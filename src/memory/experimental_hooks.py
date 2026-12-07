# src\memory\experimental_hooks.py
# experimental_hooks.py
# =============================================================================
# ЗАГОТОВКИ ДЛЯ ЭКСПЕРИМЕНТАЛЬНЫХ КОНТУРОВ ПАМЯТИ (MEMORY v3.0 EXTENSIONS)
# Все плагины выключены по умолчанию (enabled=False -> нулевой оверхед).
# =============================================================================
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseMemoryContourPlugin(nn.Module):
    """
    Унифицированный интерфейс подключения экспериментальных контуров памяти
    на произвольных частотах (T = 32, 128, 512, 2048...).
    """
    def __init__(self, name: str, update_period_tokens: int = 128, enabled: bool = False):
        super().__init__()
        self.plugin_name = name
        self.update_period_tokens = int(update_period_tokens)
        self.enabled = bool(enabled)

    def reset_session(self) -> None:
        pass

    def reset_slots(self, reset_mask: List[bool]) -> None:
        pass

    def slice_batch(self, keep_indices: List[int]) -> None:
        pass

    def rollback_to_chunk(self, chunk_tag: int) -> None:
        pass

    def on_micro_step(
        self,
        bottleneck_state: torch.Tensor,
        token_pos: int,
        entropy: float = 0.0,
    ) -> None:
        """Вызывается каждые update_period_tokens (при enabled=True)."""
        pass

    def build_kv_slots(
        self,
        query_q: torch.Tensor,
        chunk_tag: int,
    ) -> Optional[torch.Tensor]:
        """Возвращает [B, K_ext, d_attn] для конкатенации в session_kv (или None)."""
        return None

    def on_attention_feedback(self, attn_weights: torch.Tensor) -> None:
        """Обратная связь реального внимания из UKB по слотам этого плагина."""
        pass


class HierarchicalPyramidPlugin(BaseMemoryContourPlugin):
    """
    Заготовка 4-уровневой иерархической памяти с кратными периодами (32, 128, 512, 2048)
    (идеи Nested Learning / HOPE, TNT, MS-SSM и дерева Фенвика Log-Linear Attention).

    === АРХИТЕКТУРНЫЙ ПЛАН (ОБЯЗАТЕЛЬНОЕ ТРЕБОВАНИЕ ДЛЯ СЛЕДУЮЩЕГО ЭТАПА) ===
    1. Иерархическая память НЕ должна читать произвольные скрытые активации
       замороженного бэкбона RWKV-7 напрямую.
    2. Она будет работать ИСКЛЮЧИТЕЛЬНО с матричным состоянием S_mem полностью нового
       выделенного RWKV-слоя, добавленного в бэкбон после слоёв 2..6.
    3. Для этого выделенного слоя необходимо модифицировать residual connection
       (например, гейтированный/суженный skip или проекционный ботлнек с нулевым/
       ограниченным прямым обходом), чтобы сформировать строгий информационный
       ботлнек и заставить значимые признаки проходить через состояние S_mem,
       не допуская неконтролируемого просачивания произвольных активаций слоя.
    4. Обновление уровней пирамиды:
         - Level 0 (32 tok):   быстрое локальное сжатие S_mem (локальный контекст / шаг формулы)
         - Level 1 (128 tok):  базовый чанк (синхронизирован с M+ и UKB)
         - Level 2 (512 tok):  среднесрочная сводка (абзац / блок рассуждения)
         - Level 3 (2048 tok): глобальный якорь эпизода (логарифмическая пирамида до 100M)
    =========================================================================
    """
    def __init__(
        self,
        d_attn: int = 512,
        periods: Tuple[int, ...] = (32, 128, 512, 2048),
        slots_per_level: int = 2,
        enabled: bool = False,
    ):
        super().__init__(name="hier_pyramid", update_period_tokens=min(periods), enabled=enabled)
        self.d_attn = d_attn
        self.periods = tuple(int(p) for p in periods)
        self.slots_per_level = int(slots_per_level)

        # Заготовка: послойные проекторы уровней иерархии и их временные эмбеддинги
        self.level_embed = nn.Parameter(torch.randn(len(self.periods), 1, d_attn) * 0.02)
        self.level_decay_logits = nn.Parameter(torch.tensor([-0.5, 0.5, 1.5, 2.5], dtype=torch.float32)[: len(self.periods)])
        # Буферы сжатых сводок на CPU/GPU (инициализируются лениво при активации)
        self._level_states: Dict[int, Optional[torch.Tensor]] = {p: None for p in self.periods}

    def reset_session(self) -> None:
        for p in self.periods:
            self._level_states[p] = None

    def reset_slots(self, reset_mask: List[bool]) -> None:
        if not any(reset_mask):
            return
        for p, st in self._level_states.items():
            if st is not None:
                for b, do_r in enumerate(reset_mask):
                    if do_r and b < st.shape[0]:
                        st[b].zero_()

    def slice_batch(self, keep_indices: List[int]) -> None:
        for p, st in self._level_states.items():
            if st is not None:
                self._level_states[p] = st[keep_indices].clone()

    def on_micro_step(
        self,
        bottleneck_state: torch.Tensor,
        token_pos: int,
        entropy: float = 0.0,
    ) -> None:
        """
        Принимает сжатое представление S_mem выделенного bottleneck RWKV-слоя [B, slots_per_level, d_attn].
        Обновляет только те уровни пирамиды, для которых token_pos кратен периоду p.
        """
        if not self.enabled:
            return
        decays = torch.sigmoid(self.level_decay_logits.float())
        for idx, p in enumerate(self.periods):
            if token_pos > 0 and (token_pos % p == 0):
                d = float(decays[idx].item())
                cur = self._level_states[p]
                x = bottleneck_state.detach().float()
                if cur is None or cur.shape != x.shape or cur.device != x.device:
                    self._level_states[p] = x.clone()
                else:
                    self._level_states[p] = d * cur + (1.0 - d) * x

    def build_kv_slots(self, query_q: torch.Tensor, chunk_tag: int) -> Optional[torch.Tensor]:
        if not self.enabled:
            return None
        parts = []
        dt = query_q.dtype
        dev = query_q.device
        for idx, p in enumerate(self.periods):
            st = self._level_states[p]
            if st is not None:
                parts.append(st.to(device=dev, dtype=dt) + self.level_embed[idx].to(device=dev, dtype=dt).unsqueeze(0))
        if not parts:
            return None
        return torch.cat(parts, dim=1)


class OmegaSurpriseGatePlugin(BaseMemoryContourPlugin):
    """
    Заготовка под оконное правило Omega-Rule (Google ATLAS, ICML 2026):
    оценка «удивления» (surprise) целого окна контекста вместо одиночного токена
    для фильтрации шумных чанков до записи в M+ / Larimar.
    """
    def __init__(self, d_attn: int = 512, window_tokens: int = 128, enabled: bool = False):
        super().__init__(name="omega_surprise", update_period_tokens=window_tokens, enabled=enabled)
        self.surprise_head = nn.Sequential(
            nn.LayerNorm(d_attn + 1),
            nn.Linear(d_attn + 1, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.surprise_head[-1].bias, 1.0)
        self.last_write_gate: Optional[torch.Tensor] = None

    def compute_write_gate(self, chunk_summary: torch.Tensor, window_entropy: float = 0.0) -> torch.Tensor:
        """Возвращает скалярный гейт записи в [0, 1] формы [B]. При enabled=False всегда 1.0."""
        B = chunk_summary.shape[0]
        if not self.enabled:
            return torch.ones((B,), device=chunk_summary.device, dtype=torch.float32)
        dt = self.surprise_head[1].weight.dtype
        ent = torch.full((B, 1), float(window_entropy), device=chunk_summary.device, dtype=dt)
        g = torch.sigmoid(self.surprise_head(torch.cat([chunk_summary.to(dtype=dt), ent], dim=-1)).squeeze(-1).float())
        self.last_write_gate = g.detach()
        return g


class ContentStateAnchorPlugin(BaseMemoryContourPlugin):
    """
    Заготовка под Content-Routed State Anchors (MARCH / Google Memory Caching)
    и оффлайн-консолидацию (Google Sleep Framework) для контекстов 10M–100M токенов.
    """
    def __init__(
        self,
        d_attn: int = 512,
        anchor_period_tokens: int = 2048,
        max_anchors: int = 16384,
        enabled: bool = False,
    ):
        super().__init__(name="state_anchors", update_period_tokens=anchor_period_tokens, enabled=enabled)
        self.d_attn = d_attn
        self.max_anchors = int(max_anchors)
        self._anchor_keys_cpu: List[torch.Tensor] = []
        self._anchor_vals_cpu: List[torch.Tensor] = []

    def reset_session(self) -> None:
        self._anchor_keys_cpu.clear()
        self._anchor_vals_cpu.clear()