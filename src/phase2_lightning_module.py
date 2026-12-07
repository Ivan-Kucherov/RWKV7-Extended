# src\phase2_lightning_module.py
# phase2_lightning_module.py
# =============================================================================
# LIGHTNING МОДУЛЬ ДЛЯ ФАЗЫ 2 (v2.1): UKB v2.1 + DUAL-LORA + ROSA/ENGRAM
# =============================================================================
import gc
import inspect
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import psutil
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from configuration_k2_horizon import K2HorizonConfig
from model import (
    HybridRWKV7KnowledgeBank,
    K2HorizonKnowledgeBank,
    RWKV7aLM,
    compute_hybrid_loss,
    load_rwkv7_from_safetensors,
)
from modeling_k2_horizon import K2HorizonForCausalLM


def wasserstein_uld_loss(pred_logits: torch.Tensor, top_teacher_probs: torch.Tensor) -> torch.Tensor:
    """Universal Logit Distillation (ULD) через расстояние Вассерштейна W_1."""
    pred_probs = F.softmax(pred_logits.float(), dim=-1)
    k = top_teacher_probs.shape[-1]
    top_student_probs, _ = torch.topk(pred_probs, k=k, dim=-1)
    top_student_probs = top_student_probs / (top_student_probs.sum(dim=-1, keepdim=True) + 1e-8)

    cdf_student = torch.cumsum(top_student_probs, dim=-1)
    cdf_teacher = torch.cumsum(top_teacher_probs.to(pred_logits.device, dtype=torch.float32), dim=-1)
    return torch.mean(torch.abs(cdf_student - cdf_teacher))


class LoRALinearWrapper(nn.Module):
    """Лёгкая обёртка LoRA поверх замороженного nn.Linear без изменения исходных весов."""

    def __init__(self, base: nn.Linear, r: int, alpha: Optional[float] = None, group_name: str = "main"):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha if alpha is not None else r)
        self.scaling = self.alpha / float(self.r)
        self.group_name = group_name

        for p in self.base.parameters():
            p.requires_grad = False

        in_f = base.in_features
        out_f = base.out_features
        dt = base.weight.dtype
        dev = base.weight.device

        self.lora_A = nn.Parameter(torch.empty((self.r, in_f), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_dt = x.to(dtype=self.lora_A.dtype)
        delta = F.linear(F.linear(x_dt, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(dtype=out.dtype)


def inject_dual_lora_into_rwkv(
    rwkv_model: nn.Module,
    lora_main_r: int = 128,
    lora_mem_r: int = 16,
    early_layers: int = 6,
) -> Dict[str, int]:
    """
    Встраивает Dual-LoRA в блоки RWKV-7:
      - слои 0..early_layers-1 -> lora_mem (под ROSA / Engram)
      - слои early_layers..23  -> lora_main (под домен и шину UKB v2.1)
    """
    target_names = {"receptance", "key", "value", "output"}
    stats = {"mem_layers": 0, "main_layers": 0, "mem_params": 0, "main_params": 0}
    blocks = getattr(rwkv_model, "blocks", None)
    if blocks is None:
        return stats

    for l_idx, block in enumerate(blocks):
        is_early = l_idx < early_layers
        r_use = lora_mem_r if is_early else lora_main_r
        g_name = "mem" if is_early else "main"
        if r_use <= 0:
            continue

        for sub_name in ("att", "ffn"):
            sub = getattr(block, sub_name, None)
            if sub is None:
                continue
            for attr_name, child in list(sub.named_children()):
                if attr_name in target_names and isinstance(child, nn.Linear):
                    wrapped = LoRALinearWrapper(child, r=r_use, alpha=float(r_use), group_name=g_name)
                    setattr(sub, attr_name, wrapped)
                    n_p = wrapped.lora_A.numel() + wrapped.lora_B.numel()
                    stats[f"{g_name}_layers"] += 1
                    stats[f"{g_name}_params"] += n_p
    return stats


class Phase2LightningModule(pl.LightningModule):
    """
    LightningModule для Фазы 2 v2.1:
      - Замороженные базовые модели: RWKV-7 1.5B + K2-Horizon 0.9B
      - Шина UKB v2.1 (16 софт-токенов, адаптивный SANE a=3.0)
      - Dual-LoRA (lora_main + lora_mem)
      - ROSA + DynamicSessionEngram (legacy-контуры отключены по умолчанию)
      - Контрастивный Shuffle-Margin Loss + калибровка гейтов строго по shuf_gap > threshold
    """

    def __init__(
        self,
        k2_path: str = r"G:\models\K2-Horizon-0.9B",
        rwkv_path: str = r"G:\models\RWKV7-G1k-1.5B-20260930",
        phase1_ckpt_path: Optional[str] = r"checkpoints\phase1_5\phase1_5_last.pt",
        lr: float = 1e-4,
        lr_lora: float = 5e-5,
        beta_norm: float = 0.002,
        lambda_uld: float = 0.3,
        weight_decay: float = 0.01,
        use_ukb_v2: bool = True,
        k_soft: int = 16,
        sane_a: float = 3.0,
        use_dual_lora: bool = True,
        lora_main_r: int = 128,
        lora_mem_r: int = 16,
        enable_rosa: bool = True,
        enable_engram: bool = True,
        disable_legacy_memory: bool = True,
        train_mode: str = "k2_only",
        shuf_weight: float = 0.5,
        shuf_margin: float = 0.08,
        gate_weight: float = 0.25,
        gate_shuf_threshold: float = 0.02,
        symbolic_only: bool = False,
        disable_k2: bool = False,
        sane_tau_ckpt: Optional[str] = None,
        memory_profile: str = "train",
        persistent_slots: int = 0,
        d_bus: int = 512,
        rank: int = 4,
        v46_memory: bool = False,
        freeze_memory_v46: bool = False,
        lora_mem_lr_scale: float = 0.15,
        lr_mem_v46: float = 1.5e-5,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr = float(lr)
        self.lr_lora = float(lr_lora)
        self.beta_norm = float(beta_norm)
        self.lambda_uld = float(lambda_uld)
        self.weight_decay = float(weight_decay)

        self.use_ukb_v2 = bool(use_ukb_v2)
        self.k_soft = int(k_soft)
        self.sane_a = float(sane_a)
        self.use_dual_lora = bool(use_dual_lora)
        self.enable_rosa = bool(enable_rosa)
        self.enable_engram = bool(enable_engram)
        self.disable_legacy_memory = bool(disable_legacy_memory)
        self.train_mode = str(train_mode)
        self.shuf_weight = float(shuf_weight)
        self.shuf_margin = float(shuf_margin)
        self.gate_weight = float(gate_weight)
        self.gate_shuf_threshold = float(gate_shuf_threshold)
        self.symbolic_only = bool(symbolic_only)
        self.disable_k2 = bool(disable_k2)
        self.sane_tau_ckpt = sane_tau_ckpt
        self.memory_profile = str(memory_profile)
        self.persistent_slots = max(0, int(persistent_slots))
        self.d_bus = int(d_bus)
        self.rank = int(rank)
        self.v46_memory = bool(v46_memory)
        self.freeze_memory_v46 = bool(freeze_memory_v46)
        self.lora_mem_lr_scale = float(lora_mem_lr_scale)
        self.lr_mem_v46 = float(lr_mem_v46)
        self._mem_write_eps: List[Dict[str, Any]] = []
        self._mem_write_q_builder = None
        self._mem_write_every: int = 0
        self._mem_write_weight: float = 0.0
        self._mem_write_rng = None
        self._opt_step_cnt: int = 0
        self._persist_accum_tokens = 0
        self._last_shuf_gap = 0.0
        self._last_diag: Optional[Dict[str, Any]] = None
        self._stream_states: Optional[List[Dict[str, Any]]] = None

        # 1. Загрузка K2-Horizon (0.9B, заморожена) — пропускаем при disable_k2=True
        if self.disable_k2:
            print("[Phase2] --disable_k2: K2-Horizon (0.9B) отключена (экономия ~1.8 ГБ VRAM).")
            self.k2_model = None
        else:
            print("[Phase2] Загрузка K2-Horizon (0.9B)...")
            cfg = K2HorizonConfig()
            self.k2_model = K2HorizonForCausalLM(cfg)
            sf_file = os.path.join(k2_path, "model-00000-of-00001.safetensors")
            if os.path.exists(sf_file):
                weights = load_file(sf_file, device="cpu")
                self.k2_model.load_state_dict(weights, strict=False)
                del weights
            self.k2_model.to(dtype=torch.bfloat16)
            self.k2_model.eval()
            if hasattr(self.k2_model, "model"):
                self.k2_model.model.gradient_checkpointing = True

        # 2. Загрузка RWKV-7 (1.5B, база заморожена)
        print("[Phase2] Загрузка RWKV-7 (1.5B)...")
        self.rwkv_model = RWKV7aLM(
            vocab_size=65536,
            n_embd=2048,
            n_layer=24,
            head_size=64,
            dim_ffn=8192,
            d_decay=96,
            d_aaa=96,
            d_mv=64,
            d_gate=256,
        )
        load_rwkv7_from_safetensors(self.rwkv_model, rwkv_path, device="cpu")
        self.rwkv_model.to(dtype=torch.bfloat16)
        self.rwkv_model.use_cuda_graph = False
        self.rwkv_model.gradient_checkpointing = True
        self.rwkv_model.ckpt_stride = 2

        # 3. Сборка HybridRWKV7KnowledgeBank с фильтрацией поддерживаемых аргументов
        print(f"[Phase2] Сборка гибрида (UKB v2.1={self.use_ukb_v2}, k_soft={self.k_soft}, SANE a={self.sane_a})...")
        if self.disable_k2:
            # Пустая заглушка без аллокации 0.9B K2HorizonDenseDecoder
            bank = K2HorizonKnowledgeBank.__new__(K2HorizonKnowledgeBank)
            nn.Module.__init__(bank)
            bank.selected_layers = (9, 14, 20, 27)
            bank.hf_model = None
            bank.native_decoder = None
            bank.device = "cpu"
        else:
            bank = K2HorizonKnowledgeBank()
            bank.hf_model = self.k2_model

        init_sig = inspect.signature(HybridRWKV7KnowledgeBank.__init__).parameters
        candidate_kwargs: Dict[str, Any] = {
            "rwkv_model": self.rwkv_model,
            "knowledge_bank": bank,
            "n_layer": 24,
            "n_heads": 32,
            "head_dim": 64,
            "hidden_size": 2048,
            "d_llm": 1536,
            "d_attn": self.d_bus,
            "k_tokens": 8,
            "n_probes": 8,
            "rank": self.rank,
            "enable_virtual_wkv": False,
            "enable_mac_readout": self.v46_memory,
            "enable_ds_msh": self.v46_memory,
            "enable_vcro": self.v46_memory,
            "enable_pointer_copy": self.v46_memory,
            "enable_kalmanet": False,
            "enable_ukb_v2": self.use_ukb_v2,
            "ukb_m_slots": 8,
            "ukb_k_soft": self.k_soft,
            "ukb_k_resp": 8,
            "ukb_sane_a": self.sane_a,
            "enable_rosa": self.enable_rosa,
            "enable_engram": self.enable_engram,
            "enable_memory_bus": bool(self.enable_rosa or self.enable_engram or (not self.disable_legacy_memory)),
        }
        filtered_kwargs = {k: v for k, v in candidate_kwargs.items() if k in init_sig}
        self.hybrid = HybridRWKV7KnowledgeBank(**filtered_kwargs)
        self.hybrid.to(dtype=torch.bfloat16)

        # Перевод символьного контура (ROSA + Engram) в float32 ДО загрузки чекпоинтов
        self._cast_symbolic_fp32()

        # 4. Загрузка прогретого моста из Фазы 1.5 (или Фазы 1)
        if phase1_ckpt_path and str(phase1_ckpt_path).lower() != "none" and os.path.exists(phase1_ckpt_path):
            print(f"[Phase2] Загрузка прогретого моста: {phase1_ckpt_path}")
            ckpt = torch.load(phase1_ckpt_path, map_location="cpu", weights_only=True)
            for key in ("memory_probes", "query_proj", "ukb", "memory_bus", "perceiver", "cross_attn", "state_reinjection"):
                if key in ckpt and hasattr(self.hybrid, key) and getattr(self.hybrid, key) is not None:
                    miss, unexp = getattr(self.hybrid, key).load_state_dict(ckpt[key], strict=False)
                    print(f"  ✓ {key} загружен (missing={len(miss)}, unexpected={len(unexp)})")
            print(f"  ✓ Источник: phase={ckpt.get('phase', '?')}, step={ckpt.get('step', '?')}, loss={ckpt.get('loss', '?')}")
            del ckpt

        # 5. Заморозка базовых моделей
        for p in self.parameters():
            p.requires_grad = False

        # 6. Встраивание Dual-LoRA в RWKV-7 (при необходимости)
        if self.use_dual_lora:
            r_main = lora_main_r if self.train_mode in ("k2_only", "joint") else 0
            r_mem = lora_mem_r if self.train_mode in ("memory_only", "joint") else lora_mem_r
            l_stats = inject_dual_lora_into_rwkv(
                self.rwkv_model,
                lora_main_r=r_main,
                lora_mem_r=r_mem,
                early_layers=6,
            )
            print(
                f"[Phase2] Dual-LoRA встроен: "
                f"lora_mem={l_stats['mem_params'] / 1e6:.2f}M ({l_stats['mem_layers']} слоёв), "
                f"lora_main={l_stats['main_params'] / 1e6:.2f}M ({l_stats['main_layers']} слоёв)"
            )

        # 7. Разморозка шины UKB/адаптеров: нужна и для K2, и для полного 3-контурного Memory v3
        need_ukb_bus = (self.train_mode in ("k2_only", "joint")) or (not self.disable_legacy_memory)
        if need_ukb_bus:
            for p in self.hybrid.memory_probes.parameters():
                p.requires_grad = True
            for p in self.hybrid.query_proj.parameters():
                p.requires_grad = True
            if self.use_ukb_v2 and getattr(self.hybrid, "ukb", None) is not None:
                for p in self.hybrid.ukb.parameters():
                    p.requires_grad = True
                if self.disable_k2:
                    for p in self.hybrid.ukb.plugins.parameters():
                        p.requires_grad = False
                    for p in self.hybrid.ukb.query_hub.bus_gate.parameters():
                        p.requires_grad = False
                if self.k2_model is not None:
                    for p in self.k2_model.parameters():
                        p.requires_grad = False
            else:
                for attr in ("perceiver", "cross_attn", "state_reinjection"):
                    mod = getattr(self.hybrid, attr, None)
                    if mod is not None:
                        for p in mod.parameters():
                            p.requires_grad = True

        # Загрузка откалиброванного послойного потолка SANE (tau_hard_per_layer)
        if (
            self.sane_tau_ckpt
            and os.path.exists(self.sane_tau_ckpt)
            and getattr(self.hybrid, "ukb", None) is not None
            and hasattr(self.hybrid.ukb.reinjection, "tau_hard_per_layer")
        ):
            sane_sd = torch.load(self.sane_tau_ckpt, map_location="cpu", weights_only=True)
            if "tau_hard_per_layer" in sane_sd:
                self.hybrid.ukb.reinjection.tau_hard_per_layer.copy_(sane_sd["tau_hard_per_layer"].float())
                print(f"[Phase2] Загружена калибровка SANE из {self.sane_tau_ckpt}")

        # Если gate_weight <= 0 -> держим гейты UKB принудительно открытыми (нет Dead-Gate Collapse!)
        if self.use_ukb_v2 and getattr(self.hybrid, "ukb", None) is not None:
            ukb = self.hybrid.ukb
            ukb.force_bypass_gates = (self.gate_weight <= 0.0)
            ukb.force_disable_memory_bus = bool(self.disable_legacy_memory)
            if ukb.force_bypass_gates:
                for p in ukb.query_hub.bus_gate.parameters():
                    p.requires_grad = False
                if "k2_horizon" in ukb.plugins:
                    for p in ukb.plugins["k2_horizon"].router.parameters():
                        p.requires_grad = False
                    for p in ukb.plugins["k2_horizon"].conf_head.parameters():
                        p.requires_grad = False

        # Если включён symbolic_only — замораживаем всё, кроме ROSA и Engram
        if self.symbolic_only:
            for p in self.parameters():
                p.requires_grad = False

        # Разморозка ROSA + Engram внутри memory_bus.symbolic (legacy-ветки остаются замороженными)
        mb = getattr(self.hybrid, "memory_bus", None)
        if mb is not None and hasattr(mb, "symbolic"):
            self._cast_symbolic_fp32()
            sym = mb.symbolic
            for name, p in sym.named_parameters():
                if name == "rosa.rosa_embed.weight" and getattr(sym.rosa, "_frozen_emb_ref", False):
                    p.requires_grad = False
                elif name.startswith("rosa.") and not self.enable_rosa:
                    p.requires_grad = False
                elif name.startswith("engram.") and not self.enable_engram:
                    p.requires_grad = False
                else:
                    p.requires_grad = True
            mb.enable_semantic = not self.disable_legacy_memory
            mb.enable_larimar = not self.disable_legacy_memory
            if hasattr(mb, "configure_context_profile"):
                mb.configure_context_profile(self.memory_profile)
            if (not self.disable_legacy_memory) and (not self.symbolic_only):
                for p in mb.parameters():
                    p.requires_grad = True
                if getattr(sym.rosa, "_frozen_emb_ref", False):
                    sym.rosa.rosa_embed.requires_grad_(False)
            if hasattr(mb, "experimental_plugins"):
                for pl in mb.experimental_plugins.values():
                    if not pl.enabled:
                        for p in pl.parameters():
                            p.requires_grad = False

        if self.v46_memory and getattr(self.hybrid, "ukb", None) is not None:
            self.hybrid.ukb.enable_query_hub = False
            self.hybrid.ukb.vcro_dropout_prob = 0.0
            self.hybrid.ukb.force_bypass_gates = True
            self.hybrid.ukb.force_disable_memory_bus = False
            if getattr(self.hybrid, "memory_bus", None) is not None:
                self.hybrid.memory_bus.symbolic.rosa.enable_undo_log = False
                self.hybrid.memory_bus.symbolic.engram.enable_undo_log = False
        if self.freeze_memory_v46:
            # Полная заморозка памяти v4.6: учим ТОЛЬКО Dual-LoRA (математический CoT)
            for name, p in self.named_parameters():
                p.requires_grad = ("lora_" in name)
            print("[Phase2] --freeze_memory_v46: вся память v4.6 заморожена, обучается только Dual-LoRA")
        elif self.v46_memory:
            # Медленная ко-адаптация всей Memory v4.6 (запись + чтение) с отключением мёртвых веток
            for p in self.rwkv_model.mac_readouts.parameters():
                p.requires_grad = True
            if getattr(self.rwkv_model, "ds_msh", None) is not None:
                for p in self.rwkv_model.ds_msh.parameters():
                    p.requires_grad = True
            if getattr(self.rwkv_model, "pointer_head", None) is not None:
                for p in self.rwkv_model.pointer_head.parameters():
                    p.requires_grad = True
            ukb_m = getattr(self.hybrid, "ukb", None)
            if ukb_m is not None:
                for unused_u in (ukb_m.plugins, ukb_m.query_hub, ukb_m.bus_cross_attn, ukb_m.ln_q, ukb_m.ln_kv, ukb_m.ffn, ukb_m.ln_ffn):
                    for p in unused_u.parameters():
                        p.requires_grad = False
                for rn, rp in ukb_m.reinjection.named_parameters():
                    if "sane_tau_proj" not in rn:
                        rp.requires_grad = False
            mb_m = getattr(self.hybrid, "memory_bus", None)
            if mb_m is not None:
                for p in mb_m.kalmanet.parameters():
                    p.requires_grad = False
                if hasattr(mb_m.semantic.archive, "query_encoder"):
                    for p in mb_m.semantic.archive.query_encoder.parameters():
                        p.requires_grad = False
            print(f"[Phase2] Memory v4.6 активна для записи и чтения (lr_mem_v46={self.lr_mem_v46})")

        self._ensure_fp32_scalars()

        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[Phase2] Итого обучаемых параметров: {n_train / 1e6:.2f}M (режим={self.train_mode})")
        gc.collect()

    def _cast_symbolic_fp32(self) -> None:
        mb = getattr(self.hybrid, "memory_bus", None)
        if mb is None or not hasattr(mb, "symbolic"):
            return
        sym = mb.symbolic
        sym.rosa.in_proj.float()
        sym.rosa.out_proj.float()
        sym.rosa.len_gain.data = sym.rosa.len_gain.data.float()
        sym.rosa.len_bias.data = sym.rosa.len_bias.data.float()
        sym.rosa.occ_scale.data = sym.rosa.occ_scale.data.float()
        sym.engram.read_proj.float()
        sym.engram.write_proj.float()
        sym.engram.key_proj.float()
        sym.engram.gate.data = sym.engram.gate.data.float()
        if hasattr(mb, "coverage") and hasattr(mb.coverage, "penalty_scale"):
            mb.coverage.penalty_scale.data = mb.coverage.penalty_scale.data.float()
        if hasattr(mb, "semantic"):
            if hasattr(mb.semantic.fifo, "layer_mix_logits"):
                mb.semantic.fifo.layer_mix_logits.data = mb.semantic.fifo.layer_mix_logits.data.float()
            if hasattr(mb.semantic.archive, "logit_scale"):
                mb.semantic.archive.logit_scale.data = mb.semantic.archive.logit_scale.data.float()

    def _ensure_fp32_scalars(self) -> None:
        """Защита критических скаляров и маршрутизации от квантования BF16 (ULP stall)."""
        if self.use_ukb_v2 and getattr(self.hybrid, "ukb", None) is not None:
            ukb = self.hybrid.ukb
            ukb.query_hub.mhc_req_logits.data = ukb.query_hub.mhc_req_logits.data.float()
            ukb.mhc_resp_logits.data = ukb.mhc_resp_logits.data.float()
            for _attr in ("v_scale_raw", "w_preserve_raw", "v_write_logit", "a_erase_logit", "sane_tau_proj"):
                _p = getattr(ukb.reinjection, _attr, None)
                if _p is not None and hasattr(_p, "data"):
                    _p.data = _p.data.float()
        for _m in getattr(self.rwkv_model, "mac_readouts", {}).values():
            if hasattr(_m, "gate"):
                _m.gate.data = _m.gate.data.float()
        _dm = getattr(self.rwkv_model, "ds_msh", None)
        if _dm is not None and hasattr(_dm, "w_slow_shift_raw"):
            _dm.w_slow_shift_raw.data = _dm.w_slow_shift_raw.data.float()
        _ph = getattr(self.rwkv_model, "pointer_head", None)
        if _ph is not None:
            for _pa in ("ind1_gain", "ind2_gain", "ind3_gain"):
                _pp = getattr(_ph, _pa, None)
                if _pp is not None and hasattr(_pp, "data"):
                    _pp.data = _pp.data.float()
        mb_s = getattr(getattr(self.hybrid, "memory_bus", None), "semantic", None)
        if mb_s is not None and hasattr(mb_s.fifo, "group_layer_mix_logits"):
            for _gp in mb_s.fifo.group_layer_mix_logits:
                _gp.data = _gp.data.float()
            if "k2_horizon" in ukb.plugins:
                k2p = ukb.plugins["k2_horizon"]
                for attr in ("enc_scale", "h_pre_logits", "h_post_logits", "readout_mix"):
                    if hasattr(k2p, attr):
                        getattr(k2p, attr).data = getattr(k2p, attr).data.float()
        else:
            if hasattr(self.hybrid, "state_reinjection") and hasattr(self.hybrid.state_reinjection, "alpha"):
                self.hybrid.state_reinjection.alpha.data = self.hybrid.state_reinjection.alpha.data.float()
            if hasattr(self.hybrid, "perceiver") and hasattr(self.hybrid.perceiver, "scale_factor"):
                self.hybrid.perceiver.scale_factor.data = self.hybrid.perceiver.scale_factor.data.float()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.k2_model is not None:
            self.k2_model.eval()
        return self

    def on_fit_start(self):
        self._ensure_fp32_scalars()
        self._cast_symbolic_fp32()
        mb = getattr(self.hybrid, "memory_bus", None)
        if mb is not None:
            mb.reset_session()
            if getattr(mb.symbolic.rosa, "_frozen_emb_ref", False):
                mb.symbolic.rosa.rosa_embed.to("cpu")

    def get_lora_state_dict(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for name, p in self.rwkv_model.named_parameters():
            if "lora_" in name:
                out[name] = p.detach().cpu().clone()
        return out

    def load_lora_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        own = dict(self.rwkv_model.named_parameters())
        loaded = 0
        for name, tensor in sd.items():
            if name in own:
                own[name].data.copy_(tensor.to(device=own[name].device, dtype=own[name].dtype))
                loaded += 1
        print(f"  ✓ Dual-LoRA загружен ({loaded}/{len(sd)} тензоров)")

    def setup_mem_write_anchor(
        self,
        tokenizer: Any,
        jsonl_path: str,
        every: int = 4,
        weight: float = 0.4,
        seed: int = 42,
    ) -> None:
        import json, random
        from train_phase2_memory_sft import QueryBatchBuilder
        if not jsonl_path or not os.path.exists(jsonl_path):
            print(f"[Phase2] Write-anchor датасет не найден: {jsonl_path} (пропуск)")
            return
        with open(jsonl_path, "r", encoding="utf-8") as f:
            self._mem_write_eps = [json.loads(ln) for ln in f if ln.strip()]
        self._mem_write_q_builder = QueryBatchBuilder(tokenizer, chunk_size=128, max_ans_tokens=256)
        self._mem_write_every = max(1, int(every))
        self._mem_write_weight = float(weight)
        self._mem_write_rng = random.Random(seed + 1337)
        print(
            f"[Phase2] Подключён Memory Write-Anchor: {len(self._mem_write_eps)} эпизодов "
            f"(каждые {self._mem_write_every} шагов опт., weight={self._mem_write_weight})"
        )

    @staticmethod
    def _detach_states(states: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
        if states is None:
            return None
        out = []
        for st in states:
            ns = {}
            for k, sub in st.items():
                if isinstance(sub, dict):
                    ns[k] = {sk: (sv.detach().clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in sub.items()}
                elif isinstance(sub, torch.Tensor):
                    ns[k] = sub.detach().clone()
                else:
                    ns[k] = sub
            out.append(ns)
        return out

    def _prepare_continuous_states(self, reset_mask: List[bool], B: int) -> List[Dict[str, Any]]:
        need_fresh = (
            self._stream_states is None
            or not isinstance(self._stream_states, list)
            or len(self._stream_states) == 0
            or self._stream_states[0]["att"]["att"].shape[0] != B
        )
        if need_fresh:
            st = self.rwkv_model.get_initial_states(B, self.device, dtype=torch.bfloat16)
            for s in st:
                s["att"]["att"] = s["att"]["att"].float()
            self._reset_memory_modules([True] * B)
            return st

        st = self._detach_states(self._stream_states)
        reset_idxs = [b for b, r in enumerate(reset_mask) if r]
        if reset_idxs:
            for s in st:
                for sub in s.values():
                    if isinstance(sub, dict):
                        for t in sub.values():
                            if isinstance(t, torch.Tensor) and t.shape[0] == B:
                                t[reset_idxs] = 0
            self._reset_memory_modules(reset_mask)
        return st

    def _reset_memory_modules(self, reset_mask: List[bool]) -> None:
        """Сбрасывает слоты ROSA / DynamicSessionEngram строго на границах эпизодов (reset_mask[b]=True)."""
        mb = getattr(self.hybrid, "memory_bus", None)
        if mb is not None:
            if hasattr(mb, "reset_slots"):
                mb.reset_slots(reset_mask)
            elif all(reset_mask) and hasattr(mb, "reset_session"):
                mb.reset_session()

    def _detach_memory_session(self) -> None:
        mb = getattr(self.hybrid, "memory_bus", None)
        if mb is not None:
            if hasattr(mb, "symbolic") and hasattr(mb.symbolic, "engram"):
                mb.symbolic.engram.detach_session()
            if hasattr(mb, "semantic"):
                mb.semantic.detach_session()
        if hasattr(self.rwkv_model, "clear_mac_context"):
            self.rwkv_model.clear_mac_context()

    def _call_forward_tbptt(
        self,
        token_chunks: List[torch.Tensor],
        disable_knowledge_bank: bool = False,
        shuffle_bank: bool = False,
        initial_states: Optional[List[Dict[str, Any]]] = None,
        reset_mask: Optional[List[bool]] = None,
    ):
        sig = inspect.signature(self.hybrid.forward_tbptt).parameters
        has_mb = getattr(self.hybrid, "memory_bus", None) is not None
        kwargs: Dict[str, Any] = {
            "token_chunks": token_chunks,
            "disable_knowledge_bank": disable_knowledge_bank,
            "shuffle_bank": shuffle_bank,
        }
        if "disable_memory_bus" in sig:
            kwargs["disable_memory_bus"] = (not has_mb)
        if "reset_memory_bus" in sig:
            kwargs["reset_memory_bus"] = (reset_mask is None)
        if "symbolic_only" in sig:
            kwargs["symbolic_only"] = bool(self.symbolic_only)
        if initial_states is not None:
            for k_st in ("initial_states", "init_states", "states"):
                if k_st in sig:
                    kwargs[k_st] = initial_states
                    break
        if reset_mask is not None and "reset_mask" in sig:
            kwargs["reset_mask"] = reset_mask
        return self.hybrid.forward_tbptt(**kwargs)

    @staticmethod
    def _per_sample_ce(logits_list: List[torch.Tensor], target_chunks: List[torch.Tensor]) -> torch.Tensor:
        """Возвращает средний CE по каждому примеру батча [B]."""
        B = target_chunks[0].shape[0]
        sum_loss = torch.zeros(B, device=target_chunks[0].device, dtype=torch.float32)
        sum_cnt = torch.zeros(B, device=target_chunks[0].device, dtype=torch.float32)
        for lc, tc in zip(logits_list, target_chunks):
            tok_l = F.cross_entropy(
                lc.float().reshape(-1, lc.size(-1)),
                tc.reshape(-1),
                reduction="none",
                ignore_index=-100,
            ).view(B, -1)
            mask = (tc != -100).float()
            sum_loss = sum_loss + (tok_l * mask).sum(dim=1)
            sum_cnt = sum_cnt + mask.sum(dim=1)
        return sum_loss / sum_cnt.clamp_min(1.0)

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        token_chunks = [c.to(self.device, non_blocking=True) for c in batch["token_chunks"]]
        target_chunks = [c.to(self.device, non_blocking=True) for c in batch["target_chunks"]]
        B = token_chunks[0].shape[0]

        accum = max(1, int(getattr(self.trainer, "accumulate_grad_batches", 1)))
        is_accum_end = ((batch_idx + 1) % accum == 0)

        disable_kb = (self.train_mode == "memory_only") or self.disable_k2
        reset_mask = batch.get("reset_mask", None)
        n_pers = min(self.persistent_slots, B)
        if reset_mask is not None and n_pers > 0 and self._stream_states is not None:
            if self._persist_accum_tokens >= 32768:
                reset_mask = [True if b < n_pers else bool(r) for b, r in enumerate(reset_mask)]
                self._persist_accum_tokens = 0
            else:
                reset_mask = [False if b < n_pers else bool(r) for b, r in enumerate(reset_mask)]
        if n_pers > 0:
            self._persist_accum_tokens += sum(int(c.shape[1]) for c in token_chunks)
        init_states = self._prepare_continuous_states(reset_mask, B) if reset_mask is not None else None

        # Контекстное окно без обучающих токенов (-100): обновляем состояния под no_grad без NaN
        total_valid_toks = sum(int((tc != -100).sum().item()) for tc in target_chunks)
        if total_valid_toks == 0:
            with torch.no_grad():
                _, next_states, _, _ = self._call_forward_tbptt(
                    token_chunks=token_chunks,
                    disable_knowledge_bank=disable_kb,
                    shuffle_bank=False,
                    initial_states=init_states,
                    reset_mask=reset_mask,
                )
            if reset_mask is not None and isinstance(next_states, list):
                self._stream_states = self._detach_states(next_states)
            self._detach_memory_session()
            dummy = next(p for p in self.parameters() if p.requires_grad)
            return dummy.sum() * 0.0

        # 1. Прямой проход Truncated BPTT по окну (512 токенов) с непрерывными состояниями
        logits_list, next_states, delta_states, curr_states = self._call_forward_tbptt(
            token_chunks=token_chunks,
            disable_knowledge_bank=disable_kb,
            shuffle_bank=False,
            initial_states=init_states,
            reset_mask=reset_mask,
        )
        if reset_mask is not None and isinstance(next_states, list):
            self._stream_states = self._detach_states(next_states)
        self._detach_memory_session()

        # 2. NaN-safe кросс-энтропия + мягкий штраф нормы
        ce_real_ps = self._per_sample_ce(logits_list, target_chunks)
        valid_sample_mask = torch.stack(
            [sum((tc[b] != -100).sum() for tc in target_chunks) > 0 for b in range(B)]
        ).float()
        ce_loss = (ce_real_ps * valid_sample_mask).sum() / valid_sample_mask.sum().clamp_min(1.0)
        norm_loss = torch.tensor(0.0, device=self.device)
        if self.beta_norm > 0.0 and delta_states:
            n_terms = [
                d.float().pow(2).mean()
                for step_d in delta_states
                for d in (step_d if isinstance(step_d, list) else [step_d])
                if isinstance(d, torch.Tensor)
            ]
            if n_terms:
                norm_loss = torch.stack(n_terms).mean()
        # Декорреляция слотов dec_K2 по батчу (не даёт шине схлопнуться в константный сдвиг)
        loss_y_decorr = ce_loss * 0.0
        ukb_cur = getattr(self.hybrid, "ukb", None) if self.use_ukb_v2 else None
        resp_slots = getattr(ukb_cur, "last_resp_slots", None) if ukb_cur is not None else None
        if (not disable_kb) and resp_slots and len(resp_slots) > 0 and B > 1:
            y_flat = F.normalize(resp_slots[0].float().reshape(B, -1), dim=-1)
            y_sim = y_flat @ y_flat.T
            y_off = y_sim.masked_select(~torch.eye(B, dtype=torch.bool, device=self.device))
            loss_y_decorr = F.relu(y_off - 0.35).pow(2).mean()

        loss_total = ce_loss + self.beta_norm * norm_loss + 0.25 * loss_y_decorr

        # 3. ULD-дистилляция (если есть кэш учителя для math-примеров)
        distill_loss = torch.tensor(0.0, device=self.device)
        if "teacher_probs" in batch and self.lambda_uld > 0.0:
            teacher_probs = batch["teacher_probs"].to(self.device, non_blocking=True)
            full_student_logits = torch.cat(logits_list, dim=1)
            if full_student_logits.shape[1] == teacher_probs.shape[1]:
                distill_loss = wasserstein_uld_loss(full_student_logits, teacher_probs)
                loss_total = loss_total + self.lambda_uld * distill_loss

        # 4. Контрастивный Shuffle-Margin + калибровка гейтов строго по shuf_gap > threshold
        loss_shuf_margin = ce_loss * 0.0
        loss_gates = ce_loss * 0.0
        if (not disable_kb) and B > 1 and is_accum_end and (self.shuf_weight > 0.0 or self.gate_weight > 0.0):
            # Сохраняем гейты от реального прохода до вызова shuffled
            ukb = getattr(self.hybrid, "ukb", None) if self.use_ukb_v2 else None
            saved_gates = dict(getattr(ukb, "last_gate_tensors", {})) if ukb is not None else {}

            with torch.no_grad():
                shuf_init = self._detach_states(init_states) if init_states is not None else None
                shuf_logits, _, _, _ = self._call_forward_tbptt(
                    token_chunks=token_chunks,
                    disable_knowledge_bank=False,
                    shuffle_bank=True,
                    initial_states=shuf_init,
                    reset_mask=reset_mask,
                )
                ce_shuf_ps = self._per_sample_ce(shuf_logits, target_chunks)
                shuf_gap_ps = ce_shuf_ps - ce_real_ps.detach()
                self._last_shuf_gap = float(shuf_gap_ps.mean().item())

            if self.shuf_weight > 0.0:
                loss_shuf_margin = F.relu(ce_real_ps - ce_shuf_ps + self.shuf_margin).mean()
                loss_total = loss_total + (self.shuf_weight * 2.0) * loss_shuf_margin

            if self.gate_weight > 0.0 and saved_gates:
                # Таргет гейтов = 1 ТОЛЬКО если реальный K2 побил перемешанный K2 на > gate_shuf_threshold
                gate_target = (shuf_gap_ps > self.gate_shuf_threshold).float()
                g_terms: List[torch.Tensor] = []
                b_l = saved_gates.get("bus_gate_logit")
                r_l = saved_gates.get("router_logits", {}).get("k2_horizon")
                c_l = saved_gates.get("conf_logits", {}).get("k2_horizon")
                for lg in (b_l, r_l, c_l):
                    if lg is not None and lg.requires_grad:
                        g_terms.append(F.binary_cross_entropy_with_logits(lg.float(), gate_target))
                if g_terms:
                    loss_gates = sum(g_terms) / len(g_terms)
                    loss_total = loss_total + self.gate_weight * loss_gates

        # 5. Диагностика и метрики
        with torch.no_grad():
            ukb = getattr(self.hybrid, "ukb", None) if self.use_ukb_v2 else None
            if ukb is not None:
                diag_u = getattr(ukb, "last_diag", {})
                mean_gate = float(diag_u.get("bus_gate", 0.0))
                router_p = float(diag_u.get("router_mean", 0.0))
                conf_p = float(diag_u.get("conf_mean", 0.0))
                sane_clip = float(diag_u.get("sane_clip_frac", 0.0))
                max_gate = max(mean_gate, router_p, conf_p)
            else:
                gates = torch.tanh(self.hybrid.state_reinjection.alpha).abs()
                mean_gate = float(gates.mean().item())
                max_gate = float(gates.max().item())
                router_p = conf_p = sane_clip = 0.0

            vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
            ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)

            last_logits = logits_list[-1]
            correct_toks = 0.0
            total_toks = 0.0
            for lc, tc in zip(logits_list, target_chunks):
                vm = tc != -100
                if vm.any():
                    correct_toks += float((lc.argmax(dim=-1)[vm] == tc[vm]).float().sum().item())
                    total_toks += float(vm.sum().item())
            top1_acc = (correct_toks / total_toks * 100.0) if total_toks > 0.0 else 0.0

            sample_logits = last_logits[0, ::4, :].float()
            logit_max = float(sample_logits.abs().max().item())
            logit_std = float(sample_logits.std().item())
            probs = F.softmax(sample_logits, dim=-1)
            output_entropy = float(-(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean().item())

            state_norm = float(torch.stack([s.float().norm() for s in curr_states[-1]]).mean().item())
            train_ppl = math.exp(min(float(ce_loss.item()), 20.0))

            # Сохраняем срез реального батча для текстового аудита в Phase2RichLoggerCallback
            if is_accum_end:
                per_tok_losses = [
                    F.cross_entropy(lc[0].float(), tc[0], reduction="none", ignore_index=-100).detach().cpu()
                    for lc, tc in zip(logits_list, target_chunks)
                ]
                domains = batch.get("domains", ["math"] * B)
                self._last_diag = {
                    "tokens": torch.cat([c[0].detach().cpu() for c in token_chunks], dim=0),
                    "targets": torch.cat([c[0].detach().cpu() for c in target_chunks], dim=0),
                    "losses": torch.cat(per_tok_losses, dim=0),
                    "last_logits_0": last_logits[0].detach().cpu(),
                    "chunk_lens": [int(c.shape[1]) for c in token_chunks],
                    "chunk_0_tokens": [c[0:1].detach().cpu() for c in token_chunks],
                    "domain_0": domains[0] if domains else "math",
                    "ukb_diag": {
                        "bus_gate": mean_gate,
                        "router": router_p,
                        "conf": conf_p,
                        "sane_clip": sane_clip,
                        "shuf_gap": self._last_shuf_gap,
                    },
                }

        if is_accum_end:
            self.log("01_loss/train_total", float(loss_total.item()), on_step=True, on_epoch=False)
            self.log("01_loss/train_ce", float(ce_loss.item()), on_step=True, on_epoch=False)
            self.log("01_loss/train_ppl", train_ppl, on_step=True, on_epoch=False)
            self.log("01_loss/norm_penalty", float(norm_loss.item()), on_step=True, on_epoch=False)
            self.log("01_loss/shuf_margin", float(loss_shuf_margin.item()), on_step=True, on_epoch=False)
            self.log("01_loss/gates_bce", float(loss_gates.item()), on_step=True, on_epoch=False)
            if "teacher_probs" in batch:
                self.log("01_loss/distill_uld", float(distill_loss.item()), on_step=True, on_epoch=False)

            self.log("02_stability/logit_max", logit_max, on_step=True, on_epoch=False)
            self.log("02_stability/logit_std", logit_std, on_step=True, on_epoch=False)
            self.log("02_stability/state_norm", state_norm, on_step=True, on_epoch=False)
            self.log("02_stability/output_entropy", output_entropy, on_step=True, on_epoch=False)

            self.log("03_ukb/shuf_gap_nats", self._last_shuf_gap, on_step=True, on_epoch=False)
            self.log("03_ukb/bus_gate", mean_gate, on_step=True, on_epoch=False)
            self.log("03_ukb/router_prob", router_p, on_step=True, on_epoch=False)
            self.log("03_ukb/conf_prob", conf_p, on_step=True, on_epoch=False)
            self.log("03_ukb/sane_clip_frac", sane_clip, on_step=True, on_epoch=False)
            if ukb is not None and "sane_tau_mean" in getattr(ukb, "last_diag", {}):
                self.log("03_ukb/sane_tau_mean", float(ukb.last_diag["sane_tau_mean"]), on_step=True, on_epoch=False)

            mb = getattr(self.hybrid, "memory_bus", None)
            if mb is not None and hasattr(mb, "symbolic"):
                sym = mb.symbolic
                self.log("03_memory/rosa_len_gain", float((0.05 + F.softplus(sym.rosa.len_gain.float())).item()), on_step=True, on_epoch=False)
                self.log("03_memory/engram_gate_tanh", float(torch.tanh(sym.engram.gate.float()).item()), on_step=True, on_epoch=False)
                if n_pers > 0 and n_pers < B:
                    p_m = valid_sample_mask[:n_pers]
                    c_m = valid_sample_mask[n_pers:]
                    if p_m.sum() > 0 and c_m.sum() > 0:
                        ce_p = float(((ce_real_ps[:n_pers] * p_m).sum() / p_m.sum()).item())
                        ce_c = float(((ce_real_ps[n_pers:] * c_m).sum() / c_m.sum()).item())
                        self.log("03_memory/ce_persistent", ce_p, on_step=True, on_epoch=False)
                        self.log("03_memory/ce_clean", ce_c, on_step=True, on_epoch=False)
                        self.log("03_memory/ce_gap_persist_minus_clean", ce_p - ce_c, on_step=True, on_epoch=False)
                    self.log("03_memory/persist_accum_tokens", float(self._persist_accum_tokens), on_step=True, on_epoch=False)
                if not self.disable_legacy_memory:
                    n_arch = float(sum(a.n_items for a in mb.semantic.archive._archives))
                    self.log("03_memory/mplus_archive_chunks", n_arch, on_step=True, on_epoch=False)
                    self.log("03_memory/larimar_m_ep_norm", float(mb.larimar.M_ep.float().norm().item()), on_step=True, on_epoch=False)
                    self.log("03_memory/coverage_scale", float(mb.coverage.penalty_scale.abs().item()), on_step=True, on_epoch=False)
                    if hasattr(mb.semantic.archive, "logit_scale"):
                        self.log("03_memory/mplus_logit_scale", float(mb.semantic.archive.logit_scale.float().exp().item()), on_step=True, on_epoch=False)
                last_ml = getattr(sym.rosa, "last_match_lens", None)
                if last_ml is not None and last_ml.shape == target_chunks[-1].shape:
                    vm_l = target_chunks[-1] != -100
                    if vm_l.any():
                        m_rat = float(((vm_l & (last_ml >= 2.0)).sum().item()) / max(1, int(vm_l.sum().item())))
                        self.log("03_memory/rosa_match_ratio", m_rat, on_step=True, on_epoch=False)

            self.log("04_perf/vram_allocated_gb", vram_alloc, on_step=True, on_epoch=False)
            self.log("04_perf/ram_mb", ram_mb, on_step=True, on_epoch=False)

            # Короткие ключи для прогресс-бара и коллбэков
            self.log("loss/total", float(loss_total.item()), on_step=True, on_epoch=False)
            self.log("loss/cross_entropy", float(ce_loss.item()), on_step=True, on_epoch=False)
            self.log("gates/max_abs_tanh", max_gate, on_step=True, on_epoch=False)
            self.log("loss", float(loss_total.item()), on_step=True, on_epoch=False, prog_bar=True)
            self.log("ce", float(ce_loss.item()), on_step=True, on_epoch=False, prog_bar=True)
            self.log("s_gap", self._last_shuf_gap, on_step=True, on_epoch=False, prog_bar=True)
            self.log("gate", mean_gate, on_step=True, on_epoch=False, prog_bar=True)
            self.log("clip", sane_clip * 100.0, on_step=True, on_epoch=False, prog_bar=True)
            self.log("top1", top1_acc, on_step=True, on_epoch=False, prog_bar=True)

            if self._mem_write_eps and self._mem_write_every > 0 and self._mem_write_weight > 0.0:
                self._opt_step_cnt += 1
                if self._opt_step_cnt % self._mem_write_every == 0:
                    from src.memory.write_trainer import WriteTrainingEngine
                    mb_cur = getattr(self.hybrid, "memory_bus", None)
                    saved_mb = mb_cur.export_session_state() if (mb_cur is not None and n_pers > 0) else None
                    ukb_cur2 = getattr(self.hybrid, "ukb", None)
                    prev_vdrop = float(getattr(ukb_cur2, "vcro_dropout_prob", 0.0)) if ukb_cur2 is not None else 0.0
                    if ukb_cur2 is not None:
                        ukb_cur2.vcro_dropout_prob = 0.25
                    try:
                        ep_w = self._mem_write_rng.choice(self._mem_write_eps)
                        loss_rec, pure_ce_w, top1_w, _, nce_w = WriteTrainingEngine.compute_write_reconstruction_loss(
                            hybrid=self.hybrid,
                            q_builder=self._mem_write_q_builder,
                            ep=ep_w,
                            chunk_size=128,
                            batch_size=2,
                            n_mplus_distractors=15,
                            prefill_mem_snap=None,
                            disable_rosa_prob=0.70,
                            rng=self._mem_write_rng,
                            device=str(self.device),
                        )
                        if loss_rec is not None and loss_rec.requires_grad and torch.isfinite(loss_rec):
                            loss_total = loss_total + loss_rec * (self._mem_write_weight * float(accum))
                            self.log("03_memory/write_anchor_ce", float(pure_ce_w), on_step=True, on_epoch=False)
                            self.log("03_memory/write_anchor_infonce", float(nce_w), on_step=True, on_epoch=False)
                            self.log("03_memory/write_anchor_top1", float(top1_w), on_step=True, on_epoch=False)
                    finally:
                        if ukb_cur2 is not None:
                            ukb_cur2.vcro_dropout_prob = prev_vdrop
                        self._detach_memory_session()
                        if saved_mb is not None and mb_cur is not None:
                            mb_cur.import_broadcast_state(saved_mb, B)
                            mb_cur.reset_slots([b >= n_pers for b in range(B)])

        return loss_total

    def on_before_optimizer_step(self, optimizer):
        with torch.no_grad():
            total_sq = 0.0
            for block_name in ("memory_probes", "query_proj", "ukb"):
                mod = getattr(self.hybrid, block_name, None)
                if mod is None:
                    continue
                bsq = 0.0
                for p in mod.parameters():
                    if p.requires_grad and p.grad is not None:
                        bsq += p.grad.detach().float().pow(2).sum().item()
                total_sq += bsq
                self.log(f"02_stability/grad_norm_{block_name}", math.sqrt(bsq), on_step=True, on_epoch=False)

            mb = getattr(self.hybrid, "memory_bus", None)
            if mb is not None and hasattr(mb, "symbolic"):
                for s_name in ("rosa", "engram"):
                    s_mod = getattr(mb.symbolic, s_name, None)
                    if s_mod is None:
                        continue
                    ssq = sum(p.grad.detach().float().pow(2).sum().item() for p in s_mod.parameters() if p.requires_grad and p.grad is not None)
                    total_sq += ssq
                    self.log(f"02_stability/grad_norm_mem_{s_name}", math.sqrt(ssq), on_step=True, on_epoch=False)

            lora_sq = 0.0
            for name, p in self.rwkv_model.named_parameters():
                if "lora_" in name and p.requires_grad and p.grad is not None:
                    lora_sq += p.grad.detach().float().pow(2).sum().item()
            total_sq += lora_sq
            self.log("02_stability/grad_norm_dual_lora", math.sqrt(lora_sq), on_step=True, on_epoch=False)
            self.log("02_stability/grad_norm_global", math.sqrt(total_sq), on_step=True, on_epoch=False)

    def configure_optimizers(self):
        bridge_decay: List[nn.Parameter] = []
        bridge_no_decay: List[nn.Parameter] = []
        sym_matrices: List[nn.Parameter] = []
        sym_scalars: List[nn.Parameter] = []
        lora_main_params: List[nn.Parameter] = []
        lora_mem_params: List[nn.Parameter] = []

        no_decay_suffixes = (
            "mhc_req_logits",
            "mhc_resp_logits",
            "h_pre_logits",
            "h_post_logits",
            "enc_scale",
            "soft_pos_emb",
            "readout_k2_base",
            "readout_mix",
            "v_scale_raw",
            "sane_tau_proj",
            "alpha",
            "scale_factor",
        )

        sym_scalar_suffixes = ("rosa.len_gain", "rosa.len_bias", "rosa.occ_scale", "engram.gate")
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in name:
                if any(f".blocks.{l}." in name for l in range(6)):
                    lora_mem_params.append(p)
                else:
                    lora_main_params.append(p)
            elif ".memory_bus.symbolic." in name:
                if name.endswith(sym_scalar_suffixes) or p.ndim < 2:
                    sym_scalars.append(p)
                else:
                    sym_matrices.append(p)
            elif p.ndim < 2 or name.endswith(no_decay_suffixes):
                bridge_no_decay.append(p)
            else:
                bridge_decay.append(p)

        m_lr = self.lr_mem_v46 if self.v46_memory else self.lr
        s_mat_lr = self.lr_mem_v46 if self.v46_memory else max(3e-4, self.lr)
        s_sca_lr = (self.lr_mem_v46 * 2.0) if self.v46_memory else max(1e-3, self.lr * 3.0)
        groups = []
        if bridge_decay:
            groups.append({"params": bridge_decay, "lr": m_lr, "weight_decay": self.weight_decay})
        if bridge_no_decay:
            groups.append({"params": bridge_no_decay, "lr": m_lr * (2.0 if self.v46_memory else 1.0), "weight_decay": 0.0})
        if sym_matrices:
            groups.append({"params": sym_matrices, "lr": s_mat_lr, "weight_decay": 0.01})
        if sym_scalars:
            groups.append({"params": sym_scalars, "lr": s_sca_lr, "weight_decay": 0.0})
        if lora_main_params:
            groups.append({"params": lora_main_params, "lr": self.lr_lora, "weight_decay": self.weight_decay})
        if lora_mem_params:
            groups.append({"params": lora_mem_params, "lr": self.lr_lora * self.lora_mem_lr_scale, "weight_decay": self.weight_decay})

        try:
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(groups, betas=(0.9, 0.98))
        except ImportError:
            opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)

        max_steps = getattr(self.trainer, "max_steps", 10000)
        if max_steps is None or max_steps <= 0:
            max_steps = 10000
        warmup = min(200, max(20, max_steps // 20))

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            progress = min(1.0, max(0.0, float(step - warmup) / float(max(1, max_steps - warmup))))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "step", "frequency": 1},
        }