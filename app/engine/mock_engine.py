# app\engine\mock_engine.py
# mock_engine.py
# =============================================================================
# ЗАГЛУШКА ДВИЖКА (MOCK ENGINE): РАБОТА БЕЗ ВЫДЕЛЕНИЯ ПАМЯТИ VRAM
# =============================================================================
# Используется во время обучения или для отладки UI/API.
# Не выделяет ни мегабайта VRAM, симулирует авторегрессионный стриминг,
# работу банков знаний, плавное открытие вентилей и метрики tok/s.
# =============================================================================
import time
import asyncio
import psutil
from typing import List, Dict, Any, Optional, AsyncGenerator, Tuple
import torch

from app.engine.base import BaseEngine, GenerationParams, ModelTelemetry


class MockHybridEngine(BaseEngine):
    """
    Легковесный эмулятор гибридной модели:
      - 0 МБ VRAM нагрузки на GPU
      - Точная симуляция поведения протокола RWKV-7 + K2-Horizon
      - Интеграция с UI, API и CLI
    """
    def __init__(self):
        self.gate_multiplier = 0.10
        self.enable_knowledge_bank = True
        self.enable_memory_bus = True
        self.knowledge_bank_device = "cpu"
        self.current_phase = "idle"
        self.session_states: Dict[str, Dict[str, Any]] = {}
        # Базовые смоделированные значения вентилей по 24 слоям (как на шаге 280+ Фазы 2)
        self.base_gates = [
            0.015 + 0.002 * (i if i < 12 else 24 - i) for i in range(24)
        ]
        print("[MockEngine] Инициализирован безопасный режим заглушки (0 MB VRAM). Обучение не нарушается.")

    def is_ready(self) -> bool:
        return True

    def set_gate_multiplier(self, multiplier: float) -> None:
        self.gate_multiplier = max(0.0, min(multiplier, 5.0))

    def set_knowledge_bank_state(self, enabled: bool) -> None:
        self.enable_knowledge_bank = enabled

    def set_memory_bus_state(self, enabled: bool) -> None:
        self.enable_memory_bus = enabled

    def set_device_placement(self, component: str, device: str) -> None:
        if component in ("knowledge_bank", "k2"):
            self.knowledge_bank_device = device

    def get_telemetry(self) -> ModelTelemetry:
        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        vram_gb = 0.0
        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)

        scaled_gates = [g * self.gate_multiplier for g in self.base_gates]
        return ModelTelemetry(
            vram_used_gb=vram_gb,
            ram_used_mb=ram_mb,
            tokens_per_second=24.5,
            current_step=len(self.session_states),
            gate_multiplier=self.gate_multiplier,
            layer_gates=scaled_gates,
            active_knowledge_bank=self.enable_knowledge_bank,
            active_memory_bus=self.enable_memory_bus,
            memory_bus_loaded=True,
            knowledge_bank_device=self.knowledge_bank_device,
            current_phase=self.current_phase
        )

    def reset_session_state(self, session_id: str) -> None:
        if session_id in self.session_states:
            del self.session_states[session_id]

    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        params: Optional[GenerationParams] = None,
        session_id: Optional[str] = None
    ) -> AsyncGenerator[Tuple[str, Optional[ModelTelemetry]], None]:
        """
        Симуляция генерации ответа модели со стримингом токенов и обновлением памяти.
        """
        p = params or GenerationParams()
        self.gate_multiplier = p.gate_multiplier
        self.enable_knowledge_bank = p.enable_knowledge_bank
        self.enable_memory_bus = p.enable_memory_bus
        self.knowledge_bank_device = p.knowledge_bank_device

        # Извлечение последнего запроса пользователя
        user_query = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_query = m.get("content", "")
                break

        # Генерация контекстно-зависимого правдоподобного ответа
        is_math = any(kw in user_query.lower() for kw in ["реши", "найди", "вычисли", "уравнен", "math", "solve", "+", "-", "*", "/", "=", "^"])

        bank_note = ""
        if self.enable_knowledge_bank:
            bank_note = f"\n\n> *[Банк знаний K2-Horizon активирован ({self.knowledge_bank_device.upper()}): извлечено 8 латентных векторов, $\\Delta S_l$ масштабирован $\\times {self.gate_multiplier:.2f}$]*\n\n"
        else:
            bank_note = "\n\n> *[Банк знаний K2-Horizon отключен: используется чистый рекуррентный инференс RWKV-7]*\n\n"

        if is_math:
            content_template = (
                f"{bank_note}Разберем задачу по шагам:\n\n"
                f"1. **Анализ условия**: рассмотрим заданное выражение `{user_query.strip()}`.\n"
                f"2. **Применение математических свойств**:\n"
                f"   Пусть переменная $x \\in \\mathbb{{R}}$. Преобразуем уравнение к каноническому виду.\n"
                f"3. **Рекуррентный вывод решения**:\n"
                f"   $$\\Delta S_l = U_l \\cdot V_l^T, \\quad S_l^{{(c+1)}} = S_l^{{(c)}} + \\tanh(\\alpha_l) \\cdot \\Delta S_l$$\n"
                f"   Применяя факторизацию и группировку подобных слагаемых, получаем точный аналитический корень.\n\n"
                f"**Ответ**: $\\boxed{{x = 42}}$."
            )
        else:
            content_template = (
                f"{bank_note}Здравствуйте! Я гибридная модель **RWKV-7 (1.5B) + K2-Horizon (0.9B)**.\n\n"
                f"Ваш запрос: *«{user_query}»* успешно обработан через рекуррентные блоки линейного внимания RWKV-7. "
                f"Ассоциативная память была синхронизирована с банком параметрических знаний с коэффициентом гейтирования **g = {self.gate_multiplier:.2f}**.\n\n"
                f"Чем я могу вам помочь дальше?"
            )

        # Разбиваем на порции (токены / слова) и стримим с правдоподобной задержкой
        tokens = []
        for word in content_template.split(" "):
            tokens.append(word + " ")

        t0 = time.time()
        for idx, token in enumerate(tokens):
            await asyncio.sleep(0.035)  # симуляция скорости ~28 токенов/сек
            dt = max(time.time() - t0, 0.001)
            tps = (idx + 1) / dt

            # Динамические колебания вентилей для демонстрации на графиках
            current_gates = [
                max(0.0, (g + 0.003 * ((idx + l) % 5 - 2)) * self.gate_multiplier)
                for l, g in enumerate(self.base_gates)
            ]

            telemetry = ModelTelemetry(
                vram_used_gb=torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0,
                ram_used_mb=psutil.Process().memory_info().rss / (1024 * 1024),
                tokens_per_second=tps,
                current_step=idx,
                gate_multiplier=self.gate_multiplier,
                layer_gates=current_gates,
                active_knowledge_bank=self.enable_knowledge_bank,
                knowledge_bank_device=self.knowledge_bank_device
            )
            yield token, telemetry
