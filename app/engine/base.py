# app\engine\base.py
# base.py
# =============================================================================
# БАЗОВЫЙ ИНТЕРФЕЙС И ДАТАКЛАССЫ ДВИЖКА МОДЕЛЕЙ (ENGINE BASE)
# =============================================================================
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, AsyncGenerator, Tuple


@dataclass
class GenerationParams:
    """Параметры генерации текста и управления памятью."""
    temperature: float = 0.7
    top_p: float = 0.85
    presence_penalty: float = 0.3
    frequency_penalty: float = 0.3
    max_tokens: int = 512
    stop_sequences: List[str] = field(default_factory=lambda: ["\n\nUser:", "\n\nQuestion:", "</s>", "<|im_end|>"])
    # Множитель скалярных вентилей alpha: 1.0 = как при обучении, 0.0 = выключено, >1.0 = усиление
    gate_multiplier: float = 0.10
    # Включение/выключение банка знаний K2-Horizon
    enable_knowledge_bank: bool = True
    # Включение/выключение многоконтурной памяти (Memory Bus)
    enable_memory_bus: bool = True
    # Включение/выключение ризонинга по префиксу (<think> vs <think></think>)
    enable_reasoning: bool = False
    # Устройство для банка знаний: 'cpu' (для экономии VRAM) или 'cuda'
    knowledge_bank_device: str = "cpu"


@dataclass
class ModelTelemetry:
    """Телеметрия состояния модели и ресурсов системы."""
    vram_used_gb: float = 0.0
    ram_used_mb: float = 0.0
    tokens_per_second: float = 0.0
    current_step: int = 0
    # Множитель скалярных вентилей
    gate_multiplier: float = 1.0
    # Значения вентилей tanh(alpha_l) * multiplier по 24 слоям
    layer_gates: List[float] = field(default_factory=lambda: [0.0] * 24)
    active_knowledge_bank: bool = True
    active_memory_bus: bool = False
    memory_bus_loaded: bool = False
    knowledge_bank_device: str = "cpu"
    # Текущая фаза вычислений: "idle", "rwkv" (только RWKV), "knowledge_bank" (ожидание/расчет банка знаний)
    current_phase: str = "idle"
    # Индекс текущего чанка между обращениями к банку знаний (для визуальной разметки)
    chunk_index: int = 0


class BaseEngine(ABC):
    """Абстрактный базовый класс движка генерации."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Готовность движка к инференсу."""
        pass

    @abstractmethod
    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        params: Optional[GenerationParams] = None,
        session_id: Optional[str] = None
    ) -> AsyncGenerator[Tuple[str, Optional[ModelTelemetry]], None]:
        """
        Асинхронный генератор потока токенов.
        Возвращает кортежи: (текст_токена, телеметрия_шага).
        """
        pass

    @abstractmethod
    def set_gate_multiplier(self, multiplier: float) -> None:
        """Динамическая настройка множителя вентилей памяти."""
        pass

    @abstractmethod
    def set_knowledge_bank_state(self, enabled: bool) -> None:
        """Включение/выключение банка знаний."""
        pass

    @abstractmethod
    def set_memory_bus_state(self, enabled: bool) -> None:
        """Включение/выключение многоконтурной памяти (Memory Bus)."""
        pass

    @abstractmethod
    def set_device_placement(self, component: str, device: str) -> None:
        """Перемещение компонента ('knowledge_bank', 'rwkv') на CPU или GPU."""
        pass

    @abstractmethod
    def get_telemetry(self) -> ModelTelemetry:
        """Получение текущей телеметрии."""
        pass

    @abstractmethod
    def reset_session_state(self, session_id: str) -> None:
        """Сброс рекуррентной памяти RWKV-7 для указанной сессии."""
        pass
