# tests\test_inference_phase2.py
# test_inference_phase2.py
# -*- coding: utf-8 -*-
"""
Тест реального инференса гибридной модели RWKV-7 (1.5B) + K2-Horizon (0.9B) с весами Фазы 2.
"""
import os
import sys
import asyncio
import torch

from app.engine.hybrid_engine import HybridProductionEngine
from app.engine.base import GenerationParams


async def run_test():
    print("=" * 80)
    print("ТЕСТИРОВАНИЕ РЕАЛЬНОГО ИНФЕРЕНСА С ЧЕКПОИНТОМ ФАЗЫ 2")
    print("=" * 80)

    adapter_path = "checkpoints/phase2/phase2_adapter_best.pt"
    if not os.path.exists(adapter_path):
        print(f"ОШИБКА: Чекпоинт {adapter_path} не найден!")
        return

    print(f"Инициализация HybridProductionEngine с {adapter_path}...")
    engine = HybridProductionEngine(
        adapter_ckpt_path=adapter_path,
        lazy_load=False
    )

    t = engine.get_telemetry()
    print(f"Телеметрия до генерации: VRAM = {t.vram_used_gb:.2f} GiB, RAM = {t.ram_used_mb:.1f} MB")
    print(f"Среднее значение вентилей: {sum(t.layer_gates)/len(t.layer_gates):.5f}")

    messages = [
        {"role": "user", "content": "What is 2 + 3? Answer shortly."}
    ]

    print("\n" + "-" * 40)
    print("1. ТЕСТ С АДАПТЕРАМИ ФАЗЫ 2 (Gate = 1.0, Банк знаний K2 = ВКЛ):")
    print("-" * 40)
    params_adapted = GenerationParams(
        max_tokens=40,
        temperature=0.7,
        top_p=0.85,
        gate_multiplier=1.0,
        enable_knowledge_bank=True,
        stop_sequences=["\n\nUser:"]
    )

    full_response_adapted = ""
    last_telemetry = None
    async for token_text, telemetry in engine.generate_stream(messages, params=params_adapted, session_id="test_session_1"):
        full_response_adapted += token_text
        print(token_text, end="", flush=True)
        last_telemetry = telemetry

    print("\n")
    if last_telemetry:
        print(f"Скорость: {last_telemetry.tokens_per_second:.1f} tok/s | VRAM: {last_telemetry.vram_used_gb:.2f} GiB | RAM: {last_telemetry.ram_used_mb:.1f} MB")

    print("\n" + "-" * 40)
    print("2. ТЕСТ ЧИСТОГО RWKV-7 (Gate = 0.0, Банк знаний K2 = ВЫКЛ):")
    print("-" * 40)
    engine.reset_session_state("test_session_2")
    params_rwkv_only = GenerationParams(
        max_tokens=40,
        temperature=0.7,
        top_p=0.85,
        gate_multiplier=0.0,
        enable_knowledge_bank=False,
        stop_sequences=["\n\nUser:"]
    )

    full_response_rwkv = ""
    async for token_text, telemetry in engine.generate_stream(messages, params=params_rwkv_only, session_id="test_session_2"):
        full_response_rwkv += token_text
        print(token_text, end="", flush=True)

    print("\n")
    print("=" * 80)
    print("ТЕСТ УСПЕШНО ЗАВЕРШЕН!")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(run_test())
