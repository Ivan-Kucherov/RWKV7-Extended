# tests\test_cli_commands.py
# test_cli_commands.py
# -*- coding: utf-8 -*-
"""
Интеграционный тест интерактивного терминала CLI.
"""
import os
import sys
import asyncio
import io
from rich.console import Console

from app.cli import RWKVExtendedCLI
from app.engine.hybrid_engine import HybridProductionEngine
from app.engine.base import GenerationParams

async def test_cli():
    print("=" * 80)
    print("ИНТЕГРАЦИОННЫЙ ТЕСТ CLI ТЕРМИНАЛА")
    print("=" * 80)

    adapter_path = "checkpoints/phase2/phase2_adapter_best.pt"
    engine = HybridProductionEngine(adapter_ckpt_path=adapter_path, lazy_load=False)
    cli = RWKVExtendedCLI(engine=engine, storage_dir="app_data/sessions")

    # 1. Проверка баннера и списка сессий
    print("\n[1] Проверка отображения баннера и сессий:")
    cli.print_banner()
    cli.cmd_sessions()

    # 2. Создание новой сессии
    print("\n[2] Создание новой сессии диалога:")
    new_sess = cli.session_manager.create_session("Тестовая математика")
    cli.cmd_switch(new_sess.id)
    print(f"Текущая сессия: {cli.current_session_id} ({cli.get_current_title()})")

    # 3. Настройка параметров и шлюза
    print("\n[3] Настройка множителя вентилей и банка знаний:")
    cli.cmd_gate("0.1")
    cli.cmd_bank("on")
    cli.cmd_telemetry()

    # 4. Проверка генерации ответа в сессии
    print("\n[4] Тест генерации ответа в активной сессии:")
    user_prompt = "What is 10 plus 15?"
    cli.session_manager.add_message(cli.current_session_id, "user", user_prompt)
    session = cli.session_manager.get_session(cli.current_session_id)

    full_reply = ""
    params = GenerationParams(
        max_tokens=25,
        temperature=0.7,
        top_p=0.85,
        gate_multiplier=0.1,
        enable_knowledge_bank=True
    )
    async for token, tel in engine.generate_stream(session.messages, params=params, session_id=cli.current_session_id):
        full_reply += token
        print(token, end="", flush=True)
    print("\n")

    cli.session_manager.add_message(cli.current_session_id, "assistant", full_reply)

    # 5. Проверка сохранения в JSON
    sess_file = os.path.join("app_data/sessions", f"{cli.current_session_id}.json")
    print(f"\n[5] Проверка персистентного сохранения сессии: {sess_file}")
    assert os.path.exists(sess_file), f"Файл {sess_file} не найден!"
    print(f"  ✓ Сессия успешно сохранена (размер {os.path.getsize(sess_file)} байт)")

    print("=" * 80)
    print("ТЕСТ CLI УСПЕШНО ЗАВЕРШЕН!")
    print("=" * 80)

if __name__ == "__main__":
    asyncio.run(test_cli())
