# app\cli.py
# cli.py
# =============================================================================
# ИНТЕРАКТИВНЫЙ CLI КЛИЕНТ ДЛЯ RWKV-EXTENDED (НА БАЗЕ RICH)
# =============================================================================
import os
import sys
import time
import asyncio
import argparse
from typing import Optional, List, Dict, Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.live import Live
from rich.text import Text
from rich.prompt import Prompt

from app.engine.base import BaseEngine, GenerationParams
from app.engine.mock_engine import MockHybridEngine
from app.sessions.manager import SessionManager


class RWKVExtendedCLI:
    """
    Интерактивный консольный терминал для работы с моделью.
    """
    def __init__(self, engine: Optional[BaseEngine] = None, storage_dir: str = "app_data/sessions"):
        self.console = Console()
        self.engine = engine or MockHybridEngine()
        self.session_manager = SessionManager(storage_dir=storage_dir)

        # Выбираем последнюю активную сессию
        sessions_list = self.session_manager.list_sessions()
        self.current_session_id = sessions_list[0]["id"] if sessions_list else self.session_manager.create_session("Основной диалог").id
        self.params = GenerationParams()

    def print_banner(self):
        banner_text = (
            "[bold cyan]RWKV-7 (1.5B) + K2-Horizon (0.9B) Extended Terminal[/bold cyan]\n"
            "[dim]Рекуррентный интеллект с линейным вниманием и банком знаний[/dim]\n\n"
            f"[yellow]Активная сессия:[/yellow] [bold white]{self.get_current_title()}[/bold white] "
            f"([dim]{self.current_session_id}[/dim])\n"
            f"[green]Множитель вентилей памяти:[/green] [bold white]x{self.params.gate_multiplier:.2f}[/bold white] | "
            f"[magenta]Банк K2:[/magenta] [bold white]{'ВКЛЮЧЕН' if self.params.enable_knowledge_bank else 'ВЫКЛЮЧЕН'} ({self.params.knowledge_bank_device.upper()})[/bold white] | "
            f"[blue]Memory Bus:[/blue] [bold white]{'ВКЛЮЧЕНА' if self.params.enable_memory_bus else 'ВЫКЛЮЧЕНА'}[/bold white]\n"
            "[dim]Введите [bold]/help[/bold] для списка команд или начните диалог.[/dim]"
        )
        self.console.print(Panel(banner_text, border_style="cyan"))

    def get_current_title(self) -> str:
        s = self.session_manager.get_session(self.current_session_id)
        return s.title if s else "Диалог"

    def cmd_help(self):
        table = Table(title="Доступные команды терминала", border_style="cyan")
        table.add_column("Команда", style="bold yellow", width=22)
        table.add_column("Описание", style="white")

        table.add_row("/sessions", "Список всех сохраненных сессий")
        table.add_row("/new [название]", "Создать новую сессию диалога")
        table.add_row("/switch <номер/id>", "Переключиться на сессию")
        table.add_row("/delete <номер/id>", "Удалить сессию")
        table.add_row("/clear", "Очистить историю сообщений текущей сессии")
        table.add_row("/gate <число>", "Установить множитель вентилей памяти (0.0..3.0)")
        table.add_row("/bank <on|off>", "Включить / выключить банк знаний K2-Horizon")
        table.add_row("/memory <on|off>", "Включить / выключить многоконтурную память (Memory Bus)")
        table.add_row("/device <cpu|cuda>", "Перенести банк знаний на CPU или GPU")
        table.add_row("/params", "Показать и настроить параметры генерации (temp, top_p)")
        table.add_row("/telemetry", "Показать загрузку VRAM, RAM и значения вентилей")
        table.add_row("/exit, /quit", "Выйти из терминала")
        self.console.print(table)

    def cmd_sessions(self):
        sessions = self.session_manager.list_sessions()
        table = Table(title="Сохраненные сессии диалогов", border_style="blue")
        table.add_column("#", style="dim", width=4)
        table.add_column("Название", style="bold white", width=30)
        table.add_column("Сообщений", justify="center", width=12)
        table.add_column("Гейт", justify="center", width=8)
        table.add_column("Дата изменения", style="dim", width=20)
        table.add_column("ID", style="dim cyan")

        for idx, s in enumerate(sessions, 1):
            is_active = (s["id"] == self.current_session_id)
            prefix = "[bold green]▶[/bold green] " if is_active else "  "
            table.add_row(
                f"{idx}",
                f"{prefix}{s['title']}",
                str(s["message_count"]),
                f"x{s['gate_multiplier']:.2f}",
                s["updated_at"],
                s["id"]
            )
        self.console.print(table)

    def cmd_switch(self, arg: str):
        if not arg:
            self.console.print("[red]Укажите номер или ID сессии. Например: /switch 1[/red]")
            return

        sessions = self.session_manager.list_sessions()
        target_id = None
        if arg.isdigit():
            idx = int(arg) - 1
            if 0 <= idx < len(sessions):
                target_id = sessions[idx]["id"]
        else:
            if self.session_manager.get_session(arg):
                target_id = arg

        if target_id:
            self.current_session_id = target_id
            self.console.print(f"[green]Переключено на сессию:[/green] [bold]{self.get_current_title()}[/bold]")
        else:
            self.console.print(f"[red]Сессия не найдена: {arg}[/red]")

    def cmd_delete(self, arg: str):
        if not arg:
            self.console.print("[red]Укажите номер или ID сессии. Например: /delete 2[/red]")
            return

        sessions = self.session_manager.list_sessions()
        target_id = None
        if arg.isdigit():
            idx = int(arg) - 1
            if 0 <= idx < len(sessions):
                target_id = sessions[idx]["id"]
        else:
            target_id = arg

        if target_id:
            self.session_manager.delete_session(target_id)
            self.console.print(f"[yellow]Сессия {target_id} удалена.[/yellow]")
            # Если удалили текущую, переключаем на первую оставшуюся
            rem = self.session_manager.list_sessions()
            self.current_session_id = rem[0]["id"]
        else:
            self.console.print(f"[red]Сессия не найдена: {arg}[/red]")

    def cmd_gate(self, val_str: str):
        try:
            val = float(val_str)
            self.params.gate_multiplier = val
            self.engine.set_gate_multiplier(val)
            self.session_manager.update_session(self.current_session_id, params={"gate_multiplier": val})
            self.console.print(f"[green]Множитель вентилей памяти обновлен:[/green] [bold white]x{val:.2f}[/bold white]")
        except ValueError:
            self.console.print("[red]Используйте: /gate <число>. Например: /gate 1.25[/red]")

    def cmd_bank(self, val_str: str):
        v = val_str.strip().lower()
        if v in ("on", "1", "true", "вкл"):
            self.params.enable_knowledge_bank = True
            self.engine.set_knowledge_bank_state(True)
            self.session_manager.update_session(self.current_session_id, params={"enable_knowledge_bank": True})
            self.console.print("[green]Банк знаний K2-Horizon активирован.[/green]")
        elif v in ("off", "0", "false", "выкл"):
            self.params.enable_knowledge_bank = False
            self.engine.set_knowledge_bank_state(False)
            self.session_manager.update_session(self.current_session_id, params={"enable_knowledge_bank": False})
            self.console.print("[yellow]Банк знаний K2-Horizon отключен (чистый RWKV-7).[/yellow]")
        else:
            self.console.print("[red]Используйте: /bank on или /bank off[/red]")

    def cmd_memory(self, val_str: str):
        v = val_str.strip().lower()
        if v in ("on", "1", "true", "вкл"):
            self.params.enable_memory_bus = True
            self.engine.set_memory_bus_state(True)
            self.session_manager.update_session(self.current_session_id, params={"enable_memory_bus": True})
            self.console.print("[green]Многоконтурная память (Memory Bus) активирована.[/green]")
        elif v in ("off", "0", "false", "выкл"):
            self.params.enable_memory_bus = False
            self.engine.set_memory_bus_state(False)
            self.session_manager.update_session(self.current_session_id, params={"enable_memory_bus": False})
            self.console.print("[yellow]Многоконтурная память (Memory Bus) отключена.[/yellow]")
        else:
            self.console.print("[red]Используйте: /memory on или /memory off[/red]")

    def cmd_device(self, val_str: str):
        dev = val_str.strip().lower()
        if dev in ("cpu", "cuda", "cuda:0"):
            self.params.knowledge_bank_device = dev
            self.engine.set_device_placement("knowledge_bank", dev)
            self.session_manager.update_session(self.current_session_id, params={"knowledge_bank_device": dev})
            self.console.print(f"[green]Устройство банка знаний переключено на: [bold]{dev.upper()}[/bold][/green]")
        else:
            self.console.print("[red]Доступные устройства: /device cpu или /device cuda[/red]")

    def cmd_telemetry(self):
        tel = self.engine.get_telemetry()
        table = Table(title="Телеметрия состояния системы и адаптеров", border_style="magenta")
        table.add_column("Метрика", style="bold white")
        table.add_column("Значение", style="bold green")

        table.add_row("VRAM выделено (CUDA)", f"{tel.vram_used_gb:.2f} GiB")
        table.add_row("ОЗУ процесса (RAM)", f"{tel.ram_used_mb:.1f} MB")
        table.add_row("Банк знаний", f"{'ВКЛЮЧЕН' if tel.active_knowledge_bank else 'ОТКЛЮЧЕН'} ({tel.knowledge_bank_device.upper()})")
        table.add_row("Многоконтурная память", f"{'ВКЛЮЧЕНА' if tel.active_memory_bus else 'ОТКЛЮЧЕНА'} (веса: {'OK' if tel.memory_bus_loaded else 'НЕТ'})")
        table.add_row("Множитель вентилей", f"x{self.params.gate_multiplier:.2f}")

        # Послойные вентили (первые 4 и последние 4)
        gates_str = ", ".join(f"L{i}:{g:.4f}" for i, g in enumerate(tel.layer_gates[:6])) + " ... " + ", ".join(f"L{i}:{g:.4f}" for i, g in enumerate(tel.layer_gates[-4:], 20))
        table.add_row("Срезы вентилей (tanh)", gates_str)

        self.console.print(table)

    async def run_chat_loop(self):
        self.print_banner()

        while True:
            try:
                user_input = self.console.input(f"\n[bold green]User[/bold green] [{self.get_current_title()}]: ").strip()
            except (KeyboardInterrupt, EOFError):
                self.console.print("\n[dim]Сеанс завершен.[/dim]")
                break

            if not user_input:
                continue

            # Обработка слэш-команд
            if user_input.startswith("/"):
                parts = user_input.split(" ", 1)
                cmd = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""

                if cmd in ("/exit", "/quit"):
                    self.console.print("[dim]До свидания![/dim]")
                    break
                elif cmd == "/help":
                    self.cmd_help()
                elif cmd == "/sessions":
                    self.cmd_sessions()
                elif cmd == "/new":
                    title = arg or "Новый диалог"
                    s = self.session_manager.create_session(title=title)
                    self.current_session_id = s.id
                    self.console.print(f"[green]Создана новая сессия:[/green] [bold]{title}[/bold] ({s.id})")
                elif cmd == "/switch":
                    self.cmd_switch(arg)
                elif cmd == "/delete":
                    self.cmd_delete(arg)
                elif cmd == "/clear":
                    self.session_manager.clear_messages(self.current_session_id)
                    self.engine.reset_session_state(self.current_session_id)
                    self.console.print("[yellow]История диалога очищена.[/yellow]")
                elif cmd == "/gate":
                    self.cmd_gate(arg)
                elif cmd == "/bank":
                    self.cmd_bank(arg)
                elif cmd == "/memory":
                    self.cmd_memory(arg)
                elif cmd == "/device":
                    self.cmd_device(arg)
                elif cmd == "/telemetry":
                    self.cmd_telemetry()
                elif cmd == "/params":
                    self.console.print(f"[dim]Текущие параметры:[/dim] {self.params.__dict__}")
                else:
                    self.console.print(f"[red]Неизвестная команда: {cmd}. Введите /help для справки.[/red]")
                continue

            # Обычный запрос пользователя к модели
            self.session_manager.add_message(self.current_session_id, "user", user_input)
            cur_sess = self.session_manager.get_session(self.current_session_id)

            messages = [{"role": "system", "content": cur_sess.system_prompt}]
            messages.extend(cur_sess.messages)

            self.console.print(f"[bold cyan]RWKV-7 Hybrid[/bold cyan]: ", end="")

            full_reply = ""
            last_tps = 0.0

            try:
                async for token, tel in self.engine.generate_stream(messages, self.params, self.current_session_id):
                    full_reply += token
                    self.console.print(token, end="")
                    if tel:
                        last_tps = tel.tokens_per_second

                self.console.print(f"\n[dim italic]({last_tps:.1f} tok/s | Gate: x{self.params.gate_multiplier:.2f})[/dim italic]")
                self.session_manager.add_message(self.current_session_id, "assistant", full_reply)
            except Exception as e:
                self.console.print(f"\n[bold red]Ошибка генерации: {e}[/bold red]")


def main():
    parser = argparse.ArgumentParser(description="Интерактивный CLI терминал RWKV-Extended")
    parser.add_argument("--production", action="store_true", help="Запуск с реальной загрузкой моделей (иначе Mock 0 VRAM)")
    parser.add_argument("--storage", type=str, default="app_data/sessions", help="Папка хранения сессий")
    args = parser.parse_args()

    if args.production:
        from app.engine.hybrid_engine import HybridProductionEngine
        engine = HybridProductionEngine(lazy_load=True)
    else:
        engine = MockHybridEngine()

    cli = RWKVExtendedCLI(engine=engine, storage_dir=args.storage)
    asyncio.run(cli.run_chat_loop())


if __name__ == "__main__":
    main()
