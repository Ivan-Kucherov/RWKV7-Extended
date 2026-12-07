# app\sessions\manager.py
# manager.py
# =============================================================================
# ПОДСИСТЕМА УПРАВЛЕНИЯ СЕССИЯМИ ДИАЛОГОВ (SESSION MANAGER)
# =============================================================================
import os
import json
import uuid
import time
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

from app.engine.base import GenerationParams


@dataclass
class ChatMessage:
    role: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


@dataclass
class Session:
    id: str
    title: str
    created_at: str
    updated_at: str
    system_prompt: str = "Вы — интеллектуальный помощник на базе гибридной архитектуры RWKV-7 и K2-Horizon."
    params: Dict[str, Any] = field(default_factory=lambda: asdict(GenerationParams()))
    messages: List[Dict[str, Any]] = field(default_factory=list)


class SessionManager:
    """
    Менеджер сессий с постоянным хранением на диске (JSON).
    """
    def __init__(self, storage_dir: str = "app_data/sessions"):
        self.storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)
        self.sessions: Dict[str, Session] = {}
        self._load_all_sessions()

    def _get_path(self, session_id: str) -> str:
        return os.path.join(self.storage_dir, f"{session_id}.json")

    def _load_all_sessions(self):
        for fname in os.listdir(self.storage_dir):
            if fname.endswith(".json"):
                fpath = os.path.join(self.storage_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        s = Session(**data)
                        self.sessions[s.id] = s
                except Exception as e:
                    print(f"[SessionManager] Ошибка чтения {fpath}: {e}")

        # Если сессий нет, создаем дефолтную стартовую сессию
        if not self.sessions:
            self.create_session("Основной диалог")

    def save_session(self, session: Session):
        path = self._get_path(session.id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(session), f, indent=2, ensure_ascii=False)

    def create_session(
        self,
        title: str = "Новый диалог",
        system_prompt: Optional[str] = None,
        params: Optional[GenerationParams] = None
    ) -> Session:
        sid = f"sess_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        p_dict = asdict(params) if params else asdict(GenerationParams())

        session = Session(
            id=sid,
            title=title,
            created_at=now,
            updated_at=now,
            system_prompt=system_prompt or "Вы — интеллектуальный помощник на базе гибридной архитектуры RWKV-7 и K2-Horizon.",
            params=p_dict,
            messages=[]
        )
        self.sessions[sid] = session
        self.save_session(session)
        return session

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Список сессий, отсортированный по дате обновления."""
        items = []
        for s in self.sessions.values():
            items.append({
                "id": s.id,
                "title": s.title,
                "created_at": s.created_at,
                "updated_at": s.updated_at,
                "message_count": len(s.messages),
                "gate_multiplier": s.params.get("gate_multiplier", 1.0),
                "enable_knowledge_bank": s.params.get("enable_knowledge_bank", True)
            })
        items.sort(key=lambda x: x["updated_at"], reverse=True)
        return items

    def get_session(self, session_id: str) -> Optional[Session]:
        return self.sessions.get(session_id)

    def update_session(
        self,
        session_id: str,
        title: Optional[str] = None,
        system_prompt: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None
    ) -> Optional[Session]:
        session = self.get_session(session_id)
        if not session:
            return None

        if title is not None:
            session.title = title
        if system_prompt is not None:
            session.system_prompt = system_prompt
        if params is not None:
            session.params.update(params)

        session.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.save_session(session)
        return session

    def delete_session(self, session_id: str) -> bool:
        if session_id in self.sessions:
            del self.sessions[session_id]
            fpath = self._get_path(session_id)
            if os.path.exists(fpath):
                os.remove(fpath)
            # Если удалили последнюю сессию, создаем чистую новую
            if not self.sessions:
                self.create_session("Основной диалог")
            return True
        return False

    def add_message(self, session_id: str, role: str, content: str) -> Optional[Dict[str, Any]]:
        session = self.get_session(session_id)
        if not session:
            return None

        msg = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        session.messages.append(msg)
        session.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Автоматическое переименование сессии по первому вопросу
        if len(session.messages) == 1 and role == "user":
            short_title = content.strip().replace("\n", " ")
            if len(short_title) > 30:
                short_title = short_title[:30] + "..."
            session.title = short_title

        self.save_session(session)
        return msg

    def clear_messages(self, session_id: str) -> bool:
        session = self.get_session(session_id)
        if not session:
            return False
        session.messages.clear()
        session.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.save_session(session)
        return True
