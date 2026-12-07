# app\api\server.py
# server.py
# =============================================================================
# FASTAPI БЭКЕНД СЕРВЕР (REST API, SSE СТРИМИНГ, OPENAI СОВМЕСТИМОСТЬ)
# =============================================================================
import os
import json
import time
import argparse
from typing import List, Dict, Any, Optional

import uvicorn
import starlette.routing
# Обратная совместимость с версиями starlette >= 1.0.0
_orig_router_init = starlette.routing.Router.__init__
def _safe_router_init(self, *args, **kwargs):
    kwargs.pop("on_startup", None)
    kwargs.pop("on_shutdown", None)
    return _orig_router_init(self, *args, **kwargs)
starlette.routing.Router.__init__ = _safe_router_init

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.engine.base import BaseEngine, GenerationParams, ModelTelemetry
from app.engine.mock_engine import MockHybridEngine
from app.sessions.manager import SessionManager


# Модели запросов Pydantic
class CreateSessionRequest(BaseModel):
    title: str = "Новый диалог"
    system_prompt: Optional[str] = None
    params: Optional[Dict[str, Any]] = None


class UpdateSessionRequest(BaseModel):
    title: Optional[str] = None
    system_prompt: Optional[str] = None
    params: Optional[Dict[str, Any]] = None


class ChatStreamRequest(BaseModel):
    session_id: str
    message: str
    params: Optional[Dict[str, Any]] = None


class ConfigUpdateRequest(BaseModel):
    gate_multiplier: Optional[float] = None
    enable_knowledge_bank: Optional[bool] = None
    enable_memory_bus: Optional[bool] = None
    knowledge_bank_device: Optional[str] = None


class OpenAIChatMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "rwkv7-k2-horizon"
    messages: List[OpenAIChatMessage]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.85
    max_tokens: Optional[int] = 512
    stream: Optional[bool] = False
    presence_penalty: Optional[float] = 0.3
    frequency_penalty: Optional[float] = 0.3


# Фабрика приложения FastAPI
def create_app(engine: Optional[BaseEngine] = None, storage_dir: str = "app_data/sessions") -> FastAPI:
    app = FastAPI(
        title="RWKV-Extended API",
        description="REST & SSE API для гибридной модели RWKV-7 (1.5B) + K2-Horizon (0.9B)",
        version="0.1.0"
    )

    # CORS для любых веб-клиентов
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Инициализация движка и сессий
    if engine is None:
        # По умолчанию безопасный Mock-режим (0 MB VRAM)
        engine = MockHybridEngine()

    app.state.engine = engine
    app.state.sessions = SessionManager(storage_dir=storage_dir)

    # 1. Системный статус
    @app.get("/api/status")
    async def get_status():
        eng: BaseEngine = app.state.engine
        tel = eng.get_telemetry()
        is_mock = isinstance(eng, MockHybridEngine)
        return {
            "status": "ready" if eng.is_ready() else "loading",
            "mode": "mock" if is_mock else "production",
            "telemetry": tel.__dict__,
            "sessions_count": len(app.state.sessions.sessions)
        }

    # 2. Сессии
    @app.get("/api/sessions")
    async def list_sessions():
        return app.state.sessions.list_sessions()

    @app.post("/api/sessions")
    async def create_session(req: CreateSessionRequest):
        p = GenerationParams(**req.params) if req.params else None
        s = app.state.sessions.create_session(title=req.title, system_prompt=req.system_prompt, params=p)
        return s

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str):
        s = app.state.sessions.get_session(session_id)
        if not s:
            raise HTTPException(status_code=404, detail="Сессия не найдена")
        return s

    @app.put("/api/sessions/{session_id}")
    async def update_session(session_id: str, req: UpdateSessionRequest):
        s = app.state.sessions.update_session(
            session_id, title=req.title, system_prompt=req.system_prompt, params=req.params
        )
        if not s:
            raise HTTPException(status_code=404, detail="Сессия не найдена")
        return s

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str):
        ok = app.state.sessions.delete_session(session_id)
        app.state.engine.reset_session_state(session_id)
        return {"success": ok}

    @app.post("/api/sessions/{session_id}/clear")
    async def clear_session_messages(session_id: str):
        ok = app.state.sessions.clear_messages(session_id)
        app.state.engine.reset_session_state(session_id)
        return {"success": ok}

    # 3. Конфигурация и телеметрия
    @app.get("/api/telemetry")
    async def get_telemetry():
        return app.state.engine.get_telemetry()

    @app.post("/api/config")
    async def update_config(req: ConfigUpdateRequest):
        eng: BaseEngine = app.state.engine
        if req.gate_multiplier is not None:
            eng.set_gate_multiplier(req.gate_multiplier)
        if req.enable_knowledge_bank is not None:
            eng.set_knowledge_bank_state(req.enable_knowledge_bank)
        if req.enable_memory_bus is not None:
            eng.set_memory_bus_state(req.enable_memory_bus)
        if req.knowledge_bank_device is not None:
            eng.set_device_placement("knowledge_bank", req.knowledge_bank_device)
        return eng.get_telemetry()

    # 4. Потоковый чат (Server-Sent Events)
    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatStreamRequest):
        sm: SessionManager = app.state.sessions
        eng: BaseEngine = app.state.engine

        session = sm.get_session(req.session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Сессия не найдена")

        # Добавляем сообщение пользователя
        sm.add_message(req.session_id, "user", req.message)

        # Подготовка параметров
        p_dict = dict(session.params)
        if req.params:
            p_dict.update(req.params)
        gen_params = GenerationParams(**p_dict)

        # Контекст для модели
        messages = [{"role": "system", "content": session.system_prompt}]
        messages.extend(session.messages)

        async def event_generator():
            full_response = ""
            try:
                async for token, tel in eng.generate_stream(messages, gen_params, req.session_id):
                    full_response += token
                    payload = {
                        "token": token,
                        "telemetry": tel.__dict__ if tel else None,
                        "phase": getattr(tel, "current_phase", "rwkv") if tel else "rwkv"
                    }
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

                # Сохраняем итоговый ответ ассистента в сессию
                sm.add_message(req.session_id, "assistant", full_response)
                yield "data: [DONE]\n\n"
            except Exception as e:
                err_payload = {"error": str(e)}
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    # 5. OpenAI-совместимый интерфейс (/v1/chat/completions)
    @app.post("/v1/chat/completions")
    async def openai_chat_completions(req: OpenAIChatRequest):
        eng: BaseEngine = app.state.engine
        gen_params = GenerationParams(
            temperature=req.temperature or 0.7,
            top_p=req.top_p or 0.85,
            presence_penalty=req.presence_penalty or 0.3,
            frequency_penalty=req.frequency_penalty or 0.3,
            max_tokens=req.max_tokens or 512
        )
        msg_dicts = [{"role": m.role, "content": m.content} for m in req.messages]

        if req.stream:
            async def sse_gen():
                created_ts = int(time.time())
                async for token, _ in eng.generate_stream(msg_dicts, gen_params):
                    chunk = {
                        "id": f"chatcmpl-{int(time.time()*1000)}",
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": req.model,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": token},
                            "finish_reason": None
                        }]
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse_gen(), media_type="text/event-stream")
        else:
            full_text = ""
            async for token, _ in eng.generate_stream(msg_dicts, gen_params):
                full_text += token

            return {
                "id": f"chatcmpl-{int(time.time()*1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": full_text},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": len(full_text), "total_tokens": len(full_text)}
            }

    # 6. Раздача статического Web GUI
    web_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")
    if os.path.exists(web_dir):
        app.mount("/static", StaticFiles(directory=web_dir), name="static")

        @app.get("/")
        async def serve_index():
            index_path = os.path.join(web_dir, "index.html")
            if os.path.exists(index_path):
                return FileResponse(index_path)
            return JSONResponse({"message": "Web GUI index.html не найден"})

    return app


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    mock: bool = True,
    adapter_ckpt: Optional[str] = None,
    memory_ckpt: Optional[str] = None,
):
    """Точка запуска Uvicorn сервера."""
    if mock:
        engine = MockHybridEngine()
    else:
        from app.engine.hybrid_engine import HybridProductionEngine
        kwargs = {"lazy_load": True}
        if adapter_ckpt:
            kwargs["adapter_ckpt_path"] = adapter_ckpt
        if memory_ckpt:
            kwargs["memory_ckpt_path"] = memory_ckpt
        engine = HybridProductionEngine(**kwargs)

    app = create_app(engine=engine)
    print("=" * 70)
    print(f" ЗАПУСК API СЕРВЕРА RWKV-EXTENDED ({'MOCK РЕЖИМ (0 VRAM)' if mock else 'PRODUCTION РЕЖИМ'})")
    print(f" URL Web GUI: http://localhost:{port}")
    print(f" API Документация (Swagger): http://localhost:{port}/docs")
    print("=" * 70)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="API сервер для RWKV-Extended")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--production", action="store_true", help="Запуск с реальной загрузкой моделей (иначе Mock)")
    parser.add_argument("--adapter_ckpt", type=str, default=None, help="Путь к чекпоинту адаптеров")
    parser.add_argument("--memory_ckpt", type=str, default=None, help="Путь к чекпоинту memory_bus")
    args = parser.parse_args()

    run_server(
        host=args.host,
        port=args.port,
        mock=not args.production,
        adapter_ckpt=args.adapter_ckpt,
        memory_ckpt=args.memory_ckpt,
    )
