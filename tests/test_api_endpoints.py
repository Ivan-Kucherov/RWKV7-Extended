# tests\test_api_endpoints.py
# test_api_endpoints.py
# =============================================================================
# ИНТЕГРАЦИОННЫЙ ТЕСТ API СЕРВЕРА С РЕАЛЬНЫМ ДВИЖКОМ HYBRIDPRODUCTIONENGINE
# =============================================================================
import os
import sys
import json
import asyncio
import traceback

# Monkeypatch torchaudio importlib если нужно
import importlib.util
_orig_find_spec = importlib.util.find_spec
def _patched_find_spec(name, *args, **kwargs):
    if name == "torchaudio":
        return None
    return _orig_find_spec(name, *args, **kwargs)
importlib.util.find_spec = _patched_find_spec

from starlette.testclient import TestClient
from app.api.server import create_app
from app.engine.hybrid_engine import HybridProductionEngine

def test_api():
    print("=" * 80)
    print("ИНТЕГРАЦИОННОЕ ТЕСТИРОВАНИЕ API СЕРВЕРА И WEB STUDIO")
    print("=" * 80)
    
    # 1. Инициализация реального гибридного движка
    print("\n[1] Инициализация реального движка HybridProductionEngine...")
    engine = HybridProductionEngine(
        lazy_load=False
    )
    # По умолчанию для чекпоинта фазы 2 устанавливаем оптимальный калиброванный гейт 0.1
    engine.set_gate_multiplier(0.1)
    
    # 2. Создание приложения FastAPI
    print("\n[2] Создание приложения FastAPI и клиента TestClient...")
    app = create_app(engine=engine, storage_dir="app_data/sessions")
    client = TestClient(app)
    
    # 3. Тест статического Web GUI
    print("\n[3] Тест отдачи Web GUI (GET /)...")
    resp = client.get("/")
    assert resp.status_code == 200, f"Ошибка GET /: {resp.status_code}"
    assert "RWKV Studio" in resp.text or "html" in resp.text.lower(), "Web GUI index.html не содержит ожидаемого заголовка"
    print(f"  ✓ GET / успешен: статус {resp.status_code}, длина ответа: {len(resp.text)} байт")
    
    # 4. Тест системного статуса и телеметрии
    print("\n[4] Тест системного статуса (GET /api/status и GET /api/telemetry)...")
    resp = client.get("/api/status")
    assert resp.status_code == 200
    st_data = resp.json()
    print(f"  ✓ /api/status: mode={st_data.get('mode')}, status={st_data.get('status')}")
    print(f"    VRAM: {st_data['telemetry']['vram_used_gb']:.2f} GiB | Gate: x{st_data['telemetry']['gate_multiplier']}")
    
    # 5. Тест изменения конфигурации гейтов
    print("\n[5] Тест обновления конфигурации гейтов (POST /api/config)...")
    resp = client.post("/api/config", json={"gate_multiplier": 0.15})
    assert resp.status_code == 200
    conf_data = resp.json()
    assert conf_data["gate_multiplier"] == 0.15, "Множитель гейта не обновился"
    print(f"  ✓ POST /api/config: gate_multiplier успешно изменен на {conf_data['gate_multiplier']}")
    
    # Возвращаем на калиброванные 0.10
    client.post("/api/config", json={"gate_multiplier": 0.10})
    
    # 6. Тест управления сессиями
    print("\n[6] Тест управления сессиями (POST /api/sessions, GET /api/sessions)...")
    resp = client.post("/api/sessions", json={
        "title": "API Тестовая Сессия",
        "system_prompt": "Ты краткий математический ассистент."
    })
    assert resp.status_code == 200
    sess = resp.json()
    sess_id = sess["id"]
    print(f"  ✓ Создана сессия: id={sess_id}, title='{sess['title']}'")
    
    # 7. Тест стриминга ответа чата SSE (POST /api/chat/stream)
    print(f"\n[7] Тест Server-Sent Events стриминга чата (POST /api/chat/stream) в сессию {sess_id}...")
    stream_req = {
        "session_id": sess_id,
        "message": "Вычисли 5 * 5",
        "params": {
            "max_tokens": 64,
            "temperature": 0.2
        }
    }
    
    received_tokens = []
    with client.stream("POST", "/api/chat/stream", json=stream_req) as response:
        assert response.status_code == 200, f"Ошибка стриминга: {response.status_code}"
        for line in response.iter_lines():
            if not line:
                continue
            if line.startswith("data: "):
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    payload = json.loads(data_str)
                    tok = payload.get("token", "")
                    received_tokens.append(tok)
                    sys.stdout.write(tok)
                    sys.stdout.flush()
                except Exception:
                    pass
    print()
    full_text = "".join(received_tokens).strip()
    print(f"  ✓ Получен ответ: '{full_text}'")
    assert len(full_text) > 0, "Стриминг вернул пустой ответ"
    
    # 8. Тест OpenAI-совместимого эндпоинта (/v1/chat/completions)
    print("\n[8] Тест эндпоинта OpenAI совместимости (POST /v1/chat/completions)...")
    openai_req = {
        "model": "rwkv7-k2-horizon",
        "messages": [
            {"role": "user", "content": "2 + 3 = ?"}
        ],
        "max_tokens": 32,
        "temperature": 0.2
    }
    resp = client.post("/v1/chat/completions", json=openai_req)
    assert resp.status_code == 200, f"Ошибка OpenAI API: {resp.status_code}"
    openai_data = resp.json()
    ai_msg = openai_data["choices"][0]["message"]["content"]
    print(f"  ✓ Ответ OpenAI API: '{ai_msg.strip()}'")
    
    # 9. Очистка сессии (DELETE /api/sessions/{session_id})
    print(f"\n[9] Удаление тестовой сессии (DELETE /api/sessions/{sess_id})...")
    del_resp = client.delete(f"/api/sessions/{sess_id}")
    assert del_resp.status_code == 200
    print(f"  ✓ Сессия {sess_id} успешно удалена")
    
    print("\n" + "=" * 80)
    print("ВСЕ ИНТЕГРАЦИОННЫЕ ТЕСТЫ API И WEB СЕРВЕРА ПРОШЛИ УСПЕШНО!")
    print("=" * 80)

if __name__ == "__main__":
    test_api()
