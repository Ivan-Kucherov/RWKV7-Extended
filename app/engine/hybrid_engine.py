# =============================================================================
# РЕАЛЬНЫЙ ГИБРИДНЫЙ ДВИЖОК (HYBRID PRODUCTION ENGINE)
# =============================================================================
# Поддерживает:
#   1. Оффлоад K2-Horizon полностью на CPU (сохраняя VRAM для RWKV-7 на GPU)
#   2. Динамическое масштабирование скалярных вентилей alpha_l * multiplier
#   3. Включение / отключение банка знаний на лету (Zero Delta S_l)
#   4. Сохранение, клонирование и откат матриц ассоциативной памяти S_l
#   5. Ленивую инициализацию (Lazy Load) для защиты от захвата VRAM во время обучения
# =============================================================================
import os
import time
import asyncio
import psutil
from typing import List, Dict, Any, Optional, AsyncGenerator, Tuple
import torch
import torch.nn.functional as F

from app.engine.base import BaseEngine, GenerationParams, ModelTelemetry


class HybridProductionEngine(BaseEngine):
    """
    Полнофункциональный инференс-движок RWKV-7 + K2-Horizon.
    """
    def __init__(
        self,
        rwkv_path: str = r"G:\models\RWKV7-G1k-1.5B-20260930",
        k2_path: str = r"G:\models\K2-Horizon-0.9B",
        adapter_ckpt_path: str = "checkpoints/phase2/phase2_adapter_best.pt",
        lazy_load: bool = True
    ):
        self.rwkv_path = rwkv_path
        self.k2_path = k2_path
        self.adapter_ckpt_path = adapter_ckpt_path
        self.lazy_load = lazy_load

        self.device_rwkv = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_k2 = "cpu"  # по умолчанию K2 оффлоадится на CPU для экономии VRAM
        self.gate_multiplier = 0.10
        self.enable_knowledge_bank = True
        self.current_phase = "idle"

        self.model_loaded = False
        self.hybrid = None
        self.rwkv_model = None
        self.k2_model = None
        self.rwkv_tok = None
        self.k2_tok = None
        self.session_states: Dict[str, Any] = {}
        self.states_dir = os.path.join("app_data", "states")
        os.makedirs(self.states_dir, exist_ok=True)

        if not lazy_load:
            self.load_models()

    def is_ready(self) -> bool:
        return self.model_loaded

    def load_models(self):
        """Загрузка моделей на сконфигурированные устройства."""
        if self.model_loaded:
            return

        print(f"[HybridEngine] Загрузка моделей: RWKV={self.device_rwkv}, K2={self.device_k2}...")
        from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
        from configuration_k2_horizon import K2HorizonConfig
        from modeling_k2_horizon import K2HorizonForCausalLM
        from transformers import AutoTokenizer
        from main import RWKV_TOKENIZER

        # 1. Токенизаторы
        self.rwkv_tok = RWKV_TOKENIZER("rwkv_vocab_v20230424.txt")
        self.k2_tok = AutoTokenizer.from_pretrained(self.k2_path, trust_remote_code=True)

        # 2. RWKV-7 1.5B на целевом устройстве (CUDA)
        self.rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
        load_rwkv7_from_safetensors(self.rwkv_model, self.rwkv_path, device="cpu")
        self.rwkv_model.to(dtype=torch.bfloat16, device=self.device_rwkv)
        self.rwkv_model.eval()

        # 3. K2-Horizon 0.9B на целевом устройстве (CPU или CUDA)
        cfg = K2HorizonConfig()
        self.k2_model = K2HorizonForCausalLM(cfg)
        sf_file = os.path.join(self.k2_path, "model-00000-of-00001.safetensors")
        if os.path.exists(sf_file):
            from safetensors.torch import load_file
            w = load_file(sf_file, device="cpu")
            self.k2_model.load_state_dict(w, strict=False)
            del w
        self.k2_model.to(dtype=torch.bfloat16, device=self.device_k2)
        self.k2_model.eval()

        # 4. Сборка гибрида и адаптеров
        bank = K2HorizonKnowledgeBank(device=self.device_k2)
        bank.hf_model = self.k2_model

        self.hybrid = HybridRWKV7KnowledgeBank(
            rwkv_model=self.rwkv_model,
            knowledge_bank=bank,
            n_layer=24,
            n_heads=32,
            head_dim=64,
            hidden_size=2048,
            d_llm=1536,
            d_attn=512,
            k_tokens=8,
            n_probes=8,
            rank=4
        )
        self.hybrid.to(dtype=torch.bfloat16, device=self.device_rwkv)

        # 5. Подгрузка адаптеров
        if os.path.exists(self.adapter_ckpt_path):
            print(f"  ✓ Загрузка адаптеров из: {self.adapter_ckpt_path}")
            ckpt = torch.load(self.adapter_ckpt_path, map_location=self.device_rwkv)
            for k in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
                if k in ckpt:
                    getattr(self.hybrid, k).load_state_dict(ckpt[k])
        self.base_alpha = self.hybrid.state_reinjection.alpha.detach().clone()
        self.hybrid.eval()
        self.model_loaded = True
        print("  ✓ Гибридный движок готов к инференсу.")

    def set_gate_multiplier(self, multiplier: float) -> None:
        self.gate_multiplier = max(0.0, min(multiplier, 5.0))
        if self.hybrid is not None and hasattr(self, "base_alpha"):
            with torch.no_grad():
                self.hybrid.state_reinjection.alpha.copy_(self.base_alpha * self.gate_multiplier)

    def set_knowledge_bank_state(self, enabled: bool) -> None:
        self.enable_knowledge_bank = enabled

    def set_device_placement(self, component: str, device: str) -> None:
        if component in ("knowledge_bank", "k2"):
            if self.k2_model is not None and device != self.device_k2:
                self.k2_model.to(device=device)
            self.device_k2 = device

    def reset_session_state(self, session_id: str) -> None:
        if session_id in self.session_states:
            del self.session_states[session_id]
        state_path = os.path.join(self.states_dir, f"{session_id}.pt")
        if os.path.exists(state_path):
            try:
                os.remove(state_path)
            except OSError:
                pass

    def get_telemetry(self) -> ModelTelemetry:
        ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        vram_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

        layer_gates = [0.0] * 24
        if self.hybrid is not None and hasattr(self.hybrid, "state_reinjection"):
            with torch.no_grad():
                raw_g = torch.tanh(self.hybrid.state_reinjection.alpha).abs().tolist()
                layer_gates = [g * self.gate_multiplier for g in raw_g]

        return ModelTelemetry(
            vram_used_gb=vram_gb,
            ram_used_mb=ram_mb,
            tokens_per_second=0.0,
            current_step=0,
            gate_multiplier=self.gate_multiplier,
            layer_gates=layer_gates,
            active_knowledge_bank=self.enable_knowledge_bank,
            knowledge_bank_device=self.device_k2,
            current_phase=self.current_phase
        )

    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        params: Optional[GenerationParams] = None,
        session_id: Optional[str] = None
    ) -> AsyncGenerator[Tuple[str, Optional[ModelTelemetry]], None]:
        if not self.model_loaded:
            self.load_models()

        p = params or GenerationParams()
        self.set_gate_multiplier(p.gate_multiplier)
        self.set_knowledge_bank_state(p.enable_knowledge_bank)

        # Восстановление или создание состояния сессии (истинный рекуррентный режим O(1))
        state_path = os.path.join(self.states_dir, f"{session_id}.pt") if session_id else None
        has_saved_state = False

        if session_id and session_id in self.session_states:
            states = self.session_states[session_id]
            has_saved_state = True
        elif state_path and os.path.exists(state_path):
            try:
                states = torch.load(state_path, map_location=self.device_rwkv, weights_only=True)
                self.session_states[session_id] = states
                has_saved_state = True
            except Exception:
                has_saved_state = False

        assistant_suffix = "Assistant: <think>" if p.enable_reasoning else "Assistant: <think></think"

        if has_saved_state:
            # В состоянии уже учтена вся предыдущая история — подаем только новое сообщение пользователя
            last_msg = messages[-1] if messages else {"role": "user", "content": ""}
            prompt = f"\n\nUser: {last_msg.get('content', '').strip()}\n\n{assistant_suffix}"
        else:
            states = self.rwkv_model.get_initial_states(1, self.device_rwkv, dtype=torch.bfloat16)
            # Первичная инициализация: прогоняем системный промпт и историю (если сессия загружена с диска)
            prompt = ""
            for m in messages:
                role = m.get("role", "user")
                content = m.get("content", "").strip()
                if role == "system":
                    prompt += f"System: {content}\n\n"
                elif role == "user":
                    prompt += f"User: {content}\n\n"
                elif role == "assistant":
                    prompt += f"Assistant: {content}\n\n"
            if not prompt.endswith("Assistant:"):
                prompt += assistant_suffix

        input_ids = self.rwkv_tok.encode(prompt)
        input_tensor = torch.tensor([input_ids], device=self.device_rwkv, dtype=torch.long)

        try:
            # Прогон префикса через RWKV-7
            self.current_phase = "rwkv"
            with torch.no_grad():
                logits, states, _, _, hiddens = self.rwkv_model(idx=input_tensor, states=states, return_layer_hiddens=True)
                # Первичная реинжекция знаний на основе префикса
                if self.enable_knowledge_bank:
                    self.current_phase = "knowledge_bank"
                    states, _ = self.hybrid.forward_chunk_knowledge(
                        current_states=states,
                        layer_hiddens=hiddens,
                        disable_knowledge_bank=not self.enable_knowledge_bank
                    )

            self.current_phase = "rwkv"
            generated_tokens = []
            chunk_idx = 0
            t0 = time.time()

            for step in range(p.max_tokens):
                with torch.no_grad():
                    # Сэмплирование токена из последних логитов
                    logits_last = logits[0, -1, :].clone() / max(p.temperature, 1e-4)

                    # Штраф за повторения
                    if generated_tokens and (p.presence_penalty > 0 or p.frequency_penalty > 0):
                        gen_tensor = torch.tensor(generated_tokens, device=self.device_rwkv)
                        counts = torch.bincount(gen_tensor, minlength=logits_last.size(-1))
                        logits_last = logits_last - (counts > 0).float() * p.presence_penalty - counts.float() * p.frequency_penalty

                    # Top-p сэмплирование
                    sorted_logits, sorted_indices = torch.sort(logits_last, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > p.top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    logits_last[indices_to_remove] = -float("Inf")

                    probs = F.softmax(logits_last, dim=-1)
                    cur_token = torch.multinomial(probs, num_samples=1).item()

                generated_tokens.append(cur_token)
                token_str = self.rwkv_tok.decode([cur_token])

                # Проверка стоп-токенов
                if cur_token == 0 or any(stop in token_str for stop in p.stop_sequences):
                    break

                dt = max(time.time() - t0, 0.001)
                telemetry = self.get_telemetry()
                telemetry.tokens_per_second = (step + 1) / dt
                telemetry.current_step = step
                telemetry.chunk_index = chunk_idx

                yield token_str, telemetry
                # Микро-уступка для мгновенного сброса сокета в сеть (потоковая плавность)
                await asyncio.sleep(0.001)

                # Следующий шаг авторегрессии: подаем сгенерированный токен
                with torch.no_grad():
                    next_in = torch.tensor([[cur_token]], device=self.device_rwkv, dtype=torch.long)
                    logits, states, _, _, hiddens = self.rwkv_model(idx=next_in, states=states, return_layer_hiddens=True)

                    # Каждые 128 токенов — реинжекция знаний из K2-Horizon
                    if self.enable_knowledge_bank and (step + 1) % 128 == 0:
                        self.current_phase = "knowledge_bank"
                        states, _ = self.hybrid.forward_chunk_knowledge(
                            current_states=states,
                            layer_hiddens=hiddens,
                            disable_knowledge_bank=not self.enable_knowledge_bank
                        )
                        chunk_idx += 1
                        self.current_phase = "rwkv"
        finally:
            self.current_phase = "idle"
            if session_id and states is not None:
                self.session_states[session_id] = states
                if state_path:
                    try:
                        torch.save(states, state_path)
                    except Exception as e:
                        print(f"[HybridEngine] Не удалось сохранить state на диск: {e}")
