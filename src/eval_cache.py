# src\eval_cache.py
# eval_cache.py
# =============================================================================
# КЭШИРОВАНИЕ ВЕРОЯТНОСТЕЙ И АНАЛИЗ ГЕНЕРАЦИИ ТОКЕНОВ (TOP-K)
# =============================================================================
import os
import json
import hashlib
from typing import List, Dict, Any, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from modeling_k2_horizon import K2HorizonForCausalLM
from model import RWKV7aLM, HybridRWKV7KnowledgeBank


class ProbabilityEvaluatorAndCache:
    """
    Генерирует продолжения текста, собирает распределения Top-K вероятностей токенов
    и сохраняет их в дисковый кэш, предотвращая повторные вычисления.
    """
    def __init__(self, cache_file: str = "logs/phase1/eval_cache.json"):
        self.cache_file = cache_file
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        self.cache: Dict[str, Any] = self._load_cache()

    def _load_cache(self) -> Dict[str, Any]:
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_cache(self):
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[EvalCache Предупреждение]: Не удалось сохранить кэш: {e}")

    def _make_key(self, step: int, prompt: str) -> str:
        h = hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()[:12]
        return f"step_{step}_{h}"

    def generate_with_probabilities(
        self,
        k2_model: K2HorizonForCausalLM,
        k2_tok: AutoTokenizer,
        prompt_ids: torch.Tensor,
        soft_prompt: Optional[torch.Tensor] = None,
        max_new_tokens: int = 36,
        temperature: float = 0.7,
        top_k: int = 5,
        step: Optional[int] = None,
        prompt_text: Optional[str] = None,
        tag: str = "cond"
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Проверяет наличие в кэше. Если нет — вычисляет на GPU и кэширует.
        """
        cache_key = None
        if step is not None and prompt_text is not None:
            cache_key = f"{self._make_key(step, prompt_text)}_{tag}"
            if cache_key in self.cache:
                entry = self.cache[cache_key]
                return entry["text"], entry["token_details"]

        embed_layer = k2_model.model.embed_tokens
        token_step_details = []

        with torch.no_grad():
            prompt_embeds = embed_layer(prompt_ids)
            if soft_prompt is not None:
                cur_embeds = torch.cat([soft_prompt, prompt_embeds], dim=1)
            else:
                cur_embeds = prompt_embeds

            outputs = k2_model(inputs_embeds=cur_embeds, use_cache=True)
            past_key_values = outputs.past_key_values
            next_logits = outputs.logits[:, -1, :]

            generated_ids = []
            for step_idx in range(max_new_tokens):
                scaled_logits = next_logits / max(temperature, 1e-4)
                probs = F.softmax(scaled_logits, dim=-1)

                top_probs, top_indices = torch.topk(probs, k=top_k, dim=-1)
                step_candidates = []
                for rank in range(top_k):
                    cand_id = top_indices[0, rank].item()
                    cand_prob = top_probs[0, rank].item()
                    cand_token = k2_tok.decode([cand_id], skip_special_tokens=False)
                    step_candidates.append({
                        "token": repr(cand_token)[1:-1],
                        "prob": round(cand_prob, 4),
                        "token_id": cand_id
                    })

                if temperature > 0.05:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    mask = cum_p > 0.90
                    mask[:, 1:] = mask[:, :-1].clone()
                    mask[:, 0] = False
                    filtered = sorted_p.masked_fill(mask, 0.0)
                    filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    pick = torch.multinomial(filtered, num_samples=1)
                    next_tok = sorted_idx.gather(-1, pick)
                else:
                    next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)

                token_val = next_tok.item()
                generated_ids.append(token_val)

                chosen_prob = probs[0, token_val].item()
                chosen_str = repr(k2_tok.decode([token_val]))[1:-1]

                token_step_details.append({
                    "step": step_idx + 1,
                    "chosen_token": chosen_str,
                    "chosen_prob": round(chosen_prob, 4),
                    "top_candidates": step_candidates
                })

                if token_val == k2_tok.eos_token_id:
                    break

                outputs = k2_model(input_ids=next_tok, past_key_values=past_key_values, use_cache=True)
                past_key_values = outputs.past_key_values
                next_logits = outputs.logits[:, -1, :]

        full_text = k2_tok.decode(generated_ids, skip_special_tokens=True)

        # Сохранение в кэш
        if cache_key is not None:
            self.cache[cache_key] = {
                "step": step,
                "tag": tag,
                "text": full_text,
                "token_details": token_step_details
            }
            self._save_cache()

        return full_text, token_step_details


def format_token_prob_table(step_details: List[Dict[str, Any]], max_steps_to_show: int = 6) -> str:
    """
    Форматирует вероятности токенов в компактную таблицу Markdown.
    """
    lines = [
        "| Позиция | Выбранный токен | Вероятность | Альтернативы (Top-K) |",
        "|:---:|:---|:---:|:---|"
    ]
    for s in step_details[:max_steps_to_show]:
        chosen = f"`{s['chosen_token']}`"
        p_pct = f"**{s['chosen_prob'] * 100:.1f}%**"
        alts = [
            f"`{c['token']}` ({c['prob']*100:.1f}%)"
            for c in s["top_candidates"][:4]
            if c["token"] != s["chosen_token"]
        ]
        alts_str = ", ".join(alts) if alts else "—"
        lines.append(f"| #{s['step']:02d} | {chosen} | {p_pct} | {alts_str} |")

    if len(step_details) > max_steps_to_show:
        lines.append(f"| ... | *(ещё {len(step_details) - max_steps_to_show} токенов вывода)* | ... | ... |")
    return "\n".join(lines)
