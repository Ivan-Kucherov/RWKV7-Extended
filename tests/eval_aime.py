# tests\eval_aime.py
# eval_aime.py
# =============================================================================
# ШАГ 5: ФИНАЛЬНЫЙ БЕНЧМАРК И ОЦЕНКА НА MATHARENA/AIME_2026
# =============================================================================
import os
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

import re
import argparse
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM


def extract_answer(text: str) -> str:
    """Извлекает финальный числовой ответ из блока решения."""
    # Ищем шаблон \boxed{...} или "final answer is ..."
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        return boxed[-1].strip()
    match = re.findall(r"(?:answer is|equals|is)\s*[:=]?\s*([0-9\.\-\/]+)", text, re.IGNORECASE)
    if match:
        return match[-1].strip()
    return ""


def evaluate_benchmark(
    config_name: str,
    hybrid_model: HybridRWKV7KnowledgeBank,
    tokenizer,
    dataset_name: str = "MathArena/aime_2026",
    max_tokens: int = 8192,
    disable_knowledge_bank: bool = False,
    shuffle_bank: bool = False,
    device: str = "cuda"
):
    print("=" * 70)
    print(f"ОЦЕНКА БЕНЧМАРКА: {config_name}")
    print(f"Датасет: {dataset_name} | Макс. токенов: {max_tokens}")
    print(f"Disable Bank (Ablation): {disable_knowledge_bank} | Shuffle Bank: {shuffle_bank}")
    print("=" * 70)

    # Загрузка датасета через Hugging Face Datasets
    try:
        from datasets import load_dataset
        ds = load_dataset(dataset_name, split="train")
        print(f"Загружено {len(ds)} задач из {dataset_name}.")
    except Exception as e:
        print(f"Не удалось загрузить {dataset_name} ({e}). Используется локальный проверочный набор AIME...")
        ds = [
            {
                "problem": "Find the sum of all positive integers n such that n^2 + 19n + 48 is a perfect square.",
                "solution": "Let n^2 + 19n + 48 = k^2. Then 4n^2 + 76n + 192 = 4k^2, (2n + 19)^2 - 4k^2 = 361 - 192 = 169. (2n + 19 - 2k)(2n + 19 + 2k) = 169. Final answer is 8."
            }
        ]

    hybrid_model.eval()
    correct = 0
    total = len(ds)

    for item in tqdm(ds, desc=f"Тестирование {config_name}"):
        question = item.get("problem", item.get("question", ""))
        ground_truth = extract_answer(item.get("solution", item.get("answer", "")))

        # Системный промпт с инструкцией рассуждений <think>...</think>
        prompt = (
            f"You are a helpful and rigorous mathematical reasoning assistant.\n"
            f"Please solve the following problem step by step inside <think>...</think> tags, "
            f"and then output the final answer.\n\n"
            f"Problem: {question}\n\n<think>\n"
        )

        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

        # Почанковая генерация с обновлением памяти
        generated_ids = input_ids.clone()
        states = None

        with torch.no_grad():
            for _ in range(max_tokens):
                # Прогоняем текущий токен
                logits, next_states, _, _, layer_hiddens = hybrid_model.rwkv(
                    idx=generated_ids[:, -1:], states=states, return_layer_hiddens=True
                )
                states = next_states

                # Блочное обращение к банку знаний каждые 128 токенов
                if generated_ids.shape[1] % 128 == 0:
                    states, _ = hybrid_model.forward_chunk_knowledge(
                        states,
                        layer_hiddens,
                        disable_knowledge_bank=disable_knowledge_bank,
                        shuffle_bank=shuffle_bank
                    )

                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                generated_ids = torch.cat([generated_ids, next_token], dim=-1)

                # Проверка конца последовательности
                if next_token.item() in [tokenizer.eos_token_id, 0]:
                    break

        gen_text = tokenizer.decode(generated_ids[0].tolist(), skip_special_tokens=True)
        pred_ans = extract_answer(gen_text)

        if pred_ans == ground_truth and ground_truth != "":
            correct += 1

    accuracy = correct / max(total, 1) * 100
    print(f"\n[Результат]: {config_name} -> Точность: {accuracy:.2f}% ({correct}/{total})")
    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Сравнительная оценка 4 конфигураций на AIME 2026")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--phase3_checkpoint", type=str, default="checkpoints/phase3/phase3_full_step_25000.pt")
    parser.add_argument("--max_tokens", type=int, default=8192)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Инициализация гибридной системы для бенчмарка...")

    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    cfg = K2HorizonConfig()
    k2_model = K2HorizonForCausalLM(cfg).to(dtype=torch.bfloat16, device=device)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192).to(dtype=torch.bfloat16, device=device)

    bank = K2HorizonKnowledgeBank(device=device)
    bank.hf_model = k2_model

    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model,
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
    ).to(dtype=torch.bfloat16, device=device)

    # 4 конфигурации бенчмарка:
    print("\n" + "=" * 70)
    print("ЗАПУСК СРАВНИТЕЛЬНОГО ПРОТОКОЛА ИЗ 4 КОНФИГУРАЦИЙ")
    print("=" * 70)

    # Config 1: Чистая базовая RWKV-7 1.5B (Zero-Shot)
    evaluate_benchmark("Config 1: Clean RWKV7-G1k-1.5B (Zero-Shot)", hybrid, rwkv_tok, disable_knowledge_bank=True)

    # Config 2: Контрольная модель (Ablation Delta S = 0)
    evaluate_benchmark("Config 2: Baseline Control (Delta S = 0)", hybrid, rwkv_tok, disable_knowledge_bank=True)

    # Config 3: Полная гибридная система Hybrid v1.2
    evaluate_benchmark("Config 3: Full Hybrid v1.2 (1.5B + K2-0.9B)", hybrid, rwkv_tok, disable_knowledge_bank=False, shuffle_bank=False)

    # Config 4: Shuffle-Bank Test (перемешивание выходов банка)
    evaluate_benchmark("Config 4: Shuffle-Bank Test (Ablation)", hybrid, rwkv_tok, disable_knowledge_bank=False, shuffle_bank=True)


if __name__ == "__main__":
    main()
