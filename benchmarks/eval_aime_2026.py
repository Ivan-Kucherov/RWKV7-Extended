# benchmarks\eval_aime_2026.py
# eval_aime_2026.py
# =============================================================================
# ОЦЕНКА НА БЕНЧМАРКЕ MATHARENA/AIME_2026: ЧИСТЫЙ RWKV-7 1.5B VS ГИБРИД v0.1
# =============================================================================
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

import re
import time
import json
import argparse
import importlib.util

# Monkeypatch для безопасного импорта transformers при повреждённом torchaudio
_orig_find_spec = importlib.util.find_spec
def _patched_find_spec(name, *args, **kwargs):
    if name == "torchaudio":
        return None
    return _orig_find_spec(name, *args, **kwargs)
importlib.util.find_spec = _patched_find_spec

import torch
from datasets import load_from_disk
from safetensors.torch import load_file
from transformers import AutoTokenizer

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM


@torch.no_grad()
def load_v2_or_v1_adapters(hybrid: HybridRWKV7KnowledgeBank, ckpt: dict, use_mem_arch: bool) -> None:
    """Загружает Dual-LoRA (v2.1) или legacy LoRA (v0.1), UKB и memory_bus."""
    if "rwkv_lora" in ckpt:
        pairs = {}
        for k, v in ckpt["rwkv_lora"].items():
            if k.endswith(".lora_A"):
                pairs.setdefault(k[: -len(".lora_A")], {})["A"] = v
            elif k.endswith(".lora_B"):
                pairs.setdefault(k[: -len(".lora_B")], {})["B"] = v
        merged = 0
        for base_k, ab in pairs.items():
            if "A" not in ab or "B" not in ab:
                continue
            mod = hybrid.rwkv
            ok = True
            for p in base_k.split("."):
                if hasattr(mod, p):
                    mod = getattr(mod, p)
                elif p.isdigit() and isinstance(mod, (torch.nn.ModuleList, list)):
                    mod = mod[int(p)]
                else:
                    ok = False
                    break
            if ok and isinstance(mod, torch.nn.Linear):
                dw = ab["B"].to(device=mod.weight.device, dtype=torch.float32) @ ab["A"].to(device=mod.weight.device, dtype=torch.float32)
                mod.weight.data.copy_((mod.weight.data.float() + dw).to(dtype=mod.weight.dtype))
                merged += 1
        print(f"  ✓ Dual-LoRA v2.1 вплавлен в {merged} линейных слоёв RWKV-7", flush=True)
    else:
        from src.rwkv_lora import load_rwkv_and_lora_from_ckpt
        load_rwkv_and_lora_from_ckpt(hybrid.rwkv, ckpt)

    for name in ["memory_probes", "query_proj", "ukb", "perceiver", "cross_attn", "state_reinjection"]:
        if name in ckpt and getattr(hybrid, name, None) is not None:
            getattr(hybrid, name).load_state_dict(ckpt[name], strict=False)

    if use_mem_arch and "memory_bus" in ckpt and hybrid.memory_bus is not None:
        hybrid.memory_bus.load_state_dict(ckpt["memory_bus"], strict=False)
        print("  ✓ Веса memory_bus загружены из adapter_ckpt", flush=True)

    if hybrid.memory_bus is not None:
        mb = hybrid.memory_bus
        mb.enable_semantic = False
        mb.enable_larimar = False
        if hasattr(mb, "symbolic"):
            mb.symbolic.enable_rosa = True
            mb.symbolic.enable_engram = True
            sym = mb.symbolic
            sym.rosa.in_proj.float()
            sym.rosa.out_proj.float()
            sym.rosa.len_gain.data = sym.rosa.len_gain.data.float()
            sym.rosa.len_bias.data = sym.rosa.len_bias.data.float()
            sym.rosa.occ_scale.data = sym.rosa.occ_scale.data.float()
            sym.engram.read_proj.float()
            sym.engram.write_proj.float()
            sym.engram.key_proj.float()
            sym.engram.gate.data = sym.engram.gate.data.float()
            if getattr(sym.rosa, "_frozen_emb_ref", False):
                sym.rosa.rosa_embed.to("cpu")

    ukb = getattr(hybrid, "ukb", None)
    if ukb is not None:
        ukb.force_disable_memory_bus = True
        ukb.query_hub.mhc_req_logits.data = ukb.query_hub.mhc_req_logits.data.float()
        ukb.mhc_resp_logits.data = ukb.mhc_resp_logits.data.float()
        ukb.reinjection.v_scale_raw.data = ukb.reinjection.v_scale_raw.data.float()


def normalize_problem_text(text: str) -> str:
    """Нормализация LaTeX и Юникода для AIME 2026."""
    text = re.sub(r"\[asy\].*?\[/asy\]", "", text, flags=re.DOTALL)
    text = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", text, flags=re.DOTALL)
    text = text.replace("−", "-").replace("×", r"\times ").replace("√", r"\sqrt")
    return text.strip()


def extract_aime_answer(text: str) -> str:
    """Извлекает финальный целочисленный ответ AIME (0..999) без ведущих нулей."""
    search_text = text.split("</think>")[-1] if "</think>" in text else text
    boxed = re.findall(r"\\boxed\{([^}]+)\}", search_text)
    if not boxed:
        boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        cand = re.sub(r"[^0-9\-]", "", boxed[-1].strip())
        if cand and cand.lstrip("-").isdigit():
            return str(int(cand))

    match = re.findall(
        r"(?:Answer\s*\(only the integer\)|final answer is|answer is|answer:)\s*[:=]?\s*\$?([0-9]{1,4})\$?",
        search_text,
        re.IGNORECASE,
    )
    if match:
        return str(int(match[-1]))

    nums = re.findall(r"\b([0-9]{1,3})\b", search_text[-100:])
    if nums:
        return str(int(nums[-1]))
    return ""


def sample_top_p(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    """Мягкое стохастическое сэмплирование (temperature + top_p) или greedy при T <= 0."""
    if temperature <= 1e-4:
        return int(torch.argmax(logits).item())
    scaled = logits / temperature
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        scaled[indices_to_remove] = -float("inf")
    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def generate_and_force_answer(
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer,
    prompt: str,
    max_tokens: int,
    disable_knowledge_bank: bool,
    device: str,
    temperature: float = 0.4,
    top_p: float = 0.88,
    presence_penalty: float = 0.25,
    frequency_penalty: float = 0.45,
    penalty_decay: float = 0.996,
    stream_print: bool = True,
    disable_memory_bus: bool = False,
):
    """Генерирует решение с <think>, динамическим анти-лупом и дожимом численного ответа."""
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_tensor = torch.tensor([input_ids], device=device, dtype=torch.long)
    input_cpu = torch.tensor([input_ids], device="cpu", dtype=torch.int64)
    need_ukb = not disable_knowledge_bank

    # Строго обнуляем рекуррентное состояние и сессионную память перед каждой задачей
    use_memory = (getattr(hybrid, "memory_bus", None) is not None) and (not disable_memory_bus)
    if use_memory:
        hybrid.memory_bus.reset_session()
    sym_hook = hybrid.memory_bus.apply_symbolic_step if use_memory else None

    states = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
    for st in states:
        st["att"]["att"] = st["att"]["att"].float()
    gen_tokens = []
    occurrence = torch.zeros(65536, device=device, dtype=torch.float32)
    truncated = True
    loop_detected = False
    anti_loop_boost_steps = 0
    t0 = time.time()

    with torch.no_grad():
        logits, states, _, _, hiddens = hybrid.rwkv(
            idx=input_tensor, states=states, return_layer_hiddens=need_ukb, symbolic_contour=sym_hook, tok_cpu=input_cpu
        )
        if need_ukb:
            states, _ = hybrid.forward_chunk_knowledge(
                current_states=states,
                layer_hiddens=hiddens,
                disable_knowledge_bank=False,
                disable_memory_bus=True,
            )

        for step in range(max_tokens):
            cur_temp = 0.85 if anti_loop_boost_steps > 0 else temperature
            cur_freq = max(frequency_penalty, 0.80) if anti_loop_boost_steps > 0 else frequency_penalty
            if anti_loop_boost_steps > 0:
                anti_loop_boost_steps -= 1

            step_logits = logits[0, -1, :].float()
            if presence_penalty > 0.0 or cur_freq > 0.0:
                step_logits = (
                    step_logits
                    - presence_penalty * (occurrence > 0).float()
                    - cur_freq * occurrence
                )

            cur_tok = sample_top_p(step_logits, temperature=cur_temp, top_p=top_p)
            if cur_tok == 0 or (tokenizer.eos_token_id is not None and cur_tok == tokenizer.eos_token_id):
                truncated = False
                break

            if presence_penalty > 0.0 or frequency_penalty > 0.0:
                occurrence.mul_(penalty_decay)
                # Не штрафуем базовые синтаксические токены, пробелы, \n и цифры (ID < 256)
                if cur_tok >= 256:
                    occurrence[cur_tok] += 1.0

            gen_tokens.append(cur_tok)
            if stream_print:
                tok_str = tokenizer.decode([cur_tok], skip_special_tokens=False)
                sys.stdout.write(tok_str)
                sys.stdout.flush()

            # Проверка конца реплики и детектор семантических циклов по доле уникальных 8-грамм
            if len(gen_tokens) >= 4 and len(gen_tokens) % 4 == 0:
                tail = tokenizer.decode(gen_tokens[-12:], skip_special_tokens=False)
                if "\n\nUser:" in tail or "<|endoftext|>" in tail:
                    truncated = False
                    break

            if len(gen_tokens) >= 128 and len(gen_tokens) % 16 == 0:
                w128 = gen_tokens[-128:]
                ng128 = [tuple(w128[j:j+8]) for j in range(len(w128) - 8)]
                ratio128 = len(set(ng128)) / len(ng128)
                if ratio128 < 0.45:
                    loop_detected = True
                    if stream_print:
                        sys.stdout.write(f"\n[Loop Breaker 128: ratio={ratio128:.2f} < 0.45]\n")
                        sys.stdout.flush()
                    break
                # Число-нормализованный детектор счётных циклов (460e^27, 470e^28...)
                if len(gen_tokens) >= 256:
                    w256 = gen_tokens[-256:]
                    txt256 = re.sub(r"\d+", "#", tokenizer.decode(w256, skip_special_tokens=True))
                    toks_n = re.findall(r"[a-zA-Zа-яА-Я_#+\-*/^.=()]+", txt256)
                    if len(toks_n) >= 45:
                        ng_n = [tuple(toks_n[j:j+4]) for j in range(len(toks_n) - 3)]
                        ratio_n = len(set(ng_n)) / max(1, len(ng_n))
                        if ratio_n < 0.35:
                            loop_detected = True
                            if stream_print:
                                sys.stdout.write(f"\n[Loop Breaker Norm-4gram: ratio={ratio_n:.2f} < 0.35]\n")
                                sys.stdout.flush()
                            break
                elif ratio128 < 0.65 and anti_loop_boost_steps == 0:
                    anti_loop_boost_steps = 32
                    if stream_print:
                        sys.stdout.write(f"\n[Anti-Loop Boost 32 steps: ratio128={ratio128:.2f}]\n")
                        sys.stdout.flush()

            if len(gen_tokens) >= 512 and len(gen_tokens) % 64 == 0:
                window = gen_tokens[-512:]
                ngrams = [tuple(window[j:j+8]) for j in range(len(window) - 8)]
                unique_ratio = len(set(ngrams)) / len(ngrams)
                if unique_ratio < 0.50:
                    loop_detected = True
                    if stream_print:
                        sys.stdout.write(f"\n[Loop Breaker 512: ratio={unique_ratio:.2f} < 0.50]\n")
                        sys.stdout.flush()
                    break

            next_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
            next_cpu = torch.tensor([[cur_tok]], device="cpu", dtype=torch.int64)
            logits, states, _, _, hiddens = hybrid.rwkv(
                idx=next_in, states=states, return_layer_hiddens=need_ukb, symbolic_contour=sym_hook, tok_cpu=next_cpu
            )

            if need_ukb and (step + 1) % 128 == 0:
                states, _ = hybrid.forward_chunk_knowledge(
                    current_states=states,
                    layer_hiddens=hiddens,
                    disable_knowledge_bank=False,
                    disable_memory_bus=True,
                )

    gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=False)
    forced_text = ""

    # Если модель не вывела явный \boxed{...} после </think> (или упёрлась в max_tokens), дожимаем ответ
    after_think = gen_text.split("</think>")[-1] if "</think>" in gen_text else ""
    has_boxed_after = bool(re.search(r"\\boxed\{[^}]+\}", after_think))
    if not has_boxed_after:
        force_suffix = (
            "\n</think>\nAnswer (only the integer): \\boxed{"
            if "</think>" not in gen_text
            else "\nAnswer (only the integer): \\boxed{"
        )
        if stream_print:
            sys.stdout.write(force_suffix)
            sys.stdout.flush()

        force_ids = tokenizer.encode(force_suffix, add_special_tokens=False)
        force_tensor = torch.tensor([force_ids], device=device, dtype=torch.long)
        forced_tokens = []
        with torch.no_grad():
            logits, states, _, _, _ = hybrid.rwkv(
                idx=force_tensor, states=states, return_layer_hiddens=False, symbolic_contour=sym_hook
            )
            for _ in range(16):
                cur_tok = int(torch.argmax(logits[0, -1, :]).item())
                if cur_tok == 0 or (tokenizer.eos_token_id is not None and cur_tok == tokenizer.eos_token_id):
                    break
                forced_tokens.append(cur_tok)
                tok_str = tokenizer.decode([cur_tok], skip_special_tokens=False)
                if stream_print:
                    sys.stdout.write(tok_str)
                    sys.stdout.flush()
                if "}" in tok_str or "\n" in tok_str:
                    break
                next_in = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
                logits, states, _, _, _ = hybrid.rwkv(
                    idx=next_in, states=states, return_layer_hiddens=False, symbolic_contour=sym_hook
                )

        forced_text = force_suffix + tokenizer.decode(forced_tokens, skip_special_tokens=False)

    if stream_print:
        print("", flush=True)

    full_output = gen_text + forced_text
    dt = time.time() - t0
    return full_output, len(gen_tokens), truncated, loop_detected, dt


def append_progress_logs(
    progress_md: str,
    responses_md: str,
    config_name: str,
    item_res: dict,
    full_output: str,
    running_correct: int,
    running_total: int,
):
    """Сохраняет прогресс и полный текст ответа сразу после каждой задачи."""
    with open(progress_md, "a", encoding="utf-8") as f:
        mark = "OK" if item_res["correct"] else "MISS"
        trunc = "Да" if item_res["truncated"] else "Нет"
        f.write(
            f"| {config_name} | #{item_res['problem_idx']} | {item_res['ground_truth']} | "
            f"{item_res['prediction'] or '-'} | {mark} | {item_res['tokens']} | {trunc} | "
            f"{item_res['time_sec']}s | {running_correct}/{running_total} |\n"
        )

    with open(responses_md, "a", encoding="utf-8") as f:
        f.write(f"## [{config_name}] Задача #{item_res['problem_idx']}\n")
        f.write(
            f"- **Эталон:** `{item_res['ground_truth']}` | **Ответ модели:** `{item_res['prediction']}` | "
            f"**Статус:** {'OK' if item_res['correct'] else 'MISS'} | **Токенов:** {item_res['tokens']} | "
            f"**Обрыв:** {item_res['truncated']}\n\n"
        )
        f.write("```text\n" + full_output.strip() + "\n```\n\n---\n\n")


def evaluate_config(
    name: str,
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer,
    ds,
    max_tokens: int,
    disable_knowledge_bank: bool,
    device: str,
    progress_md: str,
    responses_md: str,
    temperature: float = 0.4,
    top_p: float = 0.88,
    presence_penalty: float = 0.2,
    frequency_penalty: float = 0.2,
    penalty_decay: float = 0.99,
    disable_memory_bus: bool = False,
):
    use_mem = (getattr(hybrid, "memory_bus", None) is not None) and (not disable_memory_bus)
    print("\n" + "=" * 80, flush=True)
    print(f" БЕНЧМАРК AIME 2026: {name}", flush=True)
    print(f" Задач: {len(ds)} | max_tokens: {max_tokens} | Банк знаний: {'OFF' if disable_knowledge_bank else 'ON'} | Память: {'ON' if use_mem else 'OFF'}", flush=True)
    print("=" * 80, flush=True)

    hybrid.eval()
    correct = 0
    truncated_cnt = 0
    results = []
    t_start = time.time()

    for i, item in enumerate(ds):
        idx = item["problem_idx"]
        gt = str(int(item["answer"]))
        question = normalize_problem_text(item["problem"])

        # Точный Chat Template серии RWKV-7 G1k без лишней инструкции перед Assistant
        prompt = (
            f"User: {question}\n\n"
            f"Assistant: <think>\n"
        )

        print(f"\n--- [{i+1:02d}/{len(ds)}] Задача #{idx:02d} (Эталон: {gt}) ---", flush=True)
        full_output, n_tok, truncated, loop_detected, dt = generate_and_force_answer(
            hybrid=hybrid,
            tokenizer=tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            disable_knowledge_bank=disable_knowledge_bank,
            device=device,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            penalty_decay=penalty_decay,
            stream_print=True,
            disable_memory_bus=disable_memory_bus,
        )

        pred = extract_aime_answer(full_output)
        is_ok = (pred == gt)
        if is_ok:
            correct += 1
        if truncated:
            truncated_cnt += 1

        tps = n_tok / max(dt, 0.001)
        print(
            f">>> ИТОГ #{idx:02d}: Pred={pred or '-'} vs GT={gt} [{'OK' if is_ok else 'MISS'}] | "
            f"{n_tok} tok ({tps:.1f} tok/s, {dt:.1f}s) | loop={loop_detected} | Счёт: {correct}/{i+1}",
            flush=True,
        )

        item_res = {
            "problem_idx": idx,
            "ground_truth": gt,
            "prediction": pred,
            "correct": is_ok,
            "truncated": truncated,
            "loop_detected": loop_detected,
            "tokens": n_tok,
            "time_sec": round(dt, 2),
            "response": full_output,
        }
        results.append(item_res)
        append_progress_logs(progress_md, responses_md, name, item_res, full_output, correct, i + 1)

    total_time = time.time() - t_start
    acc = correct / max(len(ds), 1) * 100.0
    trunc_rate = truncated_cnt / max(len(ds), 1) * 100.0
    print("-" * 80, flush=True)
    print(f" ФИНАЛ ({name}): {correct}/{len(ds)} ({acc:.2f}%) | Обрывы: {truncated_cnt}/{len(ds)} ({trunc_rate:.1f}%) | Время: {total_time:.1f}s", flush=True)
    print("-" * 80, flush=True)

    return {
        "name": name,
        "correct": correct,
        "total": len(ds),
        "accuracy_pct": round(acc, 2),
        "truncated_count": truncated_cnt,
        "truncated_rate_pct": round(trunc_rate, 2),
        "total_time_sec": round(total_time, 1),
        "details": results,
    }


def safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name).strip("_")


def rebuild_aime_comparison(out_dir: str):
    """Пересобирает benchmarks/aime_2026/comparison.md из всех JSON в папке."""
    entries = []
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(out_dir, fn), "r", encoding="utf-8") as f:
            entries.append(json.load(f))
    entries.sort(key=lambda x: (0 if "RWKV7-G1k-1.5B" == x.get("model_id", x.get("name")) else 1, x.get("model_id", x.get("name", ""))))

    md = [
        "# Сравнительная таблица результатов: MathArena/aime_2026 (30 задач)\n",
        "| Модель / Версия | Точность (Pass@1) | Завершено без обрыва | Обрывы / Циклы | Средняя длина | Время |",
        "|:---|:---:|:---:|:---:|:---:|:---:|",
    ]
    for m in entries:
        toks = [x["tokens"] for x in m["details"]]
        avg_t = round(sum(toks) / max(len(toks), 1), 1)
        finished = m["total"] - m["truncated_count"]
        mid = m.get("model_id", m.get("name"))
        md.append(
            f"| **{mid}** | {m['correct']}/{m['total']} ({m['accuracy_pct']}%) | "
            f"{finished}/{m['total']} | {m['truncated_count']}/{m['total']} ({m['truncated_rate_pct']}%) | "
            f"{avg_t} tok | {m['total_time_sec']}s |"
        )
    comp_path = os.path.join(out_dir, "comparison.md")
    with open(comp_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n[Done] Сводная таблица AIME 2026 обновлена: {comp_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--adapter_ckpt", type=str, default=r"checkpoints/phase2/phase2_adapter_step_00500.pt")
    parser.add_argument("--model_name", type=str, default="", help="Имя модели для сохранения и таблицы сравнения")
    parser.add_argument("--skip_baseline", action="store_true", help="Не перепрогонять чистый RWKV7-G1k-1.5B")
    parser.add_argument("--out_dir", type=str, default=r"benchmarks/aime_2026")
    parser.add_argument("--dataset_dir", type=str, default=r"G:\datasets\aime_2026")
    parser.add_argument("--max_tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--top_p", type=float, default=0.88)
    parser.add_argument("--presence_penalty", type=float, default=0.25)
    parser.add_argument("--frequency_penalty", type=float, default=0.45)
    parser.add_argument("--penalty_decay", type=float, default=0.996)
    parser.add_argument("--limit", type=int, default=0, help="0 = все 30 задач")
    parser.add_argument("--enable_memory_bus", action="store_true", help="Активировать шину памяти MultiContourMemoryBus")
    parser.add_argument("--memory_ckpt", type=str, default="", help="Отдельный чекпоинт весов memory_bus (например phase2_memory_best.pt)")
    parser.add_argument("--disable_memory_bus", action="store_true", help="Принудительно отключить memory_bus при оценке")
    parser.add_argument("--run_rwkv_memory", action="store_true", help="Также прогнать версию RWKV7-G1k-1.5B+Memory (без K2-Horizon)")
    parser.add_argument("--rwkv_memory_name", type=str, default="RWKV7-G1k-1.5B+Memory", help="Имя для RWKV+Memory в сравнении")
    parser.add_argument("--skip_hybrid", action="store_true", help="Не прогонять гибридную версию (полезно с --run_rwkv_memory)")
    parser.add_argument("--symbolic_only", action="store_true", help="Режим Phase 3 v2.1: только Dual-LoRA + ROSA + Engram без K2-0.9B и UKB")
    args = parser.parse_args()

    model_id = args.model_name or f"Hybrid: {os.path.basename(args.adapter_ckpt)}"
    safe_id = safe_filename(model_id)

    os.makedirs(args.out_dir, exist_ok=True)
    progress_md = os.path.join(args.out_dir, f"progress_{safe_id}.md")
    responses_md = os.path.join(args.out_dir, f"responses_{safe_id}.md")

    with open(progress_md, "w", encoding="utf-8") as f:
        f.write(f"# Прогресс бенчмарка MathArena/aime_2026 ({model_id})\n\n")
        f.write("| Модель | Задача | Эталон | Предсказание | Статус | Токены | Обрыв | Время | Текущий счёт |\n")
        f.write("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
    with open(responses_md, "w", encoding="utf-8") as f:
        f.write(f"# Полные ответы модели {model_id} на MathArena/aime_2026\n\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = load_from_disk(args.dataset_dir)["train"]
    if args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    print(f"[Init] Загрузка токенизатора и RWKV-7 (1.5B) на {device}...", flush=True)
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)

    if args.symbolic_only:
        args.enable_memory_bus = True
        args.run_rwkv_memory = True
        args.skip_hybrid = True
        if args.rwkv_memory_name == "RWKV7-G1k-1.5B+Memory" and args.model_name:
            args.rwkv_memory_name = args.model_name

    k2_model = None
    if not args.skip_hybrid:
        print(f"[Init] Загрузка K2-Horizon (0.9B) на {device}...", flush=True)
        k2_cfg = K2HorizonConfig()
        k2_model = K2HorizonForCausalLM(k2_cfg)
        sf_file = os.path.join(args.k2_path, "model-00000-of-00001.safetensors")
        if os.path.exists(sf_file):
            weights = load_file(sf_file, device="cpu")
            k2_model.load_state_dict(weights, strict=False)
            del weights
        k2_model = k2_model.to(device=device, dtype=torch.bfloat16)

    bank = K2HorizonKnowledgeBank(device=("cpu" if args.skip_hybrid else device))
    bank.hf_model = k2_model

    use_mem_arch = args.enable_memory_bus or bool(args.memory_ckpt)
    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model,
        knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=512, k_tokens=8, n_probes=8, rank=4,
        enable_memory_bus=use_mem_arch,
        enable_ukb_v2=True,
        ukb_m_slots=8, ukb_k_soft=16, ukb_k_resp=8, ukb_sane_a=3.0,
    ).to(device=device, dtype=torch.bfloat16)

    print(f"[Init] Загрузка адаптеров ({model_id}): {args.adapter_ckpt}", flush=True)
    ckpt = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=True)
    load_v2_or_v1_adapters(hybrid, ckpt, use_mem_arch)
    if use_mem_arch and args.memory_ckpt and os.path.exists(args.memory_ckpt):
        mem_ckpt = torch.load(args.memory_ckpt, map_location="cpu", weights_only=True)
        if "memory_bus" in mem_ckpt and hybrid.memory_bus is not None:
            hybrid.memory_bus.load_state_dict(mem_ckpt["memory_bus"], strict=False)
            print(f"  ✓ Веса memory_bus загружены из {args.memory_ckpt} (шаг: {mem_ckpt.get('step')})", flush=True)
    print(f"  ✓ Чекпоинт загружен (шаг: {ckpt.get('step')}, loss: {ckpt.get('loss')})", flush=True)

    if not args.skip_baseline:
        res_base = evaluate_config(
            "RWKV7-G1k-1.5B",
            hybrid, rwkv_tok, ds, max_tokens=args.max_tokens, disable_knowledge_bank=True,
            device=device, progress_md=progress_md, responses_md=responses_md,
            temperature=args.temperature, top_p=args.top_p,
            presence_penalty=args.presence_penalty, frequency_penalty=args.frequency_penalty,
            penalty_decay=args.penalty_decay,
            disable_memory_bus=True,
        )
        res_base["model_id"] = "RWKV7-G1k-1.5B"
        with open(os.path.join(args.out_dir, "RWKV7-G1k-1.5B.json"), "w", encoding="utf-8") as f:
            json.dump(res_base, f, ensure_ascii=False, indent=2)

    if args.run_rwkv_memory:
        rwkv_mem_id = args.rwkv_memory_name
        rwkv_mem_safe = safe_filename(rwkv_mem_id)
        res_rwkv_mem = evaluate_config(
            rwkv_mem_id,
            hybrid, rwkv_tok, ds, max_tokens=args.max_tokens, disable_knowledge_bank=True,
            device=device, progress_md=progress_md, responses_md=responses_md,
            temperature=args.temperature, top_p=args.top_p,
            presence_penalty=args.presence_penalty, frequency_penalty=args.frequency_penalty,
            penalty_decay=args.penalty_decay,
            disable_memory_bus=False,
        )
        res_rwkv_mem["model_id"] = rwkv_mem_id
        with open(os.path.join(args.out_dir, f"{rwkv_mem_safe}.json"), "w", encoding="utf-8") as f:
            json.dump(res_rwkv_mem, f, ensure_ascii=False, indent=2)

    if not args.skip_hybrid:
        res_hybrid = evaluate_config(
            model_id,
            hybrid, rwkv_tok, ds, max_tokens=args.max_tokens, disable_knowledge_bank=False,
            device=device, progress_md=progress_md, responses_md=responses_md,
            temperature=args.temperature, top_p=args.top_p,
            presence_penalty=args.presence_penalty, frequency_penalty=args.frequency_penalty,
            penalty_decay=args.penalty_decay,
            disable_memory_bus=args.disable_memory_bus or (not use_mem_arch),
        )
        res_hybrid["model_id"] = model_id
        with open(os.path.join(args.out_dir, f"{safe_id}.json"), "w", encoding="utf-8") as f:
            json.dump(res_hybrid, f, ensure_ascii=False, indent=2)

    rebuild_aime_comparison(args.out_dir)


if __name__ == "__main__":
    main()
