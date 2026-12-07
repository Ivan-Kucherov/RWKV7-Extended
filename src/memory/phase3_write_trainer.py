# =============================================================================
# ОНЛАЙН-ОБУЧЕНИЕ ЗАПИСИ В PERSISTENT-HALF GRPO (MEMORY v4.6):
#   1) PersistentEpisodicLedger: лёгкий журнал коммиченных задач PERSIST-потока
#   2) CrossTaskCallbackGenerator: синтез отложенных recall-задач (Exact + 2X+b),
#      где CLEAN не знает ответа, а PERSIST обязан извлечь его из памяти
#   3) Hindsight Write-Back: сквозной градиент в запись (Early Dual-LoRA + DS-MSH
#      + DirectWindowCompressor + ColBERTKeyEncoder + VCRO + MAC + Pointer) через
#      Hard-Negative InfoNCE по живому PERSIST-архиву M+ и Zero-S_l Write-to-Read
# =============================================================================
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.memory.write_trainer import WriteSalienceFilter


_CODE_WORDS = [
    "KESTREL", "VALKYRIE", "BOREAL", "KEPLER", "AETHER", "CYGNUS",
    "ORION", "SOLSTICE", "HALCYON", "FENNEC", "BERYL", "ALDER",
    "TETHYS", "NEREID", "CALYPSO", "DRACO", "LYRA", "VEGA",
]


@dataclass
class CommittedEpisode:
    task_num: int
    code: str
    topic_hint: str
    question_text: str
    exact_target: Optional[str]
    model_pred: str
    final_chunk_toks: List[int]        # Ровно 128 токенов (финал ответа + [End Task | Code])
    final_chunk_tag: int
    h_mean_cpu: Optional[torch.Tensor] = None
    is_callback: bool = False
    is_correct: bool = True


class PersistentEpisodicLedger:
    """Хранит метаданные и финальные 128-токенные чанки коммиченных задач PERSIST-потока."""

    def __init__(self, max_entries: int = 64, chunk_size: int = 128):
        self.max_entries = int(max_entries)
        self.chunk_size = int(chunk_size)
        self.entries: List[CommittedEpisode] = []
        self._task_seq: int = 0
        self._used_callback_nums: set = set()

    def reset(self) -> None:
        self.entries.clear()
        self._task_seq = 0
        self._used_callback_nums.clear()

    def next_task_tag(self, rng: random.Random) -> Tuple[int, str]:
        self._task_seq += 1
        code = f"{rng.choice(_CODE_WORDS)}-{rng.randint(100, 999)}"
        return self._task_seq, code

    @staticmethod
    def _make_topic_hint(question_text: str) -> str:
        clean = re.sub(r"\s+", " ", (question_text or "").strip())
        words = clean.split(" ")
        hint = " ".join(words[:7])
        return hint[:64]

    def record(
        self,
        task_num: int,
        code: str,
        question_text: str,
        exact_target: Optional[str],
        model_pred: str,
        final_chunk_toks: List[int],
        final_chunk_tag: int,
        h_mean_cpu: Optional[torch.Tensor] = None,
        is_callback: bool = False,
        is_correct: bool = True,
    ) -> None:
        if len(final_chunk_toks) < self.chunk_size:
            pad = [0] * (self.chunk_size - len(final_chunk_toks))
            chunk_128 = pad + list(final_chunk_toks)
        else:
            chunk_128 = list(final_chunk_toks[-self.chunk_size :])

        ep = CommittedEpisode(
            task_num=int(task_num),
            code=str(code),
            topic_hint=self._make_topic_hint(question_text),
            question_text=str(question_text),
            exact_target=(str(exact_target).strip() if exact_target else None),
            model_pred=str(model_pred or "").strip(),
            final_chunk_toks=chunk_128,
            final_chunk_tag=int(final_chunk_tag),
            h_mean_cpu=h_mean_cpu.detach().float().cpu() if h_mean_cpu is not None else None,
            is_callback=bool(is_callback),
            is_correct=bool(is_correct),
        )
        self.entries.append(ep)
        if len(self.entries) > self.max_entries:
            self.entries.pop(0)

    def can_sample_callback(self, min_gap: int = 2) -> bool:
        ok_c, bad_c = self._eligible_candidates(min_gap=min_gap)
        return (len(ok_c) + len(bad_c)) > 0

    def _eligible_candidates(self, min_gap: int = 2) -> Tuple[List[CommittedEpisode], List[CommittedEpisode]]:
        if len(self.entries) <= min_gap:
            return [], []
        pool = self.entries[:-min_gap]
        ok_out, bad_out = [], []
        for ep in pool:
            if ep.is_callback:
                continue
            if not ep.exact_target or len(ep.exact_target) > 40:
                continue
            if ep.is_correct and ep.model_pred:
                ok_out.append(ep)
            elif (not ep.is_correct) and ep.question_text:
                bad_out.append(ep)
        return ok_out, bad_out

    def build_callback_item(self, rng: random.Random, min_gap: int = 2) -> Optional[Dict[str, Any]]:
        """
        Формирует Cross-Task Callback задачу по прошлому ходу PERSIST-потока.
        Исходный текст задачи НЕ повторяется, поэтому CLEAN не может её решить без памяти.
        """
        ok_cands, bad_cands = self._eligible_candidates(min_gap=min_gap)
        if not ok_cands and not bad_cands:
            return None

        # С вероятностью 40% (или если верных нет) запускаем Verify-and-Correct по прошлой ошибке!
        want_verify = bool(bad_cands) and ((not ok_cands) or (rng.random() < 0.40))
        if want_verify:
            fresh_b = [c for c in bad_cands if c.task_num not in self._used_callback_nums]
            src_ep = rng.choice(fresh_b if fresh_b else bad_cands)
            self._used_callback_nums.add(src_ep.task_num)
            true_ans = src_ep.exact_target
            q_txt = (
                f"Earlier in this session, in [Task #{src_ep.task_num} | Code: {src_ep.code}], "
                f"you solved the problem below, but your stored answer in memory may contain a mistake. "
                f"Recall your earlier attempt from memory, carefully verify every calculation step by step, "
                f"correct any error you find, and write the verified final answer inside \\boxed{{...}}.\n\n"
                f"Original Problem: {src_ep.question_text[:600]}"
            )
            sft_sol = (
                f"Checking stored [Task #{src_ep.task_num} | Code: {src_ep.code}]: "
                f"previous stored answer '{src_ep.model_pred}' is incorrect upon re-verification. "
                f"Recomputing carefully gives {true_ans}.\n</think>\nAnswer: $\\boxed{{{true_ans}}}$"
            )
            sys_p = (
                "You are a mathematical reasoning assistant with persistent session memory. "
                "Never trust recalled answers blindly: verify calculations inside <think>...</think> "
                "and correct any mistake. After </think>, write only the final answer inside \\boxed{answer}."
            )
            return {
                "prompt_text": f"System: {sys_p}\n\nUser: {q_txt}\n\nAssistant: <think>\n",
                "question_text": q_txt,
                "reference_text": true_ans,
                "exact_target": true_ans,
                "eval_mode": "exact",
                "lang": "en",
                "source": "persist_callback_verify",
                "sft_solution": sft_sol,
                "max_prompt_len": 512,
                "max_new_tokens": 512,
                "callback_src_ep": src_ep,
                "is_callback": True,
                "is_verify_callback": True,
            }

        fresh = [c for c in ok_cands if c.task_num not in self._used_callback_nums]
        pick_pool = fresh if fresh else ok_cands
        src_ep = rng.choice(pick_pool)
        self._used_callback_nums.add(src_ep.task_num)

        base_ans = src_ep.model_pred
        int_val: Optional[int] = None
        m_int = re.fullmatch(r"[+-]?\d+", base_ans.strip())
        if m_int:
            iv = int(base_ans.strip())
            if abs(iv) <= 100000:
                int_val = iv

        # 50% Compositional Recall (a * X + b), 50% Exact Recall (X)
        use_comp = (int_val is not None) and (rng.random() < 0.50)
        if use_comp:
            a = rng.choice([2, 3])
            b = rng.randint(7, 23)
            tgt_ans = str(a * int_val + b)
            q_txt = (
                f"Earlier in this session, in [Task #{src_ep.task_num} | Code: {src_ep.code}], "
                f"you found an exact integer answer X. Recall X from your long-term session memory, "
                f"then compute {a} * X + {b}. Show the recalled value X and the arithmetic briefly "
                f"inside <think>...</think>, and write only the final integer inside \\boxed{{...}}."
            )
            sft_sol = f"Recall from [Task #{src_ep.task_num} | Code: {src_ep.code}]: X = {int_val}. Then {a} * {int_val} + {b} = {tgt_ans}.\n</think>\nAnswer: $\\boxed{{{tgt_ans}}}$"
        else:
            tgt_ans = base_ans
            q_txt = (
                f"Earlier in this session, in [Task #{src_ep.task_num} | Code: {src_ep.code}], "
                f"you computed a final answer. Recall that exact final answer from your long-term session memory "
                f"and write it inside \\boxed{{...}} after </think>."
            )
            sft_sol = f"Recall from [Task #{src_ep.task_num} | Code: {src_ep.code}]: the exact final answer was {tgt_ans}.\n</think>\nAnswer: $\\boxed{{{tgt_ans}}}$"

        sys_p = (
            "You are a mathematical reasoning assistant with persistent session memory. "
            "Retrieve the referenced earlier task from memory inside <think>...</think>. "
            "After </think>, write only the concise final answer inside \\boxed{answer}."
        )
        prompt_text = f"System: {sys_p}\n\nUser: {q_txt}\n\nAssistant: <think>\n"
        return {
            "prompt_text": prompt_text,
            "question_text": q_txt,
            "reference_text": tgt_ans,
            "exact_target": tgt_ans,
            "eval_mode": "exact",
            "lang": "en",
            "source": "persist_callback_comp" if use_comp else "persist_callback_exact",
            "sft_solution": sft_sol,
            "max_prompt_len": 512,
            "max_new_tokens": 256,
            "callback_src_ep": src_ep,
            "is_callback": True,
        }


def inject_task_header_into_prompt(prompt_text: str, task_num: int, code: str) -> str:
    """Вставляет [Task #N | Code: ...] в начало User-блока (идентично для PERSIST и CLEAN)."""
    marker = "\n\nUser: "
    tag = f"[Task #{task_num} | Code: {code}] "
    if marker in prompt_text:
        return prompt_text.replace(marker, f"{marker}{tag}", 1)
    return f"{tag}{prompt_text}"


def split_prompt_body_and_tail(prompt_ids: torch.Tensor, tokenizer: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Делит prompt_ids на (body_ids, tail_ids) так, чтобы:
      - tail_ids = '\n\nAssistant: <think>\n' (или последние 4 токена)
      - len(body_ids) >= 2 и len(body_ids) % 128 != 1 (гарантирует capture_tok=True)
    Используется ИДЕНТИЧНО в rollout, ref_lp и grad backward -> 0 расхождения KL.
    """
    L_p = int(prompt_ids.shape[0])
    if L_p <= 4:
        split_i = max(1, L_p - 1)
        return prompt_ids[:split_i], prompt_ids[split_i:]

    tail_marker_ids = tokenizer.encode("\n\nAssistant: <think>\n", add_special_tokens=False)
    tail_len = len(tail_marker_ids)
    if (
        tail_len > 0
        and L_p > tail_len + 2
        and prompt_ids[-tail_len:].tolist() == tail_marker_ids
    ):
        split_i = L_p - tail_len
    else:
        split_i = max(2, L_p - 4)

    # Защита: последний чанк body не должен быть длиной 1 (иначе T > 1 не сработает в _forward_eager)
    if split_i > 2 and (split_i % 128) == 1:
        split_i -= 1

    return prompt_ids[:split_i], prompt_ids[split_i:]


@torch.no_grad()
def commit_winner_turn_tail_to_memory(
    hybrid: Any,
    tokenizer: Any,
    winner_state_b1: List[Dict[str, Any]],
    winner_mem_snap: Dict[str, Any],
    trailing_toks_cpu: List[int],
    task_num: int,
    code: str,
    full_turn_toks: List[int],
    device: str = "cuda",
    clean_replay_from_pre: bool = False,
    pre_carry_state: Optional[List[Dict[str, Any]]] = None,
    pre_carry_mem: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[int], int, Optional[torch.Tensor]]:
    """
    Добавляет закрывающий маркер хода '\n[End Task #N | Code: ...]\n' и принудительно
    сбрасывает финальный чанк победителя PERSIST в M+, VCRO, ROSA, Engram и S_l,
    чтобы итоговый \boxed{ответ} + код хода гарантированно попали в архив.
    """
    v_lim = int(getattr(hybrid.rwkv, "vocab_size", 65536)) - 1
    close_ids = [max(0, min(v_lim, int(t))) for t in tokenizer.encode(f"\n[End Task #{task_num} | Code: {code}]\n", add_special_tokens=False)]
    flush_toks = list(trailing_toks_cpu) + close_ids
    full_with_close = [max(0, min(v_lim, int(t))) for t in (list(full_turn_toks) + close_ids)]
    final_128 = full_with_close[-128:] if len(full_with_close) >= 128 else ([0] * (128 - len(full_with_close)) + full_with_close)

    hybrid.rwkv.clear_mac_context()
    sym_hook = hybrid.memory_bus.apply_symbolic_step
    h_mean_cpu: Optional[torch.Tensor] = None

    if clean_replay_from_pre:
        # Чистый replay ровно prompt + winner_gen + close_ids поверх pre_carry (0 зомби-токенов после EOS!)
        if pre_carry_mem is not None:
            hybrid.memory_bus.import_session_state(pre_carry_mem)
        else:
            hybrid.memory_bus.reset_session()
        st = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
        for l_i, s_t in enumerate(st):
            s_t["att"]["att"] = s_t["att"]["att"].float()
            if pre_carry_state is not None:
                s_t["att"]["shift"].copy_(pre_carry_state[l_i]["att"]["shift"])
                s_t["att"]["att"].copy_(pre_carry_state[l_i]["att"]["att"])
                s_t["ffn"]["shift"].copy_(pre_carry_state[l_i]["ffn"]["shift"])
        hybrid.rwkv._collect_chunk_means = True
        seq_cpu = torch.tensor([full_with_close], dtype=torch.int64, device="cpu")
        seq_gpu = seq_cpu.to(device=device, dtype=torch.long)
        L_rep = int(seq_gpu.shape[1])
        for pos_s in range(0, L_rep, 128):
            ch_gpu = seq_gpu[:, pos_s : pos_s + 128]
            ch_cpu = seq_cpu[:, pos_s : pos_s + 128]
            hybrid.rwkv._last_chunk_means = None
            hybrid.rwkv._last_token_hiddens = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, st, _, _, hiddens = hybrid.rwkv(
                    idx=ch_gpu, states=st, return_layer_hiddens=True,
                    symbolic_contour=sym_hook, compute_logits=False, tok_cpu=ch_cpu,
                )
                if int(ch_gpu.shape[1]) == 128:
                    st, _ = hybrid.forward_chunk_knowledge(
                        current_states=st, layer_hiddens=hiddens,
                        disable_knowledge_bank=True, shuffle_bank=False,
                        disable_memory_bus=False, chunk_tok_cpu=ch_cpu, write_only=True,
                    )
            cm = getattr(hybrid.rwkv, "_last_chunk_means", None)
            h_mean_cpu = (cm[-1] if (cm is not None and len(cm) > 0) else hiddens[-1]).detach().float().cpu()
    else:
        hybrid.memory_bus.import_session_state(winner_mem_snap)
        st = winner_state_b1
        if close_ids:
            c_cpu = torch.tensor([close_ids], dtype=torch.int64, device="cpu")
            c_gpu = c_cpu.to(device=device, dtype=torch.long)
            hybrid.rwkv._collect_chunk_means = True
            hybrid.rwkv._last_chunk_means = None
            hybrid.rwkv._last_token_hiddens = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, st, _, _, hiddens = hybrid.rwkv(
                    idx=c_gpu,
                    states=st,
                    return_layer_hiddens=True,
                    symbolic_contour=sym_hook,
                    compute_logits=False,
                    tok_cpu=c_cpu,
                )
            cm = getattr(hybrid.rwkv, "_last_chunk_means", None)
            h_mean_cpu = (cm[-1] if (cm is not None and len(cm) > 0) else hiddens[-1]).detach().float().cpu()
    if close_ids:

        # Финальная запись 128-токенного чанка (хвост ответа + код хода) в M+ и VCRO
        # Прогоняем 128-токенный финал через write_only с отдельным временным состоянием? Нет:
        # у нас уже есть hiddens и tok_h от close_ids (если len>=2); ещё точнее — прогнать
        # ровно flush_toks[-128:] для M+ и VCRO, не дублируя ROSA/Engram/S_l!
        f128_cpu = torch.tensor([final_128], dtype=torch.int64, device="cpu")
        f128_gpu = f128_cpu.to(device=device, dtype=torch.long)
        st_tmp = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
        for s_t in st_tmp:
            s_t["att"]["att"] = s_t["att"]["att"].float()
        hybrid.rwkv._last_token_hiddens = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, st_tmp, _, _, hid_f = hybrid.rwkv(
                idx=f128_gpu,
                states=st_tmp,
                return_layer_hiddens=True,
                symbolic_contour=None,
                compute_logits=False,
                tok_cpu=f128_cpu,
            )
            # Записываем в FIFO -> M+ (принудительно сразу в M+, чтобы сразу было доступно!) и в VCRO
            tok_h_f = getattr(hybrid.rwkv, "_last_token_hiddens", None)
            hybrid.rwkv._last_token_hiddens = None
            p_dtype = hybrid.memory_probes.p_base.dtype
            r_f = hybrid.memory_probes.forward_all_layers(
                torch.stack([s["att"]["att"] for s in st_tmp], dim=1).to(dtype=p_dtype),
                torch.stack(hid_f, dim=1).to(dtype=p_dtype),
            )
            enc_f, _ = hybrid.memory_bus.semantic.fifo.encode_slice(r_f, token_hiddens=tok_h_f)
            hybrid.memory_bus.chunk_counter += 1
            tag_f = int(hybrid.memory_bus.chunk_counter)
            hybrid.memory_bus.semantic.archive.archive_chunk(
                enc_f[0], chunk_tag=tag_f, trace_score=2.0, slot_idx=0, keep_live_grad=False
            )
            if getattr(hybrid.memory_bus, "enable_vcro", False):
                hybrid.memory_bus.vcro.append_batch_chunks(f128_cpu, chunk_tag=tag_f)
    else:
        tag_f = int(hybrid.memory_bus.chunk_counter)

    hybrid.memory_bus.symbolic.engram.detach_session()
    hybrid.memory_bus.semantic.detach_session()
    hybrid.rwkv.clear_mac_context()
    new_snap = hybrid.memory_bus.export_session_state()
    return st, new_snap, final_128, tag_f, h_mean_cpu


def compute_online_write_back_step(
    hybrid: Any,
    tokenizer: Any,
    callback_item: Dict[str, Any],
    pre_carry_mem: Optional[Dict[str, Any]],
    write_gate: Optional[WriteSalienceFilter] = None,
    ledger: Optional[PersistentEpisodicLedger] = None,
    write_weight: float = 0.25,
    n_negatives: int = 63,
    disable_rosa_prob: float = 0.70,
    rng: Optional[random.Random] = None,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Сквозной Hindsight Write-Back шаг (B=1, ~0.4s, <6 ГБ VRAM):
      1) Перекодирует финальный 128-токенный чанк исходной задачи (src_ep) С ГРАДИЕНТОМ
         через RWKV (Early Dual-LoRA + DS-MSH) -> DirectWindowCompressor -> ColBERTKeyEncoder.
      2) Считает Hard-Negative InfoNCE против до 63 реальных чанков из живого PERSIST-архива M+.
      3) Считает Zero-S_l Write-to-Read (CE + 0.35 * L_ptr_aux) на callback-запросе и ответе,
         временно включая vcro_dropout=0.20 и отключая ROSA в 70% случаев.
      4) Опционально делает мягкий шаг WriteSalienceFilter (полезный чанк vs рутина).
    Накапливает градиенты через .backward() (step оптимизатора делается в основном цикле).
    """
    src_ep: Optional[CommittedEpisode] = callback_item.get("callback_src_ep")
    if src_ep is None or not src_ep.final_chunk_toks:
        return {}
    if rng is None:
        rng = random.Random()

    arch = hybrid.memory_bus.semantic.archive
    fifo = hybrid.memory_bus.semantic.fifo
    vcro = getattr(hybrid.memory_bus, "vcro", None)
    sym_mod = hybrid.memory_bus.symbolic
    ukb = hybrid.ukb
    p_dtype = hybrid.memory_probes.p_base.dtype

    # Токенизация callback-вопроса и эталонного короткого ответа
    v_lim = int(getattr(hybrid.rwkv, "vocab_size", 65536)) - 1
    p_ids = torch.tensor(tokenizer.encode(callback_item["prompt_text"], add_special_tokens=False), dtype=torch.long, device=device).clamp(0, v_lim)
    body_ids, tail_ids = split_prompt_body_and_tail(p_ids, tokenizer)
    ans_ids_l = tokenizer.encode(callback_item["sft_solution"], add_special_tokens=False)
    eos_id = max(0, min(v_lim, int(getattr(tokenizer, "eos_token_id", None) or 0)))
    ans_ids = torch.tensor(ans_ids_l + [eos_id], dtype=torch.long, device=device).clamp(0, v_lim)

    # Маска токенов exact_target в ответе для val_boost=4.0 и L_ptr_aux
    tgt_str = str(callback_item.get("exact_target", "")).strip()
    sft_str = str(callback_item.get("sft_solution", ""))
    seq_tg = torch.cat([tail_ids, ans_ids], dim=0)
    x_tg = seq_tg[:-1].unsqueeze(0)  # [1, L_tg]
    y_tg = torch.full_like(x_tg, -100)
    y_tg[0, len(tail_ids) - 1 :] = ans_ids
    v_tg = torch.zeros_like(x_tg, dtype=torch.bool)
    if tgt_str and tgt_str in sft_str:
        pos_c = sft_str.rfind(tgt_str)
        pre_t = tokenizer.encode(sft_str[:pos_c], add_special_tokens=False)
        tgt_t = tokenizer.encode(tgt_str, add_special_tokens=False)
        s_i = (len(tail_ids) - 1) + len(pre_t)
        e_i = min(int(x_tg.shape[1]), s_i + max(1, len(tgt_t)))
        if s_i < e_i:
            v_tg[0, s_i:e_i] = True

    hybrid.memory_bus.reset_session()
    hybrid.rwkv.clear_mac_context()
    arch._ensure_batch(1)

    # 1. Загружаем до 63 реальных негативов из живого PERSIST-архива pre_carry_mem
    neg_chunks_cpu: Optional[torch.Tensor] = None
    snap_arch = (pre_carry_mem or {}).get("archive_slot0")
    n_neg = 0
    if isinstance(snap_arch, dict) and int(snap_arch.get("n_items", 0)) > 0:
        n_sn = int(snap_arch["n_items"])
        al_sn = snap_arch["alive"][:n_sn].bool()
        tg_sn = snap_arch["tags"][:n_sn]
        cand_i = [
            i for i in range(n_sn)
            if bool(al_sn[i].item()) and int(tg_sn[i].item()) != src_ep.final_chunk_tag
        ]
        if cand_i:
            pick_i = rng.sample(cand_i, min(int(n_negatives), len(cand_i)))
            idx_t = torch.tensor(pick_i, dtype=torch.long)
            n_neg = len(pick_i)
            ch_sel = snap_arch["chunks"][idx_t]
            neg_chunks_cpu = ch_sel[:, : arch.n_content_slots, :].clone()

            a0 = arch._archives[0]
            a0.ensure_capacity(n_neg + 4)
            a0.chunks_contig[:n_neg].copy_(ch_sel)
            a0.keys_contig[:n_neg].copy_(snap_arch["keys"][idx_t].float())
            a0.alive_mask[:n_neg] = True
            a0.tags_contig[:n_neg].copy_(tg_sn[idx_t])
            a0.imp_contig[:n_neg].copy_(snap_arch["imp"][idx_t])
            a0.attn_ema_contig[:n_neg].copy_(snap_arch["attn_ema"][idx_t])
            if "write_redundancy" in snap_arch and snap_arch["write_redundancy"] is not None:
                a0.write_redundancy_contig[:n_neg].copy_(snap_arch["write_redundancy"][idx_t])
            a0.n_items = n_neg
            a0.rebuild_macro_index()

    # Загружаем дистракторные чанки в VCRO из журнала (кроме исходного)
    if vcro is not None and ledger is not None:
        vcro._ensure_batch(1)
        for other_ep in ledger.entries:
            if other_ep.task_num != src_ep.task_num:
                vcro._slots[0].append_chunk(other_ep.final_chunk_toks, chunk_tag=other_ep.final_chunk_tag)

    # Временно отключаем ROSA в 70% шагов и включаем мягкий vcro_dropout=0.20
    use_sym = (rng.random() >= float(disable_rosa_prob))
    prev_rosa, prev_eng = sym_mod.enable_rosa, sym_mod.enable_engram
    prev_vdrop = float(getattr(ukb, "vcro_dropout_prob", 0.0))
    sym_mod.enable_rosa = bool(prev_rosa and use_sym)
    sym_mod.enable_engram = bool(prev_eng and use_sym)
    ukb.vcro_dropout_prob = 0.20

    captured_q: List[torch.Tensor] = []
    qh_mod = getattr(ukb, "question_query_head", None)
    q_handle = None
    if qh_mod is not None:
        def _wb_q_hook(_m, _a, out):
            qt = out[0] if isinstance(out, tuple) else out
            if isinstance(qt, torch.Tensor):
                captured_q.append(qt)
        q_handle = qh_mod.register_forward_hook(_wb_q_hook)

    ph_mod = getattr(hybrid.rwkv, "pointer_head", None)
    metrics: Dict[str, float] = {}

    try:
        # 2. Перекодировка исходного чанка факта С ГРАДИЕНТОМ
        fact_cpu = torch.tensor([src_ep.final_chunk_toks], dtype=torch.int64, device="cpu")
        fact_gpu = fact_cpu.to(device=device, dtype=torch.long)
        st_w = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
        for s_t in st_w:
            s_t["att"]["att"] = s_t["att"]["att"].float()

        sym_hook = hybrid.memory_bus.apply_symbolic_step if use_sym else None
        hybrid.rwkv._collect_chunk_means = True
        hybrid.rwkv._capture_token_hiddens = True

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hybrid.rwkv._last_token_hiddens = None
            _, st_w, _, _, hid_w = hybrid.rwkv(
                idx=fact_gpu,
                states=st_w,
                return_layer_hiddens=True,
                symbolic_contour=sym_hook,
                compute_logits=False,
                tok_cpu=fact_cpu,
            )
            tok_h_w = getattr(hybrid.rwkv, "_last_token_hiddens", None)
            hybrid.rwkv._last_token_hiddens = None
            r_w = hybrid.memory_probes.forward_all_layers(
                torch.stack([s["att"]["att"] for s in st_w], dim=1).to(dtype=p_dtype),
                torch.stack(hid_w, dim=1).to(dtype=p_dtype),
            )
            enc_w, content_w = fifo.encode_slice(r_w, token_hiddens=tok_h_w)

            tgt_tag = max(src_ep.final_chunk_tag, n_neg + 100)
            arch.archive_chunk(enc_w[0], chunk_tag=tgt_tag, trace_score=2.0, slot_idx=0, keep_live_grad=True)
            if vcro is not None:
                vcro._slots[0].append_chunk(src_ep.final_chunk_toks, chunk_tag=tgt_tag)
            hybrid.memory_bus.chunk_counter = tgt_tag + 4

            # 3. Прогон callback-вопроса с ПОЛНЫМ ОБНУЛЕНИЕМ S_l (факт идёт строго через M+/VCRO)
            zero_st = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
            for s_t in zero_st:
                s_t["att"]["att"] = s_t["att"]["att"].float()
            hybrid.rwkv.clear_mac_context()

            b_gpu = body_ids.unsqueeze(0)
            b_cpu = b_gpu.detach().to("cpu", dtype=torch.int64)
            hybrid.rwkv._last_token_hiddens = None
            _, zero_st, _, _, hid_q = hybrid.rwkv(
                idx=b_gpu,
                states=zero_st,
                return_layer_hiddens=True,
                symbolic_contour=sym_hook,
                compute_logits=False,
                tok_cpu=b_cpu,
            )
            zero_st, _ = hybrid.forward_chunk_knowledge(
                current_states=zero_st,
                layer_hiddens=hid_q,
                disable_knowledge_bank=True,
                shuffle_bank=False,
                disable_memory_bus=False,
                query_tok_cpu=b_cpu,
                chunk_tok_cpu=b_cpu,
                skip_vcro_append=True,
                write_only=False,
            )

            # Прогон tail + ответа поверх свежеполученных MAC и PointerCopyHead
            if ph_mod is not None:
                ph_mod.start_traces()
            tg_cpu = x_tg.detach().to("cpu", dtype=torch.int64)
            lg_ans, _, _, _, _ = hybrid.rwkv(
                idx=x_tg,
                states=zero_st,
                return_layer_hiddens=False,
                symbolic_contour=sym_hook,
                compute_logits=True,
                tok_cpu=tg_cpu,
            )

        # 4. Лоссы: CE ответа + L_ptr_aux + Hard-Negative InfoNCE
        tl = F.cross_entropy(
            lg_ans.float().reshape(-1, lg_ans.size(-1)),
            y_tg.reshape(-1),
            reduction="none",
            ignore_index=-100,
        ).view_as(y_tg)
        m_ans = y_tg != -100
        w_ans = m_ans.float() + (m_ans & v_tg).float() * 3.0
        ce_wb = (tl * w_ans).sum() / w_ans.sum().clamp_min(1.0)

        ptr_aux = torch.zeros((), device=device, dtype=torch.float32)
        if ph_mod is not None:
            tr_wb = ph_mod.stop_and_pop_traces()
            if not callback_item.get("is_verify_callback", False):
                ptr_aux, _, _, _ = ph_mod.compute_aux_loss(tr_wb, [y_tg], [v_tg])

        nce_wb = torch.zeros((), device=device, dtype=torch.float32)
        r1_wb, r4_wb = 0.0, 0.0
        if neg_chunks_cpu is not None and neg_chunks_cpu.shape[0] >= 3 and len(captured_q) > 0:
            q_c = F.normalize(captured_q[-1][0].float(), dim=-1, eps=1e-6)  # [8, 256]
            k_dt = arch.key_encoder.out_proj.weight.dtype
            k_pos = F.normalize(arch.key_encoder(content_w.to(dtype=k_dt)).float(), dim=-1, eps=1e-6)  # [1, 16, 256]
            with torch.no_grad():
                k_neg = F.normalize(
                    arch.key_encoder(neg_chunks_cpu.to(device=device, dtype=k_dt)).float(), dim=-1, eps=1e-6
                )
            k_all = torch.cat([k_pos, k_neg], dim=0)  # [1 + N_neg, 16, 256]
            scale = arch.logit_scale.float().exp().clamp(2.0, 40.0)
            scores = torch.einsum("qd,nkd->nqk", q_c, k_all).max(dim=-1).values.mean(dim=-1) * scale
            nce_wb = F.cross_entropy(scores.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device))
            with torch.no_grad():
                top4 = torch.topk(scores, k=min(4, scores.numel())).indices.tolist()
                r1_wb = 100.0 if top4[0] == 0 else 0.0
                r4_wb = 100.0 if 0 in top4 else 0.0

        # 5. Опциональный мягкий шаг WriteSalienceFilter (редкий полезный чанк vs рутина)
        sal_loss = torch.zeros((), device=device, dtype=torch.float32)
        if write_gate is not None and src_ep.h_mean_cpu is not None and ledger is not None and len(ledger.entries) >= 4:
            neg_hs = [
                e.h_mean_cpu for e in ledger.entries
                if e.task_num != src_ep.task_num and e.h_mean_cpu is not None
            ]
            if neg_hs:
                pos_h = src_ep.h_mean_cpu.reshape(1, -1)
                pick_neg = rng.sample(neg_hs, min(3, len(neg_hs)))
                neg_h = torch.cat([h.reshape(1, -1) for h in pick_neg], dim=0)
                bh = torch.cat([pos_h, neg_h], dim=0).to(device=device, dtype=torch.float32)
                bsc = torch.zeros((bh.shape[0], 5), device=device, dtype=torch.float32)
                bsc[0, 1] = 0.65  # novelty
                bsc[1:, 2] = 0.92 # high sim / routine
                bsc[1:, 3] = math.log1p(5.0)
                btgt = torch.cat([torch.ones(1), torch.zeros(neg_h.shape[0])], dim=0).to(device=device)
                sal_loss, _ = WriteSalienceFilter.compute_asymmetric_loss(write_gate(bh, bsc), btgt, fn_weight=6.0)

        total_wb = (ce_wb + 0.35 * ptr_aux + 0.60 * nce_wb + 0.15 * sal_loss) * float(write_weight)
        if total_wb.requires_grad and torch.isfinite(total_wb):
            total_wb.backward()

        metrics = {
            "write_back/ce": float(ce_wb.detach().item()),
            "write_back/ptr_aux": float(ptr_aux.detach().item()),
            "write_back/infonce": float(nce_wb.detach().item()),
            "write_back/r1_pct": r1_wb,
            "write_back/r4_pct": r4_wb,
        }
    finally:
        if q_handle is not None:
            q_handle.remove()
        if ph_mod is not None:
            ph_mod.stop_and_pop_traces()
        sym_mod.enable_rosa = prev_rosa
        sym_mod.enable_engram = prev_eng
        ukb.vcro_dropout_prob = prev_vdrop
        hybrid.memory_bus.symbolic.engram.detach_session()
        hybrid.memory_bus.semantic.detach_session()
        hybrid.rwkv.clear_mac_context()

    return metrics