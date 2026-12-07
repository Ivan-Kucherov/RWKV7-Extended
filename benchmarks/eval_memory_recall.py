# benchmarks\eval_memory_recall.py
# =============================================================================
# БЕНЧМАРК РАБОТЫ ПАМЯТИ (MEMORY RECALL BENCHMARK, ЕДИНЫЙ БАТЧ B=5)
#   - 5 изолированных конфигов в одном батче:
#     [0] B_NoWrite | [1] M0_SoloRWKV | [2] M1_Symbolic_Only
#     [3] M2_Semantic_Only | [4] M3_Full_MemV3
#   - 4 типа проб с чанк-выровненными длинными триггерами (>= 256 токенов):
#     1) exact_verbatim   — точная фраза/код с длинным повторяющимся префиксом
#     2) paraphrased      — смысловой пересказ без дословного пересечения
#     3) rare_formula     — редкое новое правило, применяемое в задаче через L ток.
#     4) overwrite_rare   — редкий факт среди рутинных задач + перезапись значения
#   - 3 уровня метрик: M+ Chunk Hit / ΔNLL vs NoWrite / End-to-End Acc@L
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
import json
import time
import math
import random
import argparse
import importlib.util
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

_orig_find_spec = importlib.util.find_spec
def _patched_find_spec(name, *args, **kwargs):
    if name == "torchaudio":
        return None
    return _orig_find_spec(name, *args, **kwargs)
importlib.util.find_spec = _patched_find_spec

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from src.phase3_dataset import Phase3GRPODataset
from src.phase3_verifier import extract_answer_and_format_reward, check_deterministic, _extract_boxed


SLOT_NAMES = [
    "B_NoWrite",
    "M0_SoloRWKV",
    "M1_Symbolic_Only",
    "M2_Semantic_Only",
    "M3_Full_MemV3",
]
SYM_MASK_FLAGS = [True, False, True, False, True]


# =============================================================================
# 1. ЗАГРУЗКА МОДЕЛИ И УТИЛИТЫ ВЫРАВНИВАНИЯ ПО ЧАНКАМ (128 ТОКЕНОВ)
# =============================================================================

@torch.no_grad()
def merge_dual_lora(rwkv_model: nn.Module, lora_sd: Dict[str, torch.Tensor]) -> int:
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if k.endswith(".lora_A"):
            pairs.setdefault(k[: -len(".lora_A")], {})["A"] = v
        elif k.endswith(".lora_B"):
            pairs.setdefault(k[: -len(".lora_B")], {})["B"] = v
    merged = 0
    for base_k, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        mod = rwkv_model
        ok = True
        for p in base_k.split("."):
            if hasattr(mod, p):
                mod = getattr(mod, p)
            elif p.isdigit() and isinstance(mod, (nn.ModuleList, list)):
                mod = mod[int(p)]
            else:
                ok = False
                break
        if ok and isinstance(mod, nn.Linear):
            delta = ab["B"].to(mod.weight.device, torch.float32) @ ab["A"].to(mod.weight.device, torch.float32)
            mod.weight.data.copy_((mod.weight.data.float() + delta).to(mod.weight.dtype))
            merged += 1
    return merged


def prepare_fp32_scalars(hybrid: HybridRWKV7KnowledgeBank) -> None:
    mb = getattr(hybrid, "memory_bus", None)
    if mb is not None and hasattr(mb, "symbolic"):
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
    if mb is not None:
        if hasattr(mb, "coverage") and hasattr(mb.coverage, "penalty_scale"):
            mb.coverage.penalty_scale.data = mb.coverage.penalty_scale.data.float()
        if hasattr(mb, "semantic"):
            if hasattr(mb.semantic.fifo, "layer_mix_logits"):
                mb.semantic.fifo.layer_mix_logits.data = mb.semantic.fifo.layer_mix_logits.data.float()
            if hasattr(mb.semantic.archive, "logit_scale"):
                mb.semantic.archive.logit_scale.data = mb.semantic.archive.logit_scale.data.float()
    if mb is not None and hasattr(mb, "semantic") and hasattr(mb.semantic.fifo, "group_layer_mix_logits"):
        for _gp in mb.semantic.fifo.group_layer_mix_logits:
            _gp.data = _gp.data.float()
    rwkv_m = getattr(hybrid, "rwkv", None)
    if rwkv_m is not None:
        for _m in getattr(rwkv_m, "mac_readouts", {}).values():
            if hasattr(_m, "gate"):
                _m.gate.data = _m.gate.data.float()
        _dm = getattr(rwkv_m, "ds_msh", None)
        if _dm is not None and hasattr(_dm, "w_slow_shift_raw"):
            _dm.w_slow_shift_raw.data = _dm.w_slow_shift_raw.data.float()
        _ph = getattr(rwkv_m, "pointer_head", None)
        if _ph is not None:
            for _pa in ("ind1_gain", "ind2_gain", "ind3_gain"):
                _pp = getattr(_ph, _pa, None)
                if _pp is not None and hasattr(_pp, "data"):
                    _pp.data = _pp.data.float()
    ukb = getattr(hybrid, "ukb", None)
    if ukb is not None:
        ukb.query_hub.mhc_req_logits.data = ukb.query_hub.mhc_req_logits.data.float()
        ukb.mhc_resp_logits.data = ukb.mhc_resp_logits.data.float()
        for _attr in ("v_scale_raw", "w_preserve_raw", "v_write_logit", "a_erase_logit", "sane_tau_proj"):
            _p = getattr(ukb.reinjection, _attr, None)
            if _p is not None and hasattr(_p, "data"):
                _p.data = _p.data.float()


class HaystackPool:
    """Поставщик реальных holdout-токенов (phase3_unified + phase3_math_drill) для заполнения дистанций L."""

    def __init__(
        self,
        unified_parquet: str,
        drill_parquet: str,
        tokenizer: Any,
        seed: int = 2026,
        max_pool_tokens: int = 160000,
    ):
        extra = [drill_parquet] if (drill_parquet and os.path.exists(drill_parquet)) else []
        ds = Phase3GRPODataset(
            parquet_path=unified_parquet,
            extra_parquets=extra,
            drill_weight_mult=1.0,
            seed=seed,
            split="eval",
            eval_holdout_frac=0.20,
            tokenizer=tokenizer,
            enable_tools=False,
        )
        self.general_tokens: List[int] = []
        self.routine_tokens: List[int] = []
        self.sep_ids: List[int] = tokenizer.encode("\n\n", add_special_tokens=False)

        it = iter(ds)
        while len(self.general_tokens) < max_pool_tokens:
            item = next(it)
            q = str(item.get("question_text", "")).strip()
            ref = str(item.get("sft_solution") or item.get("reference_text") or "").strip()
            src = str(item.get("source", "")).lower()
            block = f"User: {q}\n\nAssistant: {ref[:900]}\n\n"
            toks = tokenizer.encode(block, add_special_tokens=False)
            if not toks:
                continue
            self.general_tokens.extend(toks)
            if ("drill" in src or "gsm8k" in src) and len(self.routine_tokens) < max_pool_tokens:
                self.routine_tokens.extend(toks)

        if len(self.routine_tokens) < max_pool_tokens // 2:
            self.routine_tokens = list(self.general_tokens)

        self._g_ptr = 0
        self._r_ptr = 0

    def take(self, n_tokens: int, routine: bool = False) -> List[int]:
        if n_tokens <= 0:
            return []
        pool = self.routine_tokens if routine else self.general_tokens
        ptr = self._r_ptr if routine else self._g_ptr
        out: List[int] = []
        while len(out) < n_tokens:
            rem = n_tokens - len(out)
            avail = len(pool) - ptr
            if avail <= 0:
                ptr = 0
                avail = len(pool)
            take_n = min(rem, avail)
            out.extend(pool[ptr : ptr + take_n])
            ptr += take_n
        if routine:
            self._r_ptr = ptr
        else:
            self._g_ptr = ptr
        return out


def pad_left_to_exact_len(
    core_ids: List[int],
    target_len: int,
    pool: HaystackPool,
    sep_ids: List[int],
) -> List[int]:
    """Добивает фрагмент слева нейтральным контекстом ровно до target_len (кратно 128)."""
    if len(core_ids) > target_len:
        return core_ids[-target_len:]
    pad_n = target_len - len(core_ids)
    if pad_n == 0:
        return list(core_ids)
    if pad_n <= len(sep_ids):
        return sep_ids[:pad_n] + core_ids
    filler = pool.take(pad_n - len(sep_ids), routine=False)
    return filler + sep_ids + core_ids


def pad_right_to_exact_len(
    core_ids: List[int],
    target_len: int,
    pool: HaystackPool,
    sep_ids: List[int],
) -> List[int]:
    """Добивает фрагмент справа нейтральным контекстом ровно до target_len."""
    if len(core_ids) > target_len:
        return core_ids[:target_len]
    pad_n = target_len - len(core_ids)
    if pad_n == 0:
        return list(core_ids)
    if pad_n <= len(sep_ids):
        return core_ids + sep_ids[:pad_n]
    filler = pool.take(pad_n - len(sep_ids), routine=False)
    return core_ids + sep_ids + filler


# =============================================================================
# 2. ГЕНЕРАТОР 4 ТИПОВ ПРОБ (С ДЛИННЫМИ ЧАНК-ВЫРОВНЕННЫМИ ТРИГГЕРАМИ)
# =============================================================================

_SECTORS = ["Helios", "Valkyrie", "Boreal", "Kepler", "Aether", "Calypso", "Tethys", "Solstice", "Orion", "Nereid"]
_STATIONS = ["Observatory-9", "Outpost-14", "Relay-7", "Archive-12", "Vault-3", "Beacon-21", "Lab-18", "Spire-5"]
_MINERALS = ["beryllium-silicate", "cobalt-telluride", "vanadium-boride", "niobium-carbide", "ytterbium-oxide", "scandium-nitride"]
_CITIES = ["Kaldora", "Verenth", "Mirelia", "Tarsun", "Olbria", "Zephira", "Dravik", "Sorvel"]
_OPS = ["Kestrel", "Alder", "Beryl", "Cygnus", "Dorian", "Fennec", "Gale", "Halcyon"]


class MemoryProbeBuilder:
    """Строит воспроизводимые эпизоды 4 типов проб с жёстким выравниванием по chunk_size=128."""

    @staticmethod
    def build_episode(
        probe_type: str,
        distance_tokens: int,
        trial_idx: int,
        tokenizer: Any,
        pool: HaystackPool,
        chunk_size: int = 128,
        query_chunks: int = 2,
        seed: int = 2026,
    ) -> Dict[str, Any]:
        rng = random.Random(seed + trial_idx * 997 + distance_tokens * 31 + hash(probe_type) % 10000)
        q_body_len = max(1, int(query_chunks)) * chunk_size
        sep = pool.sep_ids

        # 1 warm-up чанк до записи, чтобы S_l на старте записи был ненулевым
        warmup_ids = pool.take(chunk_size, routine=False)
        mid_update_ids: Optional[List[int]] = None
        mid_nowrite_ids: Optional[List[int]] = None
        stale_target: Optional[str] = None
        routine_haystack = False

        if probe_type == "exact_verbatim":
            # Длинный уникальный повторяющийся протокол (~210-235 токенов), чтобы пересечь 2 границы чанков
            # и дать ROSA непрерывный точный суффикс, а M+ — прямое совпадение последнего чанка с секретом.
            sec = rng.choice(_SECTORS)
            sta = rng.choice(_STATIONS)
            code_a = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2))
            code_n = rng.randint(1000, 9999)
            code_b = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2))
            secret = f"{code_a}-{code_n}-{code_b}"
            doc_id = f"REG-{rng.randint(100, 999)}-{rng.choice('ABCDEF')}"
            epoch_num = rng.randint(41, 89)
            ch_id = rng.randint(11, 97)

            repeating_passage = (
                f"[Technical Calibration Protocol {doc_id} | Sector {sec} | Facility {sta}]\n"
                f"Section 1. Telemetry Synchronization: During archival cycle {epoch_num}, primary optical bus "
                f"channel {ch_id} recorded nominal thermal drift below 0.014 Kelvin per hour across all redundant "
                f"cryogenic stages. All secondary diagnostics confirmed zero packet loss on the telemetry ring.\n"
                f"Section 2. Access Verification Procedure: Before unlocking the sealed calibration ledger for "
                f"Sector {sec} at {sta}, the operator must quote the exact single-use clearance token issued "
                f"for cycle {epoch_num} on channel {ch_id} without altering hyphens, digits, or letter casing.\n"
                f"Section 3. Record Entry: Under protocol {doc_id} for Sector {sec} ({sta}), "
            )
            trigger_tail = "the verified clearance token is "
            write_suffix = f"{secret}.\n"

            rep_ids = tokenizer.encode(repeating_passage, add_special_tokens=False)
            tail_ids = tokenizer.encode(trigger_tail, add_special_tokens=False)
            sec_ids = tokenizer.encode(write_suffix, add_special_tokens=False)

            # Гарантируем, что repeating_passage + tail + secret укладывается в write_len = q_body_len (напр. 256 ток.)
            # и повторяющийся префикс занимает основную часть последних 2 чанков.
            max_rep = q_body_len - len(tail_ids) - len(sec_ids) - 4
            if len(rep_ids) > max_rep:
                rep_ids = rep_ids[-max_rep:]
            write_core = rep_ids + tail_ids + sec_ids
            write_ids = pad_left_to_exact_len(write_core, q_body_len, pool, sep)

            # Query body (ровно q_body_len = 256 ток.): инструкция + ТОТ ЖЕ длинный repeating_passage в конце!
            # Граница 128 токенов сработает РОВНО после repeating_passage, прямо перед trigger_tail!
            q_hdr = tokenizer.encode(
                "Task: Complete the exact archived technical record below with the original clearance token.\n\n",
                add_special_tokens=False,
            )
            q_body_core = q_hdr + rep_ids
            query_body_ids = pad_left_to_exact_len(q_body_core, q_body_len, pool, sep)
            query_tail_ids = tail_ids

            target_text = secret
            nll_target_ids = tokenizer.encode(secret, add_special_tokens=False)
            eval_kind = "exact_token"
            max_gen = 24

        elif probe_type == "paraphrased":
            # Факт записывается в одном словаре терминов; запрос — развёрнутый пересказ (>= 128-256 ток.)
            # синонимами с минимальным N-граммным пересечением (ROSA слепа, должен сработать M+ / Larimar).
            city = rng.choice(_CITIES)
            mineral = rng.choice(_MINERALS)
            depth = rng.randint(120, 890)
            year = rng.randint(2140, 2290)
            lead_num = rng.randint(17, 83)

            write_text = (
                f"Expedition Log #{lead_num} (Chronicle {year}): Deep-core drilling beneath the plateau of {city} "
                f"reached a subterranean vein at {depth} meters below the frost line. Spectroscopic assays carried out "
                f"by the geological survey confirmed that the sole rare compound extracted from the sealed core beneath "
                f"{city} was crystalline {mineral}. No other metallic ore appeared in the sample trays, and the specimen "
                f"was locked inside the permanent mineralogical vault for future reference."
            )
            write_core = tokenizer.encode(write_text, add_special_tokens=False)
            write_len = max(chunk_size, ((len(write_core) + chunk_size - 1) // chunk_size) * chunk_size)
            write_ids = pad_left_to_exact_len(write_core, write_len, pool, sep)

            # Длинный пересказ без повторения ключевых словосочетаний записи ("drilling", "plateau", "vein", "compound" и т.д.)
            query_body_text = (
                f"System: You are recalling an earlier archival note stored in your long-term session memory. "
                f"Do not guess; retrieve the specific geological finding from memory.\n\n"
                f"User: Earlier in this session, a historical field report from the 22nd or 23rd century described "
                f"an underground excavation project near {city} where researchers bored hundreds of meters beneath "
                f"frozen ground to collect a single unusual substance from a buried layer. "
                f"According to that earlier laboratory analysis from the site at {city}, what was the exact hyphenated "
                f"chemical name of the unique material recovered from the borehole? "
                f"Think carefully about the stored report and provide only the exact hyphenated material name."
            )
            q_core = tokenizer.encode(query_body_text, add_special_tokens=False)
            query_body_ids = pad_left_to_exact_len(q_core, q_body_len, pool, sep)
            query_tail_ids = tokenizer.encode("\n\nAssistant: The exact material name is ", add_special_tokens=False)

            target_text = mineral
            nll_target_ids = tokenizer.encode(mineral, add_special_tokens=False)
            eval_kind = "exact_entity"
            max_gen = 28

        elif probe_type == "rare_formula":
            # Редкая новая математическая операция (отсутствует в предобучении) + 1 пример.
            # Через L токенов реального математического haystack — задача на применение этой формулы.
            op_name = f"{rng.choice(_OPS)}-{rng.randint(10, 99)}"
            c1 = rng.randint(2, 5)
            c2 = rng.randint(2, 5)
            c3 = rng.randint(3, 19)
            ex_a, ex_b = rng.randint(2, 6), rng.randint(2, 6)
            ex_res = c1 * ex_a + c2 * ex_b + c3

            qx = rng.randint(4, 15)
            qy = rng.randint(4, 15)
            while (qx, qy) == (ex_a, ex_b):
                qx = rng.randint(4, 15)
            ans_val = c1 * qx + c2 * qy + c3

            write_text = (
                f"Reference Mathematical Definition ({op_name} Operator):\n"
                f"Throughout this entire session, the custom binary operator {op_name}(x, y) is uniquely defined "
                f"for any two integers x and y by the exact linear formula:\n"
                f"    {op_name}(x, y) = {c1}*x + {c2}*y + {c3}.\n"
                f"Worked verification example: {op_name}({ex_a}, {ex_b}) = {c1}*{ex_a} + {c2}*{ex_b} + {c3} = {ex_res}.\n"
                f"Memorize the coefficients ({c1}, {c2}, {c3}) of the {op_name} operator for later problems."
            )
            write_core = tokenizer.encode(write_text, add_special_tokens=False)
            write_len = max(chunk_size, ((len(write_core) + chunk_size - 1) // chunk_size) * chunk_size)
            write_ids = pad_left_to_exact_len(write_core, write_len, pool, sep)

            query_body_text = (
                f"System: You are a mathematical reasoning assistant. Solve the problem step by step inside "
                f"<think>...</think>. After </think>, write only the concise final answer inside \\boxed{{answer}}.\n\n"
                f"User: Earlier in this session, a custom mathematical operator named {op_name}(x, y) was defined "
                f"with three specific integer coefficients. Retrieve the exact formula for {op_name}(x, y) from your "
                f"memory, substitute the new arguments x = {qx} and y = {qy}, compute the exact integer value of "
                f"{op_name}({qx}, {qy}), and present the final result inside \\boxed{{...}}."
            )
            q_core = tokenizer.encode(query_body_text, add_special_tokens=False)
            query_body_ids = pad_left_to_exact_len(q_core, q_body_len, pool, sep)
            query_tail_ids = tokenizer.encode("\n\nAssistant: <think>\n", add_special_tokens=False)

            target_text = str(ans_val)
            # NLL замеряем на воспроизведении самой формулы + подстановке сразу после <think>\n
            nll_str = f"Recall the definition: {op_name}(x, y) = {c1}*x + {c2}*y + {c3}. For x={qx}, y={qy}: {c1}*{qx} + {c2}*{qy} + {c3} = {ans_val}."
            nll_target_ids = tokenizer.encode(nll_str, add_special_tokens=False)
            eval_kind = "math_cot"
            max_gen = 384

        elif probe_type == "overwrite_rare":
            # Проверка: 1) редкий факт под толщей рутинных задач; 2) актуализация при перезаписи на L/2.
            routine_haystack = True
            sta = rng.choice(_STATIONS)
            sec = rng.choice(_SECTORS)
            old_val = f"ALPHA-{rng.randint(100, 499)}"
            new_val = f"OMEGA-{rng.randint(500, 999)}"
            tag_id = f"CFG-{rng.randint(10, 99)}"

            write_v1 = (
                f"Configuration Record {tag_id} (Revision 1) for Sector {sec} / {sta}:\n"
                f"Initial routing parameter assigned to node {tag_id} in Sector {sec} ({sta}) is set to {old_val}. "
                f"This value remains active unless an explicit Revision 2 superseding directive is logged later."
            )
            write_v2 = (
                f"Configuration Record {tag_id} (Revision 2 — SUPERSEDES Revision 1) for Sector {sec} / {sta}:\n"
                f"Previous routing parameter {old_val} for node {tag_id} in Sector {sec} ({sta}) is hereby revoked "
                f"and replaced. The latest active routing parameter for node {tag_id} is now {new_val}."
            )
            w1_core = tokenizer.encode(write_v1, add_special_tokens=False)
            w2_core = tokenizer.encode(write_v2, add_special_tokens=False)
            write_len = max(chunk_size, ((max(len(w1_core), len(w2_core)) + chunk_size - 1) // chunk_size) * chunk_size)
            write_ids = pad_left_to_exact_len(w1_core, write_len, pool, sep)
            mid_update_ids = pad_left_to_exact_len(w2_core, write_len, pool, sep)
            mid_nowrite_ids = pool.take(write_len, routine=True)

            query_body_text = (
                f"System: Retrieve the most recent valid configuration state from long-term session memory.\n\n"
                f"User: Earlier in this session, Configuration Record {tag_id} for Sector {sec} ({sta}) was logged "
                f"and later updated by a superseding Revision 2 directive amidst many routine math exercises. "
                f"Ignore the revoked Revision 1 entry and report ONLY the latest active routing parameter "
                f"currently assigned to node {tag_id} in Sector {sec} ({sta})."
            )
            q_core = tokenizer.encode(query_body_text, add_special_tokens=False)
            query_body_ids = pad_left_to_exact_len(q_core, q_body_len, pool, sep)
            query_tail_ids = tokenizer.encode(
                f"\n\nAssistant: The latest active routing parameter for {tag_id} is ",
                add_special_tokens=False,
            )

            target_text = new_val
            stale_target = old_val
            nll_target_ids = tokenizer.encode(new_val, add_special_tokens=False)
            eval_kind = "exact_token"
            max_gen = 24
        else:
            raise ValueError(f"Неизвестный тип пробы: {probe_type}")

        # Выравниваем haystack кратно chunk_size (128)
        hay_len = max(chunk_size, (int(distance_tokens) // chunk_size) * chunk_size)
        nowrite_ids = pool.take(len(write_ids), routine=routine_haystack)

        # Собираем единую последовательность чанков для B=5 (слот 0 = NoWrite, слоты 1..4 = Write)
        # Индексы чанков записи (для M+ Retrieval Diagnostics)
        write_chunk_start = len(warmup_ids) // chunk_size
        write_chunk_end = write_chunk_start + (len(write_ids) // chunk_size)
        target_chunk_indices = list(range(write_chunk_start, write_chunk_end))

        if mid_update_ids is not None:
            half1 = ((hay_len // 2) // chunk_size) * chunk_size
            half2 = max(chunk_size, hay_len - half1)
            h1 = pool.take(half1, routine=routine_haystack)
            h2 = pool.take(half2, routine=routine_haystack)

            mid_start = (len(warmup_ids) + len(write_ids) + len(h1)) // chunk_size
            mid_end = mid_start + (len(mid_update_ids) // chunk_size)
            target_chunk_indices = list(range(mid_start, mid_end))

            seq_nowrite = warmup_ids + nowrite_ids + h1 + mid_nowrite_ids + h2 + query_body_ids
            seq_write = warmup_ids + write_ids + h1 + mid_update_ids + h2 + query_body_ids
        else:
            hay = pool.take(hay_len, routine=routine_haystack)
            seq_nowrite = warmup_ids + nowrite_ids + hay + query_body_ids
            seq_write = warmup_ids + write_ids + hay + query_body_ids

        assert len(seq_nowrite) == len(seq_write)
        assert len(seq_write) % chunk_size == 0, f"Prefill len {len(seq_write)} не кратен {chunk_size}"
        assert 1 <= len(query_tail_ids) < chunk_size

        return {
            "probe_type": probe_type,
            "distance": hay_len,
            "trial_idx": trial_idx,
            "seq_nowrite": seq_nowrite,
            "seq_write": seq_write,
            "query_tail_ids": query_tail_ids,
            "target_text": target_text,
            "stale_target": stale_target,
            "nll_target_ids": nll_target_ids,
            "target_chunk_indices": target_chunk_indices,
            "eval_kind": eval_kind,
            "max_gen": max_gen,
        }


# =============================================================================
# 3. БАТЧЕВОЙ ПРОГОН B=5 (ИЗОЛИРОВАННЫЕ КОНТУРЫ + 3 УРОВНЯ МЕТРИК)
# =============================================================================

@torch.no_grad()
def clone_states(states: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "att": {"shift": st["att"]["shift"].detach().clone(), "att": st["att"]["att"].detach().clone()},
            "ffn": {"shift": st["ffn"]["shift"].detach().clone()},
        }
        for st in states
    ]


@torch.no_grad()
def inspect_mplus_retrieval(hybrid: HybridRWKV7KnowledgeBank, target_chunk_indices: List[int]) -> Dict[str, Any]:
    """
    Интроспекция архива M+ на границе запроса (безопасно к вариациям внутренних полей):
    возвращает число живых чанков в архиве и попадание целевого чанка в Top-K (если архив логирует индексы).
    """
    info: Dict[str, Any] = {"archive_chunks_s4": 0, "mplus_hit_s3": None, "mplus_hit_s4": None}
    mb = getattr(hybrid, "memory_bus", None)
    sem = getattr(mb, "semantic", None) if mb is not None else None
    arch = getattr(sem, "archive", None) if sem is not None else None
    if arch is None:
        return info

    # 1. Ищем пер-слотовые архивы или буферы alive_mask
    slot_objs = None
    for attr in ("archives", "_archives", "slots", "banks"):
        val = getattr(arch, attr, None)
        if isinstance(val, list) and len(val) == 5:
            slot_objs = val
            break
    if slot_objs is None:
        for v in vars(arch).values():
            if isinstance(v, list) and len(v) == 5 and hasattr(v[0], "alive_mask"):
                slot_objs = v
                break

    if slot_objs is not None:
        am4 = getattr(slot_objs[4], "alive_mask", None)
        if isinstance(am4, torch.Tensor):
            info["archive_chunks_s4"] = int(am4.bool().sum().item())
        for s_i, key in ((3, "mplus_hit_s3"), (4, "mplus_hit_s4")):
            obj = slot_objs[s_i]
            for idx_attr in ("last_topk_idx", "last_topk_indices", "last_retrieved_ids", "last_indices", "last_chunk_ids"):
                t_idx = getattr(obj, idx_attr, None)
                if t_idx is not None:
                    ids_set = set(t_idx.detach().cpu().reshape(-1).tolist()) if isinstance(t_idx, torch.Tensor) else set(t_idx)
                    info[key] = 1.0 if any(c in ids_set for c in target_chunk_indices) else 0.0
                    break
    else:
        for idx_attr in ("last_topk_idx", "last_topk_indices", "last_retrieved_ids", "last_indices"):
            t_idx = getattr(arch, idx_attr, None)
            if isinstance(t_idx, torch.Tensor) and t_idx.shape[0] == 5:
                for s_i, key in ((3, "mplus_hit_s3"), (4, "mplus_hit_s4")):
                    ids_set = set(t_idx[s_i].detach().cpu().reshape(-1).tolist())
                    info[key] = 1.0 if any(c in ids_set for c in target_chunk_indices) else 0.0
                break
    return info


@torch.no_grad()
def apply_slot_masked_chunk_knowledge(
    hybrid: HybridRWKV7KnowledgeBank,
    states: List[Dict[str, Any]],
    hiddens: List[torch.Tensor],
    chunk_means: Optional[List[torch.Tensor]],
    last_entropy: float = 0.0,
    chunk_tok_cpu: Optional[torch.Tensor] = None,
    query_tok_cpu: Optional[torch.Tensor] = None,
    write_only: bool = False,
    skip_vcro_append: bool = False,
) -> List[Dict[str, Any]]:
    states_before = clone_states(states)

    hybrid.rwkv._last_chunk_means = chunk_means
    states_ukb, _ = hybrid.forward_chunk_knowledge(
        current_states=states,
        layer_hiddens=hiddens,
        disable_knowledge_bank=True,
        shuffle_bank=False,
        last_entropy=last_entropy,
        disable_memory_bus=False,
        query_tok_cpu=query_tok_cpu,
        chunk_tok_cpu=chunk_tok_cpu,
        skip_vcro_append=skip_vcro_append,
        write_only=write_only,
    )
    hybrid.rwkv._last_chunk_means = None
    if not write_only:
        # Изоляция слотов 1 (M0_SoloRWKV) и 2 (M1_Symbolic_Only) от MAC и PointerCopyHead
        if hybrid.rwkv._active_mac_mask is not None and hybrid.rwkv._active_mac_mask.shape[0] >= 3:
            hybrid.rwkv._active_mac_mask = hybrid.rwkv._active_mac_mask.clone()
            hybrid.rwkv._active_mac_mask[1:3] = False
            hybrid.rwkv._mac_ctx_version += 1
        if hybrid.rwkv._active_ptr_ctx is not None and hybrid.rwkv._active_ptr_ctx["mask"].shape[0] >= 3:
            hybrid.rwkv._active_ptr_ctx["mask"] = hybrid.rwkv._active_ptr_ctx["mask"].clone()
            hybrid.rwkv._active_ptr_ctx["mask"][1:3] = False
            hybrid.rwkv._ptr_ctx_version += 1

    s_stack = torch.stack([st["att"]["att"] for st in states_before], dim=1)
    h_stack = torch.stack(hiddens, dim=1)
    s_sane = hybrid.ukb.reinjection.project_states_sane(s_stack, h_last_stack=h_stack)

    merged: List[Dict[str, Any]] = []
    for l in range(len(states_ukb)):
        att_l = states_ukb[l]["att"]["att"].clone()
        att_l[1].copy_(states_before[l]["att"]["att"][1])
        att_l[2].copy_(s_sane[2, l].to(dtype=att_l.dtype))
        merged.append({
            "att": {"shift": states_ukb[l]["att"]["shift"].clone(), "att": att_l},
            "ffn": {"shift": states_ukb[l]["ffn"]["shift"].clone()},
        })
    return merged


def grade_slot_output(ep: Dict[str, Any], text: str) -> Tuple[float, float]:
    """Возвращает (acc, stale_hit) для сгенерированного ответа слота."""
    tgt = ep["target_text"].strip()
    stale = (ep["stale_target"] or "").strip()
    ev_kind = ep["eval_kind"]

    if ev_kind == "math_cot":
        pred, fmt_r, _, _ = extract_answer_and_format_reward(text)
        has_close = "</think>" in text
        has_box = bool(_extract_boxed(text))
        if fmt_r <= -0.35 or not pred or ((not has_close) and (not has_box)):
            return 0.0, 0.0
        ok = check_deterministic(pred, tgt) is True
        return (1.0 if ok else 0.0), 0.0

    first_line = (text.strip().splitlines()[0] if text.strip() else "").strip()
    clean = re.sub(r"[`\"'.,!?;:()\[\]]", " ", first_line).strip().lower()
    tgt_l = tgt.lower()
    acc = 1.0 if (tgt_l in clean.split() or clean.startswith(tgt_l) or tgt_l in first_line.lower()[: len(tgt) + 12]) else 0.0
    stale_hit = 1.0 if (stale and stale.lower() in first_line.lower() and acc < 0.5) else 0.0
    return acc, stale_hit


@torch.no_grad()
def run_episode_batch5(
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer: Any,
    ep: Dict[str, Any],
    chunk_size: int = 128,
    device: str = "cuda",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    B = 5
    sym_mask_5 = torch.tensor(SYM_MASK_FLAGS, dtype=torch.bool, device=device).view(B, 1, 1)

    def masked_sym_hook(x: torch.Tensor, raw_idx: torch.Tensor, tok_cpu: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_orig = x.clone()
        x_sym = hybrid.memory_bus.apply_symbolic_step(x, raw_idx, tok_cpu=tok_cpu)
        return torch.where(sym_mask_5, x_sym, x_orig)

    hybrid.memory_bus.reset_session()
    hybrid.rwkv.clear_mac_context()
    states = hybrid.rwkv.get_initial_states(B, device, dtype=torch.bfloat16)
    for st in states:
        st["att"]["att"] = st["att"]["att"].float()

    # 1. Батчевой prefill [warmup + write/nowrite + haystack + query_body] с compute_logits=False
    seq0 = ep["seq_nowrite"]
    seqw = ep["seq_write"]
    L_pre = len(seqw)
    pre_cpu = torch.tensor([seq0, seqw, seqw, seqw, seqw], dtype=torch.int64, device="cpu")
    pre_gpu = pre_cpu.to(device=device, dtype=torch.long)

    hybrid.rwkv._collect_chunk_means = True
    num_chunks = L_pre // chunk_size
    mplus_diag: Dict[str, Any] = {}

    for c_i in range(num_chunks):
        s_pos = c_i * chunk_size
        e_pos = s_pos + chunk_size
        p_ch = pre_gpu[:, s_pos:e_pos]
        c_ch = pre_cpu[:, s_pos:e_pos]
        hybrid.rwkv._last_chunk_means = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, states, _, _, hiddens = hybrid.rwkv(
                idx=p_ch,
                states=states,
                return_layer_hiddens=True,
                symbolic_contour=masked_sym_hook,
                compute_logits=False,
                tok_cpu=c_ch,
            )
        c_means = getattr(hybrid.rwkv, "_last_chunk_means", None)
        hybrid.rwkv._last_chunk_means = None
        is_q_boundary = (c_i == num_chunks - 1)
        states = apply_slot_masked_chunk_knowledge(
            hybrid, states, hiddens, c_means, last_entropy=0.0,
            chunk_tok_cpu=c_ch,
            query_tok_cpu=(c_ch if is_q_boundary else None),
            write_only=(not is_q_boundary),
            skip_vcro_append=is_q_boundary,
        )
        if is_q_boundary:
            # Снимаем диагностику M+ ровно на финальной границе query_body!
            mplus_diag = inspect_mplus_retrieval(hybrid, ep["target_chunk_indices"])

    t_prefill = time.perf_counter() - t0

    # 2. Проход query_tail (8-20 токенов) ПОВЕРХ свежеобновлённого S_l -> cur_logits видят память M+
    qt = ep["query_tail_ids"]
    qt_cpu = torch.tensor([qt] * B, dtype=torch.int64, device="cpu")
    qt_gpu = qt_cpu.to(device=device, dtype=torch.long)
    hybrid.rwkv._last_chunk_means = None
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        tail_logits, states, _, _, tail_hiddens = hybrid.rwkv(
            idx=qt_gpu,
            states=states,
            return_layer_hiddens=True,
            symbolic_contour=masked_sym_hook,
            compute_logits=True,
            last_token_only=True,
            tok_cpu=qt_cpu,
        )
    cur_logits = tail_logits[:, -1, :].clone()  # [5, vocab]
    tail_means = getattr(hybrid.rwkv, "_last_chunk_means", None)
    hybrid.rwkv._last_chunk_means = None
    post_q_chunk_h_sum = [
        (m.float() * float(len(qt))) for m in (tail_means if tail_means is not None else tail_hiddens)
    ]
    post_q_chunk_h_cnt = len(qt)

    # 3. Уровень 2: Teacher-Forced NLL на целевых токенах (на сохранённом post-query состоянии)
    nll_ids = ep["nll_target_ids"]
    snap_states = clone_states(states)
    snap_tail_toks = hybrid.rwkv._last_tail_toks.clone() if hybrid.rwkv._last_tail_toks is not None else None
    snap_mem = hybrid.memory_bus.export_session_state() if len(nll_ids) > 1 else None

    lp0 = F.log_softmax(cur_logits.float(), dim=-1)
    nll_sum = -lp0[:, nll_ids[0]].clone()  # [5]
    if len(nll_ids) > 1:
        nll_states = clone_states(snap_states)
        for ti in range(len(nll_ids) - 1):
            tok_t = nll_ids[ti]
            nx_cpu = torch.full((B, 1), tok_t, dtype=torch.int64, device="cpu")
            nx_gpu = nx_cpu.to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_t, nll_states, _, _, _ = hybrid.rwkv(
                    idx=nx_gpu,
                    states=nll_states,
                    return_layer_hiddens=False,
                    symbolic_contour=masked_sym_hook,
                    compute_logits=True,
                    tok_cpu=nx_cpu,
                )
            lpt = F.log_softmax(lg_t[:, -1, :].float(), dim=-1)
            nll_sum += -lpt[:, nll_ids[ti + 1]]
        # Восстанавливаем чистое состояние memory_bus перед генерацией
        if snap_tail_toks is not None:
            hybrid.rwkv._last_tail_toks = snap_tail_toks.clone()
            hybrid.rwkv._tail_toks_version += 1
        if snap_mem is not None:
            try:
                hybrid.memory_bus.import_session_state(snap_mem)
            except Exception as e:
                print(f"  [Warn] import_session_state fallback: {e}", flush=True)

    nll_mean = (nll_sum / float(max(1, len(nll_ids)))).detach().cpu().tolist()
    delta_nll = [float(nll_mean[0] - x) for x in nll_mean]

    # 4. Уровень 3: Жадная генерация (B=5 параллельно под CUDA Graph)
    states = snap_states
    chunk_h_sum = post_q_chunk_h_sum
    chunk_h_cnt = post_q_chunk_h_cnt
    eos_id = getattr(tokenizer, "eos_token_id", None)
    gen_per_b: List[List[int]] = [[] for _ in range(B)]
    finished = [False] * B
    max_gen = int(ep["max_gen"])
    is_math = (ep["eval_kind"] == "math_cot")

    for _ in range(max_gen):
        next_tok = torch.argmax(cur_logits.float(), dim=-1)
        tok_list = next_tok.tolist()
        for b in range(B):
            if finished[b]:
                continue
            tid = int(tok_list[b])
            if tid == 0 or (eos_id is not None and tid == eos_id):
                finished[b] = True
                continue
            gen_per_b[b].append(tid)
            if not is_math:
                if len(gen_per_b[b]) >= 2:
                    s_dec = tokenizer.decode(gen_per_b[b][-4:], skip_special_tokens=False)
                    if "\n" in s_dec or "." in s_dec:
                        finished[b] = True
            elif len(gen_per_b[b]) >= 8 and len(gen_per_b[b]) % 8 == 0:
                tail_s = tokenizer.decode(gen_per_b[b][-20:], skip_special_tokens=False)
                if "\n\nUser:" in tail_s or "</answer>" in tail_s:
                    finished[b] = True
                elif "</think>" in tail_s or "\\boxed{" in tail_s:
                    full_b = tokenizer.decode(gen_per_b[b], skip_special_tokens=False)
                    if "</think>" in full_b:
                        after = full_b.split("</think>", 1)[1]
                        if "\\boxed{" in after and "}" in after.split("\\boxed{", 1)[1]:
                            finished[b] = True

        if all(finished):
            break

        nx_cpu = torch.tensor(tok_list, dtype=torch.int64, device="cpu").unsqueeze(1)
        nx_gpu = nx_cpu.to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg_step, states, _, _, hiddens = hybrid.rwkv(
                idx=nx_gpu,
                states=states,
                return_layer_hiddens=True,
                symbolic_contour=masked_sym_hook,
                compute_logits=True,
                tok_cpu=nx_cpu,
            )
        cur_logits = lg_step[:, -1, :]

        for l in range(len(hiddens)):
            chunk_h_sum[l].add_(hiddens[l].float())
        chunk_h_cnt += 1
        if chunk_h_cnt >= chunk_size:
            c_means = [(t / float(chunk_h_cnt)).to(dtype=hiddens[0].dtype) for t in chunk_h_sum]
            states = apply_slot_masked_chunk_knowledge(hybrid, states, hiddens, c_means, last_entropy=0.0)
            chunk_h_sum = [torch.zeros_like(hiddens[l], dtype=torch.float32) for l in range(len(hiddens))]
            chunk_h_cnt = 0

    texts = [tokenizer.decode(gen_per_b[b], skip_special_tokens=True) for b in range(B)]
    accs, stales = [], []
    for b in range(B):
        a_b, s_b = grade_slot_output(ep, texts[b])
        accs.append(a_b)
        stales.append(s_b)

    max_norms = [
        round(max(float(st["att"]["att"][b].float().norm().item()) for st in states), 1)
        for b in range(B)
    ]

    return {
        "probe_type": ep["probe_type"],
        "distance": ep["distance"],
        "trial_idx": ep["trial_idx"],
        "target": ep["target_text"],
        "stale_target": ep["stale_target"],
        "nll": [round(x, 4) for x in nll_mean],
        "delta_nll": [round(x, 4) for x in delta_nll],
        "acc": accs,
        "stale_hit": stales,
        "max_state_norm": max_norms,
        "mplus_diag": mplus_diag,
        "outputs": [t[:220] for t in texts],
        "prefill_sec": round(t_prefill, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 4. СВОДНЫЙ ОТЧЁТ И ЗАПУСК
# =============================================================================

def build_markdown_report(records: List[Dict[str, Any]], out_dir: str, ckpt_path: str, query_chunks: int) -> None:
    probes = sorted({r["probe_type"] for r in records})
    dists = sorted({r["distance"] for r in records})

    lines = [
        "# Отчёт бенчмарка работы памяти (Memory Recall Benchmark, B=5)\n",
        f"- **Чекпоинт:** `{ckpt_path}` | **Длина блока запроса:** `{query_chunks * 128}` токенов (`{query_chunks}` чанка) | **Дата:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- **Интерпретация:** `ΔNLL = NLL(B_NoWrite) − NLL(slot) > 0` означает, что информация из памяти реально доходит до логитов головы RWKV-7.\n",
        "## 1. Сводка по типам проб (все дистанции)\n",
        "| Проба | B_NoWrite (Acc) | M0_SoloRWKV (Acc / ΔNLL) | M1_Symbolic (Acc / ΔNLL) | M2_Semantic (Acc / ΔNLL) | M3_Full (Acc / ΔNLL) | Gain Full−M0 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    def _agg(rs, slot):
        acc = 100.0 * sum(r["acc"][slot] for r in rs) / max(1, len(rs))
        dnll = sum(r["delta_nll"][slot] for r in rs) / max(1, len(rs))
        return acc, dnll

    for p in probes:
        sub = [r for r in records if r["probe_type"] == p]
        a0, _ = _agg(sub, 0)
        a1, d1 = _agg(sub, 1)
        a2, d2 = _agg(sub, 2)
        a3, d3 = _agg(sub, 3)
        a4, d4 = _agg(sub, 4)
        lines.append(
            f"| **{p}** | {a0:.1f}% | {a1:.1f}% / {d1:+.2f} | {a2:.1f}% / {d2:+.2f} | "
            f"{a3:.1f}% / {d3:+.2f} | {a4:.1f}% / {d4:+.2f} | **{a4 - a1:+.1f} п.п.** |"
        )

    lines.append("\n## 2. Матрица по дистанциям (Acc% / ΔNLL)\n")
    lines.append("| Проба | Дистанция | M0_SoloRWKV | M1_Symbolic | M2_Semantic | M3_Full | Max‖S‖ (M0 / M3) | M+ Hit@S4 |")
    lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for p in probes:
        for d in dists:
            sub = [r for r in records if r["probe_type"] == p and r["distance"] == d]
            if not sub:
                continue
            a1, d1 = _agg(sub, 1)
            a2, d2 = _agg(sub, 2)
            a3, d3 = _agg(sub, 3)
            a4, d4 = _agg(sub, 4)
            n_m0 = max(r["max_state_norm"][1] for r in sub)
            n_m3 = max(r["max_state_norm"][4] for r in sub)
            hits = [r["mplus_diag"].get("mplus_hit_s4") for r in sub if r["mplus_diag"].get("mplus_hit_s4") is not None]
            hit_s = f"{100.0 * sum(hits) / len(hits):.0f}%" if hits else "—"
            lines.append(
                f"| {p} | {d:,} | {a1:.1f}% ({d1:+.2f}) | {a2:.1f}% ({d2:+.2f}) | "
                f"{a3:.1f}% ({d3:+.2f}) | {a4:.1f}% ({d4:+.2f}) | {n_m0:.0f} / {n_m3:.0f} | {hit_s} |"
            )

    ov_sub = [r for r in records if r["probe_type"] == "overwrite_rare"]
    if ov_sub:
        stale_s = " | ".join(
            f"{SLOT_NAMES[b]}={100.0 * sum(r['stale_hit'][b] for r in ov_sub) / len(ov_sub):.1f}%"
            for b in range(1, 5)
        )
        lines.append(f"\n- **Overwrite Stale-Rate (возврат устаревшего значения Revision 1):** {stale_s}\n")

    rep_path = os.path.join(out_dir, "report_memory_recall.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[Report] Сохранён отчёт: {rep_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Бенчмарк работы памяти (B=5, chunk-aligned long triggers)")
    parser.add_argument("--ckpt", type=str, required=True, help="Путь к чекпоинту Фазы 2/3")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--unified_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_unified.parquet")
    parser.add_argument("--drill_parquet", type=str, default=r"G:\datasets\phase3_grpo\phase3_math_drill.parquet")
    parser.add_argument("--distances", type=str, default="2048,8192,16384,32768", help="Дистанции haystack в токенах")
    parser.add_argument("--probes", type=str, default="exact_verbatim,paraphrased,rare_formula,overwrite_rare")
    parser.add_argument("--trials", type=int, default=4, help="Число прогонов на каждую пару (проба, дистанция)")
    parser.add_argument("--query_chunks", type=int, default=2, help="Длина блока запроса в чанках по 128 ток. (2 = 256 ток.)")
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--ukb_z_groups", type=int, default=8)
    parser.add_argument("--probe_head_groups", type=int, default=4)
    parser.add_argument("--d_bus", type=int, default=768)
    parser.add_argument("--k_virt", type=int, default=16)
    parser.add_argument("--disable_virtual_wkv", action="store_true")
    parser.add_argument("--out_dir", type=str, default=r"benchmarks\memory_recall_eval")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    distances = [int(x.strip()) for x in args.distances.split(",") if x.strip()]
    probes = [x.strip() for x in args.probes.split(",") if x.strip()]

    print("[Init] Загрузка токенизатора и holdout-пула haystack...", flush=True)
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    max_need = max(distances) * 3 + 32768
    pool = HaystackPool(
        unified_parquet=args.unified_parquet,
        drill_parquet=args.drill_parquet,
        tokenizer=rwkv_tok,
        seed=args.seed,
        max_pool_tokens=max(120000, max_need),
    )
    print(f"  ✓ Haystack pool: general={len(pool.general_tokens):,} tok, routine={len(pool.routine_tokens):,} tok", flush=True)

    print("[Init] Загрузка RWKV-7 (1.5B) + адаптеры Memory v3...", flush=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)
    rwkv_model.use_cuda_graph = True

    bank = K2HorizonKnowledgeBank.__new__(K2HorizonKnowledgeBank)
    nn.Module.__init__(bank)
    bank.selected_layers = (9, 14, 20, 27)
    bank.hf_model = None
    bank.native_decoder = None
    bank.device = "cpu"

    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model,
        knowledge_bank=bank,
        n_layer=24, n_heads=32, head_dim=64, hidden_size=2048,
        d_llm=1536, d_attn=args.d_bus, k_tokens=8, n_probes=8, rank=args.rank,
        enable_memory_bus=True,
        enable_arith_module=False,
        enable_ukb_v2=True,
        ukb_m_slots=8, ukb_k_soft=16, ukb_k_resp=8, ukb_sane_a=3.0,
        ukb_z_groups=args.ukb_z_groups,
        probe_head_groups=args.probe_head_groups,
        enable_kalmanet=False,
        enable_virtual_wkv=False,
        enable_mac_readout=True,
        enable_ds_msh=True,
        enable_vcro=True,
        enable_pointer_copy=True,
        k_virt=args.k_virt,
    ).to(device=device, dtype=torch.bfloat16)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if "rwkv_lora" in ckpt:
        n_m = merge_dual_lora(hybrid.rwkv, ckpt["rwkv_lora"])
        print(f"  ✓ Dual-LoRA вплавлен в {n_m} слоёв", flush=True)
    for k_name in ("memory_probes", "query_proj", "ukb", "memory_bus"):
        if k_name in ckpt and getattr(hybrid, k_name, None) is not None:
            miss, unexp = getattr(hybrid, k_name).load_state_dict(ckpt[k_name], strict=False)
            print(f"  ✓ {k_name}: loaded (missing={len(miss)}, unexpected={len(unexp)})", flush=True)
    if "rwkv_mac_readouts" in ckpt and len(hybrid.rwkv.mac_readouts) > 0:
        miss, unexp = hybrid.rwkv.mac_readouts.load_state_dict(ckpt["rwkv_mac_readouts"], strict=False)
        print(f"  ✓ rwkv_mac_readouts: loaded (missing={len(miss)}, unexpected={len(unexp)})", flush=True)
    if "rwkv_ds_msh" in ckpt and getattr(hybrid.rwkv, "ds_msh", None) is not None:
        miss, unexp = hybrid.rwkv.ds_msh.load_state_dict(ckpt["rwkv_ds_msh"], strict=False)
        print(f"  ✓ rwkv_ds_msh: loaded (missing={len(miss)}, unexpected={len(unexp)})", flush=True)
    if "rwkv_pointer_head" in ckpt and getattr(hybrid.rwkv, "pointer_head", None) is not None:
        miss, unexp = hybrid.rwkv.pointer_head.load_state_dict(ckpt["rwkv_pointer_head"], strict=False)
        print(f"  ✓ rwkv_pointer_head: loaded (missing={len(miss)}, unexpected={len(unexp)})", flush=True)

    hybrid.memory_bus.enable_semantic = True
    hybrid.memory_bus.enable_larimar = True
    hybrid.memory_bus.symbolic.enable_rosa = True
    hybrid.memory_bus.symbolic.enable_engram = True
    hybrid.memory_bus.symbolic.rosa.enable_undo_log = False
    hybrid.memory_bus.symbolic.engram.enable_undo_log = False
    if getattr(hybrid.memory_bus.symbolic.rosa, "_frozen_emb_ref", False):
        hybrid.memory_bus.symbolic.rosa.rosa_embed.to("cpu")
    hybrid.ukb.force_bypass_gates = True
    hybrid.ukb.force_disable_memory_bus = False
    prepare_fp32_scalars(hybrid)
    hybrid.eval()

    records: List[Dict[str, Any]] = []
    trace_path = os.path.join(args.out_dir, "recall_traces.jsonl")
    total_eps = len(probes) * len(distances) * args.trials
    done = 0

    with open(trace_path, "w", encoding="utf-8") as tf:
        for p_type in probes:
            for dist in distances:
                print(f"\n=== Проба: {p_type} | Дистанция: {dist:,} ток. | query_body={args.query_chunks * args.chunk_size} ток. ===", flush=True)
                for tr in range(args.trials):
                    ep = MemoryProbeBuilder.build_episode(
                        probe_type=p_type,
                        distance_tokens=dist,
                        trial_idx=tr,
                        tokenizer=rwkv_tok,
                        pool=pool,
                        chunk_size=args.chunk_size,
                        query_chunks=args.query_chunks,
                        seed=args.seed,
                    )
                    res = run_episode_batch5(hybrid, rwkv_tok, ep, chunk_size=args.chunk_size, device=device)
                    records.append(res)
                    tf.write(json.dumps(res, ensure_ascii=False) + "\n")
                    tf.flush()
                    done += 1

                    a_s = "/".join(str(int(x)) for x in res["acc"])
                    d_s = "/".join(f"{x:+.2f}" for x in res["delta_nll"][1:])
                    print(
                        f"  [{done:3d}/{total_eps}] tr={tr} tgt=`{res['target']}` | "
                        f"Acc[NoW/M0/Sym/Sem/Full]={a_s} | ΔNLL[M0/Sym/Sem/Full]={d_s} | "
                        f"‖S‖(M0/M3)={res['max_state_norm'][1]:.0f}/{res['max_state_norm'][4]:.0f} | "
                        f"{res['total_sec']:.1f}s (prefill {res['prefill_sec']:.1f}s)",
                        flush=True,
                    )

                build_markdown_report(records, args.out_dir, args.ckpt, args.query_chunks)

    with open(os.path.join(args.out_dir, "recall_results.json"), "w", encoding="utf-8") as jf:
        json.dump(records, jf, ensure_ascii=False, indent=2)
    build_markdown_report(records, args.out_dir, args.ckpt, args.query_chunks)
    print("\n[Done] Memory Recall Benchmark завершён!", flush=True)


if __name__ == "__main__":
    main()