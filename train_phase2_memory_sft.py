# train_phase2_memory_sft.py
# =============================================================================
# ФАЗА 2.5: MEMORY SFT (АМОРТИЗИРОВАННЫЙ ДЛИННЫЙ ПРЕФИЛЛ + M+ InfoNCE + CE)
#   - 1 длинный префилл (8k-32k, no_grad, compute_logits=False) -> 20 запросов
#   - Точная 128-токенная граница в конце вопроса: M+ инжектирует факт в S_l
#     строго ДО генерации ответа; ROSA/Engram видят весь префилл потокенно
#   - Лосс: L_CE (ответы по памяти + 15% чистой математики) + λ * L_InfoNCE(M+)
#   - Полная совместимость чекпоинтов с train_phase3.py и eval_memory_recall.py
# =============================================================================
import os

os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

import json
import math
import time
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

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer
from tqdm import tqdm

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, load_rwkv7_from_safetensors
from src.memory.write_trainer import WriteSalienceFilter, WriteTrainingEngine
from train_phase3 import (
    inject_dual_lora_into_rwkv,
    detect_dual_lora_ranks,
    get_dual_lora_state_dict,
    load_dual_lora_state_dict,
    migrate_ukb_v2_checkpoint_weights,
    ensure_phase3_fp32_scalars,
)

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False


# =============================================================================
# 1. ХУК КОНТРАСТИВНОГО ОБУЧЕНИЯ РЕТРИВЕРА M+ (InfoNCE + RECALL@1 / RECALL@4)
# =============================================================================

class MPlusContrastiveHook:
    """
    Перехватывает входы key_mlp (4 группы слоёв [1, 4, 512] на чанк) при архивации
    и выходы query_mlp ([B_q, 4, 128]) на границе вопроса. Считает InfoNCE и честные
    Recall@1 / Recall@4 строго по мульти-векторному MaxSim (4 ключа x 4 запроса).
    """

    def __init__(self, hybrid: HybridRWKV7KnowledgeBank):
        self.archive = getattr(getattr(getattr(hybrid, "memory_bus", None), "semantic", None), "archive", None)
        self.key_mod = self._find_submod(self.archive, ("key_encoder", "key_mlp", "k_proj", "key_proj"))
        self.compressor = getattr(getattr(getattr(getattr(hybrid, "memory_bus", None), "semantic", None), "fifo", None), "token_compressor", None)
        self.use_pooled_grad = (self.compressor is not None) and hasattr(self.compressor, "forward_from_pooled")
        ukb_qh = getattr(getattr(hybrid, "ukb", None), "question_query_head", None)
        self.query_mod = ukb_qh if isinstance(ukb_qh, nn.Module) else self._find_submod(
            self.archive, ("query_encoder", "query_mlp", "q_proj", "query_proj")
        )
        self.enabled = (self.archive is not None) and (self.key_mod is not None) and (self.query_mod is not None)

        self._handle_k = None
        self._handle_q = None
        self.prefill_key_inputs: List[torch.Tensor] = []  # каждый элемент: [1, G_k=4, 512] на CPU
        self._cur_chunk_k_calls: List[torch.Tensor] = []
        self._seen_k_shapes: List[Tuple[int, ...]] = []
        self.captured_q_outs: List[torch.Tensor] = []
        self.last_pos_sim: Optional[float] = None
        self.last_neg_max_sim: Optional[float] = None
        self.last_per_sample_recall: Dict[int, Tuple[float, float]] = {}
        self._warned_once = False
        self._logged_diag_once = False

    @staticmethod
    def _find_submod(obj: Any, names: Tuple[str, ...]) -> Optional[nn.Module]:
        if obj is None:
            return None
        for n in names:
            mod = getattr(obj, n, None)
            if isinstance(mod, nn.Module):
                return mod
        return None

    def start_prefill_capture(self) -> None:
        self.prefill_key_inputs = []
        self._cur_chunk_k_calls = []
        self._seen_k_shapes = []
        if not self.enabled:
            return

        if self.use_pooled_grad:
            def _c_hook(mod, _args, _out):
                lp = getattr(mod, "last_pooled_in", None)
                if lp is None or not isinstance(lp, torch.Tensor):
                    return
                x = lp.detach().to("cpu", dtype=torch.bfloat16, copy=True)
                sh = tuple(x.shape)
                if sh not in self._seen_k_shapes and len(self._seen_k_shapes) < 8:
                    self._seen_k_shapes.append(sh)
                self._cur_chunk_k_calls.append(x)
            self._handle_k = self.compressor.register_forward_hook(_c_hook)
        else:
            def _k_hook(_mod, args, _out):
                if not args or not isinstance(args[0], torch.Tensor):
                    return
                x = args[0].detach().to("cpu", copy=True)
                sh = tuple(x.shape)
                if sh not in self._seen_k_shapes and len(self._seen_k_shapes) < 8:
                    self._seen_k_shapes.append(sh)
                self._cur_chunk_k_calls.append(x)
            self._handle_k = self.key_mod.register_forward_hook(_k_hook)

    def begin_chunk(self, _chunk_idx: int) -> None:
        self._cur_chunk_k_calls = []

    def end_chunk(self, _chunk_idx: int) -> None:
        if not self._cur_chunk_k_calls:
            return
        chosen = None
        for x in self._cur_chunk_k_calls:
            if x.ndim == 3 and x.shape[0] == 1:
                chosen = x
                break
        if chosen is None:
            for x in self._cur_chunk_k_calls:
                if x.ndim == 2 and x.shape[0] == 1:
                    chosen = x.unsqueeze(1)
                    break
        if chosen is not None:
            self.prefill_key_inputs.append(chosen.contiguous())
        self._cur_chunk_k_calls = []

    def stop_prefill_capture(self) -> int:
        if self._handle_k is not None:
            self._handle_k.remove()
            self._handle_k = None
        self._cur_chunk_k_calls = []
        return len(self.prefill_key_inputs)

    def start_query_capture(self) -> None:
        self.captured_q_outs = []
        if not self.enabled:
            return

        def _q_hook(_mod, _args, out):
            qt = out[0] if isinstance(out, tuple) else out
            if isinstance(qt, torch.Tensor):
                self.captured_q_outs.append(qt)

        self._handle_q = self.query_mod.register_forward_hook(_q_hook)

    def stop_query_capture(self) -> None:
        if self._handle_q is not None:
            self._handle_q.remove()
            self._handle_q = None

    @staticmethod
    def _maxsim_batch(q_g: torch.Tensor, k_cand: torch.Tensor) -> torch.Tensor:
        """q_g: [G_q, D], k_cand: [N, G_k, D] -> MaxSim [N]."""
        sim = torch.einsum("gd,nmd->ngm", q_g, k_cand)
        return sim.max(dim=-1).values.mean(dim=-1)

    def compute_infonce_and_recall(
        self,
        boundary_idx: int,
        target_chunk_indices: List[int],
        n_negatives: int = 31,
        rng: Optional[random.Random] = None,
        device: str = "cuda",
    ) -> Tuple[torch.Tensor, Optional[float], Optional[float]]:
        zero = torch.zeros((), device=device, dtype=torch.float32)
        n_keys = len(self.prefill_key_inputs)
        if (not self.enabled) or n_keys < 4 or not self.captured_q_outs:
            return zero, None, None

        b_idx = min(max(0, int(boundary_idx)), len(self.captured_q_outs) - 1)
        q_raw = self.captured_q_outs[b_idx]
        B_exp = len(target_chunk_indices)
        if q_raw.ndim == 2:
            q_raw = q_raw.unsqueeze(1)
        if q_raw.ndim != 3 or q_raw.shape[0] != B_exp:
            if not self._warned_once:
                print(f"  [Warn MPlusContrastiveHook] Неожиданная форма q_raw={tuple(q_raw.shape)} при B_q={B_exp}", flush=True)
                self._warned_once = True
            return zero, None, None

        valid_pairs = [
            (b, int(tc)) for b, tc in enumerate(target_chunk_indices)
            if 0 <= int(tc) < n_keys
        ]
        if not valid_pairs:
            return zero, None, None

        try:
            q_norm = F.normalize(q_raw.float(), dim=-1, eps=1e-6)
            k_dtype = next(self.key_mod.parameters()).dtype
            if hasattr(self.archive, "logit_scale"):
                scale = self.archive.logit_scale.float().exp().clamp(2.0, 40.0)
            else:
                scale = torch.tensor(12.0, device=device, dtype=torch.float32)

            if rng is None:
                rng = random.Random()

            losses: List[torch.Tensor] = []
            all_idxs = list(range(n_keys))
            for b, t_idx in valid_pairs:
                neg_pool = [i for i in all_idxs if i != t_idx]
                negs = rng.sample(neg_pool, min(n_negatives, len(neg_pool)))
                cand_idxs = [t_idx] + negs
                k_in = torch.cat([self.prefill_key_inputs[i] for i in cand_idxs], dim=0).to(device=device, dtype=k_dtype)
                k_feat = self.compressor.forward_from_pooled(k_in) if self.use_pooled_grad else k_in
                k_norm = F.normalize(self.key_mod(k_feat).float(), dim=-1, eps=1e-6)
                sim_logits = self._maxsim_batch(q_norm[b], k_norm).unsqueeze(0) * scale
                tgt = torch.zeros(1, dtype=torch.long, device=device)
                losses.append(F.cross_entropy(sim_logits, tgt))

            if not losses:
                return zero, None, None
            loss_nce = torch.stack(losses).mean()

            with torch.no_grad():
                all_k_in = torch.cat(self.prefill_key_inputs, dim=0).to(device=device, dtype=k_dtype)
                all_k_feat = self.compressor.forward_from_pooled(all_k_in) if self.use_pooled_grad else all_k_in
                all_k_norm = F.normalize(self.key_mod(all_k_feat).float(), dim=-1, eps=1e-6)
                q_det = q_norm.detach()
                r1_hits, r4_hits = 0, 0
                pos_sims, neg_max_sims = [], []
                self.last_per_sample_recall = {}
                for b, t_idx in valid_pairs:
                    scores = self._maxsim_batch(q_det[b], all_k_norm)
                    pos_s = float(scores[t_idx].item())
                    scores_neg = scores.clone()
                    scores_neg[t_idx] = -1e9
                    neg_s = float(scores_neg.max().item())
                    pos_sims.append(pos_s)
                    neg_max_sims.append(neg_s)
                    top4 = torch.topk(scores, k=min(4, n_keys)).indices.tolist()
                    h1 = 1.0 if top4[0] == t_idx else 0.0
                    h4 = 1.0 if t_idx in top4 else 0.0
                    r1_hits += int(h1)
                    r4_hits += int(h4)
                    self.last_per_sample_recall[b] = (h1, h4)
                r1 = r1_hits / float(len(valid_pairs))
                r4 = r4_hits / float(len(valid_pairs))
                self.last_pos_sim = sum(pos_sims) / len(pos_sims)
                self.last_neg_max_sim = sum(neg_max_sims) / len(neg_max_sims)

            if not self._logged_diag_once:
                print(
                    f"  [M+ MaxSim InfoNCE OK] keys={n_keys} (k_shapes={self._seen_k_shapes[:4]}), "
                    f"q_shape={tuple(q_raw.shape)}, nce={float(loss_nce.detach().item()):.3f}, "
                    f"R@1={r1*100:.1f}%, R@4={r4*100:.1f}%",
                    flush=True,
                )
                self._logged_diag_once = True

            return loss_nce, r1, r4
        except Exception as e:
            if not self._warned_once:
                print(f"  [Warn MPlusContrastiveHook] Пропуск InfoNCE: {e}", flush=True)
                self._warned_once = True
            return zero, None, None


# =============================================================================
# 2. УТИЛИТЫ ВЫРАВНИВАНИЯ ЗАПРОСОВ, КЛОНИРОВАНИЯ И ЧЕКПОИНТИНГА
# =============================================================================

_NEUTRAL_PREAMBLE = (
    "Memory lookup session checkpoint. Review the stored archival entries, formulas, network addresses, "
    "and unique identifiers accumulated earlier in this session before answering the request below. "
    "Ensure exact retrieval of coefficients, identifiers, and numeric values without guessing. "
    "Служебный заголовок обращения к долговременной памяти сессии: проверьте ранее сохранённые "
    "формулы, сетевые параметры и уникальные идентификаторы перед формированием точного ответа.\n\n"
)


class QueryBatchBuilder:
    """Упаковывает мини-батч запросов с точной 128-токенной границей в конце вопроса."""

    def __init__(self, tokenizer: Any, chunk_size: int = 128, max_ans_tokens: int = 256):
        self.tokenizer = tokenizer
        self.chunk_size = int(chunk_size)
        self.max_ans_tokens = int(max_ans_tokens)
        self.eos_id = getattr(tokenizer, "eos_token_id", None) or 0
        self.tail_marker = "\n\nAssistant: <think>\n"
        self.tail_ids = tokenizer.encode(self.tail_marker, add_special_tokens=False)
        pre_ids = tokenizer.encode(_NEUTRAL_PREAMBLE, add_special_tokens=False)
        while len(pre_ids) < self.chunk_size * 2:
            pre_ids = pre_ids + pre_ids
        self.pad_preamble_ids = pre_ids

    def build_minibatch(
        self,
        queries: List[Dict[str, Any]],
        device: str = "cuda",
    ) -> Dict[str, Any]:
        """
        Все запросы в мини-батче имеют единое число body-чанков (обычно 1 чанк = 128 ток.),
        поэтому граница M+/UKB (c_idx = n_body_chunks - 1) совпадает для всех элементов батча
        и срабатывает строго ДО `Assistant: <think>\n` и первого токена ответа.
        """
        cs = self.chunk_size
        B_q = len(queries)
        parsed_bodies: List[List[int]] = []
        parsed_tails: List[List[int]] = []
        parsed_ans: List[List[int]] = []

        for q in queries:
            p_txt = str(q["prompt_text"])
            if self.tail_marker in p_txt:
                body_str = p_txt.split(self.tail_marker, 1)[0]
                t_ids = self.tail_ids
            else:
                body_str = p_txt
                t_ids = self.tail_ids

            b_ids = self.tokenizer.encode(body_str, add_special_tokens=False)
            a_ids = self.tokenizer.encode(str(q["answer_text"]), add_special_tokens=False)
            if len(a_ids) > self.max_ans_tokens - 1:
                a_ids = a_ids[: self.max_ans_tokens - 1]
            a_ids = a_ids + [self.eos_id]

            parsed_bodies.append(b_ids)
            parsed_tails.append(t_ids)
            parsed_ans.append(a_ids)

        max_body = max(len(b) for b in parsed_bodies)
        n_body_chunks = max(1, (max_body + cs - 1) // cs)
        body_len = n_body_chunks * cs

        # Формируем (x_seq, y_seq) для каждого запроса с точным каузальным сдвигом +1
        x_seqs: List[List[int]] = []
        y_seqs: List[List[int]] = []
        for b_ids, t_ids, a_ids in zip(parsed_bodies, parsed_tails, parsed_ans):
            pad_n = body_len - len(b_ids)
            if pad_n > 0:
                body_padded = self.pad_preamble_ids[-pad_n:] + b_ids
            else:
                body_padded = b_ids[-body_len:]

            full_seq = body_padded + t_ids + a_ids
            x_seq = full_seq[:-1]
            mask_prefix_len = len(body_padded) + len(t_ids) - 1
            y_seq = ([-100] * mask_prefix_len) + a_ids
            assert len(x_seq) == len(y_seq)
            x_seqs.append(x_seq)
            y_seqs.append(y_seq)

        max_len = max(len(x) for x in x_seqs)
        n_total_chunks = max(n_body_chunks + 1, (max_len + cs - 1) // cs)
        L_pad = n_total_chunks * cs

        x_mat = torch.zeros((B_q, L_pad), dtype=torch.long)
        y_mat = torch.full((B_q, L_pad), -100, dtype=torch.long)
        v_mat = torch.zeros((B_q, L_pad), dtype=torch.bool)
        qm_mat = torch.zeros((B_q, L_pad), dtype=torch.bool)
        max_q_tok = max(1, max(len(b) for b in parsed_bodies))
        q_only_cpu = torch.zeros((B_q, max_q_tok), dtype=torch.int64)
        for i, (q, xs, ys, b_ids, t_ids, a_ids) in enumerate(zip(queries, x_seqs, y_seqs, parsed_bodies, parsed_tails, parsed_ans)):
            x_mat[i, : len(xs)] = torch.tensor(xs, dtype=torch.long)
            y_mat[i, : len(ys)] = torch.tensor(ys, dtype=torch.long)
            # Маска ТОЛЬКО реальных токенов вопроса (без левой преамбулы _NEUTRAL_PREAMBLE)
            real_b_len = min(body_len, len(b_ids))
            if real_b_len > 0:
                qm_mat[i, body_len - real_b_len : body_len] = True
                q_only_cpu[i, : len(b_ids)] = torch.tensor(b_ids, dtype=torch.int64)
            ans_str = str(q.get("answer_text", ""))
            tgt_str = str(q.get("exact_target", "")).strip()
            ans_offset = body_len + len(t_ids) - 1
            if tgt_str and (tgt_str in ans_str):
                pos_c = ans_str.find(tgt_str)
                pre_toks = self.tokenizer.encode(ans_str[:pos_c], add_special_tokens=False)
                tgt_toks = self.tokenizer.encode(tgt_str, add_special_tokens=False)
                s_i = ans_offset + len(pre_toks)
                e_i = min(len(ys), s_i + max(1, len(tgt_toks)))
                if s_i < e_i:
                    v_mat[i, s_i:e_i] = True
            elif "\\boxed{" in ans_str:
                pos_c = ans_str.find("\\boxed{")
                pre_toks = self.tokenizer.encode(ans_str[:pos_c], add_special_tokens=False)
                s_i = ans_offset + len(pre_toks)
                e_i = min(len(ys), ans_offset + len(a_ids))
                if s_i < e_i:
                    v_mat[i, s_i:e_i] = True

        token_chunks = [x_mat[:, c * cs : (c + 1) * cs].to(device, non_blocking=True) for c in range(n_total_chunks)]
        target_chunks = [y_mat[:, c * cs : (c + 1) * cs].to(device, non_blocking=True) for c in range(n_total_chunks)]
        val_mask_chunks = [v_mat[:, c * cs : (c + 1) * cs].to(device, non_blocking=True) for c in range(n_total_chunks)]
        q_valid_masks = [qm_mat[:, c * cs : (c + 1) * cs].to(device, non_blocking=True) for c in range(n_total_chunks)]
        query_toks_cpu = [q_only_cpu if c == (n_body_chunks - 1) else None for c in range(n_total_chunks)]

        return {
            "token_chunks": token_chunks,
            "target_chunks": target_chunks,
            "val_mask_chunks": val_mask_chunks,
            "q_valid_masks": q_valid_masks,
            "query_toks_cpu": query_toks_cpu,
            "n_body_chunks": n_body_chunks,
            "body_len": body_len,
            "target_chunk_indices": [int(q.get("target_chunk_idx", -1)) for q in queries],
            "families": [str(q.get("family", "unknown")) for q in queries],
        }


@torch.no_grad()
def expand_states_for_batch(states_b1: List[Dict[str, Any]], B_q: int) -> List[Dict[str, Any]]:
    out = []
    for st in states_b1:
        out.append({
            "att": {
                "shift": st["att"]["shift"].detach().expand(B_q, -1, -1).clone(),
                "att": st["att"]["att"].detach().expand(B_q, -1, -1, -1).clone(),
            },
            "ffn": {
                "shift": st["ffn"]["shift"].detach().expand(B_q, -1, -1).clone(),
            },
        })
    return out


def compute_per_sample_ce_and_acc(
    logits_list: List[torch.Tensor],
    target_chunks: List[torch.Tensor],
    val_mask_chunks: Optional[List[torch.Tensor]] = None,
    val_boost: float = 4.0,
) -> Tuple[torch.Tensor, float, float]:
    B = target_chunks[0].shape[0]
    dev = target_chunks[0].device
    sum_loss = torch.zeros(B, device=dev, dtype=torch.float32)
    sum_cnt = torch.zeros(B, device=dev, dtype=torch.float32)
    correct_toks = 0.0
    total_toks = 0.0
    val_loss_sum = 0.0
    val_tok_cnt = 0.0

    for i, (lc, tc) in enumerate(zip(logits_list, target_chunks)):
        tok_l = F.cross_entropy(
            lc.float().reshape(-1, lc.size(-1)),
            tc.reshape(-1),
            reduction="none",
            ignore_index=-100,
        ).view(B, -1)
        m = (tc != -100)
        w = m.float()
        if val_mask_chunks is not None:
            vm = m & val_mask_chunks[i]
            if vm.any():
                w = w + vm.float() * float(max(0.0, val_boost - 1.0))
                with torch.no_grad():
                    val_loss_sum += float((tok_l.detach() * vm.float()).sum().item())
                    val_tok_cnt += float(vm.sum().item())
        sum_loss = sum_loss + (tok_l * w).sum(dim=1)
        sum_cnt = sum_cnt + w.sum(dim=1)
        if m.any():
            with torch.no_grad():
                correct_toks += float((lc.argmax(dim=-1)[m] == tc[m]).sum().item())
                total_toks += float(m.sum().item())

    per_sample_ce = sum_loss / sum_cnt.clamp_min(1.0)
    top1 = (100.0 * correct_toks / total_toks) if total_toks > 0.0 else 0.0
    val_ce = (val_loss_sum / val_tok_cnt) if val_tok_cnt > 0.0 else float(per_sample_ce.detach().mean().item())
    return per_sample_ce, top1, val_ce


@torch.no_grad()
def run_prefill_episode(
    hybrid: HybridRWKV7KnowledgeBank,
    prefill_tokens: List[int],
    chunk_size: int,
    nce_hook: MPlusContrastiveHook,
    device: str = "cuda",
    collect_write_feats: bool = False,
    sym_tok_mask: Optional[torch.Tensor] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float, Dict[str, Any]]:
    """
    Быстрый no_grad-префилл длинного эпизода (8k-32k токенов, B=1).
    При collect_write_feats=True дополнительно собирает h_mean, surprise_nll,
    symbol_density, novelty и dup_count для обучения WriteSalienceFilter.
    """
    was_train = hybrid.training
    hybrid.eval()
    hybrid.memory_bus.reset_session()
    hybrid.rwkv.clear_mac_context()
    states = hybrid.rwkv.get_initial_states(1, device, dtype=torch.bfloat16)
    for st in states:
        st["att"]["att"] = st["att"]["att"].float()

    n_chunks = len(prefill_tokens) // chunk_size
    pre_cpu = torch.tensor(prefill_tokens[: n_chunks * chunk_size], dtype=torch.int64).view(1, -1)
    pre_gpu = pre_cpu.to(device=device, dtype=torch.long)
    sym_hook = hybrid.memory_bus.apply_symbolic_step
    hybrid.rwkv._collect_chunk_means = True

    h_means_cpu: List[torch.Tensor] = []
    nlls_list: List[float] = []
    sym_dens_list: List[float] = []

    nce_hook.start_prefill_capture()
    try:
        for c_i in range(n_chunks):
            nce_hook.begin_chunk(c_i)
            s = c_i * chunk_size
            e = s + chunk_size
            ch_gpu = pre_gpu[:, s:e]
            ch_cpu = pre_cpu[:, s:e]
            hybrid.rwkv._last_chunk_means = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_c, states, _, _, hiddens = hybrid.rwkv(
                    idx=ch_gpu,
                    states=states,
                    return_layer_hiddens=True,
                    symbolic_contour=sym_hook,
                    compute_logits=collect_write_feats,
                    tok_cpu=ch_cpu,
                )
                if collect_write_feats:
                    cm = getattr(hybrid.rwkv, "_last_chunk_means", None)
                    h_last_mean = (cm[-1] if (cm is not None and len(cm) > 0) else hiddens[-1]).detach().float().cpu()
                    h_means_cpu.append(h_last_mean)
                    if logits_c is not None and ch_gpu.shape[1] >= 2:
                        nll_c = float(
                            F.cross_entropy(
                                logits_c[0, :-1].float(),
                                ch_gpu[0, 1:],
                                reduction="mean",
                            ).item()
                        )
                        del logits_c
                    else:
                        nll_c = 2.0
                    nlls_list.append(nll_c)
                    if sym_tok_mask is not None:
                        sd_c = float(sym_tok_mask[ch_cpu.clamp(0, sym_tok_mask.numel() - 1)].float().mean().item())
                    else:
                        sd_c = 0.0
                    sym_dens_list.append(sd_c)

                states, _ = hybrid.forward_chunk_knowledge(
                    current_states=states,
                    layer_hiddens=hiddens,
                    disable_knowledge_bank=True,
                    shuffle_bank=False,
                    last_entropy=0.0,
                    disable_memory_bus=False,
                    chunk_tok_cpu=ch_cpu,
                    write_only=True,
                )
                hybrid.rwkv.clear_mac_context()
                hybrid.rwkv._last_chunk_means = None
            nce_hook.end_chunk(c_i)
    finally:
        nce_hook.stop_prefill_capture()
        if was_train:
            hybrid.train()

    hybrid.memory_bus.symbolic.engram.detach_session()
    hybrid.memory_bus.semantic.detach_session()

    states_snap = expand_states_for_batch(states, 1)
    mem_snap = hybrid.memory_bus.export_session_state()
    max_s_norm = max(float(st["att"]["att"].float().norm().item()) for st in states_snap)
    write_feats = (
        WriteTrainingEngine.finalize_prefill_write_features(h_means_cpu, nlls_list, sym_dens_list)
        if collect_write_feats else {}
    )
    return states_snap, mem_snap, max_s_norm, write_feats
@torch.no_grad()
def run_quick_recall_audit(
    hybrid: HybridRWKV7KnowledgeBank,
    tokenizer: Any,
    q_builder: QueryBatchBuilder,
    states_snap: List[Dict[str, Any]],
    mem_snap: Dict[str, Any],
    sample_queries: List[Dict[str, Any]],
    chunk_size: int,
    device: str = "cuda",
    max_new_tokens: int = 192,
) -> Tuple[str, float]:
    """Жадная проверка на 2–3 запросах поверх текущего заполненного префилла для визуального контроля в TB."""
    was_train = hybrid.training
    hybrid.eval()
    rows = [
        "| Family | Dist | Target | Prediction (Memory v3) | Hit |",
        "|:---|:---:|:---|:---|:---:|",
    ]
    hits = 0
    sym_hook = hybrid.memory_bus.apply_symbolic_step
    eos_id = getattr(tokenizer, "eos_token_id", None)

    for q in sample_queries:
        mb = q_builder.build_minibatch([q], device=device)
        n_bc = mb["n_body_chunks"]
        q_states = expand_states_for_batch(states_snap, 1)
        hybrid.memory_bus.import_broadcast_state(mem_snap, 1)
        hybrid.rwkv.clear_mac_context()

        hybrid.rwkv._collect_chunk_means = True
        for c_i in range(n_bc):
            ch = mb["token_chunks"][c_i]
            hybrid.rwkv._last_chunk_means = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, q_states, _, _, hiddens = hybrid.rwkv(
                    idx=ch, states=q_states, return_layer_hiddens=True,
                    symbolic_contour=sym_hook, compute_logits=False, tok_cpu=ch.cpu(),
                )
                c_means = getattr(hybrid.rwkv, "_last_chunk_means", None)
                hybrid.rwkv._last_chunk_means = None
                qv_i = mb["q_valid_masks"][c_i] if "q_valid_masks" in mb else None
                qt_i = mb["query_toks_cpu"][c_i] if "query_toks_cpu" in mb else None
                q_states, _ = hybrid.forward_chunk_knowledge(
                    current_states=q_states, layer_hiddens=hiddens,
                    disable_knowledge_bank=True, shuffle_bank=False, disable_memory_bus=False,
                    q_valid_mask=qv_i, query_tok_cpu=qt_i, chunk_tok_cpu=ch.cpu(), skip_vcro_append=True,
                )

        # Проход tail (`\n\nAssistant: <think>\n`) поверх обновлённого S_l
        t_cpu = torch.tensor([q_builder.tail_ids], dtype=torch.int64)
        t_gpu = t_cpu.to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, q_states, _, _, _ = hybrid.rwkv(
                idx=t_gpu, states=q_states, return_layer_hiddens=False,
                symbolic_contour=sym_hook, compute_logits=True, last_token_only=True, tok_cpu=t_cpu,
            )
        cur_logits = lg[0, -1, :]
        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            tid = int(torch.argmax(cur_logits.float()).item())
            if tid == 0 or (eos_id is not None and tid == eos_id):
                break
            gen_ids.append(tid)
            nx_cpu = torch.tensor([[tid]], dtype=torch.int64)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, q_states, _, _, _ = hybrid.rwkv(
                    idx=nx_cpu.to(device=device, dtype=torch.long), states=q_states,
                    return_layer_hiddens=False, symbolic_contour=sym_hook, compute_logits=True, tok_cpu=nx_cpu,
                )
            cur_logits = lg[0, -1, :]

        pred_txt = tokenizer.decode(gen_ids, skip_special_tokens=True).replace("\n", " ↵ ").replace("|", "/")
        tgt_s = str(q.get("exact_target", "")).strip()
        is_hit = bool(tgt_s) and (tgt_s.lower() in pred_txt.lower())
        hits += int(is_hit)
        rows.append(
            f"| {q.get('family', '?')} | {int(q.get('distance_tokens', 0)):,} | "
            f"`{tgt_s[:48]}` | `{pred_txt[:220]}` | {'OK' if is_hit else 'MISS'} |"
        )

    hybrid.rwkv.clear_mac_context()
    if was_train:
        hybrid.train()
    return "\n".join(rows), (100.0 * hits / max(1, len(sample_queries)))


def safe_load_partial_state_dict(mod: nn.Module, sd: Dict[str, torch.Tensor]) -> Tuple[int, int, int]:
    own = mod.state_dict()
    filtered = {}
    skipped = 0
    for k, v in sd.items():
        if k in own and own[k].shape == v.shape:
            filtered[k] = v
        elif k in own:
            skipped += 1
    miss, _ = mod.load_state_dict(filtered, strict=False)
    return len(filtered), len(miss), skipped


def save_phase25_checkpoint(
    hybrid: HybridRWKV7KnowledgeBank,
    step: int,
    episode: int,
    avg_loss: float,
    path: str,
) -> None:
    payload: Dict[str, Any] = {
        "step": int(step),
        "episode": int(episode),
        "loss": float(avg_loss),
        "phase": "2.5_memory_sft",
        "ukb_v2": True,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    for name in ("memory_probes", "query_proj", "ukb", "memory_bus", "perceiver", "cross_attn", "state_reinjection"):
        mod = getattr(hybrid, name, None)
        if mod is not None:
            payload[name] = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    lora_sd = get_dual_lora_state_dict(hybrid.rwkv)
    if lora_sd:
        payload["rwkv_lora"] = lora_sd
    if hasattr(hybrid.rwkv, "mac_readouts") and len(hybrid.rwkv.mac_readouts) > 0:
        payload["rwkv_mac_readouts"] = {k: v.detach().cpu().clone() for k, v in hybrid.rwkv.mac_readouts.state_dict().items()}
    if getattr(hybrid.rwkv, "ds_msh", None) is not None:
        payload["rwkv_ds_msh"] = {k: v.detach().cpu().clone() for k, v in hybrid.rwkv.ds_msh.state_dict().items()}
    if getattr(hybrid.rwkv, "pointer_head", None) is not None:
        payload["rwkv_pointer_head"] = {k: v.detach().cpu().clone() for k, v in hybrid.rwkv.pointer_head.state_dict().items()}
    wg_ref = getattr(hybrid, "_write_gate_ref", None)
    if wg_ref and wg_ref[0] is not None:
        payload["write_salience_gate"] = {k: v.detach().cpu().clone() for k, v in wg_ref[0].state_dict().items()}

    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    print(f"\n[Checkpoint Phase 2.5] -> {path} (step={step}, ep={episode}, loss={avg_loss:.4f})", flush=True)


# =============================================================================
# 3. ОСНОВНОЙ ЦИКЛ ОБУЧЕНИЯ ФАЗЫ 2.5
# =============================================================================

def train_phase2_memory_sft() -> None:
    parser = argparse.ArgumentParser(description="Фаза 2.5: Memory SFT (длинные префиллы + InfoNCE на M+ + CE)")
    parser.add_argument("--exp_name", type=str, default="exp_001_phase2_5_memory_sft")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--init_ckpt", type=str, default=r"checkpoints\phase2_v2\phase2_adapter_step_00400.pt")
    parser.add_argument("--dataset_jsonl", type=str, default=r"G:\datasets\phase2_memory_prefill_v1.jsonl")
    parser.add_argument("--out_dir", type=str, default=r"checkpoints\phase2_5")

    parser.add_argument("--epochs", type=int, default=2, help="Число проходов по эпизодам датасета")
    parser.add_argument("--max_episodes", type=int, default=0, help="Ограничить число эпизодов (0 = все)")
    parser.add_argument("--query_batch_size", type=int, default=2, help="Число параллельных запросов на шаг (2 безопасно для 12 ГБ)")
    parser.add_argument("--grad_accum", type=int, default=4, help="Аккумуляция градиента по мини-батчам запросов")
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--max_ans_tokens", type=int, default=256)
    parser.add_argument("--sane_a", type=float, default=3.0, help="Порог SANE alpha (Парето-оптимум 2.5..3.0)")
    parser.add_argument("--rank", type=int, default=12, help="Ранг Delta-Rule реинжекции в S_l")
    parser.add_argument("--ukb_z_groups", type=int, default=8, help="Число погрупповых векторов z_l на слой")
    parser.add_argument("--probe_head_groups", type=int, default=4, help="Число групп голов для delta_p в DynamicMemoryProbes")
    parser.add_argument("--enable_kalmanet", action="store_true", help="Включить GatedKalmaNetOrthogonalizer (по умолчанию выключен)")
    parser.add_argument("--d_bus", type=int, default=768, help="Размерность шины Memory v4.0 (768)")
    parser.add_argument("--k_virt", type=int, default=16, help="Число виртуальных WKV-токенов записи (16 = 1 CUDA-тайл)")
    parser.add_argument("--val_boost", type=float, default=4.0, help="Усиление веса CE на токенах exact_target (GUID/IP/формула)")
    parser.add_argument("--disable_virtual_wkv", action="store_true", help="Отключить Virtual-WKV 4А (выключен по умолчанию при MAC)")
    parser.add_argument("--enable_virtual_wkv", action="store_true", help="Принудительно включить Virtual-WKV 4А поверх MAC")
    parser.add_argument("--disable_mac_readout", action="store_true", help="Отключить MACResidualReadout на слоях 15, 22")
    parser.add_argument("--disable_ds_msh", action="store_true", help="Отключить DS-MSH + CALM-Router")
    parser.add_argument("--disable_vcro", action="store_true", help="Отключить VCRO uint16 Ring Buffer")
    parser.add_argument("--vcro_top_k", type=int, default=2, help="Число сырых чанков VCRO для MAC (1..2)")
    parser.add_argument("--recon_distractors", type=int, default=127, help="Число дистракторов в Write-Reconstruction (127)")
    parser.add_argument("--disable_rosa_recon_prob", type=float, default=0.70, help="Вероятность отключения ROSA/Engram в Write-Reconstruction")
    parser.add_argument("--vcro_dropout", type=float, default=0.20, help="Вероятность dropout VCRO в MAC на обучении (защита M+->UKB)")
    parser.add_argument("--disable_pointer_copy", action="store_true", help="Отключить PointerCopyHead v2")
    parser.add_argument("--ptr_aux_weight", type=float, default=0.50, help="Вес вспомогательного лосса L_ptr_aux на токенах exact_target")

    parser.add_argument("--mem_lr", type=float, default=3e-4, help="LR для M+, FIFO, Larimar, Coverage")
    parser.add_argument("--sym_lr", type=float, default=3e-4, help="LR для ROSA и Engram (матрицы; скаляры 3x)")
    parser.add_argument("--ukb_lr", type=float, default=1.5e-4, help="LR для UKB, memory_probes, query_proj, SANE")
    parser.add_argument("--lora_lr", type=float, default=5e-6, help="Мягкий LR для Dual-LoRA")
    parser.add_argument("--lora_mem_r", type=int, default=16)
    parser.add_argument("--lora_main_r", type=int, default=32)

    parser.add_argument("--infonce_weight", type=float, default=0.5, help="Вес контрастивного лосса InfoNCE на ретривер M+")
    parser.add_argument("--infonce_negs", type=int, default=31, help="Число негативных чанков в InfoNCE")
    parser.add_argument("--math_anchor_weight", type=float, default=0.5, help="Вес CE на чистых math-якорях (защита от интерференции)")
    parser.add_argument("--beta_norm", type=float, default=0.001, help="Вспомогательный штраф нормы дельт")
    parser.add_argument("--vram_cap_gb", type=float, default=11.0, help="Целевой потолок VRAM в ГБ (с запасом под WDDM)")

    parser.add_argument("--save_every_ep", type=int, default=25, help="Сохранять чекпоинт каждые N эпизодов")
    parser.add_argument("--audit_every_ep", type=int, default=10, help="Запускать жадный тест запоминания каждые N эпизодов")
    parser.add_argument("--skip_episodes", type=int, default=0, help="Сдвиг старта по эпизодам (напр. 200 после phase2_5_ep_00200.pt)")
    parser.add_argument("--write_recon_weight", type=float, default=0.5, help="Вес Write-Reconstruction (обнулённый S_l -> 100% запись в Memory v3)")
    parser.add_argument("--write_recon_batch", type=int, default=2, help="Число фактов на шаг Write-Reconstruction")
    parser.add_argument("--short_e2e_weight", type=float, default=0.6, help="Вес коротких сквозных эпизодов (Dual-LoRA + Memory v3 в момент записи)")
    parser.add_argument("--short_e2e_batch", type=int, default=2, help="Батч коротких сквозных эпизодов")
    parser.add_argument("--short_e2e_distractors", type=int, default=4, help="Число дистракторных чанков в коротком сквозном эпизоде")
    parser.add_argument("--salience_weight", type=float, default=0.35, help="Вес асимметричного фильтра редкое/рутина")
    parser.add_argument("--write_fn_weight", type=float, default=6.0, help="Во сколько раз пропуск редкого дороже запоминания рутины")
    parser.add_argument("--keep_routine_copies", type=int, default=2, help="Сколько копий однотипной рутины сохранять в памяти")
    parser.add_argument("--ckpt_stride", type=int, default=2, help="Шаг gradient checkpointing в RWKV (1=мин VRAM, 2=быстрее ~30%)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    log_dir = os.path.join("logs", "phase2_5", args.exp_name)
    os.makedirs(log_dir, exist_ok=True)

    print("=" * 88)
    print(f" ФАЗА 2.5: MEMORY SFT | {args.exp_name}")
    print(
        f" init={args.init_ckpt} | q_bs={args.query_batch_size}x{args.grad_accum} | "
        f"sane_a={args.sane_a} | InfoNCE_w={args.infonce_weight}"
    )
    print(f" LR: mem={args.mem_lr}, sym={args.sym_lr}, ukb={args.ukb_lr}, lora={args.lora_lr}")
    print("=" * 88)

    # 1. Загрузка датасета эпизодов
    if not os.path.exists(args.dataset_jsonl):
        raise FileNotFoundError(
            f"Датасет не найден: {args.dataset_jsonl}. Сначала запустите scripts/build_memory_prefill_dataset.py"
        )
    with open(args.dataset_jsonl, "r", encoding="utf-8") as f:
        episodes = [json.loads(line) for line in f if line.strip()]
    if args.max_episodes > 0:
        episodes = episodes[: args.max_episodes]
    print(f"[1/3] Загружено эпизодов префилла: {len(episodes)} (запросов: {sum(len(e['queries']) for e in episodes):,})")

    # 2. Загрузка RWKV-7 1.5B + Hybrid Memory v3 (без K2-Horizon)
    print("[2/3] Загрузка RWKV-7 (1.5B) и сборка Memory v3 + UKB v2.1...")
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)
    rwkv_model.gradient_checkpointing = True
    rwkv_model.ckpt_stride = max(1, int(args.ckpt_stride))
    rwkv_model.use_cuda_graph = False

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
        ukb_m_slots=8, ukb_k_soft=16, ukb_k_resp=8, ukb_sane_a=args.sane_a,
        ukb_z_groups=args.ukb_z_groups,
        probe_head_groups=args.probe_head_groups,
        enable_kalmanet=args.enable_kalmanet,
        enable_virtual_wkv=bool(args.enable_virtual_wkv and (not args.disable_virtual_wkv)),
        enable_mac_readout=(not args.disable_mac_readout),
        enable_ds_msh=(not args.disable_ds_msh),
        enable_vcro=(not args.disable_vcro),
        enable_pointer_copy=(not args.disable_pointer_copy),
        vcro_top_k=args.vcro_top_k,
        k_virt=args.k_virt,
    ).to(device=device, dtype=torch.bfloat16)

    ensure_phase3_fp32_scalars(hybrid)
    hybrid.memory_bus.enable_semantic = True
    hybrid.memory_bus.enable_larimar = True
    hybrid.memory_bus.symbolic.enable_rosa = True
    hybrid.memory_bus.symbolic.enable_engram = True
    hybrid.memory_bus.symbolic.rosa.enable_undo_log = False
    hybrid.memory_bus.symbolic.engram.enable_undo_log = False
    hybrid.ukb.force_bypass_gates = True
    hybrid.ukb.force_disable_memory_bus = False
    hybrid.ukb.enable_query_hub = False
    if getattr(hybrid.memory_bus.symbolic.rosa, "_frozen_emb_ref", False):
        hybrid.memory_bus.symbolic.rosa.rosa_embed.to("cpu")

    # Переносим неиспользуемые legacy v1-адаптеры на CPU
    for unused_attr in ("arith_module", "perceiver", "cross_attn", "state_reinjection"):
        mod_u = getattr(hybrid, unused_attr, None)
        if mod_u is not None:
            mod_u.to("cpu")

    # Загрузка стартового чекпоинта и Dual-LoRA
    r_mem, r_main = args.lora_mem_r, args.lora_main_r
    init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=True) if (args.init_ckpt and os.path.exists(args.init_ckpt)) else None
    if init_ckpt is not None and "rwkv_lora" in init_ckpt:
        r_mem, r_main = detect_dual_lora_ranks(init_ckpt["rwkv_lora"], r_mem, r_main)
    l_stats = inject_dual_lora_into_rwkv(hybrid.rwkv, lora_main_r=r_main, lora_mem_r=r_mem, early_layers=6)
    print(f"  ✓ Dual-LoRA: mem(r={r_mem})={l_stats['mem_params']/1e6:.2f}M, main(r={r_main})={l_stats['main_params']/1e6:.2f}M")

    if init_ckpt is not None:
        for key in ("memory_probes", "query_proj", "ukb", "memory_bus"):
            if key in init_ckpt and getattr(hybrid, key, None) is not None:
                n_ok, n_miss, n_skip = safe_load_partial_state_dict(getattr(hybrid, key), init_ckpt[key])
                print(f"  ✓ {key}: loaded={n_ok}, new/missing={n_miss}, shape_changed_reinit={n_skip}")
        if "rwkv_lora" in init_ckpt:
            n_l = load_dual_lora_state_dict(hybrid.rwkv, init_ckpt["rwkv_lora"])
            print(f"  ✓ Dual-LoRA загружен ({n_l} тензоров)")
        if "rwkv_mac_readouts" in init_ckpt and len(hybrid.rwkv.mac_readouts) > 0:
            n_ok, n_miss, n_skip = safe_load_partial_state_dict(hybrid.rwkv.mac_readouts, init_ckpt["rwkv_mac_readouts"])
            print(f"  ✓ rwkv_mac_readouts: loaded={n_ok}, new={n_miss}, skipped={n_skip}")
            if n_miss > 0:
                for _ml in hybrid.rwkv.mac_readouts.values():
                    _ml.gate.data.fill_(0.35)
                print("  ✓ mac_readouts.gate сброшен на 0.35 (включён Null/Sink + token_gate)")
        if "rwkv_ds_msh" in init_ckpt and getattr(hybrid.rwkv, "ds_msh", None) is not None:
            n_ok, n_miss, n_skip = safe_load_partial_state_dict(hybrid.rwkv.ds_msh, init_ckpt["rwkv_ds_msh"])
            print(f"  ✓ rwkv_ds_msh: loaded={n_ok}, new={n_miss}, skipped={n_skip}")
        if "rwkv_pointer_head" in init_ckpt and getattr(hybrid.rwkv, "pointer_head", None) is not None:
            n_ok, n_miss, n_skip = safe_load_partial_state_dict(hybrid.rwkv.pointer_head, init_ckpt["rwkv_pointer_head"])
            print(f"  ✓ rwkv_pointer_head: loaded={n_ok}, new={n_miss}, skipped={n_skip}")
        saved_wg_sd = init_ckpt.get("write_salience_gate")
        del init_ckpt
    else:
        saved_wg_sd = None

    write_gate = WriteSalienceFilter(
        hidden_size=2048,
        d_hidden=256,
        keep_routine_copies=args.keep_routine_copies,
        skip_threshold=0.25,
        init_bias=2.2,
    ).to(device=device, dtype=torch.float32)
    if saved_wg_sd is not None:
        write_gate.load_state_dict(saved_wg_sd, strict=False)
        print("  ✓ write_salience_gate загружен из чекпоинта")
    else:
        print(f"  ✓ write_salience_gate инициализирован (Fail-Open bias=+2.2, fn_w={args.write_fn_weight}, keep_routine={args.keep_routine_copies})")
    hybrid._write_gate_ref = [write_gate]
    sym_tok_mask = WriteTrainingEngine.build_symbol_token_mask(rwkv_tok, vocab_size=65536)

    # Гарантируем обновлённый sane_a (поверх загруженного объекта)
    hybrid.ukb.reinjection.sane_a = float(args.sane_a)
    hybrid.ukb.vcro_dropout_prob = float(args.vcro_dropout)

    # 3. Настройка обучаемых параметров и оптимизатора
    for p in hybrid.parameters():
        p.requires_grad = False
    for mod in (hybrid.memory_probes, hybrid.query_proj, hybrid.ukb, hybrid.memory_bus):
        for p in mod.parameters():
            p.requires_grad = True
    # Отключаем неиспользуемые ветки K2 и неактивные экспериментальные плагины
    for p in hybrid.ukb.plugins.parameters():
        p.requires_grad = False
    for p in hybrid.ukb.query_hub.parameters():
        p.requires_grad = False
    if not args.enable_kalmanet:
        for p in hybrid.memory_bus.kalmanet.parameters():
            p.requires_grad = False
    if getattr(hybrid, "enable_virtual_wkv", False) or getattr(hybrid, "enable_mac_readout", False):
        for unused_ukb in (hybrid.ukb.bus_cross_attn, hybrid.ukb.ln_q, hybrid.ukb.ln_kv, hybrid.ukb.ffn, hybrid.ukb.ln_ffn):
            for p in unused_ukb.parameters():
                p.requires_grad = False
    if getattr(hybrid, "enable_mac_readout", False) and (not getattr(hybrid, "enable_virtual_wkv", False)):
        for rn, rp in hybrid.ukb.reinjection.named_parameters():
            if "sane_tau_proj" not in rn:
                rp.requires_grad = False
    if len(hybrid.rwkv.mac_readouts) > 0:
        for p in hybrid.rwkv.mac_readouts.parameters():
            p.requires_grad = True
    if getattr(hybrid.rwkv, "ds_msh", None) is not None:
        for p in hybrid.rwkv.ds_msh.parameters():
            p.requires_grad = True
    if getattr(hybrid.rwkv, "pointer_head", None) is not None:
        for p in hybrid.rwkv.pointer_head.parameters():
            p.requires_grad = True
    # Заморозка и выгрузка мёртвого archive.query_encoder (заменён на ukb.question_query_head)
    if getattr(hybrid.ukb, "question_query_head", None) is not None and hasattr(hybrid.memory_bus.semantic.archive, "query_encoder"):
        for p in hybrid.memory_bus.semantic.archive.query_encoder.parameters():
            p.requires_grad = False
        hybrid.memory_bus.semantic.archive.query_encoder.to("cpu")
    if hasattr(hybrid.memory_bus, "experimental_plugins"):
        for pl_mod in hybrid.memory_bus.experimental_plugins.values():
            if not getattr(pl_mod, "enabled", False):
                for p in pl_mod.parameters():
                    p.requires_grad = False
    if getattr(hybrid.memory_bus.symbolic.rosa, "_frozen_emb_ref", False):
        hybrid.memory_bus.symbolic.rosa.rosa_embed.requires_grad_(False)
    for name, p in hybrid.rwkv.named_parameters():
        if "lora_" in name:
            p.requires_grad = True

    ensure_phase3_fp32_scalars(hybrid)

    mem_v3_mat, mem_v3_sca = [], []
    sym_mat, sym_sca = [], []
    ukb_mat, ukb_sca = [], []
    lora_params = []
    for n, p in hybrid.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in n:
            lora_params.append(p)
        elif n.startswith("memory_bus.symbolic."):
            (sym_sca if p.ndim < 2 else sym_mat).append(p)
        elif n.startswith("memory_bus."):
            (mem_v3_sca if p.ndim < 2 else mem_v3_mat).append(p)
        else:
            (ukb_sca if p.ndim < 2 else ukb_mat).append(p)

    write_gate_params = [p for p in write_gate.parameters() if p.requires_grad]
    all_train_params = mem_v3_mat + mem_v3_sca + sym_mat + sym_sca + ukb_mat + ukb_sca + lora_params + write_gate_params
    print(
        f"[3/3] Обучаемых параметров: {sum(p.numel() for p in all_train_params)/1e6:.2f}M "
        f"(MemV3={sum(p.numel() for p in mem_v3_mat+mem_v3_sca)/1e6:.2f}M, "
        f"ROSA+Engram={sum(p.numel() for p in sym_mat+sym_sca)/1e6:.2f}M, "
        f"UKB={sum(p.numel() for p in ukb_mat+ukb_sca)/1e6:.2f}M, "
        f"DualLoRA={sum(p.numel() for p in lora_params)/1e6:.2f}M)"
    )

    param_groups = [
        pg for pg in [
            {"params": mem_v3_mat, "lr": args.mem_lr, "weight_decay": 0.01},
            {"params": mem_v3_sca, "lr": args.mem_lr * 2.0, "weight_decay": 0.0},
            {"params": sym_mat, "lr": args.sym_lr, "weight_decay": 0.01},
            {"params": sym_sca, "lr": args.sym_lr * 3.0, "weight_decay": 0.0},
            {"params": ukb_mat, "lr": args.ukb_lr, "weight_decay": 0.01},
            {"params": ukb_sca, "lr": args.ukb_lr * 2.5, "weight_decay": 0.0},
            {"params": write_gate_params, "lr": args.mem_lr, "weight_decay": 0.01},
            {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.01},
        ] if len(pg["params"]) > 0
    ]

    if HAS_BNB:
        print("[Optimizer] bitsandbytes.optim.AdamW8bit")
        optimizer = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.98))
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    est_q_per_ep = max(1, int(sum(len(e["queries"]) for e in episodes) / max(1, len(episodes))))
    est_total_steps = max(1, (len(episodes) * args.epochs * max(1, est_q_per_ep // max(1, args.query_batch_size))) // max(1, args.grad_accum))
    warmup_steps = min(50, max(10, est_total_steps // 15))

    def _lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = min(1.0, float(st - warmup_steps) / float(max(1, est_total_steps - warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    nce_hook = MPlusContrastiveHook(hybrid)
    print(f"[M+ InfoNCE Hook] Активен={nce_hook.enabled} (key_mod={type(nce_hook.key_mod).__name__ if nce_hook.key_mod else None}, query_mod={type(nce_hook.query_mod).__name__ if nce_hook.query_mod else None})")

    q_builder = QueryBatchBuilder(rwkv_tok, chunk_size=args.chunk_size, max_ans_tokens=args.max_ans_tokens)
    writer = SummaryWriter(log_dir=log_dir)
    progress_md = os.path.join(log_dir, "progress.md")
    with open(progress_md, "w", encoding="utf-8") as f:
        f.write(f"# Прогресс Фазы 2.5: Memory SFT ({args.exp_name})\n\n")
        f.write(f"- **Старт:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | **init:** `{args.init_ckpt}`\n\n")
        f.write("| Ep | Step | PrefillTok | CE_Mem | CE_Math | InfoNCE | M+ R@1 | M+ R@4 | Top-1 | SANE Clip | Max‖S‖ | AuditHit | PeakVRAM |\n")
        f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")

    print(f"[TensorBoard] tensorboard --logdir logs\\phase2_5 --host 0.0.0.0 --port 6010")

    rng = random.Random(args.seed)
    global_step = 0
    ep_counter = 0
    accum_cnt = 0
    best_mem_ce = float("inf")
    last_time_save = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    hybrid.train()

    total_eps = len(episodes) * args.epochs
    pbar = tqdm(total=total_eps, desc="Фаза 2.5: Memory SFT")

    for epoch in range(args.epochs):
        ep_order = list(range(len(episodes)))
        rng.shuffle(ep_order)
        if epoch == 0 and args.skip_episodes > 0:
            sk = args.skip_episodes % max(1, len(ep_order))
            ep_order = ep_order[sk:] + ep_order[:sk]

        for idx_in_ep in ep_order:
            ep = episodes[idx_in_ep]
            ep_counter += 1
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            # --- ШАГ A: 1 длинный no_grad-префилл на весь эпизод ---
            t_p0 = time.perf_counter()
            states_snap, mem_snap, prefill_s_norm, prefill_write_feats = run_prefill_episode(
                hybrid=hybrid,
                prefill_tokens=ep["prefill_tokens"],
                chunk_size=args.chunk_size,
                nce_hook=nce_hook,
                device=device,
                collect_write_feats=(args.salience_weight > 0.0),
                sym_tok_mask=sym_tok_mask,
            )
            t_prefill = time.perf_counter() - t_p0
            if torch.cuda.is_available() and (
                ep["n_chunks"] >= 192
                or (torch.cuda.memory_allocated() / (1024 ** 3)) >= (args.vram_cap_gb - 0.5)
            ):
                torch.cuda.empty_cache()

            # --- ШАГ B: Амортизированные мини-батчи запросов с градиентом ---
            t_q0 = time.perf_counter()
            ep_queries = list(ep["queries"])
            rng.shuffle(ep_queries)

            ep_ce_mem: List[float] = []
            ep_ce_math: List[float] = []
            ep_nce: List[float] = []
            ep_r1: List[float] = []
            ep_r4: List[float] = []
            ep_top1: List[float] = []
            ep_clip: List[float] = []
            ep_val_ce: List[float] = []
            ep_vcro_hit: List[float] = []
            ep_ptr_aux: List[float] = []
            ep_ptr_val_c: List[float] = []
            ep_ptr_oth_c: List[float] = []
            ep_ptr_mass: List[float] = []
            ep_fam_ce: Dict[str, List[float]] = {}

            for q_start in range(0, len(ep_queries), args.query_batch_size):
                q_batch = ep_queries[q_start : q_start + args.query_batch_size]
                B_q = len(q_batch)
                mb = q_builder.build_minibatch(q_batch, device=device)

                q_init_states = expand_states_for_batch(states_snap, B_q)
                hybrid.memory_bus.import_broadcast_state(mem_snap, B_q)

                ph_mod = getattr(hybrid.rwkv, "pointer_head", None)
                if ph_mod is not None:
                    ph_mod.start_traces()
                nce_hook.start_query_capture()
                try:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        hybrid.rwkv.clear_mac_context()
                        logits_list, _, delta_states, _ = hybrid.forward_tbptt(
                            token_chunks=mb["token_chunks"],
                            initial_states=q_init_states,
                            modality_dropout=0.0,
                            disable_knowledge_bank=True,
                            shuffle_bank=False,
                            reset_memory_bus=False,
                            disable_memory_bus=False,
                            q_valid_masks=mb.get("q_valid_masks"),
                            query_toks_cpu=mb.get("query_toks_cpu"),
                            force_read_boundary=mb["n_body_chunks"] - 1,
                            skip_vcro_append_from=mb["n_body_chunks"] - 1,
                        )
                finally:
                    nce_hook.stop_query_capture()
                    ptr_traces_b = ph_mod.stop_and_pop_traces() if ph_mod is not None else []

                # 1. Кросс-энтропия по токенам ответа (раздельно память и чистая математика)
                ce_ps, top1_b, val_ce_b = compute_per_sample_ce_and_acc(
                    logits_list, mb["target_chunks"], mb.get("val_mask_chunks"), val_boost=args.val_boost
                )
                ep_val_ce.append(val_ce_b)
                mem_w = torch.tensor(
                    [args.math_anchor_weight if fam == "clean_math_anchor" else 1.0 for fam in mb["families"]],
                    device=device,
                    dtype=torch.float32,
                )
                loss_ce = (ce_ps * mem_w).sum() / mem_w.sum().clamp_min(1e-6)

                # 2. Прямой InfoNCE на ретривер M+ на границе вопроса (c_idx = n_body_chunks - 1)
                loss_nce = torch.zeros((), device=device, dtype=torch.float32)
                r1_b, r4_b = None, None
                if args.infonce_weight > 0.0:
                    loss_nce, r1_b, r4_b = nce_hook.compute_infonce_and_recall(
                        boundary_idx=mb["n_body_chunks"] - 1,
                        target_chunk_indices=mb["target_chunk_indices"],
                        n_negatives=args.infonce_negs,
                        rng=rng,
                        device=device,
                    )

                # 3. Мягкий штраф нормы дельт
                loss_norm = torch.zeros((), device=device, dtype=torch.float32)
                if args.beta_norm > 0.0 and delta_states:
                    n_terms = [
                        d.float().pow(2).mean()
                        for dl in delta_states
                        for d in (dl if isinstance(dl, list) else [dl])
                        if isinstance(d, torch.Tensor)
                    ]
                    if n_terms:
                        loss_norm = torch.stack(n_terms).mean()

                loss_ptr_aux = torch.zeros((), device=device, dtype=torch.float32)
                if ph_mod is not None and ptr_traces_b and args.ptr_aux_weight > 0.0:
                    loss_ptr_aux, cr_v, cr_o, hm_v = ph_mod.compute_aux_loss(
                        ptr_traces_b, mb["target_chunks"], mb.get("val_mask_chunks")
                    )
                    if hm_v is not None:
                        ep_ptr_aux.append(float(loss_ptr_aux.detach().item()))
                        ep_ptr_mass.append(hm_v)
                    if cr_v is not None:
                        ep_ptr_val_c.append(cr_v)
                    if cr_o is not None:
                        ep_ptr_oth_c.append(cr_o)
                loss_total = loss_ce + args.infonce_weight * loss_nce + args.ptr_aux_weight * loss_ptr_aux + args.beta_norm * loss_norm
                (loss_total / float(args.grad_accum)).backward()

                hybrid.memory_bus.symbolic.engram.detach_session()
                hybrid.memory_bus.semantic.detach_session()
                hybrid.rwkv.clear_mac_context()

                # Сбор метрик мини-батча
                ce_vals = ce_ps.detach().cpu().tolist()
                for fam, cv in zip(mb["families"], ce_vals):
                    if fam == "clean_math_anchor":
                        ep_ce_math.append(cv)
                    else:
                        ep_ce_mem.append(cv)
                        ep_fam_ce.setdefault(fam, []).append(cv)
                if r1_b is not None:
                    ep_nce.append(float(loss_nce.detach().item()))
                    ep_r1.append(r1_b)
                    ep_r4.append(r4_b)
                vcro_picked = getattr(getattr(hybrid.memory_bus, "vcro", None), "last_picked_tags", None)
                if vcro_picked and len(vcro_picked) == len(mb["target_chunk_indices"]):
                    for b_i, tc_i in enumerate(mb["target_chunk_indices"]):
                        if tc_i >= 0:
                            ep_vcro_hit.append(1.0 if ((tc_i + 1) in vcro_picked[b_i]) else 0.0)
                ep_top1.append(top1_b)
                ep_clip.append(float(getattr(hybrid.ukb.reinjection, "last_sane_clip_frac", 0.0)))

                accum_cnt += 1
                if accum_cnt >= args.grad_accum:
                    gnorm = float(torch.nn.utils.clip_grad_norm_(all_train_params, 1.0).item())
                    if math.isfinite(gnorm):
                        optimizer.step()
                        scheduler.step()
                        global_step += 1
                        writer.add_scalar("03_stability/grad_norm_global", gnorm, global_step)
                    optimizer.zero_grad(set_to_none=True)
                    accum_cnt = 0

            t_query = time.perf_counter() - t_q0

            # --- ШАГ C: ОБУЧЕНИЕ ЗАПИСИ (Salience + Write-Reconstruction + Short E2E) ---
            w_rec_ce, w_rec_vce, w_rec_t1, w_rec_nce, w_e2e_ce, w_e2e_vce, w_sal_l = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            w_rare_rec, w_rout_skip = 100.0, 0.0
            did_write_step = False

            if args.salience_weight > 0.0 and prefill_write_feats:
                tgt_set = {
                    int(q["target_chunk_idx"]) for q in ep["queries"]
                    if int(q.get("target_chunk_idx", -1)) >= 0
                }
                loss_sal, sal_st = WriteTrainingEngine.compute_salience_step(
                    write_gate=write_gate,
                    write_feats=prefill_write_feats,
                    target_chunk_indices=tgt_set,
                    fn_weight=args.write_fn_weight,
                    keep_routine_copies=args.keep_routine_copies,
                    rng=rng,
                    device=device,
                )
                if loss_sal.requires_grad:
                    (loss_sal * float(args.salience_weight)).backward()
                    did_write_step = True
                w_sal_l = float(loss_sal.detach().item())
                w_rare_rec = float(sal_st.get("rare_recall_pct", 100.0))
                w_rout_skip = float(sal_st.get("routine_skip_pct", 0.0))

            if args.write_recon_weight > 0.0:
                try:
                    loss_rec, pure_rec_ce, w_rec_t1, w_rec_vce, w_rec_nce = WriteTrainingEngine.compute_write_reconstruction_loss(
                        hybrid=hybrid,
                        q_builder=q_builder,
                        ep=ep,
                        chunk_size=args.chunk_size,
                        batch_size=args.write_recon_batch,
                        n_mplus_distractors=args.recon_distractors,
                        prefill_mem_snap=mem_snap,
                        disable_rosa_prob=args.disable_rosa_recon_prob,
                        rng=rng,
                        device=device,
                    )
                    if loss_rec is not None and loss_rec.requires_grad:
                        (loss_rec * float(args.write_recon_weight)).backward()
                        w_rec_ce = float(pure_rec_ce)
                        did_write_step = True
                finally:
                    hybrid.memory_bus.symbolic.engram.detach_session()
                    hybrid.memory_bus.semantic.detach_session()

            if args.short_e2e_weight > 0.0:
                try:
                    loss_e2e, _, w_e2e_vce = WriteTrainingEngine.compute_short_e2e_write_loss(
                        hybrid=hybrid,
                        q_builder=q_builder,
                        ep=ep,
                        chunk_size=args.chunk_size,
                        n_distractors=args.short_e2e_distractors,
                        batch_size=args.short_e2e_batch,
                        attenuate_state_prob=0.5,
                        rng=rng,
                        device=device,
                    )
                    if loss_e2e is not None and loss_e2e.requires_grad:
                        (loss_e2e * float(args.short_e2e_weight)).backward()
                        w_e2e_ce = float(loss_e2e.detach().item())
                        did_write_step = True
                finally:
                    hybrid.memory_bus.symbolic.engram.detach_session()
                    hybrid.memory_bus.semantic.detach_session()

            if did_write_step:
                wg_gnorm = float(torch.nn.utils.clip_grad_norm_(all_train_params, 1.0).item())
                if math.isfinite(wg_gnorm):
                    optimizer.step()
                    scheduler.step()
                    global_step += 1
                    writer.add_scalar("03_stability/grad_norm_write_step", wg_gnorm, global_step)
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0

                tb_w = max(1, global_step)
                if args.write_recon_weight > 0.0:
                    writer.add_scalar("02_write/recon_ce", w_rec_ce, tb_w)
                    writer.add_scalar("02_write/recon_val_ce", w_rec_vce, tb_w)
                    writer.add_scalar("02_write/recon_top1_pct", w_rec_t1, tb_w)
                    writer.add_scalar("02_write/recon_infonce", w_rec_nce, tb_w)
                if args.short_e2e_weight > 0.0:
                    writer.add_scalar("02_write/short_e2e_ce", w_e2e_ce, tb_w)
                    writer.add_scalar("02_write/short_e2e_val_ce", w_e2e_vce, tb_w)
                if args.salience_weight > 0.0:
                    writer.add_scalar("02_write/salience_loss", w_sal_l, tb_w)
                    writer.add_scalar("02_write/salience_rare_recall_pct", w_rare_rec, tb_w)
                    writer.add_scalar("02_write/salience_routine_skip_pct", w_rout_skip, tb_w)
            if torch.cuda.is_available():
                vram_peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
                if ep["n_chunks"] >= 192 or vram_peak >= (args.vram_cap_gb - 0.4):
                    torch.cuda.empty_cache()
            else:
                vram_peak = 0.0
            ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)

            def _avg(xs: List[float], d: float = 0.0) -> float:
                return float(sum(xs) / len(xs)) if xs else d

            m_ce = _avg(ep_ce_mem)
            ma_ce = _avg(ep_ce_math)
            m_nce = _avg(ep_nce)
            m_r1 = _avg(ep_r1) * 100.0
            m_r4 = _avg(ep_r4) * 100.0
            m_t1 = _avg(ep_top1)
            m_clip = _avg(ep_clip) * 100.0

            # Логи в TensorBoard по номеру эпизода (и global_step)
            writer.add_scalar("01_loss/ce_memory", m_ce, ep_counter)
            if ep_ce_math:
                writer.add_scalar("01_loss/ce_math_anchor", ma_ce, ep_counter)
            if ep_nce:
                writer.add_scalar("01_loss/infonce_mplus", m_nce, ep_counter)
                writer.add_scalar("02_recall/mplus_r1_pct", m_r1, ep_counter)
                writer.add_scalar("02_recall/mplus_r4_pct", m_r4, ep_counter)
            writer.add_scalar("02_recall/top1_acc_pct", m_t1, ep_counter)
            if ep_val_ce:
                writer.add_scalar("02_recall/ce_exact_val", _avg(ep_val_ce), ep_counter)
            if ep_vcro_hit:
                writer.add_scalar("02_recall/vcro_hit_pct", _avg(ep_vcro_hit) * 100.0, ep_counter)
            if ep_ptr_aux:
                writer.add_scalar("01_loss/ptr_aux_loss", _avg(ep_ptr_aux), ep_counter)
            if ep_ptr_mass:
                writer.add_scalar("02_recall/ptr_hit_mass_pct", _avg(ep_ptr_mass) * 100.0, ep_counter)
            if ep_ptr_val_c:
                writer.add_scalar("03_memory/ptr_copy_on_val", _avg(ep_ptr_val_c), ep_counter)
            if ep_ptr_oth_c:
                writer.add_scalar("03_memory/ptr_copy_on_other", _avg(ep_ptr_oth_c), ep_counter)
            for fam, fvals in ep_fam_ce.items():
                writer.add_scalar(f"02_recall/ce_{fam}", _avg(fvals), ep_counter)

            writer.add_scalar("03_stability/sane_clip_pct", m_clip, ep_counter)
            writer.add_scalar("03_stability/sane_tau_mean", float(getattr(hybrid.ukb.reinjection, "last_sane_tau_mean", 0.0)), ep_counter)
            writer.add_scalar("03_stability/sane_beta_mean", float(getattr(hybrid.ukb.reinjection, "last_beta_mean", 0.0)), ep_counter)
            writer.add_scalar("03_stability/vwkv_w_preserve", float(getattr(hybrid.ukb.reinjection, "last_w_preserve_mean", 0.0)), ep_counter)
            for ml_k, ml_mod in getattr(hybrid.rwkv, "mac_readouts", {}).items():
                writer.add_scalar(f"03_memory/mac_gate_l{ml_k}", float(torch.tanh(ml_mod.gate.float()).item()), ep_counter)
            if getattr(hybrid.rwkv, "ds_msh", None) is not None:
                writer.add_scalar("03_memory/ds_msh_shift_mean", float(F.softplus(hybrid.rwkv.ds_msh.w_slow_shift_raw.float()).mean().item()), ep_counter)
            writer.add_scalar("03_memory/mplus_last_write_red", float(getattr(hybrid.memory_bus.semantic.archive, "last_write_redundancy", 0.0)), ep_counter)
            writer.add_scalar("03_stability/prefill_state_norm", prefill_s_norm, ep_counter)

            sym = hybrid.memory_bus.symbolic
            writer.add_scalar("03_memory/rosa_len_gain", float((0.05 + F.softplus(sym.rosa.len_gain.float())).item()), ep_counter)
            writer.add_scalar("03_memory/engram_gate", float(torch.tanh(sym.engram.gate.float()).item()), ep_counter)
            if hasattr(hybrid.memory_bus.semantic.archive, "logit_scale"):
                writer.add_scalar("03_memory/mplus_logit_scale", float(hybrid.memory_bus.semantic.archive.logit_scale.float().exp().item()), ep_counter)
            writer.add_scalar("03_memory/larimar_norm", float(hybrid.memory_bus.larimar.M_ep.float().norm().item()), ep_counter)

            writer.add_scalar("04_perf/prefill_sec", t_prefill, ep_counter)
            writer.add_scalar("04_perf/query_sec", t_query, ep_counter)
            writer.add_scalar("04_perf/vram_peak_gb", vram_peak, ep_counter)
            writer.add_scalar("04_perf/ram_mb", ram_mb, ep_counter)

            # Периодический жадный аудит реального воспроизведения фактов поверх префилла
            audit_hit_str = "—"
            if ep_counter == 1 or (args.audit_every_ep > 0 and ep_counter % args.audit_every_ep == 0):
                mem_only_q = [q for q in ep["queries"] if q.get("family") != "clean_math_anchor"]
                pick_q = mem_only_q[:3]
                if pick_q:
                    md_tbl, hit_pct = run_quick_recall_audit(
                        hybrid, rwkv_tok, q_builder, states_snap, mem_snap, pick_q, args.chunk_size, device=device
                    )
                    writer.add_text("samples/memory_sft_audit", f"### Ep {ep_counter} (step={global_step}, hit={hit_pct:.0f}%)\n{md_tbl}", ep_counter)
                    writer.add_scalar("02_recall/audit_greedy_hit_pct", hit_pct, ep_counter)
                    audit_hit_str = f"{hit_pct:.0f}%"

            with open(progress_md, "a", encoding="utf-8") as pf:
                pf.write(
                    f"| {ep_counter} | {global_step} | {ep['n_chunks']*args.chunk_size:,} | "
                    f"{m_ce:.4f} | {ma_ce:.4f} | {m_nce:.4f} | {m_r1:.1f}% | {m_r4:.1f}% | "
                    f"{m_t1:.1f}% | {m_clip:.1f}% | {prefill_s_norm:.1f} | {audit_hit_str} | {vram_peak:.2f}G |\n"
                )
                pf.flush()

            pbar.update(1)
            pbar.set_postfix({
                "ce_m": f"{m_ce:.3f}",
                "nce": f"{m_nce:.2f}",
                "R@1": f"{m_r1:.0f}%",
                "R@4": f"{m_r4:.0f}%",
                "t1": f"{m_t1:.1f}%",
                "vram": f"{vram_peak:.1f}G",
            })

            # Чекпоинтинг
            now_t = time.monotonic()
            if (ep_counter % args.save_every_ep == 0) or (now_t - last_time_save >= 1800.0):
                last_time_save = now_t
                save_phase25_checkpoint(
                    hybrid, global_step, ep_counter, m_ce,
                    os.path.join(args.out_dir, f"phase2_5_ep_{ep_counter:05d}.pt"),
                )
                save_phase25_checkpoint(
                    hybrid, global_step, ep_counter, m_ce,
                    os.path.join(args.out_dir, "phase2_5_last.pt"),
                )
                if m_ce > 0.0 and m_ce < best_mem_ce:
                    best_mem_ce = m_ce
                    save_phase25_checkpoint(
                        hybrid, global_step, ep_counter, m_ce,
                        os.path.join(args.out_dir, "phase2_5_best.pt"),
                    )

    save_phase25_checkpoint(
        hybrid, global_step, ep_counter, best_mem_ce if math.isfinite(best_mem_ce) else 0.0,
        os.path.join(args.out_dir, "phase2_5_last.pt"),
    )
    writer.close()
    print("\n[Done] Фаза 2.5 (Memory SFT) завершена!")


if __name__ == "__main__":
    train_phase2_memory_sft()