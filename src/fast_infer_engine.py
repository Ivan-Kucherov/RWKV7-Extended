# src\fast_infer_engine.py
# fast_infer_engine.py
from __future__ import annotations

import os
import sys
import time
import copy
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from model import (
    RWKV7aLM,
    K2HorizonKnowledgeBank,
    HybridRWKV7KnowledgeBank,
    load_rwkv7_from_safetensors,
    load_rwkv7_fast_infer_cuda,
    rwkv7_op,
)


@dataclass
class AblationConfig:
    name: str = "M7_Full"
    enable_rosa: bool = True
    enable_engram: bool = True
    enable_semantic: bool = True
    enable_larimar: bool = True
    enable_k2: bool = True
    shuffle_k2: bool = False
    enable_arith: bool = True

    @property
    def use_symbolic(self) -> bool:
        return self.enable_rosa or self.enable_engram

    @property
    def use_chunk_memory(self) -> bool:
        return self.enable_semantic or self.enable_larimar

    @property
    def use_chunk_update(self) -> bool:
        return self.enable_k2 or self.use_chunk_memory


@dataclass
class GenerationResult:
    task_idx: int
    text: str
    token_ids: List[int]
    num_tokens: int
    truncated: bool
    loop_detected: bool
    arith_triggers: int
    time_sec: float


def _sync_cg_states(hybrid: HybridRWKV7KnowledgeBank, states: List[Dict[str, Any]], slot_indices: Optional[List[int]] = None):
    """Синхронизирует обновлённые матрицы состояния (после K2 / ALU / сброса слота) с буферами CUDA Graph."""
    B = states[0]["att"]["att"].shape[0]
    for cg_attr in ("_cg_cache", "_cg_split_cache"):
        cg_dict = getattr(hybrid.rwkv, cg_attr, None)
        if not isinstance(cg_dict, dict):
            continue
        for cache in cg_dict.values():
            c_st = cache.get("states")
            if not c_st or c_st[0]["att"]["att"].shape[0] != B:
                continue
            if c_st[0]["att"]["att"].data_ptr() == states[0]["att"]["att"].data_ptr():
                continue
            for l in range(hybrid.n_layer):
                if slot_indices is None:
                    c_st[l]["att"]["shift"].copy_(states[l]["att"]["shift"])
                    c_st[l]["att"]["att"].copy_(states[l]["att"]["att"])
                    c_st[l]["ffn"]["shift"].copy_(states[l]["ffn"]["shift"])
                else:
                    for b in slot_indices:
                        c_st[l]["att"]["shift"][b].copy_(states[l]["att"]["shift"][b])
                        c_st[l]["att"]["att"][b].copy_(states[l]["att"]["att"][b])
                        c_st[l]["ffn"]["shift"][b].copy_(states[l]["ffn"]["shift"][b])


class FastHybridInferenceEngine:
    """
    Высокопроизводительный движок инференса для HybridRWKV7KnowledgeBank:
      - Custom CUDA WKV-7 (bf16 I/O + in-place fp32 state)
      - Полный двойной CUDA Graph (g_early + g_deep)
      - Fused GPU sampling из Albatross
      - Continuous Batching с фиксированным B (без пересоздания графов)
      - Prefix State Cache для длинных контекстов (32k / 64k)
    """
    def __init__(
        self,
        hybrid: HybridRWKV7KnowledgeBank,
        tokenizer: Any,
        device: str = "cuda",
        chunk_size: int = 128,
    ):
        self.hybrid = hybrid
        self.tokenizer = tokenizer
        self.device = device
        self.chunk_size = chunk_size
        self.has_fast_cuda = load_rwkv7_fast_infer_cuda(verbose=False)
        self._rand_states_cache: Dict[int, torch.Tensor] = {}
        self.prof: Dict[str, float] = {}
        self.reset_profiler()

        self.hybrid.eval()
        # Выгружаем неиспользуемые в инференсе таблицы K2 и ROSA в CPU RAM
        k2_hf = getattr(self.hybrid.knowledge_bank, "hf_model", None)
        if k2_hf is not None:
            if hasattr(k2_hf, "lm_head"):
                k2_hf.lm_head.to("cpu")
            if hasattr(k2_hf, "model") and hasattr(k2_hf.model, "embed_tokens"):
                k2_hf.model.embed_tokens.to("cpu")
        if self.hybrid.memory_bus is not None and self.hybrid.memory_bus.symbolic.rosa._frozen_emb_ref:
            self.hybrid.memory_bus.symbolic.rosa.rosa_embed.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def reset_profiler(self) -> None:
        self.prof = {
            "gen_steps": 0.0,
            "gen_tokens": 0.0,
            "t_rwkv_step": 0.0,
            "t_sample": 0.0,
            "t_arith": 0.0,
            "t_chunk_upd": 0.0,
            "chunk_upd_calls": 0.0,
            "t_prefill_rwkv": 0.0,
            "t_prefill_chunk_upd": 0.0,
            "prefill_tokens": 0.0,
        }
        if self.hybrid.memory_bus is not None:
            sym = self.hybrid.memory_bus.symbolic
            sym.enable_profile = True
            sym.prof_rosa_sec = 0.0
            sym.prof_engram_sec = 0.0
            sym.prof_calls = 0

    def get_profiler_summary(self) -> Dict[str, float]:
        steps = max(1.0, self.prof["gen_steps"])
        chk_calls = max(1.0, self.prof["chunk_upd_calls"])
        rosa_s = 0.0
        eng_s = 0.0
        sym_calls = 1.0
        if self.hybrid.memory_bus is not None:
            sym = self.hybrid.memory_bus.symbolic
            rosa_s = float(getattr(sym, "prof_rosa_sec", 0.0))
            eng_s = float(getattr(sym, "prof_engram_sec", 0.0))
            sym_calls = max(1.0, float(getattr(sym, "prof_calls", 0)))
        return {
            "rwkv_step_ms": (self.prof["t_rwkv_step"] / steps) * 1000.0,
            "rosa_call_ms": (rosa_s / sym_calls) * 1000.0,
            "engram_call_ms": (eng_s / sym_calls) * 1000.0,
            "sample_step_ms": (self.prof["t_sample"] / steps) * 1000.0,
            "arith_step_ms": (self.prof["t_arith"] / steps) * 1000.0,
            "chunk_upd_ms": (self.prof["t_chunk_upd"] / chk_calls) * 1000.0 if self.prof["chunk_upd_calls"] > 0 else 0.0,
            "prefill_tok_s": self.prof["prefill_tokens"] / max(1e-6, self.prof["t_prefill_rwkv"] + self.prof["t_prefill_chunk_upd"]) if self.prof["prefill_tokens"] > 0 else 0.0,
        }

    def apply_ablation(self, cfg: AblationConfig) -> None:
        self.hybrid.enable_arith_module = cfg.enable_arith
        if self.hybrid.memory_bus is not None:
            self.hybrid.memory_bus.symbolic.enable_rosa = cfg.enable_rosa
            self.hybrid.memory_bus.symbolic.enable_engram = cfg.enable_engram
            self.hybrid.memory_bus.enable_semantic = cfg.enable_semantic
            self.hybrid.memory_bus.enable_larimar = cfg.enable_larimar

    def _get_rand_states(self, B: int, seed: int = 42) -> torch.Tensor:
        if B not in self._rand_states_cache:
            self._rand_states_cache[B] = torch.ops.rwkv7_fast_infer.setup_rand(seed, B)
        return self._rand_states_cache[B]

    def _sample_batch(
        self,
        logits: torch.Tensor,
        penalties: Optional[torch.Tensor],
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        frequency_penalty: float,
        penalty_decay: float,
        seed: int = 42,
    ) -> torch.Tensor:
        if temperature <= 1e-4:
            if penalties is not None and (presence_penalty > 0.0 or frequency_penalty > 0.0):
                adj = logits.float() - penalties
                toks = torch.argmax(adj, dim=-1)
                # Обновление штрафов для greedy при необходимости
                penalties.mul_(penalty_decay)
                for b in range(toks.shape[0]):
                    tid = int(toks[b].item())
                    if tid >= 256:
                        penalties[b, tid] += presence_penalty if penalties[b, tid] == 0 else frequency_penalty
                return toks.to(torch.long)
            return torch.argmax(logits, dim=-1).to(torch.long)

        logits_f32 = logits.float().contiguous()
        B = logits_f32.shape[0]
        if self.has_fast_cuda:
            r_states = self._get_rand_states(B, seed=seed)
            if penalties is not None and (presence_penalty > 0.0 or frequency_penalty > 0.0):
                toks = torch.ops.rwkv7_fast_infer.batch_sampling_repetition_temperature_topk_topp(
                    logits_f32, penalties, r_states,
                    presence_penalty, frequency_penalty, penalty_decay,
                    temperature, top_k, top_p, 256,
                )
            else:
                toks = torch.ops.rwkv7_fast_infer.batch_sampling_temperature_topk_topp(
                    logits_f32, r_states, temperature, top_k, top_p,
                )
            return toks.to(torch.long)

        # Fallback на PyTorch
        if penalties is not None and (presence_penalty > 0.0 or frequency_penalty > 0.0):
            logits_f32 = logits_f32 - penalties
        scaled = logits_f32 / temperature
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            remove_mask = cum_probs > top_p
            remove_mask[:, 1:] = remove_mask[:, :-1].clone()
            remove_mask[:, 0] = False
            scaled = scaled.scatter(1, sorted_idx, sorted_logits.masked_fill(remove_mask, -float("inf")))
        probs = torch.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    @torch.inference_mode()
    def prefill_prefix(
        self,
        token_ids: List[int],
        cfg: AblationConfig,
        initial_states: Optional[List[Dict[str, Any]]] = None,
        reset_memory: bool = True,
        return_last_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], List[Dict[str, Any]], List[torch.Tensor], Optional[Dict[str, Any]]]:
        """
        Быстрый префилл последовательности произвольной длины (до 64k+ токенов) при B=1
        с пропуском rwkv.head на всех промежуточных токенах.
        Возвращает (last_logits, states, layer_hiddens, mem_snapshot).
        """
        self.apply_ablation(cfg)
        use_mem_bus = (self.hybrid.memory_bus is not None) and (cfg.use_symbolic or cfg.use_chunk_memory)
        if use_mem_bus and reset_memory:
            self.hybrid.memory_bus.reset_session()
        sym_hook = (self.hybrid.memory_bus.apply_symbolic_step if (self.hybrid.memory_bus is not None and cfg.use_symbolic) else None)

        if initial_states is None:
            states = self.hybrid.rwkv.get_initial_states(1, self.device, dtype=torch.bfloat16)
            for st in states:
                st["att"]["att"] = st["att"]["att"].float()
        else:
            states = [
                {
                    "att": {"shift": st["att"]["shift"].clone(), "att": st["att"]["att"].clone()},
                    "ffn": {"shift": st["ffn"]["shift"].clone()},
                }
                for st in initial_states
            ]

        L = len(token_ids)
        logits = None
        hiddens = []
        tok_tensor_all = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        tok_cpu_all = torch.tensor(token_ids, dtype=torch.long, device="cpu").unsqueeze(0)

        self.hybrid.rwkv._collect_chunk_means = cfg.use_chunk_update
        self.hybrid.rwkv._capture_token_hiddens = cfg.use_chunk_memory
        for l in range(self.hybrid.n_layer):
            self.hybrid.rwkv.blocks[l].att._inplace_wkv = True
        try:
            for start in range(0, L, self.chunk_size):
                end = min(L, start + self.chunk_size)
                is_last_chunk = (end == L)
                p_chunk = tok_tensor_all[:, start:end]
                p_cpu = tok_cpu_all[:, start:end]
                self.hybrid.rwkv._last_chunk_means = None
                self.hybrid.rwkv._last_token_hiddens = None
                t_p0 = time.perf_counter()
                logits, states, _, _, hiddens = self.hybrid.rwkv(
                    idx=p_chunk,
                    states=states,
                    return_layer_hiddens=cfg.use_chunk_update or is_last_chunk,
                    symbolic_contour=sym_hook,
                    compute_logits=(return_last_logits and is_last_chunk),
                    last_token_only=True,
                    tok_cpu=p_cpu,
                )
                self.prof["t_prefill_rwkv"] += time.perf_counter() - t_p0
                self.prof["prefill_tokens"] += float(end - start)
                if cfg.use_chunk_update and (end - start == self.chunk_size or is_last_chunk):
                    t_pc0 = time.perf_counter()
                    states, _ = self.hybrid.forward_chunk_knowledge(
                        current_states=states,
                        layer_hiddens=hiddens,
                        disable_knowledge_bank=(not cfg.enable_k2),
                        shuffle_bank=cfg.shuffle_k2,
                        disable_memory_bus=(not cfg.use_chunk_memory),
                        chunk_tok_cpu=p_cpu,
                        query_tok_cpu=(p_cpu if is_last_chunk else None),
                        write_only=(not is_last_chunk),
                        skip_vcro_append=is_last_chunk,
                    )
                    self.prof["t_prefill_chunk_upd"] += time.perf_counter() - t_pc0
        finally:
            for l in range(self.hybrid.n_layer):
                self.hybrid.rwkv.blocks[l].att._inplace_wkv = False

        mem_snap = self.hybrid.memory_bus.export_session_state() if use_mem_bus else None
        return (logits[:, -1, :] if logits is not None else None), states, hiddens, mem_snap

    def _prefill_single_slot(
        self,
        slot_b: int,
        token_ids: List[int],
        states: List[Dict[str, Any]],
        cfg: AblationConfig,
        prefix_states: Optional[List[Dict[str, Any]]] = None,
        prefix_mem_snap: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Префиллит одну задачу и записывает её состояние строго в слот slot_b батча."""
        use_sym = (self.hybrid.memory_bus is not None) and cfg.use_symbolic
        use_mb = (self.hybrid.memory_bus is not None) and (cfg.use_symbolic or cfg.use_chunk_memory)
        if use_mb:
            # Сбрасываем только нужный слот памяти (для prefix_mem_snap предварительно копируем его)
            if prefix_mem_snap is None:
                mask = [i == slot_b for i in range(states[0]["att"]["att"].shape[0])]
                self.hybrid.memory_bus.reset_slots(mask)

        # Копируем стартовое состояние в B=1 буфер для быстрого префилла
        if prefix_states is not None:
            st1 = [
                {
                    "att": {"shift": st["att"]["shift"][0:1].clone(), "att": st["att"]["att"][0:1].clone()},
                    "ffn": {"shift": st["ffn"]["shift"][0:1].clone()},
                }
                for st in prefix_states
            ]
        else:
            st1 = self.hybrid.rwkv.get_initial_states(1, self.device, dtype=torch.bfloat16)
            for st in st1:
                st["att"]["att"] = st["att"]["att"].float()

        # Для изоляции слотов памяти при префилле задачи (когда prefix_mem_snap is None) используем прямой проход по чанкам
        # (ROSA/Engram при B=1 пишут в слот 0 — поэтому при B > 1 копируем их состояние в slot_b, если нужно;
        # ещё чище: прогоняем все промпты одного батча через prefill_slot_inplace).
        L = len(token_ids)
        tok_t = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        tok_c = torch.tensor(token_ids, dtype=torch.long, device="cpu").unsqueeze(0)
        sym_hook = None
        if use_sym:
            # Временно перенаправляем запись ROSA/Engram в slot_b
            mb = self.hybrid.memory_bus
            mb.symbolic.rosa._ensure_slot = slot_b
            sym_hook = lambda h, tids, tok_cpu=None: self._apply_sym_single_slot(slot_b, h, tids, tok_cpu)

        logits_last = None
        for l in range(self.hybrid.n_layer):
            self.hybrid.rwkv.blocks[l].att._inplace_wkv = True
        try:
            for start in range(0, L, self.chunk_size):
                end = min(L, start + self.chunk_size)
                is_last = (end == L)
                logits_c, st1, _, _, hiddens1 = self.hybrid.rwkv(
                    idx=tok_t[:, start:end],
                    states=st1,
                    return_layer_hiddens=(cfg.use_chunk_update or is_last),
                    symbolic_contour=sym_hook,
                    compute_logits=is_last,
                    last_token_only=True,
                    tok_cpu=tok_c[:, start:end],
                )
                if is_last:
                    logits_last = logits_c[0, -1, :]
                if cfg.use_chunk_update and (end - start == self.chunk_size or is_last):
                    # Для K2-only можно обновить напрямую (без мутации других слотов memory_bus)
                    if cfg.enable_k2 and not cfg.use_chunk_memory:
                        st1, _ = self.hybrid.forward_chunk_knowledge(
                            current_states=st1,
                            layer_hiddens=hiddens1,
                            disable_knowledge_bank=False,
                            shuffle_bank=cfg.shuffle_k2,
                            disable_memory_bus=True,
                        )
        finally:
            for l in range(self.hybrid.n_layer):
                self.hybrid.rwkv.blocks[l].att._inplace_wkv = False

        for l in range(self.hybrid.n_layer):
            states[l]["att"]["shift"][slot_b].copy_(st1[l]["att"]["shift"][0])
            states[l]["att"]["att"][slot_b].copy_(st1[l]["att"]["att"][0])
            states[l]["ffn"]["shift"][slot_b].copy_(st1[l]["ffn"]["shift"][0])
        return logits_last

    def _apply_sym_single_slot(self, slot_b: int, hidden: torch.Tensor, token_ids: torch.Tensor, tok_cpu: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Применяет символьный контур (ROSA/Engram) строго к изолированному слоту slot_b при B=1 префилле."""
        sym = self.hybrid.memory_bus.symbolic
        if (not sym.enable_rosa) and (not sym.enable_engram):
            return hidden
        if tok_cpu is None:
            tok_cpu = token_ids.detach().to("cpu", dtype=torch.int64)
        T = tok_cpu.shape[1]

        if sym.enable_rosa:
            rosa = sym.rosa
            from src.memory.symbolic_contour import _FallbackSuffixAutomaton
            with rosa._lock:
                while len(rosa._sams) <= slot_b:
                    rosa._sams.append(_FallbackSuffixAutomaton(max_undo_chunks=32))
                sam = rosa._sams[slot_b]
                pred_out = torch.zeros((1, T), dtype=torch.int64)
                len_out = torch.zeros((1, T), dtype=torch.float32)
                occ_out = torch.zeros((1, T), dtype=torch.float32)
                for t, tok in enumerate(tok_cpu[0].tolist()):
                    p_tok, m_len, m_occ = sam.step(int(tok))
                    if p_tok >= 0 and m_len > 0:
                        pred_out[0, t] = p_tok
                        len_out[0, t] = float(m_len)
                        occ_out[0, t] = float(m_occ)
            pred_t = pred_out.to(device=hidden.device, non_blocking=True)
            ml = len_out.to(device=hidden.device, non_blocking=True)
            oc = occ_out.to(device=hidden.device, non_blocking=True)
            proj_dt = rosa.in_proj.weight.dtype
            if rosa._frozen_emb_ref:
                emb = rosa.in_proj(rosa._frozen_emb_ref[0](pred_t).to(dtype=proj_dt)).clamp(-rosa.deepembed_clamp, rosa.deepembed_clamp)
            else:
                emb = rosa.rosa_embed(pred_t).to(dtype=proj_dt).clamp(-rosa.deepembed_clamp, rosa.deepembed_clamp)
            delta = rosa.out_proj(emb)
            has_m = (ml >= 2.0).float()
            gate = torch.sigmoid(
                (0.05 + F.softplus(rosa.len_gain.float())) * torch.log1p(ml)
                - F.softplus(rosa.occ_scale.float()) * torch.log1p(oc)
                + rosa.len_bias.float()
            ) * has_m
            hidden = hidden + (gate.unsqueeze(-1) * delta.float()).to(dtype=hidden.dtype)

        if sym.enable_engram:
            eng = sym.engram
            eng.flush_pending_writes()
            with eng._lock:
                eng._ensure_batch_slots(slot_b + 1)
                row = tok_cpu
                prev = eng._prev_tokens_per_b[slot_b]
                comb = torch.cat([prev, row], dim=1) if prev is not None else row
                eng._prev_tokens_per_b[slot_b] = comb[:, -2:].detach().clone()
                t_prev1 = F.pad(comb, (1, 0), value=0)[:, :-1]
                t_prev2 = F.pad(comb, (2, 0), value=0)[:, :-2]
                base_h = ((t_prev2 * 1000003) ^ (t_prev1 * 65537) ^ comb)[:, -T:]
                slots_s = ((base_h.unsqueeze(-1) * eng._hash_salts_cpu[:eng.num_heads].view(1, 1, eng.num_heads)) >> 16).abs() % eng.num_slots
                retr_cpu = eng._tables[slot_b][slots_s[0]].mean(dim=1).unsqueeze(0)
            proj_dt = eng.read_proj.weight.dtype
            retr = retr_cpu.to(device=hidden.device, dtype=proj_dt, non_blocking=True)
            key = eng.key_proj(retr)
            hp = hidden.to(dtype=proj_dt)
            nh = hp * torch.rsqrt(hp.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dtype=proj_dt)
            nk = key * torch.rsqrt(key.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dtype=proj_dt)
            ctx_raw = (nh * nk).sum(dim=-1, keepdim=True) / (eng.hidden_size ** 0.5)
            ctx_gate = torch.sigmoid(ctx_raw.abs().clamp_min(1e-6).sqrt() * ctx_raw.sign()).to(dtype=proj_dt)
            delta = ctx_gate * eng.read_proj(retr).clamp(-eng.key_clamp, eng.key_clamp)
            hidden = hidden + (torch.tanh(eng.gate.float()).to(dtype=proj_dt) * delta).to(dtype=hidden.dtype)
            w_cpu = eng.write_proj(hp).clamp(-eng.key_clamp, eng.key_clamp).to(device="cpu", dtype=eng.table.dtype)
            with eng._lock:
                ps = slots_s[0].reshape(-1)
                wv = w_cpu[0].unsqueeze(1).expand(-1, eng.num_heads, -1).reshape(-1, eng.engram_dim)
                eng._tables[slot_b][ps] = 0.5 * eng._tables[slot_b][ps] + 0.5 * wv

        return hidden

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts: List[str],
        cfg: AblationConfig,
        batch_size: int = 8,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.9,
        top_k: int = 0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        penalty_decay: float = 0.996,
        stop_strings: Tuple[str, ...] = ("\n\nUser:", "</answer>", "<|endoftext|>"),
        prefix_states: Optional[List[Dict[str, Any]]] = None,
        prefix_mem_snap: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> List[GenerationResult]:
        """
        Continuous Batching фиксированного размера B (или волновой режим при наличии общего prefix_states).
        """
        n_tasks = len(prompts)
        if n_tasks == 0:
            return []

        # При общем длинном префиксе прогоняем синхронными волнами размера B для 100% изоляции памяти
        if (prefix_states is not None or prefix_mem_snap is not None) and n_tasks > batch_size:
            all_res: List[GenerationResult] = []
            for w_start in range(0, n_tasks, batch_size):
                wave_prompts = prompts[w_start : w_start + batch_size]
                wave_res = self.generate_batch(
                    prompts=wave_prompts,
                    cfg=cfg,
                    batch_size=len(wave_prompts),
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                    penalty_decay=penalty_decay,
                    stop_strings=stop_strings,
                    prefix_states=prefix_states,
                    prefix_mem_snap=prefix_mem_snap,
                    seed=seed + w_start,
                )
                for r in wave_res:
                    r.task_idx += w_start
                    all_res.append(r)
            return all_res

        self.apply_ablation(cfg)
        B = min(max(1, batch_size), n_tasks)
        results: List[Optional[GenerationResult]] = [None] * n_tasks
        eos_id = getattr(self.tokenizer, "eos_token_id", 0) or 0
        win_len = getattr(self.hybrid.arith_module, "win_len", 32) if getattr(self.hybrid, "arith_module", None) is not None else 32

        states = self.hybrid.rwkv.get_initial_states(B, self.device, dtype=torch.bfloat16)
        for st in states:
            st["att"]["att"] = st["att"]["att"].float()

        use_mem_bus = (self.hybrid.memory_bus is not None) and (cfg.use_symbolic or cfg.use_chunk_memory)
        if use_mem_bus:
            if prefix_mem_snap is not None:
                self.hybrid.memory_bus.import_broadcast_state(prefix_mem_snap, B)
            else:
                self.hybrid.memory_bus.reset_session()

        sym_hook = (self.hybrid.memory_bus.apply_symbolic_step if (self.hybrid.memory_bus is not None and cfg.use_symbolic) else None)
        use_pen = (presence_penalty > 0.0 or frequency_penalty > 0.0)
        penalties = torch.zeros((B, self.hybrid.rwkv.vocab_size), dtype=torch.float32, device=self.device) if use_pen else None

        prompt_ids_all = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]

        slot_task: List[int] = [-1] * B
        slot_tokens: List[List[int]] = [[] for _ in range(B)]
        slot_prompt_tail: List[List[int]] = [[] for _ in range(B)]
        slot_start_t: List[float] = [0.0] * B
        slot_trigs: List[int] = [0] * B
        slot_active: List[bool] = [False] * B

        cur_logits = torch.zeros((B, self.hybrid.rwkv.vocab_size), dtype=torch.bfloat16, device=self.device)
        next_queue_idx = 0

        def _assign_slot(b: int) -> bool:
            nonlocal next_queue_idx
            if next_queue_idx >= n_tasks:
                slot_active[b] = False
                slot_task[b] = -1
                return False
            t_idx = next_queue_idx
            next_queue_idx += 1
            pids = prompt_ids_all[t_idx]
            slot_task[b] = t_idx
            slot_tokens[b] = []
            slot_prompt_tail[b] = pids[-win_len:]
            slot_start_t[b] = time.perf_counter()
            slot_trigs[b] = 0
            slot_active[b] = True
            if penalties is not None:
                penalties[b].zero_()
            lg = self._prefill_single_slot(
                b, pids, states, cfg, prefix_states=prefix_states, prefix_mem_snap=prefix_mem_snap
            )
            cur_logits[b].copy_(lg)
            return True

        for b in range(B):
            _assign_slot(b)
        _sync_cg_states(self.hybrid, states)

        global_step = 0
        while any(slot_active):
            t_s0 = time.perf_counter()
            next_tok = self._sample_batch(
                cur_logits, penalties, temperature, top_p, top_k,
                presence_penalty, frequency_penalty, penalty_decay, seed=seed,
            )
            tok_cpu = next_tok.to("cpu", dtype=torch.long).unsqueeze(1)
            tok_list = tok_cpu[:, 0].tolist()
            self.prof["t_sample"] += time.perf_counter() - t_s0

            for b in range(B):
                if not slot_active[b]:
                    continue
                tid = int(tok_list[b])
                done = False
                truncated = False
                loop_det = False

                if tid == 0 or tid == eos_id:
                    done = True
                else:
                    slot_tokens[b].append(tid)
                    self.prof["gen_tokens"] += 1.0
                    n_gen = len(slot_tokens[b])
                    if n_gen >= 4 and n_gen % 4 == 0:
                        tail = self.tokenizer.decode(slot_tokens[b][-16:], skip_special_tokens=False)
                        if any(s in tail for s in stop_strings):
                            done = True
                        elif "</think>" in tail or "\\boxed{" in tail:
                            full_txt = self.tokenizer.decode(slot_tokens[b], skip_special_tokens=False)
                            if "</think>" in full_txt:
                                _, after_t = full_txt.split("</think>", 1)
                                if ("\\boxed{" in after_t and "}" in after_t.split("\\boxed{", 1)[1] and ("\n" in tail or tail.endswith("."))) or len(after_t) > 400:
                                    done = True
                    if (not done) and n_gen >= 128 and n_gen % 32 == 0:
                        w128 = slot_tokens[b][-128:]
                        ng = [tuple(w128[j : j + 8]) for j in range(len(w128) - 8)]
                        if len(set(ng)) / max(1, len(ng)) < 0.45:
                            done = True
                            loop_det = True
                            truncated = True
                    if (not done) and n_gen >= max_new_tokens:
                        done = True
                        truncated = True

                if done:
                    t_idx = slot_task[b]
                    txt = self.tokenizer.decode(slot_tokens[b], skip_special_tokens=False)
                    results[t_idx] = GenerationResult(
                        task_idx=t_idx,
                        text=txt,
                        token_ids=list(slot_tokens[b]),
                        num_tokens=len(slot_tokens[b]),
                        truncated=truncated,
                        loop_detected=loop_det,
                        arith_triggers=slot_trigs[b],
                        time_sec=round(time.perf_counter() - slot_start_t[b], 3),
                    )
                    slot_active[b] = False
                    slot_task[b] = -1

            if (not any(slot_active)) and (next_queue_idx >= n_tasks):
                break

            # Сначала прогоняем шаг RWKV для продолжающихся слотов
            t_r0 = time.perf_counter()
            nx = next_tok.unsqueeze(1)
            logits_step, states, _, _, hiddens = self.hybrid.rwkv(
                idx=nx,
                states=states,
                return_layer_hiddens=(cfg.enable_arith or cfg.use_chunk_update),
                symbolic_contour=sym_hook,
                tok_cpu=tok_cpu,
            )
            cur_logits = logits_step[:, -1, :].clone()
            self.prof["t_rwkv_step"] += time.perf_counter() - t_r0
            self.prof["gen_steps"] += 1.0
            global_step += 1

            # 1. Арифметический модуль (только по активным слотам)
            if cfg.enable_arith and getattr(self.hybrid, "arith_module", None) is not None and any(slot_active):
                t_a0 = time.perf_counter()
                g_probs = torch.sigmoid(self.hybrid.arith_module.predict_gate(hiddens).float())
                active_t = torch.tensor(slot_active, device=self.device, dtype=torch.bool)
                trig_mask = ((g_probs > self.hybrid.arith_gate_threshold) & active_t).float()
                if (trig_mask > 0.5).any():
                    win_rows = []
                    for b in range(B):
                        hist = (slot_prompt_tail[b] + slot_tokens[b])[-win_len:]
                        if len(hist) < win_len:
                            hist = [0] * (win_len - len(hist)) + hist
                        win_rows.append(hist)
                        if trig_mask[b].item() > 0.5:
                            slot_trigs[b] += 1
                    win_ids = torch.tensor(win_rows, dtype=torch.long, device=self.device)
                    recent_emb = self.hybrid.rwkv.emb(win_ids).detach()
                    states, _, _ = self.hybrid.apply_arithmetic_step(
                        states, hiddens, override_trigger_mask=trig_mask, recent_embeds=recent_emb,
                    )
                    _sync_cg_states(self.hybrid, states)
                self.prof["t_arith"] += time.perf_counter() - t_a0

            # 2. Межчанковый вызов K2-Horizon / Семантической памяти + Larimar
            if cfg.use_chunk_update and (global_step % self.chunk_size == 0) and any(slot_active):
                t_c0 = time.perf_counter()
                states, _ = self.hybrid.forward_chunk_knowledge(
                    current_states=states,
                    layer_hiddens=hiddens,
                    disable_knowledge_bank=(not cfg.enable_k2),
                    shuffle_bank=cfg.shuffle_k2,
                    disable_memory_bus=(not cfg.use_chunk_memory),
                )
                _sync_cg_states(self.hybrid, states)
                self.prof["t_chunk_upd"] += time.perf_counter() - t_c0
                self.prof["chunk_upd_calls"] += 1.0

            # 3. Переназначение освободившихся слотов строго ПОСЛЕ rwkv/arith/chunk_update
            reassigned: List[int] = []
            if next_queue_idx < n_tasks:
                for b in range(B):
                    if not slot_active[b]:
                        if _assign_slot(b):
                            reassigned.append(b)
            if reassigned:
                _sync_cg_states(self.hybrid, states, slot_indices=reassigned)

        if self.hybrid.memory_bus is not None:
            self.hybrid.memory_bus.symbolic.engram.flush_pending_writes()

        return [r for r in results if r is not None]

# =============================================================================
# МИКРОБЕНЧМАРК: ТОЧНОСТЬ ЯДРА + СКОРОСТЬ B=1 / B=8 / PREFILL 16K
# =============================================================================
def run_self_benchmark():
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from configuration_k2_horizon import K2HorizonConfig
    from modeling_k2_horizon import K2HorizonForCausalLM
    from src.rwkv_lora import load_rwkv_and_lora_from_ckpt

    parser = argparse.ArgumentParser(description="Микробенчмарк быстрого инференса RWKV-7 + модулей")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gen_tokens", type=int, default=128)
    parser.add_argument("--prefill_len", type=int, default=16384)
    args = parser.parse_args()

    device = "cuda"
    print("=== [1/3] Проверка JIT-компиляции и численной точности rwkv7_fast_infer ===")
    ok = load_rwkv7_fast_infer_cuda(verbose=True)
    assert ok, "Не удалось скомпилировать rwkv7_fast_infer!"

    torch.manual_seed(0)
    B, T, C, H = 4, 17, 2048, 32
    r = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.2
    w = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.2
    v = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.2
    a = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.1
    b = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.1
    st0 = torch.randn(B, H, 64, 64, device=device, dtype=torch.float32) * 0.1

    with torch.no_grad():
        y_ref, st_ref = rwkv7_op(r, w, k, v, a, b, state=st0.clone(), head_size=64, force_jit=True)
        y_fast, st_fast = rwkv7_op(r, w, k, v, a, b, state=st0.clone(), head_size=64, force_jit=False)
    diff_y = (y_ref.float() - y_fast.float()).abs().max().item()
    diff_s = (st_ref.float() - st_fast.float()).abs().max().item()
    print(f"  ✓ Parity check (B={B}, T={T}): max_abs_diff(y)={diff_y:.2e}, max_abs_diff(state)={diff_s:.2e}")

    print("\n=== [2/3] Загрузка модели и замер пропускной способности ===")
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model = rwkv_model.to(device=device, dtype=torch.bfloat16)

    k2_model = K2HorizonForCausalLM(K2HorizonConfig())
    sf = os.path.join(args.k2_path, "model-00000-of-00001.safetensors")
    if os.path.exists(sf):
        k2_model.load_state_dict(load_file(sf, device="cpu"), strict=False)
    k2_model = k2_model.to(device=device, dtype=torch.bfloat16)

    bank = K2HorizonKnowledgeBank(device=device)
    bank.hf_model = k2_model
    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_model, knowledge_bank=bank,
        enable_memory_bus=True, enable_arith_module=True,
    ).to(device=device, dtype=torch.bfloat16)

    if args.ckpt and os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        load_rwkv_and_lora_from_ckpt(hybrid.rwkv, ckpt)
        for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection", "memory_bus", "arith_module"]:
            if name in ckpt and getattr(hybrid, name, None) is not None:
                getattr(hybrid, name).load_state_dict(ckpt[name], strict=False)
        hybrid.arith_module.float()

    engine = FastHybridInferenceEngine(hybrid, rwkv_tok, device=device)

    sample_prompt = "User: Find the sum of all integers from 1 to 100.\n\nAssistant: <think>\n"
    for label, cfg, bsz in [
        ("M0 Pure RWKV (B=1)", AblationConfig("M0", False, False, False, False, False, False, False), 1),
        (f"M0 Pure RWKV (B={args.batch_size})", AblationConfig("M0", False, False, False, False, False, False, False), args.batch_size),
        ("M7 Full Hybrid (B=1)", AblationConfig("M7", True, True, True, True, True, False, True), 1),
        (f"M7 Full Hybrid (B={args.batch_size})", AblationConfig("M7", True, True, True, True, True, False, True), args.batch_size),
    ]:
        # Прогрев CUDA Graph
        _ = engine.generate_batch([sample_prompt] * bsz, cfg, batch_size=bsz, max_new_tokens=16, temperature=0.0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = engine.generate_batch([sample_prompt] * bsz, cfg, batch_size=bsz, max_new_tokens=args.gen_tokens, temperature=0.4, top_p=0.9, presence_penalty=0.25, frequency_penalty=0.45)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tot_tok = sum(r.num_tokens for r in res)
        vram = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"  [{label:24s}] {tot_tok:5d} tok за {dt:5.2f}s -> {tot_tok / max(dt, 1e-4):6.1f} tok/s | VRAM={vram:.2f} GB")

    print(f"\n=== [3/3] Замер Prefill ({args.prefill_len} токенов) ===")
    dummy_ids = [100 + (i % 5000) for i in range(args.prefill_len)]
    for label, cfg in [
        ("Prefill M0 Pure RWKV", AblationConfig("M0", False, False, False, False, False, False, False)),
        ("Prefill M7 Full Hybrid", AblationConfig("M7", True, True, True, True, True, False, True)),
    ]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.prefill_prefix(dummy_ids, cfg, return_last_logits=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"  [{label:24s}] {args.prefill_len} tok за {dt:5.2f}s -> {args.prefill_len / max(dt, 1e-4):7.1f} tok/s")


if __name__ == "__main__":
    run_self_benchmark()