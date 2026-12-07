# train_phase1_5_roundtrip.py
# =============================================================================
# ФАЗА 1.5: ДВУХСТАДИЙНЫЙ СКВОЗНОЙ ROUND-TRIP МОСТА UKB v2.1
#   Заморожены: RWKV-7 (1.5B) + K2-Horizon (0.9B) — нулевой риск забывания языка!
#   Стадия 1.5A (шаги 0 .. stage_a_steps):
#     - Прогрев обратной ветки (dec_K2 + query_proj + bus_cross_attn + mhc_resp + SANE-Delta)
#     - enc_K2 / QueryHub / probes заморожены (no_grad -> 0 VRAM на граф K2, защита весов Фазы 1)
#     - Гейты принудительно открыты (bypass_gates=True -> нет Dead-Gate Collapse)
#   Стадия 1.5B (шаги stage_a_steps .. max_steps):
#     - Разморозка enc_K2 / QueryHub / probes с 0.1x LR + косинусный якорь скрытых слоёв K2
#     - Калибровка bus_gate, router_k2 и conf_head через BCE по реальному выигрышу RWKV-7
# =============================================================================
import os

os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import argparse
import gc
import math
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoTokenizer

from configuration_k2_horizon import K2HorizonConfig
from model import (
    HybridRWKV7KnowledgeBank,
    K2HorizonKnowledgeBank,
    RWKV7aLM,
    load_rwkv7_from_safetensors,
)
from modeling_k2_horizon import K2HorizonForCausalLM
from src.streaming_dataset import MemmapPhase1Dataset, Phase1ParquetStreamingDataset

torch.set_float32_matmul_precision("high")


def atomic_save(payload: Dict[str, Any], path: str) -> None:
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def build_bridge_payload(hybrid: HybridRWKV7KnowledgeBank, step: int, clean_gain: float, shuf_gap: float, loss_real: float) -> Dict[str, Any]:
    return {
        "step": int(step),
        "phase": "1.5_roundtrip",
        "clean_gain": float(clean_gain),
        "shuf_gap": float(shuf_gap),
        "loss": float(loss_real),
        "ukb_v2": True,
        "memory_probes": {k: v.detach().cpu().clone() for k, v in hybrid.memory_probes.state_dict().items()},
        "query_proj": {k: v.detach().cpu().clone() for k, v in hybrid.query_proj.state_dict().items()},
        "ukb": {k: v.detach().cpu().clone() for k, v in hybrid.ukb.state_dict().items()},
    }


def retokenize_postfix_for_rwkv(
    k2_tok: Any,
    rwkv_tok: Any,
    cont_ids: torch.Tensor,
    tgt_ids: torch.Tensor,
    post_len: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Перекодирует (continue + target) из токенов K2 в токены RWKV-7 фиксированной длины post_len."""
    B = cont_ids.shape[0]
    rows: List[List[int]] = []
    min_len = post_len
    for i in range(B):
        c_txt = k2_tok.decode(cont_ids[i].tolist(), skip_special_tokens=True)
        t_txt = k2_tok.decode(tgt_ids[i].tolist(), skip_special_tokens=True)
        ids = rwkv_tok.encode(c_txt + t_txt, add_special_tokens=False)
        if len(ids) < 12:
            return None
        ids = ids[:post_len]
        min_len = min(min_len, len(ids))
        rows.append(ids)
    if min_len < 12:
        return None
    trimmed = [r[:min_len] for r in rows]
    return torch.tensor(trimmed, dtype=torch.long, device=device)


def retokenize_prefix_for_k2(
    rwkv_tok: Any,
    k2_tok: Any,
    rwkv_prefix: torch.Tensor,
    max_len: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Перекодирует префикс RWKV в токены K2 (для якоря скрытых слоёв K2 на Стадии 1.5B)."""
    B = rwkv_prefix.shape[0]
    rows: List[List[int]] = []
    min_len = max_len
    for i in range(B):
        txt = rwkv_tok.decode(rwkv_prefix[i].tolist(), skip_special_tokens=True)
        ids = k2_tok.encode(txt, add_special_tokens=False)
        if len(ids) < 8:
            return None
        ids = ids[-max_len:]
        min_len = min(min_len, len(ids))
        rows.append(ids)
    if min_len < 8:
        return None
    # Выравниваем по правому краю (хвост префикса), чтобы последние 4 токена были концом префикса
    trimmed = [r[-min_len:] for r in rows]
    return torch.tensor(trimmed, dtype=torch.long, device=device)


def set_stage_trainability(hybrid: HybridRWKV7KnowledgeBank, stage: str) -> Tuple[List[nn.Parameter], List[nn.Parameter], List[nn.Parameter]]:
    """
    Настраивает обучаемые группы параметров:
      - Stage A: только обратная ветка (dec_K2, query_proj, bus_cross_attn, mhc_resp, reinjection)
      - Stage B: + мягкая донастройка прямой ветки (0.1x LR) + гейты (bus_gate, router, conf_head)
    """
    for p in hybrid.parameters():
        p.requires_grad = False

    ukb = hybrid.ukb
    k2_plug = ukb.plugins["k2_horizon"]

    # 1. Группа обратной ветки (всегда активна)
    back_modules: List[nn.Module] = [
        hybrid.query_proj,
        ukb.module_id_embed,
        ukb.mod_ctx_norm,
        ukb.bus_cross_attn,
        ukb.ln_q,
        ukb.ln_kv,
        ukb.ffn,
        ukb.ln_ffn,
        ukb.reinjection,
        k2_plug.dec_in_proj,
        k2_plug.dec_ln_q,
        k2_plug.dec_ln_kv,
        k2_plug.dec_cross_attn,
        k2_plug.dec_ffn_ln,
        k2_plug.dec_ffn,
        k2_plug.dec_out_norm,
    ]
    back_params_extra: List[nn.Parameter] = [
        ukb.mhc_resp_logits,
        k2_plug.h_post_logits,
        k2_plug.dec_queries,
        k2_plug.dec_bank_pos_emb,
    ]

    back_params: List[nn.Parameter] = []
    for m in back_modules:
        for p in m.parameters():
            p.requires_grad = True
            back_params.append(p)
    for p in back_params_extra:
        p.requires_grad = True
        back_params.append(p)

    # Критические скаляры и маршрутизация в float32 от BF16 ULP-залипания
    ukb.mhc_resp_logits.data = ukb.mhc_resp_logits.data.float()
    k2_plug.h_post_logits.data = k2_plug.h_post_logits.data.float()
    ukb.reinjection.v_scale_raw.data = ukb.reinjection.v_scale_raw.data.float()

    # 2. Группа прямой ветки (только Stage B, 0.1x LR)
    front_params: List[nn.Parameter] = []
    # 3. Группа гейтов (только Stage B)
    gate_params: List[nn.Parameter] = []

    if stage == "B":
        for p in hybrid.memory_probes.parameters():
            p.requires_grad = True
            front_params.append(p)
        for p in ukb.query_hub.parameters():
            p.requires_grad = True
            front_params.append(p)
        # Отделяем bus_gate в группу гейтов
        gate_ids = set(id(p) for p in ukb.query_hub.bus_gate.parameters())
        front_params = [p for p in front_params if id(p) not in gate_ids]
        for p in ukb.query_hub.bus_gate.parameters():
            p.requires_grad = True
            gate_params.append(p)

        for attr in ("h_pre_logits", "soft_pos_emb", "enc_scale", "readout_k2_base", "readout_mix"):
            if hasattr(k2_plug, attr):
                p = getattr(k2_plug, attr)
                p.requires_grad = True
                front_params.append(p)
        for sub in ("enc_self_ln", "enc_self_attn", "enc_ffn_ln", "enc_ffn", "enc_out_proj", "enc_rms_norm"):
            for p in getattr(k2_plug, sub).parameters():
                p.requires_grad = True
                front_params.append(p)

        for m_g in (k2_plug.router, k2_plug.conf_head):
            for p in m_g.parameters():
                p.requires_grad = True
                gate_params.append(p)

        ukb.query_hub.mhc_req_logits.data = ukb.query_hub.mhc_req_logits.data.float()
        k2_plug.enc_scale.data = k2_plug.enc_scale.data.float()
        k2_plug.h_pre_logits.data = k2_plug.h_pre_logits.data.float()
        if hasattr(k2_plug, "readout_mix"):
            k2_plug.readout_mix.data = k2_plug.readout_mix.data.float()

    # Убираем возможные дубликаты
    def _dedup(lst: List[nn.Parameter]) -> List[nn.Parameter]:
        seen = set()
        out = []
        for p in lst:
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
        return out

    return _dedup(back_params), _dedup(front_params), _dedup(gate_params)


def make_optimizer(
    back_params: List[nn.Parameter],
    front_params: List[nn.Parameter],
    gate_params: List[nn.Parameter],
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    groups = [{"params": back_params, "lr": lr, "weight_decay": weight_decay}]
    if front_params:
        groups.append({"params": front_params, "lr": lr * 0.1, "weight_decay": weight_decay})
    if gate_params:
        groups.append({"params": gate_params, "lr": lr * 0.5, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)


def rwkv_postfix_ce(
    rwkv_model: RWKV7aLM,
    post_ids: torch.Tensor,
    states: List[Dict[str, Any]],
    need_grad: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Считает CE потерю RWKV-7 на постфиксе post_ids, стартуя из заданных состояний states.
    Возвращает (ce_per_sample [B], logits [B, L-1, V]).
    """
    inp_ids = post_ids[:, :-1]
    tgt_ids = post_ids[:, 1:]
    B, L = tgt_ids.shape

    if need_grad:
        # Включаем train() только для гарантированного прохода через autograd-ветку WKV (веса RWKV заморожены)
        rwkv_model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _, _, _ = rwkv_model(
                idx=inp_ids,
                states=states,
                return_layer_hiddens=False,
                compute_logits=True,
            )
    else:
        rwkv_model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _, _, _ = rwkv_model(
                idx=inp_ids,
                states=states,
                return_layer_hiddens=False,
                compute_logits=True,
            )

    per_tok = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        tgt_ids.reshape(-1),
        reduction="none",
    ).view(B, L)
    return per_tok.mean(dim=1), logits


def train_phase1_5(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    exp_log_dir = os.path.join(args.log_dir, args.exp_name)
    os.makedirs(exp_log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=exp_log_dir)

    print("=" * 80)
    print(f"  ФАЗА 1.5: ROUND-TRIP КАЛИБРОВКА UKB v2.1 ({args.exp_name})")
    print(f"  Чекпоинт Фазы 1 : {args.phase1_ckpt}")
    print(f"  Stage A (warmup): 0 .. {args.stage_a_steps} шагов (enc_K2 заморожен, bypass_gates=True)")
    print(f"  Stage B (joint) : {args.stage_a_steps} .. {args.max_steps} шагов (enc_K2 0.1x LR + гейты)")
    print(f"  Батч            : B={args.batch_size} x accum={args.accumulate} = {args.batch_size * args.accumulate}")
    print(f"  Окна            : prefix_len={args.prefix_len} (var 48..{args.prefix_len}), post_len={args.post_len}")
    print("=" * 80)

    # 1. Модели (обе базовые модели заморожены!)
    print("[Init] Загрузка K2-Horizon (0.9B)...")
    k2_cfg = K2HorizonConfig()
    k2_model = K2HorizonForCausalLM(k2_cfg)
    sf_file = os.path.join(args.k2_path, "model-00000-of-00001.safetensors")
    if os.path.exists(sf_file):
        w_k2 = load_file(sf_file, device="cpu")
        k2_model.load_state_dict(w_k2, strict=False)
        del w_k2
    k2_model.to(device=device, dtype=torch.bfloat16)
    k2_model.eval()
    for p in k2_model.parameters():
        p.requires_grad = False
    k2_tok = AutoTokenizer.from_pretrained(args.k2_path, trust_remote_code=True)

    print("[Init] Загрузка RWKV-7 (1.5B)...")
    rwkv_model = RWKV7aLM(
        vocab_size=65536,
        n_embd=2048,
        n_layer=24,
        head_size=64,
        dim_ffn=8192,
        d_decay=96,
        d_aaa=96,
        d_mv=64,
        d_gate=256,
    )
    load_rwkv7_from_safetensors(rwkv_model, args.rwkv_path, device="cpu")
    rwkv_model.to(device=device, dtype=torch.bfloat16)
    rwkv_model.eval()
    rwkv_model.use_cuda_graph = False
    for p in rwkv_model.parameters():
        p.requires_grad = False
    rwkv_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)

    print("[Init] Сборка HybridRWKV7KnowledgeBank (UKB v2.1)...")
    bank = K2HorizonKnowledgeBank()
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
        rank=4,
        enable_ukb_v2=True,
        ukb_m_slots=8,
        ukb_k_soft=args.k_soft,
        ukb_k_resp=8,
        ukb_sane_a=args.sane_a,
    )
    hybrid.to(device=device, dtype=torch.bfloat16)
    # Возвращаем ссылки базовых моделей без перезаписи и держим их замороженными
    for p in k2_model.parameters():
        p.requires_grad = False
    for p in rwkv_model.parameters():
        p.requires_grad = False

    # Загрузка прогретого чекпоинта Фазы 1 (или продолжение Фазы 1.5)
    if args.phase1_ckpt and os.path.exists(args.phase1_ckpt):
        print(f"[Init] Загрузка весов моста из: {args.phase1_ckpt}")
        ckpt = torch.load(args.phase1_ckpt, map_location="cpu", weights_only=True)
        if "memory_probes" in ckpt:
            hybrid.memory_probes.load_state_dict(ckpt["memory_probes"], strict=False)
        if "query_proj" in ckpt:
            hybrid.query_proj.load_state_dict(ckpt["query_proj"], strict=False)
        if "ukb" in ckpt:
            miss, unexp = hybrid.ukb.load_state_dict(ckpt["ukb"], strict=False)
            print(f"  ✓ ukb загружен (missing={len(miss)}, unexpected={len(unexp)}, step={ckpt.get('step', 'N/A')})")
        del ckpt
    gc.collect()

    # 2. Датасет (потоковый Parquet с увеличенным prefix_len=256 или существующий Memmap)
    memmap_dir = r"G:\models\cache_phase1_memmap"
    if args.use_memmap and os.path.exists(os.path.join(memmap_dir, "metadata.json")):
        print(f"[Data] Memmap кэш: {memmap_dir}")
        dataset = MemmapPhase1Dataset(cache_dir=memmap_dir)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=0)
    else:
        print(f"[Data] Потоковый Parquet Streaming: {args.parquet_pattern} (prefix_len={args.prefix_len}, target_len=96)")
        dataset = Phase1ParquetStreamingDataset(
            parquet_pattern=args.parquet_pattern,
            k2_model_dir=args.k2_path,
            prefix_len=args.prefix_len,
            target_len=96,
        )
        dataloader = DataLoader(dataset, batch_size=args.batch_size, pin_memory=True, num_workers=0)

    # 3. Стадия A на старте
    current_stage = "A" if args.stage_a_steps > 0 else "B"
    back_p, front_p, gate_p = set_stage_trainability(hybrid, current_stage)
    optimizer = make_optimizer(back_p, front_p, gate_p, lr=args.lr, weight_decay=args.weight_decay)
    print(f"[Stage {current_stage}] Обучаемых параметров: {sum(p.numel() for p in hybrid.parameters() if p.requires_grad) / 1e6:.2f}M")

    # Менеджер чекпоинтов (раз в 30 мин с перезаписью + 3 лучших по clean_gain + last)
    top_records: List[Dict[str, Any]] = []
    last_periodic_t = time.monotonic()
    last_log_t = time.monotonic()
    progress_md = os.path.join(exp_log_dir, "progress.md")
    with open(progress_md, "w", encoding="utf-8") as f:
        f.write("# Фаза 1.5: Round-Trip UKB v2.1\n\n")
        f.write("| Шаг | Стадия | CE_real | CE_clean | CleanGain | ShufGap | SANE_clip | Gate | VRAM |\n")
        f.write("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")

    global_step = 0
    micro_idx = 0
    grad_verified = False
    ema_clean_gain = 0.0
    ema_shuf_gap = 0.0
    ema_ce_real = 0.0
    ema_ce_clean = 0.0

    pbar = tqdm(total=args.max_steps, desc=f"Phase1.5[{current_stage}]", dynamic_ncols=True)
    optimizer.zero_grad(set_to_none=True)

    try:
        while global_step < args.max_steps:
            for batch in dataloader:
                if global_step >= args.max_steps:
                    break

                # Переход Стадия A -> Стадия B
                if current_stage == "A" and global_step >= args.stage_a_steps:
                    current_stage = "B"
                    back_p, front_p, gate_p = set_stage_trainability(hybrid, "B")
                    optimizer = make_optimizer(back_p, front_p, gate_p, lr=args.lr * 0.6, weight_decay=args.weight_decay)
                    optimizer.zero_grad(set_to_none=True)
                    pbar.set_description("Phase1.5[B]")
                    print(
                        f"\n[Stage B] Переход на шаге {global_step}: разморожены enc_K2/QueryHub (0.1x LR) и гейты "
                        f"({sum(p.numel() for p in hybrid.parameters() if p.requires_grad) / 1e6:.2f}M params)",
                        flush=True,
                    )

                rwkv_prefix_full = batch["rwkv_prefix_ids"].to(device, non_blocking=True)
                cont_ids = batch["k2_continue_ids"]
                tgt_ids = batch["k2_target_suffix_ids"]
                B = rwkv_prefix_full.shape[0]
                if B < 2:
                    continue

                # Переменная длина префикса (лечит переобучение на фиксированный prefix_len=128)
                L_pre_full = rwkv_prefix_full.shape[1]
                if L_pre_full > 64 and random.random() < 0.5:
                    crop_len = random.randint(48, L_pre_full)
                    rwkv_prefix = rwkv_prefix_full[:, -crop_len:].contiguous()
                else:
                    rwkv_prefix = rwkv_prefix_full

                rwkv_post = retokenize_postfix_for_rwkv(k2_tok, rwkv_tok, cont_ids, tgt_ids, args.post_len, device)
                if rwkv_post is None:
                    continue

                is_accum_end = ((micro_idx + 1) % args.accumulate == 0)
                bypass_gates = (current_stage == "A")

                # 1. Префилл замороженной RWKV-7 (без градиентов и без rwkv.head)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    rwkv_model.eval()
                    init_st = rwkv_model.get_initial_states(B, device, dtype=torch.bfloat16)
                    for st in init_st:
                        st["att"]["att"] = st["att"]["att"].float()
                    _, s_pre, _, _, layer_hiddens = rwkv_model(
                        idx=rwkv_prefix,
                        states=init_st,
                        return_layer_hiddens=True,
                        compute_logits=False,
                    )
                    chunk_means = getattr(rwkv_model, "_last_chunk_means", None)

                # 2. Чистый бейзлайн RWKV-7 без шины (no_grad)
                ce_clean_ps, _ = rwkv_postfix_ce(rwkv_model, rwkv_post, s_pre, need_grad=False)

                # 3. Проход через шину UKB v2.1 -> s_inj
                hybrid.train()
                k2_model.eval()
                k2_plug = hybrid.ukb.plugins["k2_horizon"]

                loss_k2_anchor = torch.tensor(0.0, device=device)

                if current_stage == "A":
                    # В Стадии A enc_K2 и K2-Horizon идут строго под no_grad (0 VRAM, защита Фазы 1!)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        r_all, u_bus, bus_gate_logit = hybrid.ukb.build_request_from_states(
                            s_pre, layer_hiddens, chunk_means
                        )
                        e_soft = k2_plug.encode_soft_prompt(u_bus)
                        o_bank, _ = k2_plug.knowledge_bank(inputs_embeds=e_soft)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        s_inj, deltas = hybrid.ukb.forward_chunk(
                            current_states=s_pre,
                            layer_hiddens=layer_hiddens,
                            chunk_means=chunk_means,
                            bypass_gates=True,
                            plugin_o_bank_overrides={"k2_horizon": o_bank},
                            precomputed_request=(r_all, u_bus, bus_gate_logit),
                        )
                else:
                    # Стадия B: полный сквозной граф (K2 всего на 16 токенах -> <300 МБ VRAM)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        r_all, u_bus, bus_gate_logit = hybrid.ukb.build_request_from_states(
                            s_pre, layer_hiddens, chunk_means
                        )
                        e_soft = k2_plug.encode_soft_prompt(u_bus)
                        o_bank, _ = k2_plug.knowledge_bank(inputs_embeds=e_soft)
                        s_inj, deltas = hybrid.ukb.forward_chunk(
                            current_states=s_pre,
                            layer_hiddens=layer_hiddens,
                            chunk_means=chunk_means,
                            bypass_gates=False,
                            plugin_o_bank_overrides={"k2_horizon": o_bank},
                            precomputed_request=(r_all, u_bus, bus_gate_logit),
                        )

                    # Косинусный якорь слоёв K2 (раз в accum шагов): удерживает o_bank_soft в родном пространстве K2
                    if is_accum_end and args.k2_anchor_weight > 0.0:
                        k2_pre_ids = retokenize_prefix_for_k2(rwkv_tok, k2_tok, rwkv_prefix, max_len=128, device=device)
                        if k2_pre_ids is not None:
                            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                k2_pre_emb = k2_model.model.embed_tokens(k2_pre_ids)
                                o_bank_txt, _ = k2_plug.knowledge_bank(inputs_embeds=k2_pre_emb)
                            # Сравниваем средние представления последних 4 Readout-токенов с хвостом реального текста
                            ro_soft_vec = F.normalize(o_bank[:, -4:, :].float().mean(dim=1), dim=-1)
                            ro_txt_vec = F.normalize(o_bank_txt[:, -4:, :].float().mean(dim=1), dim=-1)
                            loss_k2_anchor = (1.0 - (ro_soft_vec * ro_txt_vec).sum(dim=-1)).mean()

                # 4. Постфикс через замороженную RWKV-7 с градиентом по s_inj!
                ce_real_ps, _ = rwkv_postfix_ce(rwkv_model, rwkv_post, s_inj, need_grad=True)
                loss_ce_real = ce_real_ps.mean()

                # 5. Контрастивный Shuffled-проход (no_grad, строго на is_accum_end)
                loss_shuf_margin = loss_ce_real * 0.0
                shuf_gap_val = ema_shuf_gap
                if is_accum_end:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        s_shuf, _ = hybrid.ukb.forward_chunk(
                            current_states=s_pre,
                            layer_hiddens=layer_hiddens,
                            chunk_means=chunk_means,
                            shuffle_bank=True,
                            bypass_gates=bypass_gates,
                            plugin_o_bank_overrides={"k2_horizon": o_bank.detach()},
                            precomputed_request=(r_all.detach(), u_bus.detach(), bus_gate_logit.detach()),
                        )
                    ce_shuf_ps, _ = rwkv_postfix_ce(rwkv_model, rwkv_post, s_shuf, need_grad=False)
                    shuf_gap_val = float((ce_shuf_ps - ce_real_ps.detach()).mean().item())
                    loss_shuf_margin = F.relu(ce_real_ps - ce_shuf_ps + args.shuf_margin).mean()

                # 6. Clean-Advantage Margin (ломает Zero-Beta Collapse!)
                loss_clean_margin = F.relu(ce_real_ps - ce_clean_ps + args.clean_margin).mean()

                # 7. Калибровка гейтов на Стадии B (только после прогрева dec_K2!)
                loss_gates = loss_ce_real * 0.0
                if current_stage == "B":
                    clean_gain_ps = (ce_clean_ps - ce_real_ps.detach())  # [B], >0 если K2 помогла
                    gate_target = (clean_gain_ps > 0.02).float()
                    gt = hybrid.ukb.last_gate_tensors
                    b_l = gt.get("bus_gate_logit")
                    r_l = gt.get("router_logits", {}).get("k2_horizon")
                    c_l = gt.get("conf_logits", {}).get("k2_horizon")
                    g_terms = []
                    for lg in (b_l, r_l, c_l):
                        if lg is not None:
                            g_terms.append(F.binary_cross_entropy_with_logits(lg.float(), gate_target))
                    if g_terms:
                        loss_gates = sum(g_terms) / len(g_terms)

                # Декорреляция выходов dec_K2 по батчу (запрещает константное смещение вместо фактов K2)
                loss_y_decorr = loss_ce_real * 0.0
                resp_slots = getattr(hybrid.ukb, "last_resp_slots", None)
                if resp_slots and len(resp_slots) > 0 and B > 1:
                    y_flat = F.normalize(resp_slots[0].float().reshape(B, -1), dim=-1)
                    y_sim = y_flat @ y_flat.T
                    y_off = y_sim.masked_select(~torch.eye(B, dtype=torch.bool, device=device))
                    loss_y_decorr = F.relu(y_off - 0.35).pow(2).mean()

                total_loss = (
                    loss_ce_real
                    + args.clean_weight * loss_clean_margin
                    + (args.shuf_weight * 2.0) * loss_shuf_margin
                    + args.gate_weight * loss_gates
                    + args.k2_anchor_weight * loss_k2_anchor
                    + 0.5 * loss_y_decorr
                )

                (total_loss / float(args.accumulate)).backward()

                # Двусторонний контрастивный шаг на ce_shuf (выполняется ПОСЛЕ освобождения графа real -> 0 лишней VRAM)
                if is_accum_end and args.shuf_weight > 0.0:
                    active_shuf = (ce_real_ps.detach() - ce_shuf_ps.detach() + args.shuf_margin > 0.0).float()
                    if active_shuf.sum().item() > 0.0:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            s_shuf_g, _ = hybrid.ukb.forward_chunk(
                                current_states=s_pre,
                                layer_hiddens=layer_hiddens,
                                chunk_means=chunk_means,
                                shuffle_bank=True,
                                bypass_gates=bypass_gates,
                                plugin_o_bank_overrides={"k2_horizon": o_bank.detach()},
                                precomputed_request=(r_all.detach(), u_bus.detach(), bus_gate_logit.detach()),
                            )
                        ce_shuf_g, _ = rwkv_postfix_ce(rwkv_model, rwkv_post, s_shuf_g, need_grad=True)
                        # Мягкий штраф на чужой K2 только пока shuf_gap < shuf_margin
                        loss_shuf_push = -0.35 * (args.shuf_weight * 2.0) * (ce_shuf_g * active_shuf).mean()
                        (loss_shuf_push / float(args.accumulate)).backward()
                micro_idx += 1

                # Автопроверка прохождения градиента сквозь RWKV-7 на первом микробатче!
                if not grad_verified:
                    dec_g = sum(p.grad.detach().abs().sum().item() for p in k2_plug.dec_in_proj.parameters() if p.grad is not None)
                    sane_g = sum(p.grad.detach().abs().sum().item() for p in hybrid.ukb.reinjection.parameters() if p.grad is not None)
                    print(f"\n[GradCheck Step 0] dec_in_proj grad={dec_g:.4e}, SANE-Delta grad={sane_g:.4e}", flush=True)
                    if dec_g == 0.0 or sane_g == 0.0:
                        raise RuntimeError(
                            "Градиент не проходит сквозь RWKV7aLM.forward(..., states=s_inj)! "
                            "Проверьте, не используется ли inference-ядро без backward внутри model.py."
                        )
                    grad_verified = True

                if is_accum_end:
                    trainable_now = [p for p in hybrid.parameters() if p.requires_grad and p.grad is not None]
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_now, 1.0).item())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    # Метрики
                    ce_r_v = float(loss_ce_real.detach().item())
                    ce_c_v = float(ce_clean_ps.mean().item())
                    clean_gain_v = ce_c_v - ce_r_v
                    alpha = 0.1 if global_step > 10 else 0.5
                    ema_ce_real = (1 - alpha) * ema_ce_real + alpha * ce_r_v if global_step > 1 else ce_r_v
                    ema_ce_clean = (1 - alpha) * ema_ce_clean + alpha * ce_c_v if global_step > 1 else ce_c_v
                    ema_clean_gain = (1 - alpha) * ema_clean_gain + alpha * clean_gain_v if global_step > 1 else clean_gain_v
                    ema_shuf_gap = (1 - alpha) * ema_shuf_gap + alpha * shuf_gap_val if global_step > 1 else shuf_gap_val

                    diag = hybrid.ukb.last_diag
                    vram_res = torch.cuda.memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
                    delta_norm = float(torch.stack([d.detach().float().norm(dim=(-2, -1)).mean() for d in deltas]).mean().item())

                    # TensorBoard на каждом шаге оптимизатора
                    writer.add_scalar("loss/total", float(total_loss.detach().item()), global_step)
                    writer.add_scalar("loss/ce_real_rwkv", ce_r_v, global_step)
                    writer.add_scalar("loss/ce_clean_rwkv", ce_c_v, global_step)
                    writer.add_scalar("loss/clean_margin", float(loss_clean_margin.detach().item()), global_step)
                    writer.add_scalar("loss/shuf_margin", float(loss_shuf_margin.detach().item()), global_step)
                    writer.add_scalar("loss/gates_bce", float(loss_gates.detach().item()), global_step)
                    writer.add_scalar("loss/k2_anchor", float(loss_k2_anchor.detach().item()), global_step)

                    writer.add_scalar("metrics/clean_gain_nats", clean_gain_v, global_step)
                    writer.add_scalar("metrics/clean_gain_ema", ema_clean_gain, global_step)
                    writer.add_scalar("metrics/shuf_gap_nats", shuf_gap_val, global_step)
                    writer.add_scalar("metrics/shuf_gap_ema", ema_shuf_gap, global_step)

                    writer.add_scalar("ukb/delta_s_head_norm", delta_norm, global_step)
                    writer.add_scalar("ukb/sane_clip_frac", diag.get("sane_clip_frac", 0.0), global_step)
                    writer.add_scalar("ukb/bus_gate_prob", diag.get("bus_gate", 0.0), global_step)
                    writer.add_scalar("ukb/router_prob", diag.get("router_mean", 0.0), global_step)
                    writer.add_scalar("ukb/conf_prob", diag.get("conf_mean", 0.0), global_step)
                    writer.add_scalar("gradients/total_norm", grad_norm, global_step)
                    writer.add_scalar("system/vram_reserved_gb", vram_res, global_step)
                    writer.add_scalar("system/ram_mb", ram_mb, global_step)

                    pbar.update(1)
                    pbar.set_postfix({
                        "ce": f"{ema_ce_real:.3f}",
                        "c_gain": f"{ema_clean_gain:+.4f}",
                        "s_gap": f"{ema_shuf_gap:+.4f}",
                        "dS": f"{delta_norm:.2f}",
                        "clip": f"{diag.get('sane_clip_frac', 0.0)*100:.1f}%",
                        "VRAM": f"{vram_res:.2f}G",
                    })

                    now = time.monotonic()
                    # Логирование в progress.md не реже раза в 45 секунд
                    if (now - last_log_t) >= 45.0:
                        last_log_t = now
                        with open(progress_md, "a", encoding="utf-8") as f:
                            f.write(
                                f"| {global_step} | {current_stage} | {ema_ce_real:.4f} | {ema_ce_clean:.4f} | "
                                f"{ema_clean_gain:+.4f} | {ema_shuf_gap:+.4f} | {diag.get('sane_clip_frac', 0.0)*100:.1f}% | "
                                f"{diag.get('bus_gate', 0.0):.2f} | {vram_res:.2f}G |\n"
                            )
                        writer.flush()

                    # Чекпоинт раз в 30 минут с перезаписью + last
                    if (now - last_periodic_t) >= 1800.0:
                        last_periodic_t = now
                        pld = build_bridge_payload(hybrid, global_step, ema_clean_gain, ema_shuf_gap, ema_ce_real)
                        atomic_save(pld, os.path.join(args.output_dir, "phase1_5_periodic.pt"))
                        atomic_save(pld, os.path.join(args.output_dir, "phase1_5_last.pt"))
                        print(f"\n[Checkpoint 30m] step={global_step}, clean_gain={ema_clean_gain:+.4f}, shuf_gap={ema_shuf_gap:+.4f}", flush=True)

                    # Топ-3 лучших чекпоинта по максимальному clean_gain (после 50 шагов)
                    if global_step >= 50 and (global_step % 25 == 0):
                        score = ema_clean_gain + 0.25 * ema_shuf_gap
                        qualifies = (len(top_records) < 3) or (score > top_records[-1]["score"] + 1e-4)
                        if qualifies:
                            pld = build_bridge_payload(hybrid, global_step, ema_clean_gain, ema_shuf_gap, ema_ce_real)
                            top_records.append({"score": score, "step": global_step, "payload": pld})
                            top_records.sort(key=lambda r: r["score"], reverse=True)
                            top_records = top_records[:3]
                            for r_i, rec in enumerate(top_records, start=1):
                                atomic_save(rec["payload"], os.path.join(args.output_dir, f"phase1_5_best_{r_i}.pt"))
                            atomic_save(top_records[0]["payload"], os.path.join(args.output_dir, "phase1_5_best.pt"))

    except KeyboardInterrupt:
        print("\n[Interrupt] Остановка по Ctrl+C, сохраняем финальный чекпоинт...", flush=True)
    finally:
        pld = build_bridge_payload(hybrid, global_step, ema_clean_gain, ema_shuf_gap, ema_ce_real)
        atomic_save(pld, os.path.join(args.output_dir, "phase1_5_last.pt"))
        pbar.close()
        writer.close()
        print(f"[Done] Сохранен phase1_5_last.pt (step={global_step}, clean_gain={ema_clean_gain:+.4f}, shuf_gap={ema_shuf_gap:+.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Фаза 1.5: Round-Trip калибровка моста UKB v2.1")
    parser.add_argument("--exp_name", type=str, default="exp_001_roundtrip_v21")
    parser.add_argument("--phase1_ckpt", type=str, default=r"checkpoints\phase1_v2\phase1_adapter_best.pt")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    parser.add_argument("--parquet_pattern", type=str, default=r"G:\Downloads\*.parquet")
    parser.add_argument("--use_memmap", action="store_true")
    parser.add_argument("--output_dir", type=str, default="checkpoints/phase1_5")
    parser.add_argument("--log_dir", type=str, default="logs/phase1_5")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--prefix_len", type=int, default=256)
    parser.add_argument("--post_len", type=int, default=64)
    parser.add_argument("--k_soft", type=int, default=16)
    parser.add_argument("--sane_a", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--stage_a_steps", type=int, default=1500)
    parser.add_argument("--max_steps", type=int, default=4500)
    parser.add_argument("--clean_weight", type=float, default=1.0)
    parser.add_argument("--clean_margin", type=float, default=0.05)
    parser.add_argument("--shuf_weight", type=float, default=0.6)
    parser.add_argument("--shuf_margin", type=float, default=0.08)
    parser.add_argument("--gate_weight", type=float, default=0.25)
    parser.add_argument("--k2_anchor_weight", type=float, default=0.20)
    args = parser.parse_args()
    train_phase1_5(args)