# =============================================================================
# LIGHTNING МОДУЛЬ И КОЛЛБЭКИ ДЛЯ ФАЗЫ 2-MEMORY:
# ОБУЧЕНИЕ МНОГОКОНТУРНОЙ ШИНЫ ПАМЯТИ ПОВЕРХ ЧЕКПОИНТА ФАЗЫ 2
# =============================================================================
import os
import gc
import math
from datetime import datetime
from typing import Dict, Any, Optional, List

import psutil
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from safetensors.torch import load_file

from model import (
    RWKV7aLM,
    K2HorizonKnowledgeBank,
    HybridRWKV7KnowledgeBank,
    compute_hybrid_loss,
    load_rwkv7_from_safetensors,
)
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM
from src.phase2_lightning_module import wasserstein_uld_loss


class Phase2MemoryLightningModule(pl.LightningModule):
    """
    LightningModule для обучения многоконтурной подсистемы памяти (phase2_memory):
      - RWKV-7 1.5B: заморожен (BFloat16)
      - K2-Horizon 0.9B: заморожен (BFloat16)
      - Адаптеры Фазы 2 (memory_probes, query_proj, perceiver, cross_attn, state_reinjection):
        загружаются из чекпоинта Фазы 2 и ПОЛНОСТЬЮ ЗАМОРАЖИВАЮТСЯ
      - Обучается ТОЛЬКО MultiContourMemoryBus (symbolic, semantic, larimar, kalmanet, coverage, source_type_embed)
    """
    def __init__(
        self,
        k2_path: str = r"G:\models\K2-Horizon-0.9B",
        rwkv_path: str = r"G:\models\RWKV7-G1k-1.5B-20260930",
        phase2_ckpt_path: str = r"E:\FirstProj\RWKV_Extended\checkpoints\phase2\phase2_adapter_step_02750.pt",
        memory_ckpt_path: Optional[str] = None,
        lr: float = 1e-4,
        beta_norm: float = 0.005,
        lambda_uld: float = 0.5,
        weight_decay: float = 0.01,
        use_lora: bool = False,
        lora_r: int = 64,
        lora_alpha: int = 128,
        lora_lr: float = 2e-5,
        unfreeze_adapters: bool = False,
        adapter_lr: float = 5e-5,
        log_window_steps: int = 10,
        symbolic_only: bool = False,
        reset_symbolic: bool = False,
        freeze_lora: bool = False,
        train_arith: bool = False,
        arith_lr: float = 3e-4,
        beta_arith: float = 1.0,
        arith_group_size: int = 4,
        arith_ckpt_path: Optional[str] = None,
        arith_tf_prob: float = 0.85,

    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.beta_norm = beta_norm
        self.lambda_uld = lambda_uld
        self.weight_decay = weight_decay
        self.use_lora = bool(use_lora)
        self.lora_lr = float(lora_lr)
        self.unfreeze_adapters = bool(unfreeze_adapters)
        self.adapter_lr = float(adapter_lr)
        self.log_window_steps = max(1, int(log_window_steps))
        self.symbolic_only = bool(symbolic_only)
        self.reset_symbolic = bool(reset_symbolic)
        self.freeze_lora = bool(freeze_lora)
        self.train_arith = bool(train_arith)
        self.arith_lr = float(arith_lr)
        self.beta_arith = float(beta_arith)
        self.arith_group_size = int(arith_group_size)
        self.arith_ckpt_path = arith_ckpt_path
        self._win_buf: Dict[str, List[float]] = {}
        self._grad_buf: Dict[str, List[float]] = {}
        self.arith_tf_prob = max(0.0, min(1.0, float(arith_tf_prob)))

        # 1. Загрузка K2-Horizon (0.9B)
        print("[Phase2-Memory] Загрузка K2-Horizon (0.9B)...")
        cfg = K2HorizonConfig()
        self.k2_model = K2HorizonForCausalLM(cfg)
        sf_file = os.path.join(k2_path, "model-00000-of-00001.safetensors")
        if os.path.exists(sf_file):
            weights = load_file(sf_file, device="cpu")
            self.k2_model.load_state_dict(weights, strict=False)
            del weights
        self.k2_model.to(dtype=torch.bfloat16)
        if hasattr(self.k2_model, "model"):
            self.k2_model.model.gradient_checkpointing = True

        # 2. Загрузка RWKV-7 (1.5B)
        print("[Phase2-Memory] Загрузка RWKV-7 (1.5B)...")
        self.rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
        load_rwkv7_from_safetensors(self.rwkv_model, rwkv_path, device="cpu")
        self.rwkv_model.to(dtype=torch.bfloat16)

        # 3. Сборка гибридного банка знаний с включённой шиной памяти
        print("[Phase2-Memory] Сборка HybridRWKV7KnowledgeBank (enable_memory_bus=True)...")
        bank = K2HorizonKnowledgeBank()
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
            rank=4,
            enable_memory_bus=True,
            enable_arith_module=self.train_arith,
            arith_group_size=self.arith_group_size,
        )
        self.hybrid.to(dtype=torch.bfloat16)

        # Переводим символьный контур (ROSA+Engram) и скаляры в float32 ДО load_state_dict,
        # чтобы при загрузке не происходило квантование в bfloat16
        sym = self.hybrid.memory_bus.symbolic
        sym.rosa.in_proj.float()
        sym.rosa.out_proj.float()
        sym.rosa.len_gain.data = sym.rosa.len_gain.data.float()
        sym.rosa.len_bias.data = sym.rosa.len_bias.data.float()
        sym.rosa.occ_scale.data = sym.rosa.occ_scale.data.float()
        sym.engram.read_proj.float()
        sym.engram.write_proj.float()
        sym.engram.key_proj.float()
        sym.engram.gate.data = sym.engram.gate.data.float()
        self.hybrid.memory_bus.coverage.penalty_scale.data = self.hybrid.memory_bus.coverage.penalty_scale.data.float()
        
        # 4. Загрузка обученных адаптеров Фазы 2
        if not phase2_ckpt_path or not os.path.exists(phase2_ckpt_path):
            raise FileNotFoundError(f"Не найден чекпоинт Фазы 2: {phase2_ckpt_path}")

        print(f"[Phase2-Memory] Загрузка адаптеров Фазы 2: {phase2_ckpt_path}")
        ckpt = torch.load(phase2_ckpt_path, map_location="cpu", weights_only=True)
        for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
            if name in ckpt and hasattr(self.hybrid, name):
                getattr(self.hybrid, name).load_state_dict(ckpt[name], strict=False)
        if "memory_bus" in ckpt and self.hybrid.memory_bus is not None:
            self.hybrid.memory_bus.load_state_dict(ckpt["memory_bus"], strict=False)
            print("  ✓ Веса memory_bus загружены из базового чекпоинта")
        if "arith_module" in ckpt and getattr(self.hybrid, "arith_module", None) is not None:
            self._load_arith_state_compat(self.hybrid.arith_module, ckpt["arith_module"])
            print("  ✓ Веса arith_module загружены из базового чекпоинта")
        print(f"  ✓ Чекпоинт загружен (исходный шаг: {ckpt.get('step', '?')}, loss: {ckpt.get('loss', '?')})")

        # 4.1 Загрузка весов memory_bus / arith_module для продолжения обучения
        mem_ckpt = None
        if memory_ckpt_path and os.path.exists(memory_ckpt_path):
            print(f"[Phase2-Memory] Продолжение обучения memory_bus из: {memory_ckpt_path}")
            mem_ckpt = torch.load(memory_ckpt_path, map_location="cpu", weights_only=True)
            if "memory_bus" in mem_ckpt and self.hybrid.memory_bus is not None:
                mb_sd = mem_ckpt["memory_bus"]
                if self.reset_symbolic:
                    mb_sd = {k: v for k, v in mb_sd.items() if not k.startswith("symbolic.")}
                    print("  • reset_symbolic=True: веса ROSA и Engram сброшены на обучение с нуля (остальная memory_bus загружена)")
                self.hybrid.memory_bus.load_state_dict(mb_sd, strict=False)
                print(f"  ✓ Веса memory_bus восстановлены (шаг: {mem_ckpt.get('step', '?')}, loss: {mem_ckpt.get('loss', '?')})")
            if "arith_module" in mem_ckpt and getattr(self.hybrid, "arith_module", None) is not None:
                self._load_arith_state_compat(self.hybrid.arith_module, mem_ckpt["arith_module"])
                print("  ✓ Веса arith_module восстановлены из memory_ckpt")

        a_ckpt = None
        if self.arith_ckpt_path and os.path.exists(self.arith_ckpt_path):
            a_ckpt = torch.load(self.arith_ckpt_path, map_location="cpu", weights_only=True)
            if "arith_module" in a_ckpt and getattr(self.hybrid, "arith_module", None) is not None:
                self._load_arith_state_compat(self.hybrid.arith_module, a_ckpt["arith_module"])
                print(f"  ✓ Веса arith_module загружены из {self.arith_ckpt_path}")

        if getattr(self.hybrid, "arith_module", None) is not None:
            loaded_ckpts = [c for c in (ckpt, mem_ckpt, a_ckpt) if isinstance(c, dict)]
            if hasattr(self.hybrid.arith_module, "arith_probes"):
                has_trained_probes = any(
                    any("arith_probes.p_base" in k for k in sub.keys())
                    for src in loaded_ckpts
                    for sub in (src.get("arith_module", {}), src.get("state_dict", {}))
                )
                if not has_trained_probes:
                    self._load_arith_state_compat(self.hybrid.arith_module.arith_probes, self.hybrid.memory_probes.state_dict())
                    print("  ✓ arith_probes инициализированы весами memory_probes")
        # 5. Заморозка ВСЕХ параметров модели и адаптеров Фазы 2
        for p in self.k2_model.parameters():
            p.requires_grad = False
        for p in self.rwkv_model.parameters():
            p.requires_grad = False
        for p in self.hybrid.parameters():
            p.requires_grad = False

        # 6. Разморозка механизма памяти / LoRA / арифметического модуля
        if self.train_arith:
            if getattr(self.hybrid, "arith_module", None) is not None:
                self.hybrid.arith_module.tf_prob = self.arith_tf_prob
            # Подхватываем LoRA из ckpt/mem_ckpt (или инициализируем при --use_lora)
            lora_src = mem_ckpt if (mem_ckpt is not None and "rwkv_lora" in mem_ckpt) else (ckpt if "rwkv_lora" in ckpt else None)
            if lora_src is not None or self.use_lora:
                from src.rwkv_lora import apply_lora_to_rwkv, load_lora_state_dict
                rwkv_tr, rwkv_tot = apply_lora_to_rwkv(self.rwkv_model, r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0)
                n_l = load_lora_state_dict(self.rwkv_model, lora_src["rwkv_lora"]) if lora_src is not None else 0
                if self.use_lora and not self.freeze_lora:
                    for n, p in self.rwkv_model.named_parameters():
                        p.requires_grad = ("lora_A." in n or "lora_B." in n)
                    print(f"  ✓ LoRA ({n_l} тензоров) РАЗМОРОЖЕНА для совместного обучения ({rwkv_tr / 1e6:.2f}M / {rwkv_tot / 1e6:.2f}M, lr={self.lora_lr})")
                else:
                    for p in self.rwkv_model.parameters():
                        p.requires_grad = False
                    print(f"  ✓ LoRA ({n_l} тензоров) загружена из чекпоинта и ЗАМОРОЖЕНА")
            self.rwkv_model.gradient_checkpointing = True
            self.rwkv_model.ckpt_stride = 2
            # Держим arith_module строго в float32 для стабильности поразрядных голов (без NaN в bf16)
            self.hybrid.arith_module.float()
            self.hybrid.arith_module.tf_prob = self.arith_tf_prob
            for p in self.hybrid.arith_module.parameters():
                p.requires_grad = True
            arith_tr = sum(p.numel() for p in self.hybrid.arith_module.parameters() if p.requires_grad)
            print(f"[Phase2-Arith] Режим train_arith=True (fp32): всё заморожено, обучается ТОЛЬКО arith_module ({arith_tr:,} параметров, group_size={self.arith_group_size})")
        elif self.symbolic_only:
            # Учим ТОЛЬКО ROSA и Engram (symbolic), все остальные части memory_bus, адаптеры и LoRA заморожены
            sym = self.hybrid.memory_bus.symbolic
            sym.rosa.in_proj.float()
            sym.rosa.out_proj.float()
            sym.rosa.len_gain.data = sym.rosa.len_gain.data.float()
            sym.rosa.len_bias.data = sym.rosa.len_bias.data.float()
            sym.rosa.occ_scale.data = sym.rosa.occ_scale.data.float()
            sym.engram.read_proj.float()
            sym.engram.write_proj.float()
            sym.engram.key_proj.float()
            sym.engram.gate.data = sym.engram.gate.data.float()
            for name, p in sym.named_parameters():
                if name == "rosa.rosa_embed.weight" and sym.rosa._frozen_emb_ref:
                    p.requires_grad = False
                else:
                    p.requires_grad = True
            if self.use_lora:
                from src.rwkv_lora import apply_lora_to_rwkv, load_lora_state_dict
                apply_lora_to_rwkv(self.rwkv_model, r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0)
                if memory_ckpt_path and os.path.exists(memory_ckpt_path):
                    m_ck = torch.load(memory_ckpt_path, map_location="cpu", weights_only=True)
                    if "rwkv_lora" in m_ck:
                        load_lora_state_dict(self.rwkv_model, m_ck["rwkv_lora"])
                for p in self.rwkv_model.parameters():
                    p.requires_grad = False
                self.rwkv_model.gradient_checkpointing = True
            print("[Phase2-Memory] Режим symbolic_only=True: обучаются ТОЛЬКО ROSA и Engram (fp32), всё остальное заморожено.")
        else:
            for p in self.hybrid.memory_bus.parameters():
                p.requires_grad = True
            if self.hybrid.memory_bus.symbolic.rosa._frozen_emb_ref:
                self.hybrid.memory_bus.symbolic.rosa.rosa_embed.requires_grad_(False)
            if self.unfreeze_adapters:
                for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
                    mod = getattr(self.hybrid, name, None)
                    if mod is not None:
                        for p in mod.parameters():
                            p.requires_grad = True
                print("[Phase2-Memory] Адаптеры K2-RWKV разморожены для совместного обучения")
            if self.use_lora:
                from src.rwkv_lora import apply_lora_to_rwkv, load_lora_state_dict
                rwkv_tr, rwkv_tot = apply_lora_to_rwkv(self.rwkv_model, r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0)
                if memory_ckpt_path and os.path.exists(memory_ckpt_path):
                    m_ck = torch.load(memory_ckpt_path, map_location="cpu", weights_only=True)
                    if "rwkv_lora" in m_ck:
                        load_lora_state_dict(self.rwkv_model, m_ck["rwkv_lora"])
                if self.freeze_lora:
                    for p in self.rwkv_model.parameters():
                        p.requires_grad = False
                    print(f"[Phase2-Memory LoRA] Загружено из чекпоинта и ЗАМОРОЖЕНО (freeze_lora=True)")
                else:
                    print(f"[Phase2-Memory LoRA] RWKV-7: обучаемо {rwkv_tr / 1e6:.2f}M / {rwkv_tot / 1e6:.2f}M параметров (r={lora_r}, alpha={lora_alpha})")
                self.rwkv_model.gradient_checkpointing = True

        mem_trainable = sum(p.numel() for p in self.hybrid.memory_bus.parameters() if p.requires_grad)
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[Phase2-Memory] Обучаемых параметров памяти: {mem_trainable:,} ({total_trainable:,} всего)")
        gc.collect()

    def on_fit_start(self):
        # Защита скалярных вентилей памяти от квантования bfloat16 (BFloat16 ULP Stall)
        mb = self.hybrid.memory_bus
        mb.symbolic.rosa.len_gain.data = mb.symbolic.rosa.len_gain.data.float()
        mb.symbolic.rosa.len_bias.data = mb.symbolic.rosa.len_bias.data.float()
        mb.symbolic.rosa.occ_scale.data = mb.symbolic.rosa.occ_scale.data.float()
        mb.symbolic.engram.gate.data = mb.symbolic.engram.gate.data.float()
        mb.coverage.penalty_scale.data = mb.coverage.penalty_scale.data.float()
        if self.train_arith and getattr(self.hybrid, "arith_module", None) is not None:
            self.hybrid.arith_module.float()

        # Выгрузка неиспользуемых в forward таблиц в CPU RAM (~410 МБ VRAM)
        if hasattr(self.k2_model, "lm_head"):
            self.k2_model.lm_head.to("cpu")
        if hasattr(self.k2_model, "model") and hasattr(self.k2_model.model, "embed_tokens"):
            self.k2_model.model.embed_tokens.to("cpu")
        if mb is not None and mb.symbolic.rosa._frozen_emb_ref:
            mb.symbolic.rosa.rosa_embed.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._carry_states = None
        mb.reset_session()
    def _load_arith_state_compat(self, arith_mod, sd: dict):
        cur_sd = arith_mod.state_dict()
        fixed_sd = {}
        expanded = []
        skipped = []
        for k, v in sd.items():
            if k not in cur_sd:
                continue
            cur = cur_sd[k]
            if cur.shape == v.shape:
                fixed_sd[k] = v
                continue

            # 1) Расширение win_pos_emb [24, D] -> [32, D] (старые 24 в хвосте, новые 8 = нули)
            if k == "win_pos_emb" and v.ndim == 2 and cur.shape[1] == v.shape[1] and cur.shape[0] > v.shape[0]:
                padded = torch.zeros_like(cur)
                padded[-v.shape[0] :] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            # 2) Расширение arith_probes.p_base [L, 8, H, D] -> [L, 12, H, D]
            # Старые 8 сохраняем; новые 4 оставляем со штатной малой инициализацией (0.02),
            # чтобы при нулевых новых столбцах head_proj не возникло седловой точки 0*0
            if k.endswith("p_base") and v.ndim == 4 and cur.shape[0] == v.shape[0] and cur.shape[2:] == v.shape[2:] and cur.shape[1] > v.shape[1]:
                padded = cur.clone()
                padded[:, : v.shape[1]] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            # 3) Расширение arith_probes.layer_scales [L, 1, 8, 1, D] -> [L, 1, 12, 1, D]
            if k.endswith("layer_scales") and v.ndim == 5 and cur.shape[:2] == v.shape[:2] and cur.shape[3:] == v.shape[3:] and cur.shape[2] > v.shape[2]:
                padded = cur.clone()
                padded[:, :, : v.shape[2]] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            # 4) Расширение arith_probes.delta_proj.weight [512, 256] -> [768, 256] (новые строки = нули)
            if k.endswith("delta_proj.weight") and v.ndim == 2 and cur.shape[1] == v.shape[1] and cur.shape[0] > v.shape[0]:
                padded = torch.zeros_like(cur)
                padded[: v.shape[0]] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            # 5) Расширение arith_probes.delta_proj.bias [512] -> [768] (новые элементы = нули)
            if k.endswith("delta_proj.bias") and v.ndim == 1 and cur.shape[0] > v.shape[0]:
                padded = torch.zeros_like(cur)
                padded[: v.shape[0]] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            # 6) Расширение state_reader.head_proj.weight [64, 512] -> [64, 768] (новые столбцы = нули)
            # Гарантирует 100% совпадение выхода со старым 8-зондовым чекпоинтом на шаге 0
            if k.endswith("head_proj.weight") and v.ndim == 2 and cur.shape[0] == v.shape[0] and cur.shape[1] > v.shape[1]:
                padded = torch.zeros_like(cur)
                padded[:, : v.shape[1]] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            skipped.append(k)

        arith_mod.load_state_dict(fixed_sd, strict=False)
        if expanded:
            print(f"  • _load_arith_state_compat: расширены слои ({len(expanded)}): {', '.join(expanded)}")
        if skipped:
            print(f"  • _load_arith_state_compat: пропущены {len(skipped)} слоёв с новой формой")

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        token_chunks = [c.to(self.device) for c in batch["token_chunks"]]
        target_chunks = [c.to(self.device) for c in batch["target_chunks"]]
        chunk_trigger_events = batch.get("chunk_trigger_events")
        if chunk_trigger_events is not None:
            chunk_trigger_events = [
                {
                    pos: {k: v.to(self.device) for k, v in ev_dict.items()}
                    for pos, ev_dict in c_map.items()
                }
                for c_map in chunk_trigger_events
            ]

        accum = max(1, int(getattr(self.trainer, "accumulate_grad_batches", 1)))
        is_accum_end = ((batch_idx + 1) % accum == 0)
        diag_step = self.global_step + 1
        need_full_logits = is_accum_end and (diag_step % self.log_window_steps == 0 or self.global_step == 0)

        # Быстрый почанковый backward для train_arith (освобождает 3/4 графов VRAM на лету)
        if self.train_arith and ("teacher_probs" not in batch):
            B = token_chunks[0].shape[0]
            num_chunks = len(token_chunks)
            use_memory = self.hybrid.memory_bus is not None

            if "reset_mask" in batch:
                reset_mask = batch["reset_mask"]
                if isinstance(reset_mask, torch.Tensor):
                    reset_mask = [bool(x) for x in reset_mask.tolist()]
                if use_memory:
                    self.hybrid.memory_bus.reset_slots(reset_mask)
                if self._carry_states is not None:
                    if all(reset_mask):
                        self._carry_states = None
                    elif any(reset_mask):
                        for l in range(len(self._carry_states)):
                            for b, do_reset in enumerate(reset_mask):
                                if do_reset:
                                    self._carry_states[l]["att"]["shift"][b].zero_()
                                    self._carry_states[l]["att"]["att"][b].zero_()
                                    self._carry_states[l]["ffn"]["shift"][b].zero_()
                states = self._carry_states if self._carry_states is not None else self.hybrid.rwkv.get_initial_states(B, self.device)
            else:
                if use_memory:
                    self.hybrid.memory_bus.reset_session()
                states = self.hybrid.rwkv.get_initial_states(B, self.device)

            n_valid_ce_chunks = max(1, sum(1 for tc in target_chunks if (tc != -100).any().item()))
            n_pos_total = 0
            n_neg_total = 0
            if chunk_trigger_events is not None:
                for c_idx_cnt in range(num_chunks):
                    c_map = chunk_trigger_events[c_idx_cnt] if c_idx_cnt < len(chunk_trigger_events) else None
                    if not c_map:
                        continue
                    c_len_cnt = token_chunks[c_idx_cnt].shape[1]
                    for pos_cnt in sorted(p for p in c_map.keys() if 0 <= p < c_len_cnt):
                        if bool((c_map[pos_cnt]["gate"] > 0.5).any().item()):
                            n_pos_total += 1
                        else:
                            n_neg_total += 1

            rwkv_trainable = any(p.requires_grad for p in self.hybrid.rwkv.parameters())
            sym_hook = self.hybrid.memory_bus.apply_symbolic_step if use_memory else None
            win_len = getattr(self.hybrid.arith_module, "win_len", 32)
            prev_tail_ids = None

            ce_losses_det: List[torch.Tensor] = []
            norm_losses_det: List[torch.Tensor] = []
            pos_losses_det: List[torch.Tensor] = []
            neg_losses_det: List[torch.Tensor] = []
            total_loss_val = 0.0
            last_logits_for_diag = None
            last_x_for_diag = None
            diag_logits_chunks: List[torch.Tensor] = []
            loss_last_for_pl = None

            for c_idx, chunk_idx in enumerate(token_chunks):
                tgt_c = target_chunks[c_idx]
                trig_ev = (
                    chunk_trigger_events[c_idx]
                    if chunk_trigger_events is not None and c_idx < len(chunk_trigger_events)
                    else None
                )
                skip_grad_chunk0 = (
                    c_idx == 0
                    and ("reset_mask" not in batch or self._carry_states is None)
                    and self.training
                    and not self.symbolic_only
                    and not trig_ev
                    and not rwkv_trainable
                )
                if skip_grad_chunk0:
                    with torch.no_grad():
                        logits_c, states, _, x_out_c, layer_hiddens = self.hybrid.rwkv(
                            idx=chunk_idx,
                            states=states,
                            return_layer_hiddens=True,
                            symbolic_contour=sym_hook,
                            compute_logits=need_full_logits,
                        )
                    c_arith_pairs = []
                    c_arith_losses = []
                else:
                    logits_c, x_out_c, states, layer_hiddens, c_arith_pairs, c_arith_losses = self.hybrid.forward_chunk_with_triggers(
                        chunk_idx=chunk_idx,
                        states=states,
                        sym_hook=sym_hook,
                        trigger_events=trig_ev,
                        rwkv_frozen=(not rwkv_trainable),
                        prev_tail_ids=prev_tail_ids,
                        return_x_out=True,
                        compute_logits=need_full_logits,
                    )

                prev_tail_ids = chunk_idx[:, -win_len:].detach()
                if need_full_logits and logits_c is not None:
                    diag_logits_chunks.append(logits_c.detach())

                loss_c = None
                valid_mask = tgt_c != -100
                if valid_mask.any():
                    if need_full_logits and logits_c is not None:
                        ce_c = F.cross_entropy(
                            logits_c.reshape(-1, logits_c.size(-1)), tgt_c.reshape(-1), ignore_index=-100
                        )
                    else:
                        valid_logits = self.hybrid.rwkv.head(x_out_c[valid_mask])
                        ce_c = F.cross_entropy(valid_logits.float(), tgt_c[valid_mask])
                    ce_losses_det.append(ce_c.detach())
                    loss_c = ce_c / n_valid_ce_chunks

                if c_arith_pairs:
                    denom_norm = max(1, (n_pos_total + n_neg_total) * self.hybrid.n_layer)
                    for d_l, s_l in c_arith_pairs:
                        for delta_s, s in zip(d_l, s_l):
                            nl = torch.sum(delta_s.pow(2)) / (torch.sum(s.pow(2)) + 1e-6)
                            norm_losses_det.append(nl.detach())
                            term_n = (self.beta_norm / denom_norm) * nl
                            loss_c = term_n if loss_c is None else (loss_c + term_n)

                if c_arith_losses and trig_ev is not None:
                    sorted_pos = sorted(p for p in trig_ev.keys() if 0 <= p < chunk_idx.shape[1])
                    for l_step, pos_ev in zip(c_arith_losses, sorted_pos):
                        l_f32 = l_step.float()
                        if not torch.isfinite(l_f32):
                            continue
                        has_pos = bool((trig_ev[pos_ev]["gate"] > 0.5).any().item())
                        if has_pos:
                            pos_losses_det.append(l_f32.detach())
                            w_a = self.beta_arith / max(1, n_pos_total)
                        else:
                            neg_losses_det.append(l_f32.detach())
                            w_a = self.beta_arith * 0.25 / max(1, n_neg_total)
                        term_a = w_a * l_f32
                        loss_c = term_a if loss_c is None else (loss_c + term_a)

                if c_idx < num_chunks - 1:
                    last_entropy = 0.0
                    if use_memory:
                        with torch.no_grad():
                            last_tok_logits = (
                                logits_c[:, -1, :]
                                if (logits_c is not None)
                                else self.hybrid.rwkv.head(x_out_c[:, -1, :].detach())
                            )
                            probs = F.softmax(last_tok_logits.float(), dim=-1)
                            last_entropy = float(-(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1).mean().item())
                    with torch.no_grad():
                        states, _ = self.hybrid.forward_chunk_knowledge(
                            states,
                            layer_hiddens,
                            modality_dropout=0.0,
                            disable_knowledge_bank=False,
                            shuffle_bank=False,
                            last_entropy=last_entropy,
                            disable_memory_bus=False,
                        )
                        states = [
                            {
                                "att": {"shift": s["att"]["shift"].detach(), "att": s["att"]["att"].detach()},
                                "ffn": {"shift": s["ffn"]["shift"].detach()},
                            }
                            for s in states
                        ]
                else:
                    if "reset_mask" in batch:
                        self._carry_states = [
                            {
                                "att": {"shift": s["att"]["shift"].detach(), "att": s["att"]["att"].detach()},
                                "ffn": {"shift": s["ffn"]["shift"].detach()},
                            }
                            for s in states
                        ]
                    if use_memory:
                        self.hybrid.memory_bus.semantic.fifo.detach_session()
                        self.hybrid.memory_bus.symbolic.engram.detach_session()
                    if need_full_logits:
                        last_logits_for_diag = logits_c.detach() if logits_c is not None else self.hybrid.rwkv.head(x_out_c.detach())
                        last_x_for_diag = x_out_c.detach()

                if loss_c is not None:
                    total_loss_val += float(loss_c.detach().item())

                if c_idx < num_chunks - 1:
                    if loss_c is not None and loss_c.requires_grad:
                        (loss_c / accum).backward()
                    del logits_c, x_out_c, loss_c, c_arith_losses, c_arith_pairs
                else:
                    if loss_c is not None and loss_c.requires_grad:
                        loss_last_for_pl = loss_c
                    else:
                        loss_last_for_pl = next(p for p in self.parameters() if p.requires_grad).sum() * 0.0

            with torch.no_grad():
                ce_val = float(torch.stack(ce_losses_det).mean().item()) if ce_losses_det else 0.0
                norm_val = float(torch.stack(norm_losses_det).mean().item()) if norm_losses_det else 0.0
                if pos_losses_det and neg_losses_det:
                    l_pos_v = float(torch.stack(pos_losses_det).mean().item())
                    l_neg_v = float(torch.stack(neg_losses_det).mean().item())
                    arith_loss_val = l_pos_v + 0.25 * l_neg_v
                    arith_pos_loss_val = l_pos_v
                elif pos_losses_det:
                    arith_loss_val = float(torch.stack(pos_losses_det).mean().item())
                    arith_pos_loss_val = arith_loss_val
                elif neg_losses_det:
                    arith_loss_val = 0.25 * float(torch.stack(neg_losses_det).mean().item())
                    arith_pos_loss_val = None
                else:
                    arith_loss_val = 0.0
                    arith_pos_loss_val = None

                mb = self.hybrid.memory_bus
                engram_gate = torch.tanh(mb.symbolic.engram.gate.float()).item()
                cur_metrics: Dict[str, float] = {
                    "01_loss/train_total": float(total_loss_val),
                    "01_loss/train_ce": float(ce_val),
                    "01_loss/train_ppl": float(math.exp(min(ce_val, 20.0))),
                    "01_loss/norm_penalty": float(norm_val),
                    "01_loss/arith_total": float(arith_loss_val),
                }
                if arith_pos_loss_val is not None:
                    cur_metrics["05_arith/loss_active_pos"] = arith_pos_loss_val

                am = getattr(self.hybrid.arith_module, "last_metrics", {})
                for k_am in (
                    "op_acc", "gate_f1",
                    "sign_acc_a", "exp_acc_a", "digit_acc_a", "exact_acc_a",
                    "sign_acc_b", "exp_acc_b", "digit_acc_b", "exact_acc_b",
                    "loss_a", "loss_b",
                ):
                    if k_am in am and math.isfinite(float(am[k_am])):
                        cur_metrics[f"05_arith/{k_am}"] = float(am[k_am])

                reinj = self.hybrid.arith_module.reinjection
                a_tanh = torch.tanh(reinj.alpha.detach().float())
                a_abs = a_tanh.abs()
                cur_metrics["05_arith/reinj_alpha_abs"] = float(a_abs.mean().item())
                cur_metrics["05_arith/reinj_alpha_max"] = float(a_abs.max().item())
                cur_metrics["05_arith/reinj_alpha_signed"] = float(a_tanh.mean().item())
                if a_abs.numel() >= 24:
                    cur_metrics["05_arith/reinj_alpha_early_0_7"] = float(a_abs[:8].mean().item())
                    cur_metrics["05_arith/reinj_alpha_mid_8_15"] = float(a_abs[8:16].mean().item())
                    cur_metrics["05_arith/reinj_alpha_late_16_23"] = float(a_abs[16:24].mean().item())
                cur_metrics["05_arith/delta_s_norm"] = float(getattr(self.hybrid, "_last_arith_delta_norm", 0.0))
                cur_metrics["05_arith/reinj_rel_delta"] = float(getattr(self.hybrid, "_last_arith_rel_delta", 0.0))
                cur_metrics["05_arith/reinj_cos_sim_batch"] = float(getattr(self.hybrid, "_last_arith_cos_sim", 0.0))
                g_logits = getattr(self.hybrid, "_last_arith_gate_logits", None)
                if g_logits is not None:
                    cur_metrics["05_arith/gate_prob_mean"] = float(torch.sigmoid(g_logits.detach().float()).mean().item())

                if is_accum_end:
                    vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    vram_res = torch.cuda.memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    vram_peak = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
                    cur_metrics["04_perf/vram_allocated_gb"] = float(vram_alloc)
                    cur_metrics["04_perf/vram_reserved_gb"] = float(vram_res)
                    cur_metrics["04_perf/vram_peak_gb"] = float(vram_peak)
                    cur_metrics["04_perf/ram_mb"] = float(ram_mb)

                if need_full_logits and diag_logits_chunks and last_logits_for_diag is not None:
                    corr_tok = 0
                    tot_tok = 0
                    for lc, tc in zip(diag_logits_chunks, target_chunks):
                        vm = tc != -100
                        if vm.any():
                            preds = lc.argmax(dim=-1)
                            corr_tok += int((preds[vm] == tc[vm]).sum().item())
                            tot_tok += int(vm.sum().item())
                    if tot_tok > 0:
                        cur_metrics["top1"] = corr_tok / tot_tok * 100.0

                    sample_logits = last_logits_for_diag[0, ::4, :].float()
                    cur_metrics["02_stability/logit_max"] = float(sample_logits.abs().max().item())
                    cur_metrics["02_stability/logit_std"] = float(sample_logits.std().item())
                    probs = F.softmax(sample_logits, dim=-1)
                    cur_metrics["03_hybrid_gates/output_entropy"] = float(-(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean().item())

                    per_tok_losses = [
                        F.cross_entropy(lc[0].float(), tc[0], reduction="none", ignore_index=-100).detach().cpu()
                        for lc, tc in zip(diag_logits_chunks, target_chunks)
                    ]
                    self._last_diag = {
                        "tokens": torch.cat([c[0].detach().cpu() for c in token_chunks], dim=0),
                        "targets": torch.cat([c[0].detach().cpu() for c in target_chunks], dim=0),
                        "losses": torch.cat(per_tok_losses, dim=0),
                        "last_logits_0": last_logits_for_diag[0].detach().cpu(),
                        "chunk_lens": [c.shape[1] for c in token_chunks],
                    }

                for mk, mv in cur_metrics.items():
                    self._win_buf.setdefault(mk, []).append(mv)

                pos_hist = self._win_buf.get("05_arith/loss_active_pos", [])
                disp_arith = (sum(pos_hist) / len(pos_hist)) if pos_hist else arith_loss_val
                self.log("arith", disp_arith, prog_bar=True, on_step=True, on_epoch=False)
                if arith_pos_loss_val is not None:
                    self.log("arith_pos", arith_pos_loss_val, prog_bar=False, on_step=True, on_epoch=False)

                win_loss = sum(self._win_buf["01_loss/train_total"]) / len(self._win_buf["01_loss/train_total"])
                top1_hist = self._win_buf.get("top1", [])
                win_top1 = (sum(top1_hist) / len(top1_hist)) if top1_hist else 0.0

            self.log("01_loss/train_total", win_loss, on_step=True, on_epoch=False, prog_bar=True, logger=False)
            self.log("loss/total", win_loss, on_step=True, on_epoch=False, logger=False)
            self.log("gate", engram_gate, on_step=True, on_epoch=False, prog_bar=True, logger=False)
            if top1_hist:
                self.log("top1", win_top1, on_step=True, on_epoch=False, prog_bar=True, logger=False)

            return loss_last_for_pl

        arith_losses = []
        if "reset_mask" in batch:
            B = token_chunks[0].shape[0]
            reset_mask = batch["reset_mask"]
            if isinstance(reset_mask, torch.Tensor):
                reset_mask = [bool(x) for x in reset_mask.tolist()]
            if self._carry_states is not None:
                if all(reset_mask):
                    self._carry_states = None
                elif any(reset_mask):
                    for l in range(len(self._carry_states)):
                        for b, do_reset in enumerate(reset_mask):
                            if do_reset:
                                self._carry_states[l]["att"]["shift"][b].zero_()
                                self._carry_states[l]["att"]["att"][b].zero_()
                                self._carry_states[l]["ffn"]["shift"][b].zero_()

            logits_list, final_states, delta_states, curr_states, arith_losses = self.hybrid.forward_tbptt(
                token_chunks=token_chunks,
                initial_states=self._carry_states,
                disable_knowledge_bank=False,
                shuffle_bank=False,
                reset_memory_bus=False,
                disable_memory_bus=False,
                reset_mask=reset_mask,
                symbolic_only=self.symbolic_only,
                chunk_trigger_events=chunk_trigger_events,
                return_arith_losses=True,
                detach_chunk_boundary=self.train_arith
            )
            self._carry_states = [
                {
                    "att": {"shift": s["att"]["shift"].detach(), "att": s["att"]["att"].detach()},
                    "ffn": {"shift": s["ffn"]["shift"].detach()},
                }
                for s in final_states
            ]
            self.hybrid.memory_bus.semantic.fifo.detach_session()
            self.hybrid.memory_bus.symbolic.engram.detach_session()
        else:
            logits_list, final_states, delta_states, curr_states, arith_losses = self.hybrid.forward_tbptt(
                token_chunks=token_chunks,
                initial_states=None,
                disable_knowledge_bank=False,
                shuffle_bank=False,
                reset_memory_bus=True,
                disable_memory_bus=False,
                reset_mask=None,
                symbolic_only=self.symbolic_only,
                chunk_trigger_events=chunk_trigger_events,
                return_arith_losses=True,
                detach_chunk_boundary=self.train_arith
            )

        # 1. Почанковая кросс-энтропия и штраф Фробениуса
        loss_total, ce_loss, norm_loss = compute_hybrid_loss(
            logits_list, target_chunks, delta_states, curr_states, beta_norm=self.beta_norm
        )

        # 1.1 Сбалансированный арифметический лосс (активные вычисления vs NOP в fp32)
        arith_loss_val = 0.0
        arith_pos_loss_val: Optional[float] = None
        if arith_losses and chunk_trigger_events is not None:
            pos_losses: List[torch.Tensor] = []
            neg_losses: List[torch.Tensor] = []
            flat_events = [
                ev_dict
                for c_map in chunk_trigger_events
                if c_map
                for ev_dict in c_map.values()
            ]
            for l_step, ev_dict in zip(arith_losses, flat_events):
                l_f32 = l_step.float()
                if not torch.isfinite(l_f32):
                    continue
                has_pos = bool((ev_dict["gate"] > 0.5).any().item())
                if has_pos:
                    pos_losses.append(l_f32)
                else:
                    neg_losses.append(l_f32)

            if pos_losses and neg_losses:
                l_pos = torch.stack(pos_losses).mean()
                l_neg = torch.stack(neg_losses).mean()
                l_arith = l_pos + 0.25 * l_neg
                arith_pos_loss_val = float(l_pos.item())
            elif pos_losses:
                l_arith = torch.stack(pos_losses).mean()
                arith_pos_loss_val = float(l_arith.item())
            elif neg_losses:
                l_arith = 0.25 * torch.stack(neg_losses).mean()
            else:
                l_arith = torch.stack(arith_losses).float().mean()

            loss_total = loss_total + self.beta_arith * l_arith
            arith_loss_val = float(l_arith.item())
        elif arith_losses:
            l_arith = torch.stack(arith_losses).float().mean()
            loss_total = loss_total + self.beta_arith * l_arith
            arith_loss_val = float(l_arith.item())

        # 2. ULD-дистилляция Вассерштейна (если передан кэш учителя)
        distill_loss = torch.tensor(0.0, device=self.device)
        if "teacher_probs" in batch:
            teacher_probs = batch["teacher_probs"].to(self.device)
            full_student_logits = torch.cat(logits_list, dim=1)
            distill_loss = wasserstein_uld_loss(full_student_logits, teacher_probs)
            loss_total = loss_total + self.lambda_uld * distill_loss

        # 3. Метрики состояния, логитов, памяти и ресурсов
        with torch.no_grad():
            gates = torch.tanh(self.hybrid.state_reinjection.alpha).abs()
            mean_gate = gates.mean().item()
            max_gate = gates.max().item()

            vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
            ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)

            # Точность top-1 по ВСЕМ валидным токенам всех чанков
            corr_tok = 0
            tot_tok = 0
            for lc, tc in zip(logits_list, target_chunks):
                vm = tc != -100
                if vm.any():
                    preds = lc.argmax(dim=-1)
                    corr_tok += int((preds[vm] == tc[vm]).sum().item())
                    tot_tok += int(vm.sum().item())
            top1_acc = (corr_tok / tot_tok * 100.0) if tot_tok > 0 else 0.0

            last_logits = logits_list[-1]
            sample_logits = last_logits[0, ::4, :].float()
            logit_max = sample_logits.abs().max().item()
            logit_std = sample_logits.std().item()
            probs = F.softmax(sample_logits, dim=-1)
            output_entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean().item()
            train_ppl = math.exp(min(ce_loss.item(), 20.0))

            mb = self.hybrid.memory_bus
            rosa_len_gain = float((0.05 + F.softplus(mb.symbolic.rosa.len_gain.float())).item())
            rosa_len_bias = float(mb.symbolic.rosa.len_bias.float().item())
            rosa_occ_scale = float(F.softplus(mb.symbolic.rosa.occ_scale.float()).item())
            engram_gate = torch.tanh(mb.symbolic.engram.gate.float()).item()
            cov_scale = mb.coverage.penalty_scale.abs().item()
            m_ep_norm = mb.larimar.M_ep.float().norm().item()
            archive_len = len(mb.semantic.archive.chunks_cpu)

            # Раздельный лосс на совпадениях ROSA (L_match >= 2) и без них (на последнем чанке окна)
            rosa_loss_match = 0.0
            rosa_loss_nomatch = 0.0
            rosa_match_ratio = 0.0
            last_ml = getattr(mb.symbolic.rosa, "last_match_lens", None)
            if last_ml is not None and last_ml.shape == target_chunks[-1].shape:
                tc_last = target_chunks[-1]
                valid_last = tc_last != -100
                if valid_last.any():
                    per_tok_ce = F.cross_entropy(
                        last_logits.float().reshape(-1, last_logits.size(-1)),
                        tc_last.reshape(-1),
                        reduction="none",
                        ignore_index=-100,
                    ).view_as(tc_last)
                    m_mask = valid_last & (last_ml >= 2.0)
                    nm_mask = valid_last & (last_ml < 2.0)
                    rosa_match_ratio = float(m_mask.sum().item() / max(1, int(valid_last.sum().item())))
                    if m_mask.any():
                        rosa_loss_match = float(per_tok_ce[m_mask].mean().item())
                    if nm_mask.any():
                        rosa_loss_nomatch = float(per_tok_ce[nm_mask].mean().item())

            # Накопление в скользящем окне для усреднённого логирования
            cur_metrics = {
                "01_loss/train_total": float(loss_total.item()),
                "01_loss/train_ce": float(ce_loss.item()),
                "01_loss/train_ppl": float(train_ppl),
                "01_loss/norm_penalty": float(norm_loss.item()),
                "02_stability/logit_max": float(logit_max),
                "02_stability/logit_std": float(logit_std),
                "03_memory/rosa_len_gain": rosa_len_gain,
                "03_memory/rosa_len_bias": rosa_len_bias,
                "03_memory/rosa_occ_scale": rosa_occ_scale,
                "03_memory/rosa_match_ratio": rosa_match_ratio,
                "03_memory/engram_gate_tanh": float(engram_gate),
                "03_memory/coverage_penalty_scale": float(cov_scale),
                "03_memory/larimar_m_ep_norm": float(m_ep_norm),
                "03_memory/archive_chunks": float(archive_len),
                "03_hybrid_gates/output_entropy": float(output_entropy),
                "03_hybrid_gates/mean_abs_tanh": float(mean_gate),
                "03_hybrid_gates/max_abs_tanh": float(max_gate),
                "04_perf/vram_allocated_gb": float(vram_alloc),
                "04_perf/ram_mb": float(ram_mb),
                "top1": float(top1_acc),
            }
            if self.train_arith:
                cur_metrics["01_loss/arith_total"] = arith_loss_val
                if arith_pos_loss_val is not None:
                    cur_metrics["05_arith/loss_active_pos"] = arith_pos_loss_val
                am = getattr(self.hybrid.arith_module, "last_metrics", {})
                for k_am in (
                    "op_acc", "gate_f1",
                    "sign_acc_a", "exp_acc_a", "digit_acc_a", "exact_acc_a",
                    "sign_acc_b", "exp_acc_b", "digit_acc_b", "exact_acc_b",
                    "loss_a", "loss_b",
                ):
                    if k_am in am and math.isfinite(float(am[k_am])):
                        cur_metrics[f"05_arith/{k_am}"] = float(am[k_am])

                reinj = self.hybrid.arith_module.reinjection
                a_tanh = torch.tanh(reinj.alpha.detach().float())
                a_abs = a_tanh.abs()
                cur_metrics["05_arith/reinj_alpha_abs"] = float(a_abs.mean().item())
                cur_metrics["05_arith/reinj_alpha_max"] = float(a_abs.max().item())
                cur_metrics["05_arith/reinj_alpha_signed"] = float(a_tanh.mean().item())
                if a_abs.numel() >= 24:
                    cur_metrics["05_arith/reinj_alpha_early_0_7"] = float(a_abs[:8].mean().item())
                    cur_metrics["05_arith/reinj_alpha_mid_8_15"] = float(a_abs[8:16].mean().item())
                    cur_metrics["05_arith/reinj_alpha_late_16_23"] = float(a_abs[16:24].mean().item())
                cur_metrics["05_arith/delta_s_norm"] = float(getattr(self.hybrid, "_last_arith_delta_norm", 0.0))
                cur_metrics["05_arith/reinj_rel_delta"] = float(getattr(self.hybrid, "_last_arith_rel_delta", 0.0))
                cur_metrics["05_arith/reinj_cos_sim_batch"] = float(getattr(self.hybrid, "_last_arith_cos_sim", 0.0))
                g_logits = getattr(self.hybrid, "_last_arith_gate_logits", None)
                if g_logits is not None:
                    cur_metrics["05_arith/gate_prob_mean"] = float(torch.sigmoid(g_logits.detach().float()).mean().item())

                pos_hist = self._win_buf.get("05_arith/loss_active_pos", [])
                disp_arith = (sum(pos_hist) / len(pos_hist)) if pos_hist else arith_loss_val
                self.log("arith", disp_arith, prog_bar=True, on_step=True, on_epoch=False)
                if arith_pos_loss_val is not None:
                    self.log("arith_pos", arith_pos_loss_val, prog_bar=False, on_step=True, on_epoch=False)
            if rosa_loss_match > 0.0:
                cur_metrics["03_memory/rosa_loss_on_matches"] = rosa_loss_match
            if rosa_loss_nomatch > 0.0:
                cur_metrics["03_memory/rosa_loss_on_nomatches"] = rosa_loss_nomatch
            if "teacher_probs" in batch:
                cur_metrics["01_loss/distill_uld"] = float(distill_loss.item())
            for mk, mv in cur_metrics.items():
                self._win_buf.setdefault(mk, []).append(mv)

            win_loss = sum(self._win_buf["01_loss/train_total"]) / len(self._win_buf["01_loss/train_total"])
            win_top1 = sum(self._win_buf["top1"]) / len(self._win_buf["top1"])

            if (self.global_step + 1) % 100 == 0 or self.global_step == 0:
                accum = max(1, int(getattr(self.trainer, "accumulate_grad_batches", 1)))
                is_accum_end = ((batch_idx + 1) % accum == 0)
                diag_step = self.global_step + 1
                if is_accum_end and (diag_step % self.log_window_steps == 0 or self.global_step == 0):
                    per_tok_losses = [
                        F.cross_entropy(
                            lc[0].float(), tc[0], reduction="none", ignore_index=-100
                        ).detach().cpu()
                        for lc, tc in zip(logits_list, target_chunks)
                    ]
                    self._last_diag = {
                        "tokens": torch.cat([c[0].detach().cpu() for c in token_chunks], dim=0),
                        "targets": torch.cat([c[0].detach().cpu() for c in target_chunks], dim=0),
                        "losses": torch.cat(per_tok_losses, dim=0),
                        "last_logits_0": last_logits[0].detach().cpu(),
                        "chunk_lens": [c.shape[1] for c in token_chunks],
                    }

        # Прогресс-бар и коллбэки получают усреднённые значения за окно
        self.log("01_loss/train_total", win_loss, on_step=True, on_epoch=False, prog_bar=True, logger=False)
        self.log("loss/total", win_loss, on_step=True, on_epoch=False, logger=False)
        self.log("gate", engram_gate, on_step=True, on_epoch=False, prog_bar=True, logger=False)
        self.log("top1", win_top1, on_step=True, on_epoch=False, prog_bar=True, logger=False)

        return loss_total

    def on_before_optimizer_step(self, optimizer):
        with torch.no_grad():
            total_sq = 0.0
            mb = self.hybrid.memory_bus
            for sub_name in ["symbolic", "semantic", "larimar", "kalmanet", "coverage", "source_type_embed"]:
                mod = getattr(mb, sub_name, None)
                if mod is None:
                    continue
                bsq = 0.0
                for p in mod.parameters():
                    if p.grad is not None:
                        bsq += p.grad.detach().float().pow(2).sum().item()
                total_sq += bsq
                self._grad_buf.setdefault(f"02_stability/grad_norm_mem_{sub_name}", []).append(math.sqrt(bsq))

            ad_sq = 0.0
            for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
                mod = getattr(self.hybrid, name, None)
                if mod is not None:
                    for p in mod.parameters():
                        if p.grad is not None:
                            ad_sq += p.grad.detach().float().pow(2).sum().item()
            lora_sq = 0.0
            for n, p in self.hybrid.rwkv.named_parameters():
                if p.grad is not None and ("lora_A." in n or "lora_B." in n):
                    lora_sq += p.grad.detach().float().pow(2).sum().item()
            total_sq += ad_sq + lora_sq
            self._grad_buf.setdefault("02_stability/grad_norm_adapters", []).append(math.sqrt(ad_sq))
            self._grad_buf.setdefault("02_stability/grad_norm_lora", []).append(math.sqrt(lora_sq))

            if getattr(self.hybrid, "arith_module", None) is not None:
                reinj_sq = 0.0
                alu_sq = 0.0
                for n_a, p_a in self.hybrid.arith_module.named_parameters():
                    if p_a.grad is not None:
                        g2 = p_a.grad.detach().float().pow(2).sum().item()
                        if n_a.startswith("reinjection."):
                            reinj_sq += g2
                        else:
                            alu_sq += g2
                total_sq += reinj_sq + alu_sq
                self._grad_buf.setdefault("02_stability/grad_norm_arith_alu", []).append(math.sqrt(alu_sq))
                self._grad_buf.setdefault("02_stability/grad_norm_arith_reinj", []).append(math.sqrt(reinj_sq))

            self._grad_buf.setdefault("02_stability/grad_norm_global", []).append(math.sqrt(total_sq))
            # Каждые log_window_steps шагов оптимизатора пишем честные средние за окно в TensorBoard
            next_step = self.global_step + 1
            if next_step % self.log_window_steps == 0 and self.logger is not None and hasattr(self.logger, "experiment"):
                tb = self.logger.experiment
                for mk, mvals in self._win_buf.items():
                    if mvals:
                        tb.add_scalar(mk, sum(mvals) / len(mvals), global_step=next_step)
                for gk, gvals in self._grad_buf.items():
                    if gvals:
                        tb.add_scalar(gk, sum(gvals) / len(gvals), global_step=next_step)
                self._win_buf.clear()
                self._grad_buf.clear()

    def configure_optimizers(self):
        if self.train_arith:
            arith_matrix = []
            arith_scalars = []
            for name, p in self.hybrid.arith_module.named_parameters():
                if not p.requires_grad:
                    continue
                if name.endswith(("reinjection.alpha", "stream_mhc_logits", "group_pool_slack", "win_ctx_gate")) or p.ndim < 2:
                    arith_scalars.append(p)
                else:
                    arith_matrix.append(p)
            lora_params = [
                p for n, p in self.rwkv_model.named_parameters()
                if p.requires_grad and ("lora_A." in n or "lora_B." in n)
            ]
            opt_groups = [
                {"params": arith_matrix, "lr": self.arith_lr, "weight_decay": self.weight_decay},
                {"params": arith_scalars, "lr": self.arith_lr * 5.0, "weight_decay": 0.0},
            ]
            if lora_params:
                opt_groups.append({"params": lora_params, "lr": self.lora_lr, "weight_decay": 0.01})
            try:
                import bitsandbytes as bnb
                return bnb.optim.AdamW8bit(opt_groups, betas=(0.9, 0.98), eps=1e-8)
            except ImportError:
                return torch.optim.AdamW(
                    opt_groups,
                    betas=(0.9, 0.98),
                    eps=1e-8,
                )

        if self.symbolic_only:
            sym_matrices = []
            sym_scalars = []
            scalar_names = ("rosa.len_gain", "rosa.len_bias", "rosa.occ_scale", "engram.gate")
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                if name.endswith(scalar_names) or p.ndim < 2:
                    sym_scalars.append(p)
                else:
                    sym_matrices.append(p)
            opt_groups = [
                g for g in [
                    {"params": sym_matrices, "lr": max(3e-4, self.lr), "weight_decay": 0.01},
                    {"params": sym_scalars, "lr": max(1e-3, self.lr * 3.0), "weight_decay": 0.0},
                ]
                if g["params"]
            ]
            return torch.optim.AdamW(opt_groups, betas=(0.9, 0.98), eps=1e-8)

        rosa_scalar_params = []
        other_scalar_params = []
        semantic_params = []
        adapter_params = []
        lora_params = []
        matrix_params = []
        rosa_scalars = ("rosa.len_gain", "rosa.len_bias", "rosa.occ_scale")
        other_scalars = ("engram.gate", "coverage.penalty_scale")
        adapter_prefixes = ("hybrid.memory_probes.", "hybrid.query_proj.", "hybrid.perceiver.", "hybrid.cross_attn.", "hybrid.state_reinjection.")
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_A." in name or "lora_B." in name:
                lora_params.append(p)
            elif name.startswith(adapter_prefixes):
                adapter_params.append(p)
            elif name.endswith(rosa_scalars):
                rosa_scalar_params.append(p)
            elif name.endswith(other_scalars) or p.ndim == 0:
                other_scalar_params.append(p)
            elif ".semantic." in name:
                semantic_params.append(p)
            else:
                matrix_params.append(p)

        raw_groups = [
            {"params": matrix_params, "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": semantic_params, "lr": self.lr * 5.0, "weight_decay": self.weight_decay},
            {"params": rosa_scalar_params, "lr": self.lr * 2.0, "weight_decay": 0.0},
            {"params": other_scalar_params, "lr": self.lr * 5.0, "weight_decay": 0.0},
            {"params": adapter_params, "lr": self.adapter_lr, "weight_decay": self.weight_decay},
            {"params": lora_params, "lr": self.lora_lr, "weight_decay": 0.01},
        ]
        opt_groups = [g for g in raw_groups if g["params"]]
        return torch.optim.AdamW(
            opt_groups,
            betas=(0.9, 0.98),
            eps=1e-8,
        )


class Phase2MemoryCheckpointCallback(Callback):
    """
    Чекпоинтинг для phase2_memory:
      - Сохраняет адаптеры Фазы 2 + обученную шину memory_bus в checkpoints/phase2_memory/
      - Определение лучшего чекпоинта после накопления окна avg_window=50
    """
    def __init__(self, save_dir: str = "checkpoints/phase2_memory", save_every: int = 250, avg_window: int = 50):
        super().__init__()
        self.save_dir = save_dir
        self.save_every = save_every
        self.avg_window = avg_window
        self.best_loss = float("inf")
        self.last_saved_step = -1
        self.last_best_step = -1
        self.loss_window: List[float] = []
        os.makedirs(save_dir, exist_ok=True)

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule, outputs, batch, batch_idx):
        accum = max(1, int(getattr(trainer, "accumulate_grad_batches", 1)))
        if (batch_idx + 1) % accum != 0:
            return
        loss_val = None
        if getattr(pl_module, "train_arith", False):
            val = trainer.callback_metrics.get("arith_pos", None) if trainer.callback_metrics else None
            if val is not None:
                loss_val = val.item()
        else:
            val = trainer.callback_metrics.get("loss/total", None) if trainer.callback_metrics else None
            if val is not None:
                loss_val = val.item()
            elif isinstance(outputs, dict) and "loss" in outputs:
                loss_val = outputs["loss"].item() * trainer.accumulate_grad_batches

        if loss_val is not None:
            self.loss_window.append(loss_val)
            if len(self.loss_window) > self.avg_window:
                self.loss_window.pop(0)

        step = trainer.global_step
        if step <= 0:
            return

        avg_loss = sum(self.loss_window) / len(self.loss_window) if self.loss_window else loss_val

        if step % self.save_every == 0 and step != self.last_saved_step:
            self.last_saved_step = step
            save_path = os.path.join(self.save_dir, f"phase2_memory_step_{step:05d}.pt")
            self._save_ckpt(pl_module, step, avg_loss, save_path)

        if (
            step != self.last_best_step
            and avg_loss is not None
            and len(self.loss_window) >= self.avg_window
            and avg_loss < self.best_loss
        ):
            self.best_loss = avg_loss
            self.last_best_step = step
            best_path = os.path.join(self.save_dir, "phase2_memory_best.pt")
            self._save_ckpt(pl_module, step, avg_loss, best_path)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        step = trainer.global_step
        avg_loss = sum(self.loss_window) / len(self.loss_window) if self.loss_window else None
        final_path = os.path.join(self.save_dir, "phase2_memory_final.pt")
        self._save_ckpt(pl_module, step, avg_loss, final_path)

    def _save_ckpt(self, pl_module: pl.LightningModule, step: int, loss: Optional[float], path: str):
        h = pl_module.hybrid
        payload = {
            "step": step,
            "loss": loss,
            "phase": "2_memory",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "memory_probes": {k: v.cpu() for k, v in h.memory_probes.state_dict().items()},
            "query_proj": {k: v.cpu() for k, v in h.query_proj.state_dict().items()},
            "perceiver": {k: v.cpu() for k, v in h.perceiver.state_dict().items()},
            "cross_attn": {k: v.cpu() for k, v in h.cross_attn.state_dict().items()},
            "state_reinjection": {k: v.cpu() for k, v in h.state_reinjection.state_dict().items()},
            "memory_bus": {k: v.cpu() for k, v in h.memory_bus.state_dict().items()},
        }
        if getattr(h, "arith_module", None) is not None:
            payload["arith_module"] = {k: v.cpu() for k, v in h.arith_module.state_dict().items()}
        from src.rwkv_lora import get_lora_state_dict
        lora_sd = get_lora_state_dict(h.rwkv)
        if lora_sd:
            payload["rwkv_lora"] = lora_sd
        torch.save(payload, path)
        loss_str = f"{loss:.4f}" if loss is not None else "N/A"
        print(f"\n[Checkpoint Phase2-Memory] Сохранены веса -> {path} (AvgLoss({self.avg_window}): {loss_str}, шаг {step})")
