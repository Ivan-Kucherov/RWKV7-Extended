# =============================================================================
# ФАЗА 3: CO-ADAPTATION С ЖЕСТКИМ КОНТРОЛЕМ VRAM НА RTX 3060 12 ГБ
# =============================================================================
import os
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

import math
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import RWKV7aLM, K2HorizonKnowledgeBank, HybridRWKV7KnowledgeBank, compute_hybrid_loss
from data_utils import Phase1MathDataset
from configuration_k2_horizon import K2HorizonConfig
from modeling_k2_horizon import K2HorizonForCausalLM

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False


def train_phase3(
    k2_path: str = r"G:\models\K2-Horizon-0.9B",
    rwkv_path: str = r"G:\models\RWKV7-G1k-1.5B-20260930",
    parquet_pattern: str = r"G:\Downloads\math_rewrite_dataset.chunk0-1fc861c5c5-0000*.parquet",
    phase2_checkpoint: str = "checkpoints/phase2/phase2_adapter_step_20000.pt",
    batch_size: int = 2,
    accumulate_grad_batches: int = 16,
    chunk_size: int = 128,
    num_chunks: int = 4,
    adapter_lr: float = 2e-4,
    rwkv_lr: float = 2e-5,  # в 10 раз ниже адаптеров!
    beta_norm: float = 0.01,
    modality_dropout: float = 0.15,
    disable_knowledge_bank: bool = False,
    max_steps: int = 25000,
    save_every: int = 2500,
    output_dir: str = "checkpoints/phase3"
):
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 70)
    print("ФАЗА 3: CO-ADAPTATION С ЖЕСТКИМ КОНТРОЛЕМ VRAM НА RTX 3060 12 ГБ")
    print(f"Устройство: {device} | Микробатч: {batch_size} | Накопление: {accumulate_grad_batches} (эфф. батч: {batch_size * accumulate_grad_batches})")
    print(f"Modality Dropout: {modality_dropout} | Контрольный режим без банка (Ablation): {disable_knowledge_bank}")
    print(f"Скорость обучения: Адаптеры={adapter_lr}, RWKV-7={rwkv_lr}")
    print("=" * 70)

    # 1. Загрузка K2-Horizon
    print("[1/4] Загрузка K2-Horizon (замороженная)...")
    cfg = K2HorizonConfig()
    k2_model = K2HorizonForCausalLM(cfg)
    sf_file = os.path.join(k2_path, "model-00000-of-00001.safetensors")
    if os.path.exists(sf_file):
        from safetensors.torch import load_file
        weights = load_file(sf_file, device="cpu")
        k2_model.load_state_dict(weights, strict=False)
    k2_model.to(dtype=torch.bfloat16, device=device)
    k2_model.eval()
    for p in k2_model.parameters():
        p.requires_grad = False

    # 2. Инициализация и разморозка RWKV-7 1.5B
    print("[2/4] Инициализация RWKV-7 1.5B...")
    rwkv_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
    rwkv_model.to(dtype=torch.bfloat16, device=device)
    rwkv_model.train()
    for p in rwkv_model.parameters():
        p.requires_grad = True

    # 3. Сборка гибридной модели
    print("[3/4] Сборка гибридной модели...")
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
    )
    hybrid.to(dtype=torch.bfloat16, device=device)

    # Загружаем адаптеры из Фазы 2, если есть чекпоинт
    if os.path.exists(phase2_checkpoint):
        print(f"  Загрузка обученных адаптеров Фазы 2: {phase2_checkpoint}")
        ckpt = torch.load(phase2_checkpoint, map_location=device)
        adapters = ckpt["adapters_state_dict"]
        hybrid.memory_probes.load_state_dict(adapters["memory_probes"])
        hybrid.query_proj.load_state_dict(adapters["query_proj"])
        hybrid.perceiver.load_state_dict(adapters["perceiver"])
        hybrid.cross_attn.load_state_dict(adapters["cross_attn"])
        hybrid.state_reinjection.load_state_dict(adapters["state_reinjection"])

    # Разделение параметров по группам скорости обучения:
    adapter_params = [
        p for n, p in hybrid.named_parameters()
        if p.requires_grad and not n.startswith("rwkv") and not n.startswith("knowledge_bank")
    ]
    rwkv_params = [p for p in rwkv_model.parameters() if p.requires_grad]

    param_groups = [
        {"params": adapter_params, "lr": adapter_lr, "weight_decay": 0.01},
        {"params": rwkv_params, "lr": rwkv_lr, "weight_decay": 0.01}
    ]

    # Критическое требование памяти: использование AdamW8bit для экономии VRAM (~75% на оптимизаторе)
    if HAS_BNB:
        print("[Memory Guard] Используется bitsandbytes.optim.AdamW8bit (экономия VRAM ~3.1 GiB)")
        optimizer = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.98))
    else:
        print("[Memory Guard] bitsandbytes не обнаружен, используется torch.optim.AdamW")
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    # 4. Данные
    dataset = Phase1MathDataset(
        parquet_dir_or_pattern=parquet_pattern,
        k2_model_dir=k2_path,
        max_samples=50000,
        prefix_len=num_chunks * chunk_size // 2,
        target_len=num_chunks * chunk_size // 2
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=0)

    step = 0
    running_loss = 0.0
    optimizer.zero_grad()
    pbar = tqdm(total=max_steps, desc="Фаза 3: Co-Adaptation")

    while step < max_steps:
        for batch in dataloader:
            tokens_in = batch["rwkv_prefix_ids"].to(device)
            B = tokens_in.shape[0]

            token_chunks = [tokens_in[:, i*chunk_size : (i+1)*chunk_size] for i in range(tokens_in.shape[1] // chunk_size)]
            target_chunks = token_chunks

            # Modality Dropout p=0.15 для защиты от коллапса
            logits_list, _, delta_states, curr_states = hybrid.forward_tbptt(
                token_chunks=token_chunks,
                modality_dropout=modality_dropout,
                disable_knowledge_bank=disable_knowledge_bank,
                shuffle_bank=False
            )

            loss_total, ce_loss, norm_loss = compute_hybrid_loss(
                logits_list, target_chunks, delta_states, curr_states, beta_norm=beta_norm
            )

            loss = loss_total / accumulate_grad_batches
            loss.backward()
            running_loss += loss.item() * accumulate_grad_batches

            if (step + 1) % accumulate_grad_batches == 0:
                torch.nn.utils.clip_grad_norm_(hybrid.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            step += 1
            if step % 10 == 0:
                with torch.no_grad():
                    gates = torch.tanh(hybrid.state_reinjection.alpha).abs()
                    mean_gate = gates.mean().item()
                avg_loss = running_loss / 10
                pbar.set_postfix({"Loss": f"{avg_loss:.4f}", "MeanGate": f"{mean_gate:.3f}"})
                running_loss = 0.0
            pbar.update(1)

            if step % save_every == 0 or step == max_steps:
                save_path = os.path.join(output_dir, f"phase3_full_step_{step}.pt")
                torch.save({
                    "step": step,
                    "rwkv_state_dict": rwkv_model.state_dict(),
                    "adapters_state_dict": {
                        "memory_probes": hybrid.memory_probes.state_dict(),
                        "query_proj": hybrid.query_proj.state_dict(),
                        "perceiver": hybrid.perceiver.state_dict(),
                        "cross_attn": hybrid.cross_attn.state_dict(),
                        "state_reinjection": hybrid.state_reinjection.state_dict(),
                    },
                    "alpha_gates": hybrid.state_reinjection.alpha.detach().cpu(),
                    "optimizer": optimizer.state_dict(),
                }, save_path)
                print(f"\n[Чекпоинт сохранен]: {save_path}")

            if step >= max_steps:
                break

    pbar.close()
    print("\n Фаза 3 успешно завершена!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Запуск Фазы 3: совместный тюнинг Co-Adaptation")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=16)
    parser.add_argument("--rwkv_lr", type=float, default=2e-5)
    parser.add_argument("--adapter_lr", type=float, default=2e-4)
    parser.add_argument("--disable_knowledge_bank", action="store_true", help="Ablation baseline: Delta S = 0")
    parser.add_argument("--max_steps", type=int, default=25000)
    args = parser.parse_args()

    train_phase3(
        batch_size=args.batch_size,
        accumulate_grad_batches=args.accumulate,
        rwkv_lr=args.rwkv_lr,
        adapter_lr=args.adapter_lr,
        disable_knowledge_bank=args.disable_knowledge_bank,
        max_steps=args.max_steps
    )
