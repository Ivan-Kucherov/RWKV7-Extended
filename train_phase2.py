# =============================================================================
# ОБУЧЕНИЕ ФАЗЫ 2: ВЫРАВНИВАНИЕ АДАПТЕРОВ (ADAPTER ALIGNMENT, 39.06M)
# =============================================================================
# Архитектурный контур:
#   - RWKV-7 1.5B: заморожен (BFloat16)
#   - K2-Horizon 0.9B: заморожен (BFloat16, checkpointing на 8 софт-токенах)
#   - Обучаются ВСЕ адаптеры:
#       1. memory_probes (1.11M)
#       2. query_proj (25.20M)
#       3. perceiver (9.55M)
#       4. cross_attn (2.62M)
#       5. state_reinjection (0.58M, r=4)
#       6. скалярные вентили alpha_l (Zero-Init: tanh(alpha) = 0.00 -> 0.05..0.35)
#   - Датасет: NuminaMath-CoT (бинарный Memmap uint16, окно 512, Truncated BPTT)
# =============================================================================
import os
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"

import argparse
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from src.phase2_lightning_module import Phase2LightningModule
from src.phase2_dataset import NuminaMathTBPTTDataset, TBPTTCollateFn
from src.phase2_callbacks import (
    Phase2DetailedProgressBar,
    Phase2AdapterCheckpointCallback,
    Phase2GateMonitorCallback,
    Phase2RichLoggerCallback,
)
from transformers import AutoTokenizer


def train_phase2():
    parser = argparse.ArgumentParser(description="Фаза 2: Выравнивание адаптеров RWKV-7 и K2-Horizon")
    parser.add_argument("--exp_name", type=str, default="exp_002_phase2_alignment", help="Имя эксперимента для логов")
    parser.add_argument("--batch_size", type=int, default=4, help="Размер микробатча")
    parser.add_argument("--accumulate", type=int, default=8, help="Шаги аккумуляции градиента (эффективный батч = 32)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Скорость обучения AdamW")
    parser.add_argument("--beta_norm", type=float, default=0.005, help="Коэффициент штрафа нормы Фробениуса")
    parser.add_argument("--lambda_uld", type=float, default=0.5, help="Коэффициент ULD-дистилляции Вассерштейна")
    parser.add_argument("--max_steps", type=int, default=20000, help="Максимальное число шагов обучения")
    parser.add_argument("--save_every", type=int, default=500, help="Интервал сохранения адаптеров")
    parser.add_argument("--memmap_dir", type=str, default=r"G:\datasets\NuminaMath-CoT\memmap_phase2", help="Каталог Memmap датасета")
    parser.add_argument("--teacher_cache", type=str, default=r"G:\datasets\NuminaMath-CoT\teacher_top64_cache.pt", help="Кэш логитов учителя (опционально)")
    parser.add_argument("--phase1_ckpt", type=str, default="checkpoints/phase1/phase1_adapter_best_v1.pt", help="Чекпоинт Фазы 1")
    parser.add_argument("--phase2_ckpt", type=str, default=None, help="Чекпоинт Фазы 2 для продолжения обучения")
    parser.add_argument("--skip_steps", type=int, default=0, help="Пропустить первые N шагов (чтобы идти по новым данным)")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B", help="Путь к K2-Horizon")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930", help="Путь к RWKV-7")
    parser.add_argument("--num_workers", type=int, default=0, help="Число воркеров DataLoader")
    parser.add_argument("--max_samples", type=int, default=0, help="0 = использовать весь доступный корпус")
    args = parser.parse_args()

    # Оптимизация PyTorch для CUDA
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    print("=" * 80)
    print(" ЗАПУСК ФАЗЫ 2: АВТОРЕГРЕССИОННОЕ ВЫРАВНИВАНИЕ АДАПТЕРОВ (39.06M)")
    print(f"  • Эксперимент: {args.exp_name}")
    print(f"  • Микробатч: {args.batch_size} | Аккумуляция: {args.accumulate} | Эффективный батч: {args.batch_size * args.accumulate}")
    print(f"  • Скорость обучения (LR): {args.lr} | Штраф Фробениуса (beta): {args.beta_norm}")
    print(f"  • Окно Truncated BPTT: 512 токенов (4 чанка с C0 ~ Uniform(32, 128))")
    print(f"  • Веса Фазы 1: {args.phase1_ckpt}")
    print("=" * 80)

    # 1. Датасет и DataLoader
    dataset = NuminaMathTBPTTDataset(
        memmap_dir=args.memmap_dir,
        teacher_cache_path=args.teacher_cache if os.path.exists(args.teacher_cache) else None,
        randomize_c0=True,
        max_samples=args.max_samples
    )
    collate_fn = TBPTTCollateFn(randomize_c0=True, dataset=dataset)
    train_dataset = dataset
    if args.skip_steps > 0:
        skip_samples = args.skip_steps * args.batch_size * args.accumulate
        if skip_samples < len(dataset):
            print(f"  • Пропуск первых {args.skip_steps} шагов ({skip_samples} примеров) — старт со свежих данных")
            train_dataset = torch.utils.data.Subset(dataset, range(skip_samples, len(dataset)))
    dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )

    # 2. Lightning Module
    model = Phase2LightningModule(
        k2_path=args.k2_path,
        rwkv_path=args.rwkv_path,
        phase1_ckpt_path=args.phase1_ckpt,
        lr=args.lr,
        beta_norm=args.beta_norm,
        lambda_uld=args.lambda_uld
    )

    if args.phase2_ckpt and os.path.exists(args.phase2_ckpt):
        print(f"  • Загрузка чекпоинта Фазы 2 для продолжения обучения: {args.phase2_ckpt}")
        ckpt = torch.load(args.phase2_ckpt, map_location="cpu", weights_only=True)
        for name in ["memory_probes", "query_proj", "perceiver", "cross_attn", "state_reinjection"]:
            if name in ckpt and hasattr(model.hybrid, name):
                getattr(model.hybrid, name).load_state_dict(ckpt[name], strict=False)
        print(f"  ✓ Адаптеры Фазы 2 загружены (strict=False, шаг: {ckpt.get('step', '?')}, loss: {ckpt.get('loss', '?')})")

    # 3. Логгер TensorBoard
    log_dir = os.path.join("logs", "phase2")
    logger = TensorBoardLogger(
        save_dir=log_dir,
        name=args.exp_name,
        version=""  # аккуратная структура logs/phase2/exp_name
    )

    # 4. Коллбэки
    diag_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    callbacks = [
        Phase2DetailedProgressBar(refresh_rate=1),
        Phase2AdapterCheckpointCallback(
            save_dir=os.path.join("checkpoints", "phase2"),
            save_every=args.save_every
        ),
        Phase2GateMonitorCallback(
            log_dir=os.path.join(log_dir, args.exp_name),
            report_every=50
        ),
        Phase2RichLoggerCallback(
            tokenizer=diag_tok,
            diag_every=100,
            plot_every=250
        )
    ]

    # 5. Lightning Trainer
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-true",
        max_steps=args.max_steps,
        accumulate_grad_batches=args.accumulate,
        gradient_clip_val=1.0,
        logger=logger,
        callbacks=callbacks,
        enable_checkpointing=False  # отключен тяжелый стандартный ckpt, сохраняем адаптеры через наш коллбэк
    )

    print("\n[Trainer] Старт обучения...")
    trainer.fit(model, train_dataloaders=dataloader)


if __name__ == "__main__":
    train_phase2()
