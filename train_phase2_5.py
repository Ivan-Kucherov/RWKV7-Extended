# =============================================================================
# ОБУЧЕНИЕ ФАЗЫ 2.5: ДЛИННЫЕ ЭПИЗОДЫ (2048-16384+) С ПЕРЕНОСОМ ПАМЯТИ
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
from transformers import AutoTokenizer

from src.phase2_5_dataset import Phase25SequentialDataset, Phase25BatchStreamDataset, phase25_collate_single
from src.phase2_5_memory_module import Phase25MemoryLightningModule, Phase25CheckpointCallback
from src.phase2_callbacks import (
    Phase2DetailedProgressBar,
    Phase2GateMonitorCallback,
    Phase2RichLoggerCallback,
)


def train_phase2_5():
    parser = argparse.ArgumentParser(description="Фаза 2.5: Обучение памяти на длинных эпизодах (2048-16384+)")
    parser.add_argument("--exp_name", type=str, default="exp_001_phase2_5_memory", help="Имя эксперимента")
    parser.add_argument("--manifest", type=str, default=r"G:\datasets\phase2_5_manifest_seed42.parquet")
    parser.add_argument("--tokens_bin", type=str, default=r"G:\datasets\phase2_5_tokens_seed42.bin")
    parser.add_argument("--loss_mask_bin", type=str, default=r"G:\datasets\phase2_5_loss_mask_seed42.bin")
    parser.add_argument("--phase2_ckpt", type=str, default=r"E:\FirstProj\RWKV_Extended\checkpoints\phase2\phase2_adapter_step_04303 v0.1.pt")
    parser.add_argument("--resume_ckpt", type=str, default=None, help="Чекпоинт Фазы 2.5 для возобновления")
    parser.add_argument("--skip_episodes", type=int, default=-1, help="-1 = взять consumed_episodes из resume_ckpt (иначе явный сдвиг)")
    parser.add_argument("--step_offset", type=int, default=-1, help="-1 = взять суммарный step из resume_ckpt (иначе явный сдвиг шагов)")
    parser.add_argument("--reset_rosa_out_proj", action="store_true", help="Обнулить rosa.out_proj.weight после загрузки старого чекпоинта (Zero-Init)")
    parser.add_argument("--rosa_only", action="store_true", help="Заморозить всё кроме весов ROSA и дообучать только ROSA")
    parser.add_argument("--curriculum_ratio", type=float, default=0.20, help="Доля эпизодов прогрева длиной <= 4096")
    parser.add_argument("--batch_size", type=int, default=8, help="Число параллельных независимых потоков эпизодов")
    parser.add_argument("--accumulate", type=int, default=4, help="Шаги аккумуляции градиента (эффективный батч = batch_size * accumulate)")
    parser.add_argument("--num_workers", type=int, default=1, help="Число фоновых воркеров DataLoader (1 = строгий порядок + префетч)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Скорость обучения AdamW для memory_bus")
    parser.add_argument("--beta_norm", type=float, default=0.005, help="Штраф нормы Фробениуса")
    parser.add_argument("--k2_dropout", type=float, default=0.10, help="Вероятность редкого отключения K2-Horizon")
    parser.add_argument("--max_steps", type=int, default=10000, help="Максимум шагов оптимизатора")
    parser.add_argument("--save_every", type=int, default=250, help="Интервал сохранения чекпоинтов")
    parser.add_argument("--seed", type=int, default=42, help="Фиксированный seed")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930")
    args = parser.parse_args()

    pl.seed_everything(args.seed, workers=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    start_ep = 0
    step_offset = 0
    if args.resume_ckpt and os.path.exists(args.resume_ckpt):
        meta_ckpt = torch.load(args.resume_ckpt, map_location="cpu", weights_only=True)
        if args.skip_episodes < 0:
            start_ep = int(meta_ckpt.get("consumed_episodes", 0))
        if args.step_offset < 0:
            step_offset = int(meta_ckpt.get("step", 0))
    if args.skip_episodes >= 0:
        start_ep = args.skip_episodes
    if args.step_offset >= 0:
        step_offset = args.step_offset

    # Сначала читаем общее число эпизодов для расчёта Curriculum
    tmp_ds = Phase25SequentialDataset(
        manifest_path=args.manifest,
        tokens_bin_path=args.tokens_bin,
        start_episode_idx=0,
    )
    curr_eps = int(tmp_ds.total_episodes * args.curriculum_ratio)
    del tmp_ds

    base_dataset = Phase25SequentialDataset(
        manifest_path=args.manifest,
        tokens_bin_path=args.tokens_bin,
        loss_mask_bin_path=args.loss_mask_bin,
        start_episode_idx=start_ep,
        curriculum_episodes=curr_eps,
        curriculum_max_len=4096,
    )
    effective_workers = args.num_workers
    if effective_workers > 1:
        print(f"[Warning] Потоковый TBPTT-датасет требует num_workers <= 1 (передано {effective_workers}), принудительно ставим 1.")
        effective_workers = 1

    dl_kwargs = {
        "num_workers": effective_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if effective_workers > 0:
        dl_kwargs["prefetch_factor"] = 4
        dl_kwargs["persistent_workers"] = True

    if args.batch_size > 1:
        stream_dataset = Phase25BatchStreamDataset(base_dataset, batch_size=args.batch_size)
        dataloader = DataLoader(
            stream_dataset,
            batch_size=None,
            **dl_kwargs,
        )
    else:
        dataloader = DataLoader(
            base_dataset,
            batch_size=1,
            collate_fn=phase25_collate_single,
            **dl_kwargs,
        )

    model = Phase25MemoryLightningModule(
        k2_path=args.k2_path,
        rwkv_path=args.rwkv_path,
        phase2_ckpt_path=args.phase2_ckpt,
        memory_ckpt_path=args.resume_ckpt,
        lr=args.lr,
        beta_norm=args.beta_norm,
        k2_dropout=args.k2_dropout,
        batch_size=args.batch_size,
        seed=args.seed,
        step_offset=step_offset,
        rosa_only=args.rosa_only,
    )
    if args.reset_rosa_out_proj and getattr(model.hybrid, "memory_bus", None) is not None:
        model.hybrid.memory_bus.symbolic.rosa.out_proj.weight.data.zero_()
        print("[Phase2.5] Выполнен Zero-Init сброс symbolic.rosa.out_proj.weight")

    log_dir = os.path.join("logs", "phase2_5")
    logger = TensorBoardLogger(save_dir=log_dir, name=args.exp_name, version="")
    diag_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)
    ckpt_save_dir = os.path.join("checkpoints", "phase2_5_rosa" if args.rosa_only else "phase2_5")
    callbacks = [
        Phase2DetailedProgressBar(refresh_rate=1),
        Phase25CheckpointCallback(save_dir=ckpt_save_dir, save_every=args.save_every),
        Phase2GateMonitorCallback(log_dir=os.path.join(log_dir, args.exp_name), report_every=100),
        Phase2RichLoggerCallback(tokenizer=diag_tok, diag_every=100, plot_every=100),
    ]

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-true",
        max_steps=args.max_steps,
        accumulate_grad_batches=args.accumulate,
        gradient_clip_val=1.0,
        logger=logger,
        callbacks=callbacks,
        enable_checkpointing=False,
    )

    print(f"\n[Phase2.5] Старт обучения с эпизода #{start_ep} (Curriculum={curr_eps}, seed={args.seed})...")
    trainer.fit(model, train_dataloaders=dataloader)


if __name__ == "__main__":
    train_phase2_5()
