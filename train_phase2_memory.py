# =============================================================================
# ОБУЧЕНИЕ PHASE2_MEMORY: ПРОГРЕВ И НАСТРОЙКА МЕХАНИЗМОВ ПАМЯТИ
# =============================================================================
# Архитектурный контур:
#   - RWKV-7 1.5B: заморожен (BFloat16)
#   - K2-Horizon 0.9B: заморожен (BFloat16)
#   - Адаптеры Фазы 2 (39.06M): загружаются из phase2_adapter_step_02750.pt и ЗАМОРОЖЕНЫ
#   - Обучается ТОЛЬКО MultiContourMemoryBus (ROSA, Engram, VRAM FIFO, M+, Larimar, KalmaNet, Coverage)
#   - Датасет: NuminaMath-CoT с самого начала (step=0)
# =============================================================================
import os
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.phase2_memory_module import Phase2MemoryLightningModule, Phase2MemoryCheckpointCallback
from src.phase2_dataset import (
    NuminaMathTBPTTDataset,
    TBPTTCollateFn,
    NuminaMathContinuousStreamDataset,
    Phase25ContinuousStreamDataset,
)
from src.phase2_callbacks import (
    Phase2DetailedProgressBar,
    Phase2GateMonitorCallback,
    Phase2RichLoggerCallback,
)


def train_phase2_memory():
    parser = argparse.ArgumentParser(description="Phase2-Memory: Обучение шины памяти поверх чекпоинта Фазы 2")
    parser.add_argument("--exp_name", type=str, default="exp_003_phase2_memory", help="Имя эксперимента для логов")
    parser.add_argument("--batch_size", type=int, default=4, help="Размер микробатча")
    parser.add_argument("--accumulate", type=int, default=8, help="Шаги аккумуляции градиента (эффективный батч = 32)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Скорость обучения AdamW для memory_bus")
    parser.add_argument("--beta_norm", type=float, default=0.005, help="Коэффициент штрафа нормы Фробениуса")
    parser.add_argument("--lambda_uld", type=float, default=0.5, help="Коэффициент ULD-дистилляции Вассерштейна")
    parser.add_argument("--max_steps", type=int, default=5000, help="Максимальное число шагов обучения")
    parser.add_argument("--save_every", type=int, default=250, help="Интервал сохранения чекпоинтов")
    parser.add_argument("--memmap_dir", type=str, default=r"G:\datasets\NuminaMath-CoT\memmap_phase2", help="Каталог Memmap датасета")
    parser.add_argument("--teacher_cache", type=str, default=r"G:\datasets\NuminaMath-CoT\teacher_top64_cache.pt", help="Кэш логитов учителя")
    parser.add_argument(
        "--phase2_ckpt",
        type=str,
        default=r"E:\FirstProj\RWKV_Extended\checkpoints\phase2\phase2_adapter_step_02750.pt",
        help="Базовый чекпоинт Фазы 2 (адаптеры замораживаются)",
    )
    parser.add_argument(
        "--memory_ckpt",
        type=str,
        default=None,
        help="Чекпоинт phase2_memory для продолжения обучения шины памяти",
    )
    parser.add_argument("--skip_steps", type=int, default=0, help="Пропустить первые N шагов датасета")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B", help="Путь к K2-Horizon")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930", help="Путь к RWKV-7")
    parser.add_argument("--num_workers", type=int, default=0, help="Число воркеров DataLoader")
    parser.add_argument("--max_samples", type=int, default=0, help="0 = использовать весь корпус NuminaMath-CoT")
    parser.add_argument("--continuous_stream", action="store_true", help="Непрерывная подача текстов (с переносом памяти)")
    parser.add_argument("--stream_dataset", type=str, default="numina", choices=["numina", "memory"], help="Источник для --continuous_stream: numina или memory (babilong/toucan/openmath)")
    parser.add_argument("--memory_sources", type=str, default="babilong,toucan,openmath", help="Фильтр source_id для --stream_dataset memory")
    parser.add_argument("--phase2_5_manifest", type=str, default=r"G:\datasets\phase2_5_manifest_seed42.parquet")
    parser.add_argument("--phase2_5_tokens", type=str, default=r"G:\datasets\phase2_5_tokens_seed42.bin")
    parser.add_argument("--phase2_5_mask", type=str, default=r"G:\datasets\phase2_5_loss_mask_seed42.bin")
    parser.add_argument("--numina_data_dir", type=str, default=r"G:\datasets\NuminaMath-CoT\data", help="Каталог parquet-файлов NuminaMath-CoT")
    parser.add_argument("--use_lora", action="store_true", help="Разморозить и дообучать LoRA на RWKV-7")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_lr", type=float, default=2e-5)
    parser.add_argument("--unfreeze_adapters", action="store_true", help="Разморозить адаптеры K2-RWKV для совместного обучения")
    parser.add_argument("--adapter_lr", type=float, default=5e-5)
    parser.add_argument("--symbolic_only", action="store_true", help="Обучать ТОЛЬКО ROSA и Engram (fp32), заморозив всё остальное")
    parser.add_argument("--reset_symbolic", action="store_true", help="Сбросить веса ROSA и Engram на обучение с нуля при загрузке чекпоинта")
    parser.add_argument("--freeze_lora", action="store_true", help="Загрузить LoRA из чекпоинта, но заморозить её")
    parser.add_argument("--babilong_0_4k", action="store_true", help="Заменить 32k babilong на babilong_0_4k (сохраняя шафл toucan/openmath)")
    parser.add_argument("--copy_aug_prob", type=float, default=0.15, help="Доля эпизодов с Copy-Paste / Long-Range Recall аугментацией в memory-стриме")
    parser.add_argument("--train_arith", action="store_true", help="Обучать облегченный арифметический контур (arith_module)")
    parser.add_argument("--arith_lr", type=float, default=3e-4, help="Скорость обучения для arith_module")
    parser.add_argument("--beta_arith", type=float, default=1.0, help="Вес арифметического лосса")
    parser.add_argument("--arith_group_size", type=int, default=4, help="Число слоев n в группе GroupedStateReader")
    parser.add_argument("--arith_aug_prob", type=float, default=0.65, help="Вероятность синтетических арифметических вставок")
    parser.add_argument("--arith_ckpt", type=str, default=None, help="Путь к чекпоинту для догрузки arith_module")
    parser.add_argument("--log_window_steps", type=int, default=10, help="Окно усреднения метрик в TensorBoard (в шагах оптимизатора)")
    parser.add_argument("--diag_every", type=int, default=50, help="Интервал текстовой диагностики (шаги)")
    parser.add_argument("--plot_every", type=int, default=50, help="Интервал sniper-промптов и графиков позиций (шаги)")
    parser.add_argument("--save_dir", type=str, default=os.path.join("checkpoints", "phase2_memory"), help="Каталог для сохранения чекпоинтов")
    parser.add_argument("--log_dir", type=str, default=os.path.join("logs", "phase2_memory"), help="Каталог для логов TensorBoard")
    parser.add_argument("--arith_tf_prob", type=float, default=0.85, help="Вероятность Teacher Forcing в ALU (1-p = выход модели)")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    print("=" * 80)
    print(" ЗАПУСК PHASE2_MEMORY: ОБУЧЕНИЕ МЕХАНИЗМОВ ПАМЯТИ (NuminaMath-CoT С НАЧАЛА)")
    print(f"  • Эксперимент: {args.exp_name}")
    print(f"  • Базовый чекпоинт Фазы 2 (заморожен): {args.phase2_ckpt}")
    print(f"  • Микробатч: {args.batch_size} | Аккумуляция: {args.accumulate} | Эффективный батч: {args.batch_size * args.accumulate}")
    print(f"  • LR (memory_bus): {args.lr} | Max steps: {args.max_steps}")
    print("=" * 80)

    diag_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)

    # 1. Датасет: непрерывный поток (memory или NuminaMath-CoT) или стандартный Memmap 512
    if args.continuous_stream:
        if args.stream_dataset == "memory":
            src_list = [s.strip() for s in args.memory_sources.split(",") if s.strip()]
            stream_ds = Phase25ContinuousStreamDataset(
                manifest_path=args.phase2_5_manifest,
                tokens_bin_path=args.phase2_5_tokens,
                loss_mask_bin_path=args.phase2_5_mask,
                sources=src_list,
                batch_size=args.batch_size,
                skip_episodes=args.skip_steps,
                copy_aug_prob=args.copy_aug_prob,
                babilong_override_manifest=(r"G:\datasets\babilong_0_4k_manifest_seed42.parquet" if args.babilong_0_4k else None),
                babilong_override_tokens=(r"G:\datasets\babilong_0_4k_tokens_seed42.bin" if args.babilong_0_4k else None),
                babilong_override_mask=(r"G:\datasets\babilong_0_4k_loss_mask_seed42.bin" if args.babilong_0_4k else None),
                tokenizer=diag_tok,
                train_arith=args.train_arith,
                arith_aug_prob=args.arith_aug_prob,
            )
            print(f"[Phase2-Memory] Режим: непрерывный поток MEMORY ({src_list}, {stream_ds.total_episodes:,} эпизодов)")
        else:
            stream_ds = NuminaMathContinuousStreamDataset(
                data_dir=args.numina_data_dir,
                tokenizer=diag_tok,
                batch_size=args.batch_size,
                skip_episodes=args.skip_steps,
                train_arith=args.train_arith,
                arith_aug_prob=args.arith_aug_prob,
            )
            print(f"[Phase2-Memory] Режим: непрерывный поток NuminaMath-CoT ({len(stream_ds.files)} parquet-файлов)")
        dataloader = DataLoader(
            stream_ds,
            batch_size=None,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        dataset = NuminaMathTBPTTDataset(
            memmap_dir=args.memmap_dir,
            teacher_cache_path=args.teacher_cache if os.path.exists(args.teacher_cache) else None,
            randomize_c0=True,
            max_samples=args.max_samples,
        )
        collate_fn = TBPTTCollateFn(randomize_c0=True, dataset=dataset)
        train_dataset = dataset
        if args.skip_steps > 0:
            skip_samples = args.skip_steps * args.batch_size * args.accumulate
            if skip_samples < len(dataset):
                print(f"  • Пропуск первых {args.skip_steps} шагов ({skip_samples} примеров)")
                train_dataset = torch.utils.data.Subset(dataset, range(skip_samples, len(dataset)))
        dataloader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
        )

    # 2. Lightning Module
    model = Phase2MemoryLightningModule(
        k2_path=args.k2_path,
        rwkv_path=args.rwkv_path,
        phase2_ckpt_path=args.phase2_ckpt,
        memory_ckpt_path=args.memory_ckpt,
        lr=args.lr,
        beta_norm=args.beta_norm,
        lambda_uld=args.lambda_uld,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_lr=args.lora_lr,
        unfreeze_adapters=args.unfreeze_adapters,
        adapter_lr=args.adapter_lr,
        log_window_steps=args.log_window_steps,
        symbolic_only=args.symbolic_only,
        reset_symbolic=args.reset_symbolic,
        freeze_lora=args.freeze_lora,
        train_arith=args.train_arith,
        arith_lr=args.arith_lr,
        beta_arith=args.beta_arith,
        arith_group_size=args.arith_group_size,
        arith_ckpt_path=args.arith_ckpt,
        arith_tf_prob=args.arith_tf_prob,
    )

    # 3. Логгер TensorBoard
    log_dir = args.log_dir
    logger = TensorBoardLogger(
        save_dir=log_dir,
        name=args.exp_name,
        version="",
    )

    # 4. Коллбэки
    callbacks = [
        Phase2DetailedProgressBar(refresh_rate=1),
        Phase2MemoryCheckpointCallback(
            save_dir=args.save_dir,
            save_every=args.save_every,
            avg_window=50,
        ),
        Phase2GateMonitorCallback(
            log_dir=os.path.join(log_dir, args.exp_name),
            report_every=50,
        ),
        Phase2RichLoggerCallback(
            tokenizer=diag_tok,
            diag_every=args.diag_every,
            plot_every=args.plot_every,
        ),
    ]

    # 5. Trainer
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

    print("\n[Trainer] Старт обучения phase2_memory...")
    trainer.fit(model, train_dataloaders=dataloader)


if __name__ == "__main__":
    train_phase2_memory()
