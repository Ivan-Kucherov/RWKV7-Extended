# train_phase1.py
# =============================================================================
# ФАЗА 1 НА PYTORCH LIGHTNING: ПРОГРЕВ СОФТ-ПРОМПТА S -> E (10.33M ПАРАМЕТРОВ)
# Полное разделение на модули:
#   - src/streaming_dataset.py : Потоковый датасет Parquet (ОЗУ < 100 МБ)
#   - src/eval_cache.py        : Кэш и расчет вероятностей токенов (Top-5)
#   - src/callbacks.py         : Детальный прогресс-бар и качественная генерация
#   - src/lightning_module.py  : Модель Lightning в BFloat16 с авто-восстановлением
# =============================================================================
import os
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import argparse
import torch
torch.set_float32_matmul_precision('high')
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint

from typing import Optional
from src.streaming_dataset import Phase1ParquetStreamingDataset, Phase1PretokenizedDataset, MemmapPhase1Dataset
from src.lightning_module import Phase1LightningModule
from src.callbacks import QualitativeGenerationCallback, DetailedProgressBar, Phase1AdapterCheckpointCallback


def resolve_experiment_name(base_dir: str = "logs/phase1", user_exp_name: Optional[str] = None) -> str:
    """
    Формирует имя эксперимента:
      - Если передано пользователем --exp_name, используется оно
      - Иначе автоматически присваивает номер exp_001, exp_002, ... с понятным суффиксом
    """
    if user_exp_name:
        return user_exp_name

    os.makedirs(base_dir, exist_ok=True)
    existing = [
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d)) and d.startswith("exp_")
    ]
    max_num = 0
    for d in existing:
        parts = d.split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            max_num = max(max_num, int(parts[1]))
    next_num = max_num + 1
    return f"exp_{next_num:03d}_softprompt"


def train_phase1_lightning(
    k2_path: str = r"G:\models\K2-Horizon-0.9B",
    rwkv_path: str = r"G:\models\RWKV7-G1k-1.5B-20260930",
    parquet_pattern: str = r"G:\Downloads\*.parquet",
    batch_size: int = 4,
    accumulate_grad_batches: int = 4,
    lr: float = 3e-4,
    max_steps: int = 30000,
    save_every: int = 2500,
    eval_gen_every: int = 250,
    exp_name: Optional[str] = None,
    warm_start: bool = True,
    use_binary_cache: bool = False,
    no_cache: bool = False,
    output_dir: str = "checkpoints/phase1_v2",
    log_dir: str = "logs/phase1_v2",
    use_ukb_v2: bool = True,
    k_soft: int = 16,
    sane_a: float = 3.0,
    shuffle_weight: float = 0.5,
    shuffle_margin: float = 0.15,
    shuffle_every: int = 2,
    rwkv_lora_ckpt: Optional[str] = None,
):
    # Определение названия эксперимента и изолированной папки для логов
    exp_name = resolve_experiment_name(base_dir=log_dir, user_exp_name=exp_name)
    exp_log_dir = os.path.join(log_dir, exp_name)
    os.makedirs(exp_log_dir, exist_ok=True)

    print("=" * 80)
    print("  ЗАПУСК ФАЗЫ 1 НА PYTORCH LIGHTNING 2.5")
    print(f"  Эксперимент: {exp_name}")
    print(f"  Папка логов: {exp_log_dir}")
    print(f"  Режим данных: {'Потоковый Parquet без кэша (Streaming)' if no_cache else ('Бинарный кэш 100k' if use_binary_cache else 'Авто-каскад (Memmap / Потоковый Parquet)')}")
    print(f"  Паттерн файлов данных: {parquet_pattern}")
    print(f"  Эффективный батч: {batch_size * accumulate_grad_batches} последовательностей")
    print("=" * 80)

    # 1. Датасет: автоматический выбор режима
    memmap_cache_dir = r"G:\models\cache_phase1_memmap"
    if not no_cache and os.path.exists(os.path.join(memmap_cache_dir, "metadata.json")):
        print(f"[Data] Обнаружен скоростной Memmap-кэш: {memmap_cache_dir}")
        dataset = MemmapPhase1Dataset(cache_dir=memmap_cache_dir)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=0
        )
    else:
        print(f"[Data] Потоковый режим Parquet Streaming (ОЗУ < 100 МБ) по ВСЕМ файлам: {parquet_pattern}")
        dataset = Phase1ParquetStreamingDataset(
            parquet_pattern=parquet_pattern,
            k2_model_dir=k2_path,
            prefix_len=128,
            target_len=96
        )
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            pin_memory=True,
            num_workers=0
        )

    # 2. Lightning модуль с проверкой чекпоинта для теплого старта
    last_p = os.path.join(output_dir, "phase1_adapter_last.pt")
    best_p = os.path.join(output_dir, "phase1_adapter_best.pt")
    warm_start_path = (last_p if os.path.exists(last_p) else best_p) if warm_start else None
    module = Phase1LightningModule(
        k2_path=k2_path,
        rwkv_path=rwkv_path,
        lr=lr,
        warm_start_path=warm_start_path,
        use_ukb_v2=use_ukb_v2,
        k_soft=k_soft,
        sane_a=sane_a,
        shuffle_weight=shuffle_weight,
        shuffle_margin=shuffle_margin,
        shuffle_every=shuffle_every,
        rwkv_lora_ckpt=rwkv_lora_ckpt,
    )

    # 3. TensorBoard Logger: создает папку logs/phase1/<exp_name>/ для раздельного анализа
    tb_logger = TensorBoardLogger(
        save_dir=log_dir,
        name=exp_name,
        version=""
    )

    # 4. Callbacks: чекпоинты адаптеров (20 МБ) + качественная генерация с Top-5 вероятностями + кастомный Progress Bar
    checkpoint_callback = Phase1AdapterCheckpointCallback(
        save_dir=output_dir,
        save_every=save_every,
        save_interval_sec=1800.0,
        top_k=3,
    )
    gen_callback = QualitativeGenerationCallback(
        eval_every=eval_gen_every,
        log_dir=exp_log_dir
    )
    progress_bar = DetailedProgressBar(refresh_rate=1)

    # 5. Lightning Trainer
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        max_steps=max_steps,
        accumulate_grad_batches=accumulate_grad_batches,
        gradient_clip_val=1.0,
        enable_checkpointing=False,  # Отключаем стандартный громоздкий дампер весов
        logger=tb_logger,
        callbacks=[checkpoint_callback, gen_callback, progress_bar],
        log_every_n_steps=1
    )

    print(f"\n[Trainer] Старт Lightning обучения!")
    print(f"[TensorBoard] Команда для запуска дашборда:")
    print(f'  tensorboard --logdir {log_dir} --host "0.0.0.0" --port 6007')
    print(f"[Эксперимент] {exp_name} -> {exp_log_dir}\n")
    trainer.fit(module, train_dataloaders=dataloader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PyTorch Lightning обучение Фазы 1")
    parser.add_argument("--exp_name", type=str, default=None, help="Название эксперимента (например: exp_002_softprompt)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_steps", type=int, default=30000)
    parser.add_argument("--save_every", type=int, default=2500)
    parser.add_argument("--eval_gen_every", type=int, default=250)
    parser.add_argument("--parquet_pattern", type=str, default=r"G:\Downloads\*.parquet")
    parser.add_argument("--no_warm_start", action="store_true", help="Не загружать phase1_adapter_best.pt")
    parser.add_argument("--use_binary_cache", action="store_true", help="Использовать фиксированный бинарный кэш 100k")
    parser.add_argument("--no_cache", action="store_true", help="Принудительный потоковый режим Parquet Streaming без кэша")
    parser.add_argument("--legacy_v1", action="store_true", help="Откат на старую Фазу 1 v1.0 (8 софт-токенов без UKB)")
    parser.add_argument("--k_soft", type=int, default=16, help="Число латентных софт-токенов для K2-Horizon")
    parser.add_argument("--sane_a", type=float, default=3.0, help="Коэффициент порога SANE (tau = a * sqrt(64))")
    parser.add_argument("--shuffle_weight", type=float, default=0.8, help="Вес Shuffle-Contrastive Margin Loss")
    parser.add_argument("--shuffle_margin", type=float, default=0.60, help="Целевой отрыв CE от перемешанного софт-промпта")
    parser.add_argument("--shuffle_every", type=int, default=2, help="Частота расчёта Shuffle-Contrastive Loss (в микробатчах)")
    parser.add_argument("--rwkv_lora_ckpt", type=str, default=None, help="Опциональный чекпоинт RWKV/LoRA для согласования распределения S_l")
    parser.add_argument("--output_dir", type=str, default="checkpoints/phase1_v2")
    parser.add_argument("--log_dir", type=str, default="logs/phase1_v2")
    args = parser.parse_args()

    train_phase1_lightning(
        exp_name=args.exp_name,
        batch_size=args.batch_size,
        accumulate_grad_batches=args.accumulate,
        lr=args.lr,
        max_steps=args.max_steps,
        save_every=args.save_every,
        eval_gen_every=args.eval_gen_every,
        parquet_pattern=args.parquet_pattern,
        warm_start=not args.no_warm_start,
        use_binary_cache=args.use_binary_cache,
        no_cache=args.no_cache,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        use_ukb_v2=(not args.legacy_v1),
        k_soft=args.k_soft,
        sane_a=args.sane_a,
        shuffle_weight=args.shuffle_weight,
        shuffle_margin=args.shuffle_margin,
        shuffle_every=args.shuffle_every,
        rwkv_lora_ckpt=args.rwkv_lora_ckpt,
    )
