# train_phase2.py
# =============================================================================
# ОБУЧЕНИЕ ФАЗЫ 2 (v2.1): ВЫРАВНИВАНИЕ UKB v2.1 + DUAL-LORA + ROSA/ENGRAM
# =============================================================================
# Архитектурный контур:
#   - RWKV-7 1.5B: заморожена база (BFloat16 AMP) + Dual-LoRA:
#       * lora_main (r=128) — адаптация под домен и шину UKB v2.1
#       * lora_mem  (r=16, ранние слои) — интеграция ROSA + DynamicSessionEngram
#   - K2-Horizon 0.9B: заморожена (1-проходный транскодер, 16 софт-токенов)
#   - Шина знаний UKB v2.1:
#       * memory_probes + query_proj + UniversalQueryHub + K2HorizonPlugin (enc/dec)
#       * SANEDeltaStateReinjection (адаптивный неэкспансивный, a=3.0)
#       * legacy-контуры (KalmaNet, Defrag, VRAMFifo, Larimar) отключены
#   - Датасеты:
#       * NuminaMath-CoT (Memmap uint16, TBPTT 512) -> адаптер K2 (domain="math")
#       * babilong (Parquet, окна 512)              -> память ROSA/Engram (domain="memory")
# =============================================================================
import os

os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"
os.environ["HF_HOME"] = "G:/hf_cache"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

import argparse
import glob
import random
from typing import Any, Dict, List, Optional

import pyarrow.parquet as pq
import pytorch_lightning as pl
import torch
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from src.phase2_callbacks import (
    Phase2AdapterCheckpointCallback,
    Phase2DetailedProgressBar,
    Phase2GateMonitorCallback,
    Phase2RichLoggerCallback,
)
from src.phase2_dataset import (
    MixedContinuousStreamDataset,
    NuminaMathContinuousStreamDataset,
    NuminaMathTBPTTDataset,
    Phase25ContinuousStreamDataset,
    TBPTTCollateFn,
)
from src.phase2_lightning_module import Phase2LightningModule


class BabilongTBPTTDataset(Dataset):
    """
    Читает parquet-файлы babilong и формирует окна фиксированной длины (512 токенов)
    в том же формате, что и NuminaMathTBPTTDataset, с пометкой domain='memory'.
    """

    def __init__(self, parquet_pattern: str, tokenizer: Any, seq_len: int = 512, max_samples: int = 0):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.samples: List[str] = []

        files = sorted(glob.glob(parquet_pattern)) if any(c in parquet_pattern for c in "*?") else [parquet_pattern]
        files = [f for f in files if os.path.isfile(f)]
        if not files:
            raise FileNotFoundError(f"Файлы babilong не найдены по пути: {parquet_pattern}")

        for fpath in files:
            table = pq.read_table(fpath)
            cols = set(table.column_names)
            data = table.to_pydict()
            n_rows = table.num_rows
            for i in range(n_rows):
                if {"input", "question", "target"}.issubset(cols):
                    txt = f"{data['input'][i]}\nQuestion: {data['question'][i]}\nAnswer: {data['target'][i]}"
                elif "text" in cols:
                    txt = str(data["text"][i])
                else:
                    continue
                if txt.strip():
                    self.samples.append(txt)
                    if max_samples > 0 and len(self.samples) >= max_samples:
                        break
            if max_samples > 0 and len(self.samples) >= max_samples:
                break

        print(f"[Babilong] Загружено примеров для памяти: {len(self.samples)} из {len(files)} файлов")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ids = self.tokenizer.encode(self.samples[idx], add_special_tokens=False)
        # Берем хвост последовательности, чтобы вопрос и ответ гарантированно попали в окно TBPTT
        if len(ids) >= self.seq_len:
            ids = ids[-self.seq_len :]
        else:
            pad_id = self.tokenizer.eos_token_id or 0
            ids = ids + [pad_id] * (self.seq_len - len(ids))

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "domain": "memory",
        }


class DomainMixTBPTTDataset(Dataset):
    """Смешивает NuminaMath-CoT (domain='math') и babilong (domain='memory') с заданной долей."""

    def __init__(self, math_ds: Dataset, mem_ds: Dataset, babilong_ratio: float = 0.25):
        self.math_ds = math_ds
        self.mem_ds = mem_ds
        self.babilong_ratio = float(min(max(babilong_ratio, 0.0), 1.0))

    def __len__(self) -> int:
        return len(self.math_ds)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if random.random() < self.babilong_ratio:
            m_idx = random.randint(0, len(self.mem_ds) - 1)
            item = self.mem_ds[m_idx]
            if isinstance(item, dict):
                item["domain"] = "memory"
            return item

        item = self.math_ds[idx]
        if isinstance(item, dict):
            item["domain"] = "math"
        return item


class DomainAwareCollateFn:
    """Обёртка над TBPTTCollateFn, пробрасывающая метки домена (math / memory) в батч."""

    def __init__(self, base_collate: TBPTTCollateFn):
        self.base_collate = base_collate

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        domains = [b.get("domain", "math") if isinstance(b, dict) else "math" for b in batch]
        out = self.base_collate(batch)
        out["domains"] = domains
        out["is_memory_mask"] = torch.tensor([1.0 if d == "memory" else 0.0 for d in domains], dtype=torch.float32)
        return out


def train_phase2() -> None:
    parser = argparse.ArgumentParser(description="Фаза 2 v2.1: Выравнивание UKB v2.1, Dual-LoRA и ROSA/Engram")

    # Имя и режим
    parser.add_argument("--exp_name", type=str, default="exp_001_phase2_ukb_v21", help="Имя эксперимента")
    parser.add_argument(
        "--mode",
        type=str,
        default="k2_only",
        choices=["k2_only", "memory_only", "joint"],
        help="k2_only (NuminaMath-CoT), memory_only (babilong), joint (микс обоих)",
    )

    # Батч и оптимизация
    parser.add_argument("--batch_size", type=int, default=2, help="Размер микробатча (безопасно для RTX 3060 12GB)")
    parser.add_argument("--accumulate", type=int, default=8, help="Аккумуляция градиента (эффективный батч = 16)")
    parser.add_argument("--lr", type=float, default=1e-4, help="LR для адаптеров шины UKB v2.1")
    parser.add_argument("--lr_lora", type=float, default=1e-5, help="LR для Dual-LoRA весов RWKV-7")
    parser.add_argument("--max_steps", type=int, default=10000, help="Максимальное число шагов оптимизатора")
    parser.add_argument("--save_every", type=int, default=250, help="Интервал сохранения чекпоинта")
    parser.add_argument("--diag_every", type=int, default=25, help="Интервал текстовой диагностики (шаги)")
    parser.add_argument("--plot_every", type=int, default=50, help="Интервал sniper-промптов и аудита текстов (шаги)")
    parser.add_argument("--skip_steps", type=int, default=0, help="Пропустить первые N шагов датасета")

    # Архитектура UKB v2.1, Dual-LoRA и память
    parser.add_argument("--k_soft", type=int, default=16, help="Число софт-токенов K2 (12 Query + 4 Readout)")
    parser.add_argument("--sane_a", type=float, default=3.0, help="Масштаб порога поэлементного SANE alpha (безопасный режим 3.0..5.0, Парето-оптимум 3.0)")
    parser.add_argument("--lora_main_r", type=int, default=32, help="Ранг lora_main (0 = отключить)")
    parser.add_argument("--lora_mem_r", type=int, default=16, help="Ранг lora_mem на ранних слоях под ROSA/Engram (0 = отключить)")
    parser.add_argument("--freeze_rwkv", action="store_true", help="Полностью заморозить RWKV-7 (отключить Dual-LoRA)")
    parser.add_argument("--disable_rosa", action="store_true", help="Отключить TokenRosaModule")
    parser.add_argument("--disable_engram", action="store_true", help="Отключить DynamicSessionEngram")
    parser.add_argument("--keep_legacy_memory", action="store_true", help="Включить полный 3-контурный Memory v3 (M+/FIFO/Larimar/KalmaNet/Coverage)")
    parser.add_argument("--disable_k2", action="store_true", help="Не загружать K2-Horizon 0.9B и обучать только RWKV + Dual-LoRA + Memory v3")
    parser.add_argument("--sane_tau_ckpt", type=str, default=r"checkpoints\sane_tau_calibrated.pt", help="Файл калибровки SANE tau_hard_per_layer")
    parser.add_argument("--d_bus", type=int, default=512, help="Размерность шины памяти (768 для Memory v4.6)")
    parser.add_argument("--rank", type=int, default=4, help="Ранг реинжекции (12 для Memory v4.6)")
    parser.add_argument("--v46_memory", action="store_true", help="Активировать архитектуру Memory v4.6 (MAC + DS-MSH + VCRO + Pointer)")
    parser.add_argument("--freeze_memory_v46", action="store_true", help="Заморозить всю память v4.6 и учить только Dual-LoRA (Math SFT)")
    parser.add_argument("--lora_mem_lr_scale", type=float, default=0.15, help="Множитель LR для ранних слоёв Dual-LoRA (0..5)")
    parser.add_argument("--lr_mem_v46", type=float, default=1.5e-5, help="Медленный LR для всей памяти v4.6 (запись + чтение)")
    parser.add_argument("--mem_write_jsonl", type=str, default="", help="JSONL эпизодов памяти для периодического Write-Reconstruction якоря")
    parser.add_argument("--mem_write_every", type=int, default=4, help="Частота Write-Anchor (раз в N шагов оптимизатора)")
    parser.add_argument("--mem_write_weight", type=float, default=0.4, help="Вес Write-Anchor (InfoNCE + Zero-S_l CE + L_ptr_aux)")
    parser.add_argument("--memory_profile", type=str, default="train", choices=["train", "10m", "100m"], help="Профиль CPU-буферов Engram")

    # Лоссы и гейты (с учётом выводов Фазы 1.5)
    parser.add_argument("--beta_norm", type=float, default=0.002, help="Штраф нормы (вспомогательный, основной — SANE)")
    parser.add_argument("--lambda_uld", type=float, default=0.3, help="Коэффициент ULD-дистилляции (если есть кэш учителя)")
    parser.add_argument("--shuf_weight", type=float, default=0.5, help="Вес контрастивного Shuffle-Margin Loss для K2")
    parser.add_argument("--shuf_margin", type=float, default=0.08, help="Целевой отрыв CE_shuf - CE_real")
    parser.add_argument("--gate_weight", type=float, default=0.0, help="Вес BCE-калибровки гейтов (0.0 = гейты открыты, нет Dead-Gate Collapse)")
    parser.add_argument("--gate_shuf_threshold", type=float, default=0.02, help="Порог shuf_gap (nats) для таргета гейтов=1")

    # Данные и чекпоинты
    parser.add_argument("--use_memmap", action="store_true", help="Использовать нарезку Memmap 512 (только для k2_only, без непрерывности)")
    parser.add_argument("--memmap_dir", type=str, default=r"G:\datasets\NuminaMath-CoT\memmap_phase2", help="Memmap NuminaMath-CoT")
    parser.add_argument("--numina_data_dir", type=str, default=r"G:\datasets\NuminaMath-CoT\data", help="Parquet-папка непрерывного NuminaMath-CoT")
    parser.add_argument("--drill_data_dir", type=str, default="", help="Папка с train-*.parquet тренажёра Math Drill для по-эпизодного микса")
    parser.add_argument("--drill_ratio", type=float, default=0.0, help="Доля эпизодов Math Drill в каждом батче (напр. 0.30)")
    parser.add_argument("--memory_manifest", type=str, default=r"G:\datasets\phase2_5_manifest_seed42.parquet", help="Манифест непрерывного корпуса памяти")
    parser.add_argument("--memory_tokens", type=str, default=r"G:\datasets\phase2_5_tokens_seed42.bin", help="Бинарные токены памяти")
    parser.add_argument("--memory_mask", type=str, default=r"G:\datasets\phase2_5_loss_mask_seed42.bin", help="Маска потерь памяти")
    parser.add_argument("--memory_sources", type=str, default="babilong", help="Источники из манифеста через запятую (напр. babilong или babilong,toucan)")
    parser.add_argument("--max_memory_tokens", type=int, default=4096, help="Ограничение длины эпизода памяти (0-4k эффективнее 32k; 0 = без лимита)")
    parser.add_argument("--babilong_0_4k", action="store_true", help="Подключить готовый G:\\datasets\\babilong_0_4k_*_seed42.* вместо 32k")
    parser.add_argument("--symbolic_only", action="store_true", help="Обучать ТОЛЬКО ROSA и Engram (в fp32), заморозив UKB и Dual-LoRA")
    parser.add_argument("--babilong_override_manifest", type=str, default=None, help="Манифест отдельного babilong_0_4k")
    parser.add_argument("--babilong_override_tokens", type=str, default=None, help="Токены отдельного babilong_0_4k")
    parser.add_argument("--babilong_override_mask", type=str, default=None, help="Маска отдельного babilong_0_4k")
    parser.add_argument("--copy_aug_prob", type=float, default=0.15, help="Вероятность Copy-Paste аугментации для ROSA/Engram")
    parser.add_argument("--babilong_ratio", type=float, default=0.35, help="Доля непрерывных эпизодов памяти в режиме --mode joint")
    parser.add_argument("--no_think_prob", type=float, default=0.0, help="Вероятность пустого <think></think> в NuminaMath (0.0 = 100% полный CoT)")
    parser.add_argument("--persistent_slots", type=int, default=0, help="Число первых слотов батча, в которых память и S_l НЕ сбрасываются между задачами")
    parser.add_argument("--code_manifest", type=str, default=r"G:\datasets\code_corpus_manifest_seed42.parquet", help="Манифест кодового корпуса (opencode + cpp_code)")
    parser.add_argument("--code_tokens", type=str, default=r"G:\datasets\code_corpus_tokens_seed42.bin", help="Бинарные токены кодового корпуса")
    parser.add_argument("--code_mask", type=str, default=r"G:\datasets\code_corpus_loss_mask_seed42.bin", help="Маска потерь кодового корпуса")
    parser.add_argument("--code_sources", type=str, default="opencode,cpp_code", help="Источники кодового корпуса через запятую")
    parser.add_argument("--code_ratio", type=float, default=0.0, help="Доля эпизодов кода в режиме --mode joint (напр. 0.25)")
    parser.add_argument("--max_code_tokens", type=int, default=8192, help="Макс. длина эпизода кода (0 = без лимита)")
    parser.add_argument("--teacher_cache", type=str, default=r"G:\datasets\NuminaMath-CoT\teacher_top64_cache.pt", help="Кэш учителя (опционально)")
    parser.add_argument("--bridge_ckpt", type=str, default=r"checkpoints\phase1_5\phase1_5_last.pt", help="Прогретый мост Фазы 1.5 (или Фазы 1)")
    parser.add_argument("--phase2_ckpt", type=str, default=None, help="Чекпоинт Фазы 2 для продолжения обучения")
    parser.add_argument("--k2_path", type=str, default=r"G:\models\K2-Horizon-0.9B", help="Путь к K2-Horizon")
    parser.add_argument("--rwkv_path", type=str, default=r"G:\models\RWKV7-G1k-1.5B-20260930", help="Путь к RWKV-7")
    parser.add_argument("--num_workers", type=int, default=0, help="Число воркеров DataLoader")
    parser.add_argument("--max_samples", type=int, default=0, help="0 = весь корпус")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    use_dual_lora = (not args.freeze_rwkv) and (args.lora_main_r > 0 or args.lora_mem_r > 0)
    enable_rosa = not args.disable_rosa
    enable_engram = not args.disable_engram
    disable_legacy_memory = not args.keep_legacy_memory

    print("=" * 80)
    print(f" ЗАПУСК ФАЗЫ 2 (UKB v2.1) | Режим: {args.mode} | Эксперимент: {args.exp_name}")
    print(f"  • Микробатч: {args.batch_size} x Аккумуляция: {args.accumulate} = {args.batch_size * args.accumulate}")
    print(f"  • LR моста: {args.lr} | LR Dual-LoRA: {args.lr_lora} (Dual-LoRA={'ON' if use_dual_lora else 'OFF'}, r_main={args.lora_main_r}, r_mem={args.lora_mem_r})")
    print(f"  • Шина: UKB v2.1 (k_soft={args.k_soft}, SANE a={args.sane_a}) | Гейты по shuf_gap > {args.gate_shuf_threshold}")
    print(f"  • Память: ROSA={enable_rosa}, Engram={enable_engram}, Legacy(Kalma/Defrag/FIFO/Larimar)={not disable_legacy_memory}")
    print(f"  • Чекпоинт моста (Фаза 1.5 / 1): {args.bridge_ckpt}")
    print("=" * 80)

    diag_tok = AutoTokenizer.from_pretrained(args.rwkv_path, trust_remote_code=True)

    # 1. Датасеты: память ВСЕГДА учится в непрерывном потоковом режиме (с переносом S_l / ROSA / Engram)
    if args.mode == "k2_only" and args.use_memmap:
        math_ds = NuminaMathTBPTTDataset(
            memmap_dir=args.memmap_dir,
            teacher_cache_path=args.teacher_cache if os.path.exists(args.teacher_cache) else None,
            randomize_c0=True,
            max_samples=args.max_samples,
        )
        train_dataset: Dataset = math_ds
        if args.skip_steps > 0:
            skip_samples = args.skip_steps * args.batch_size * args.accumulate
            if skip_samples < len(math_ds):
                train_dataset = torch.utils.data.Subset(math_ds, range(skip_samples, len(math_ds)))
        dataloader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=DomainAwareCollateFn(TBPTTCollateFn(randomize_c0=True, dataset=math_ds)),
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
        )
    else:
        skip_ep = args.skip_steps * args.batch_size
        math_stream = None
        mem_stream = None

        if args.mode in ("k2_only", "joint"):
            math_stream = NuminaMathContinuousStreamDataset(
                data_dir=args.numina_data_dir,
                tokenizer=diag_tok,
                batch_size=args.batch_size,
                window_len=512,
                chunk_size=128,
                skip_episodes=skip_ep,
                no_think_prob=args.no_think_prob,
                drill_data_dir=(args.drill_data_dir or None),
                drill_ratio=args.drill_ratio,
            )

        if args.mode in ("memory_only", "joint"):
            if args.babilong_0_4k:
                args.babilong_override_manifest = args.babilong_override_manifest or r"G:\datasets\babilong_0_4k_manifest_seed42.parquet"
                args.babilong_override_tokens = args.babilong_override_tokens or r"G:\datasets\babilong_0_4k_tokens_seed42.bin"
                args.babilong_override_mask = args.babilong_override_mask or r"G:\datasets\babilong_0_4k_loss_mask_seed42.bin"
            src_list = [s.strip() for s in args.memory_sources.split(",") if s.strip()]
            mem_stream = Phase25ContinuousStreamDataset(
                manifest_path=args.memory_manifest,
                tokens_bin_path=args.memory_tokens,
                loss_mask_bin_path=args.memory_mask,
                sources=src_list,
                batch_size=args.batch_size,
                window_len=512,
                chunk_size=128,
                skip_episodes=skip_ep,
                copy_aug_prob=args.copy_aug_prob,
                babilong_override_manifest=args.babilong_override_manifest,
                babilong_override_tokens=args.babilong_override_tokens,
                babilong_override_mask=args.babilong_override_mask,
                tokenizer=diag_tok,
                max_episode_tokens=args.max_memory_tokens,
            )

        if args.mode == "k2_only":
            stream_ds = math_stream
        elif args.mode == "memory_only":
            stream_ds = mem_stream
        else:
            code_stream = None
            if args.code_ratio > 0.0 and args.code_manifest and os.path.exists(args.code_manifest):
                c_srcs = [s.strip() for s in args.code_sources.split(",") if s.strip()]
                code_stream = Phase25ContinuousStreamDataset(
                    manifest_path=args.code_manifest,
                    tokens_bin_path=args.code_tokens,
                    loss_mask_bin_path=args.code_mask,
                    sources=c_srcs,
                    batch_size=args.batch_size,
                    window_len=512,
                    chunk_size=128,
                    seed=1337,
                    skip_episodes=skip_ep,
                    copy_aug_prob=0.0,
                    max_episode_tokens=args.max_code_tokens,
                )
                print(f"[Phase2] Подключён кодовый поток: {c_srcs} ({code_stream.total_episodes:,} эпизодов, ratio={args.code_ratio})")
            stream_ds = MixedContinuousStreamDataset(
                math_stream=math_stream,
                mem_stream=mem_stream,
                batch_size=args.batch_size,
                memory_ratio=args.babilong_ratio,
                window_len=512,
                chunk_size=128,
                code_stream=code_stream,
                code_ratio=args.code_ratio,
            )

        # КРИТИЧНО: потоковые IterableDataset уже выдают готовые батчи [B, 128] -> batch_size=None, shuffle=False!
        dataloader = DataLoader(
            stream_ds,
            batch_size=None,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

    # 2. Lightning Module (UKB v2.1 + Dual-LoRA + ROSA/Engram)
    model = Phase2LightningModule(
        k2_path=args.k2_path,
        rwkv_path=args.rwkv_path,
        phase1_ckpt_path=args.bridge_ckpt,
        lr=args.lr,
        lr_lora=args.lr_lora,
        beta_norm=args.beta_norm,
        lambda_uld=args.lambda_uld,
        use_ukb_v2=True,
        k_soft=args.k_soft,
        sane_a=args.sane_a,
        use_dual_lora=use_dual_lora,
        lora_main_r=args.lora_main_r,
        lora_mem_r=args.lora_mem_r,
        enable_rosa=enable_rosa,
        enable_engram=enable_engram,
        disable_legacy_memory=disable_legacy_memory,
        train_mode=args.mode,
        shuf_weight=args.shuf_weight,
        shuf_margin=args.shuf_margin,
        gate_weight=args.gate_weight,
        gate_shuf_threshold=args.gate_shuf_threshold,
        symbolic_only=args.symbolic_only,
        disable_k2=args.disable_k2,
        sane_tau_ckpt=args.sane_tau_ckpt,
        memory_profile=args.memory_profile,
        persistent_slots=args.persistent_slots,
        d_bus=args.d_bus,
        rank=args.rank,
        v46_memory=args.v46_memory,
        freeze_memory_v46=args.freeze_memory_v46,
        lora_mem_lr_scale=args.lora_mem_lr_scale,
        lr_mem_v46=args.lr_mem_v46,
    )

    # Продолжение обучения с чекпоинта Фазы 2 (поддержка v2.1 + LoRA/ROSA/Engram)
    if args.phase2_ckpt and os.path.exists(args.phase2_ckpt):
        print(f"  • Продолжение обучения с чекпоинта Фазы 2: {args.phase2_ckpt}")
        ckpt = torch.load(args.phase2_ckpt, map_location="cpu", weights_only=True)
        for name in ["memory_probes", "query_proj", "ukb", "memory_bus", "perceiver", "cross_attn", "state_reinjection"]:
            if name in ckpt and hasattr(model.hybrid, name) and getattr(model.hybrid, name) is not None:
                miss, unexp = getattr(model.hybrid, name).load_state_dict(ckpt[name], strict=False)
                print(f"    ✓ {name} загружен (missing={len(miss)}, unexpected={len(unexp)})")
        from train_phase3 import migrate_ukb_v2_checkpoint_weights
        migrate_ukb_v2_checkpoint_weights(model.hybrid, ckpt.get("ukb"))
        if "rwkv_lora" in ckpt and hasattr(model, "load_lora_state_dict"):
            model.load_lora_state_dict(ckpt["rwkv_lora"])
        if "rwkv_mac_readouts" in ckpt and len(model.hybrid.rwkv.mac_readouts) > 0:
            miss, unexp = model.hybrid.rwkv.mac_readouts.load_state_dict(ckpt["rwkv_mac_readouts"], strict=False)
            print(f"    ✓ rwkv_mac_readouts загружен (missing={len(miss)}, unexpected={len(unexp)})")
        if "rwkv_ds_msh" in ckpt and getattr(model.hybrid.rwkv, "ds_msh", None) is not None:
            miss, unexp = model.hybrid.rwkv.ds_msh.load_state_dict(ckpt["rwkv_ds_msh"], strict=False)
            print(f"    ✓ rwkv_ds_msh загружен (missing={len(miss)}, unexpected={len(unexp)})")
        if "rwkv_pointer_head" in ckpt and getattr(model.hybrid.rwkv, "pointer_head", None) is not None:
            miss, unexp = model.hybrid.rwkv.pointer_head.load_state_dict(ckpt["rwkv_pointer_head"], strict=False)
            print(f"    ✓ rwkv_pointer_head загружен (missing={len(miss)}, unexpected={len(unexp)})")
        if "write_salience_gate" in ckpt:
            model._saved_write_gate_sd = ckpt["write_salience_gate"]
            print("    ✓ write_salience_gate сохранён для проброса в чекпоинты")
        print(f"  ✓ Чекпоинт Фазы 2/2.5 загружен (шаг: {ckpt.get('step', '?')}, loss: {ckpt.get('loss', '?')})")
    if args.mem_write_jsonl:
        model.setup_mem_write_anchor(
            tokenizer=diag_tok,
            jsonl_path=args.mem_write_jsonl,
            every=args.mem_write_every,
            weight=args.mem_write_weight,
        )

    # 3. Логгер TensorBoard (отдельный каталог logs/phase2_v2)
    log_dir = os.path.join("logs", "phase2_v2")
    logger = TensorBoardLogger(
        save_dir=log_dir,
        name=args.exp_name,
        version="",
    )

    # 4. Коллбэки (отдельный каталог checkpoints/phase2_v2)
    save_dir = os.path.join("checkpoints", "phase2_v2")
    os.makedirs(save_dir, exist_ok=True)
    callbacks = [
        Phase2DetailedProgressBar(refresh_rate=1),
        Phase2AdapterCheckpointCallback(
            save_dir=save_dir,
            save_every=args.save_every,
        ),
        Phase2GateMonitorCallback(
            log_dir=os.path.join(log_dir, args.exp_name),
            report_every=args.diag_every,
        ),
        Phase2RichLoggerCallback(
            tokenizer=diag_tok,
            diag_every=args.diag_every,
            plot_every=args.plot_every,
        ),
    ]

    # 5. Lightning Trainer (строго bf16-mixed, чтобы fp32-скаляры SANE/UKB не перетирались в bf16!)
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-mixed",
        max_steps=args.max_steps,
        log_every_n_steps=1,
        accumulate_grad_batches=args.accumulate,
        gradient_clip_val=1.0,
        logger=logger,
        callbacks=callbacks,
        enable_checkpointing=False,
    )

    print(f"\n[TensorBoard] tensorboard --logdir {log_dir} --host 0.0.0.0 --port 6008")
    print("[Trainer] Старт обучения Фазы 2 (UKB v2.1)...")
    trainer.fit(model, train_dataloaders=dataloader)


if __name__ == "__main__":
    train_phase2()