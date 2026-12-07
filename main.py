# main.py
import os
# Настройка рабочих и временных путей на диске
os.makedirs("H:/temp", exist_ok=True)
os.environ["TEMP"] = "H:/temp"
os.environ["TMP"] = "H:/temp"

import sys
import json
import random
import math
import argparse
import warnings
from typing import Optional, Dict, Tuple, List, Union, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

# Импортируем архитектурные блоки гибридной системы из model.py
from model import (
    RWKV7aLM,
    K2HorizonKnowledgeBank,
    HybridRWKV7KnowledgeBank,
    compute_hybrid_loss,
    load_and_instantiate_model_v7a,
)

# Проверка доступности 8-битного оптимизатора bitsandbytes для RTX 3060
try:
    import bitsandbytes as bnb
    HAS_BITSANDBYTES = True
except ImportError:
    HAS_BITSANDBYTES = False


# =============================================================================
# 1. СЛОВАРЬ И ТОКЕНИЗАТОР RWKV WORLD (65 536 токенов)
# =============================================================================

class RWKV_TOKENIZER:
    """
    Токенизатор RWKV World v20230424 для словаря 65 536 токенов.
    """
    table: list[list[list[bytes]]]
    good: list[set[int]]
    wlen: list[int]

    def __init__(self, file_name: str = "rwkv_vocab_v20230424.txt"):
        self.idx2token = {}
        sorted_tokens = []
        if os.path.exists(file_name):
            with open(file_name, "r", encoding="utf-8") as f:
                lines = f.readlines()
            for l in lines:
                idx = int(l[:l.index(' ')])
                x = eval(l[l.index(' '):l.rindex(' ')])
                x = x.encode("utf-8") if isinstance(x, str) else x
                assert isinstance(x, bytes)
                assert len(x) == int(l[l.rindex(' '):])
                sorted_tokens += [x]
                self.idx2token[idx] = x

            self.token2idx = {}
            for k, v in self.idx2token.items():
                self.token2idx[v] = int(k)

            self.table = [[[] for _ in range(256)] for _ in range(256)]
            self.good = [set() for _ in range(256)]
            self.wlen = [0 for _ in range(256)]

            for i in reversed(range(len(sorted_tokens))):
                s = sorted_tokens[i]
                if len(s) >= 2:
                    s0 = int(s[0])
                    s1 = int(s[1])
                    self.table[s0][s1] += [s]
                    self.wlen[s0] = max(self.wlen[s0], len(s))
                    self.good[s0].add(s1)
        else:
            warnings.warn(f"[Tokenizer] Файл словаря {file_name} не найден. Используется эмуляция.")
            self.token2idx = {}
            self.idx2token = {}

    def encodeBytes(self, src: bytes) -> list[int]:
        if not self.idx2token:
            return list(src)
        src_len: int = len(src)
        tokens: list[int] = []
        i: int = 0
        while i < src_len:
            s: bytes = src[i : i + 1]
            if i < src_len - 1:
                s1: int = int(src[i + 1])
                s0: int = int(src[i])
                if s1 in self.good[s0]:
                    sss: bytes = src[i : i + self.wlen[s0]]
                    try:
                        s = next(filter(sss.startswith, self.table[s0][s1]))
                    except StopIteration:
                        pass
            tokens.append(self.token2idx.get(s, 0))
            i += len(s)
        return tokens

    def decodeBytes(self, tokens: list[int]) -> bytes:
        if not self.idx2token:
            return bytes(tokens)
        return b''.join(map(lambda i: self.idx2token.get(i, b''), tokens))

    def encode(self, src: str) -> list[int]:
        return self.encodeBytes(src.encode("utf-8"))

    def decode(self, tokens: list[int]) -> str:
        return self.decodeBytes(tokens).decode('utf-8', errors='ignore')


# =============================================================================
# 2. ДАТАСЕТ МАТЕМАТИЧЕСКИХ РАССУЖДЕНИЙ С ПОЧАНКОВОЙ НАРЕЗКОЙ (C=128, W=4)
# =============================================================================

class MathReasoningDataset(Dataset):
    """
    Датасет математических рассуждений (Chain-of-Thought) для обучения RWKV-7 + K2-Horizon.
    Поддерживает:
      - Чанкование на блоки фиксированной длины C=128
      - Окно Truncated BPTT из W чанков (например, W=4 -> 512 токенов)
      - Синтетический тест переноса знаний:
          чанк c=0: условие математической задачи
          чанк c=1: шумовой / отвлекающий математический контекст
          чанк c=2: итоговый вывод, требующий знаний из банка
    """
    def __init__(
        self,
        samples: Optional[List[str]] = None,
        tokenizer: Optional[RWKV_TOKENIZER] = None,
        chunk_size: int = 128,
        num_chunks: int = 4,
        is_synthetic: bool = False,
        synthetic_count: int = 500
    ):
        self.chunk_size = chunk_size
        self.num_chunks = num_chunks
        self.total_seq_len = chunk_size * num_chunks
        self.tokenizer = tokenizer if tokenizer is not None else RWKV_TOKENIZER()
        self.is_synthetic = is_synthetic

        if samples is not None:
            self.samples = samples
        elif is_synthetic:
            self.samples = self._generate_synthetic_cot(synthetic_count)
        else:
            # Демонстрационный набор математических задач
            self.samples = self._generate_synthetic_cot(synthetic_count)

    def _generate_synthetic_cot(self, count: int) -> List[str]:
        """Генерация цепочек рассуждений с вытеснением контекста шумовым чанком."""
        records = []
        for i in range(count):
            a = random.randint(11, 99)
            b = random.randint(11, 99)
            ans = a * b
            # Чанк 0: условие задачи
            q = f"Question: Calculate the product of {a} and {b}. Let us think step by step.\n"
            # Чанк 1: математический шум (отвлечение внимания)
            noise = (
                " Note that in algebraic geometry, a variety is an integral scheme over a field. "
                "The Euler characteristic of an algebraic surface satisfies the Noether formula 12(1 - q + p_g) = c_1^2 + c_2. "
                "Furthermore, prime factorization is unique in any principal ideal domain."
            )
            # Чанк 2: решение и результат
            sol = f" Now returning to our original problem: {a} multiplied by {b} equals {ans}. The final answer is {ans}.\n"
            full_text = q + noise + sol
            records.append(full_text)
        return records

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.samples[idx]
        tokens = self.tokenizer.encode(text)

        # Гарантируем наличие стартового BOS-токена (токен 0 или 1) для стабилизации RNN
        if not tokens or tokens[0] != 0:
            tokens = [0] + tokens

        # Паддинг или обрезка до total_seq_len + 1 (для сдвинутых целей LM)
        target_len = self.total_seq_len + 1
        if len(tokens) < target_len:
            tokens = tokens + [0] * (target_len - len(tokens))
        else:
            tokens = tokens[:target_len]

        tokens_tensor = torch.tensor(tokens, dtype=torch.long)
        input_ids = tokens_tensor[:-1]   # [total_seq_len]
        target_ids = tokens_tensor[1:]   # [total_seq_len]

        # Нарезка на W чанков по C=128 токенов: [W, C]
        input_chunks = input_ids.view(self.num_chunks, self.chunk_size)
        target_chunks = target_ids.view(self.num_chunks, self.chunk_size)

        return {
            "input_chunks": input_chunks,
            "target_chunks": target_chunks
        }


# =============================================================================
# 3. LIGHTNING MODULE ДЛЯ ТРЕХФАЗНОГО ОБУЧЕНИЯ НА RTX 3060 12 ГБ
# =============================================================================

class HybridRWKV7LightningModule(pl.LightningModule):
    """
    Модуль PyTorch Lightning для управления трехфазным обучением:
      - Фаза 1: Прогрев энкодера состояний S -> E (задача продолжения текста в K2-Horizon)
      - Фаза 2: Выравнивание Cross-Attention и низкоранговой реинжекции (39.06M параметров адаптеров)
      - Фаза 3: Совместный End-to-End тюнинг с Modality Dropout (p=0.15)
      - Контрольный бейзлайн: Baseline (Delta S = 0) и Shuffle-Bank
    """
    def __init__(
        self,
        phase: int = 2,
        lr: float = 3e-4,
        rwkv_lr_ratio: float = 0.1,
        beta_norm: float = 0.01,
        modality_dropout: float = 0.15,
        use_8bit_adam: bool = False,
        disable_knowledge_bank: bool = False,
        shuffle_bank: bool = False,
        k2_horizon_path: Optional[str] = "IFM/K2-Horizon-0.9B",
        rwkv_checkpoint_path: Optional[str] = None,
        # Геометрия моделей
        n_layer: int = 24,
        n_heads: int = 32,
        head_dim: int = 64,
        hidden_size: int = 2048,
        d_llm: int = 1536,
        d_attn: int = 512,
        k_tokens: int = 8,
        n_probes: int = 8,
        rank: int = 4
    ):
        super().__init__()
        self.save_hyperparameters()

        self.phase = phase
        self.lr = lr
        self.rwkv_lr_ratio = rwkv_lr_ratio
        self.beta_norm = beta_norm
        self.modality_dropout = modality_dropout
        self.use_8bit_adam = use_8bit_adam
        self.disable_knowledge_bank = disable_knowledge_bank
        self.shuffle_bank = shuffle_bank

        # 1. Инициализация рекуррентного ядра RWKV-7 1.5B
        if rwkv_checkpoint_path is not None and os.path.exists(rwkv_checkpoint_path):
            print(f"[Init] Загрузка чекпоинта RWKV-7: {rwkv_checkpoint_path}")
            self.rwkv = load_and_instantiate_model_v7a(rwkv_checkpoint_path, device='cpu')
        else:
            print("[Init] Инициализация нативного RWKV-7 1.5B (24 слоя, hidden 2048, 32 головы)")
            self.rwkv = RWKV7aLM(
                vocab_size=65536,
                n_embd=hidden_size,
                n_layer=n_layer,
                head_size=head_dim,
                dim_ffn=8192
            )

        # 2. Инициализация внешнего банка знаний K2-Horizon 0.9B
        print(f"[Init] Инициализация банка знаний K2-Horizon ({k2_horizon_path})")
        self.bank = K2HorizonKnowledgeBank(
            model_name_or_path=k2_horizon_path,
            device='cpu',
            selected_layers=(9, 14, 20, 27)
        )

        # 3. Инициализация полной гибридной системы
        self.hybrid = HybridRWKV7KnowledgeBank(
            rwkv_model=self.rwkv,
            knowledge_bank=self.bank,
            n_layer=n_layer,
            n_heads=n_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
            d_llm=d_llm,
            d_attn=d_attn,
            k_tokens=k_tokens,
            n_probes=n_probes,
            rank=rank
        )

        # 4. Настройка заморозки/разморозки весов под текущую фазу обучения
        self._configure_phase_freezing()

    def _configure_phase_freezing(self):
        """Конфигурация обучаемых параметров в зависимости от текущей фазы."""
        # Банк знаний K2-Horizon ВСЕГДА заморожен по весам
        self.bank.freeze_weights()

        if self.phase == 1:
            print("[Фаза 1] Прогрев софт-промпта: RWKV-7 заморожена, обучаются только зонды и Perceiver")
            for p in self.rwkv.parameters():
                p.requires_grad = False
            for p in self.hybrid.memory_probes.parameters():
                p.requires_grad = True
            for p in self.hybrid.perceiver.parameters():
                p.requires_grad = True
            for p in self.hybrid.query_proj.parameters():
                p.requires_grad = False
            for p in self.hybrid.cross_attn.parameters():
                p.requires_grad = False
            for p in self.hybrid.state_reinjection.parameters():
                p.requires_grad = False

        elif self.phase == 2:
            print("[Фаза 2] Выравнивание адаптеров: RWKV-7 заморожена, обучаются ВСЕ 39.06M параметров адаптеров")
            for p in self.rwkv.parameters():
                p.requires_grad = False
            for p in self.hybrid.memory_probes.parameters():
                p.requires_grad = True
            for p in self.hybrid.query_proj.parameters():
                p.requires_grad = True
            for p in self.hybrid.perceiver.parameters():
                p.requires_grad = True
            for p in self.hybrid.cross_attn.parameters():
                p.requires_grad = True
            for p in self.hybrid.state_reinjection.parameters():
                p.requires_grad = True

        elif self.phase == 3:
            print("[Фаза 3] Co-Adaptation: RWKV-7 разморожена со сниженным LR (0.1x), обучаются адаптеры и RWKV-7")
            for p in self.rwkv.parameters():
                p.requires_grad = True
            for p in self.hybrid.memory_probes.parameters():
                p.requires_grad = True
            for p in self.hybrid.query_proj.parameters():
                p.requires_grad = True
            for p in self.hybrid.perceiver.parameters():
                p.requires_grad = True
            for p in self.hybrid.cross_attn.parameters():
                p.requires_grad = True
            for p in self.hybrid.state_reinjection.parameters():
                p.requires_grad = True

        adapter_counts = self.hybrid.count_adapter_parameters()
        print(f"[Параметры адаптеров]: {adapter_counts['total_adapters'] / 1e6:.2f} млн обучаемых параметров")

    def forward(self, input_chunks: torch.Tensor):
        # input_chunks: [B, W, C]
        token_chunks_list = [input_chunks[:, w, :] for w in range(input_chunks.shape[1])]
        return self.hybrid.forward_tbptt(
            token_chunks=token_chunks_list,
            disable_knowledge_bank=self.disable_knowledge_bank,
            shuffle_bank=self.shuffle_bank
        )

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        input_chunks = batch["input_chunks"]    # [B, W, C]
        target_chunks = batch["target_chunks"]  # [B, W, C]
        B, W, C = input_chunks.shape

        token_chunks_list = [input_chunks[:, w, :] for w in range(W)]
        target_chunks_list = [target_chunks[:, w, :] for w in range(W)]

        # Modality Dropout в Фазе 3
        mod_drop = self.modality_dropout if self.phase == 3 else 0.0

        logits_list, _, delta_states_list, current_states_list = self.hybrid.forward_tbptt(
            token_chunks=token_chunks_list,
            modality_dropout=mod_drop,
            disable_knowledge_bank=self.disable_knowledge_bank,
            shuffle_bank=self.shuffle_bank
        )

        total_loss, ce_loss, norm_loss = compute_hybrid_loss(
            chunk_logits=logits_list,
            target_chunks=target_chunks_list,
            delta_states_list=delta_states_list,
            current_states_list=current_states_list,
            beta_norm=self.beta_norm
        )

        # Вычисляем среднюю норму гейтов tanh(alpha_l)
        with torch.no_grad():
            gates = torch.tanh(self.hybrid.state_reinjection.alpha).abs()
            mean_gate = gates.mean()
            max_gate = gates.max()
            ppl = torch.exp(ce_loss.clamp(max=20.0))

        # Логирование ключевых метрик для отслеживания сходимости (если подключен Trainer)
        if self._trainer is not None:
            self.log("train/total_loss", total_loss, prog_bar=True, on_step=True, on_epoch=True)
            self.log("train/ce_loss", ce_loss, prog_bar=True, on_step=True, on_epoch=True)
            self.log("train/norm_loss", norm_loss, on_step=True, on_epoch=True)
            self.log("train/ppl", ppl, prog_bar=True, on_step=True, on_epoch=True)
            self.log("train/mean_gate", mean_gate, prog_bar=True, on_step=True, on_epoch=True)
            self.log("train/max_gate", max_gate, on_step=True, on_epoch=True)

        return total_loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        input_chunks = batch["input_chunks"]
        target_chunks = batch["target_chunks"]
        B, W, C = input_chunks.shape

        token_chunks_list = [input_chunks[:, w, :] for w in range(W)]
        target_chunks_list = [target_chunks[:, w, :] for w in range(W)]

        # 1. Штатный прогон гибридной системы
        logits_list, _, delta_states_list, current_states_list = self.hybrid.forward_tbptt(
            token_chunks=token_chunks_list,
            disable_knowledge_bank=self.disable_knowledge_bank,
            shuffle_bank=self.shuffle_bank
        )
        val_loss, val_ce, _ = compute_hybrid_loss(
            logits_list, target_chunks_list, delta_states_list, current_states_list, beta_norm=0.0
        )
        val_ppl = torch.exp(val_ce.clamp(max=20.0))

        if self._trainer is not None:
            self.log("val/ce_loss", val_ce, prog_bar=True, on_epoch=True)
            self.log("val/ppl", val_ppl, prog_bar=True, on_epoch=True)

        # 2. Контрольный тест: проверка чувствительности к перемешиванию банка (Shuffle-Bank)
        if batch_idx == 0 and B > 1:
            with torch.no_grad():
                shuffled_logits, _, _, _ = self.hybrid.forward_tbptt(
                    token_chunks=token_chunks_list,
                    disable_knowledge_bank=False,
                    shuffle_bank=True
                )
                _, shuffle_ce, _ = compute_hybrid_loss(
                    shuffled_logits, target_chunks_list, [], [], beta_norm=0.0
                )
                if self._trainer is not None:
                    self.log("val/shuffle_ce_loss", shuffle_ce, on_epoch=True)

        return val_loss

    def configure_optimizers(self):
        """
        Настройка оптимизатора с раздельными группами параметров:
          - В Фазе 3: LR рекуррентного ядра RWKV в 10 раз ниже адаптеров
          - Поддержка 8-битного AdamW для экономии VRAM на RTX 3060
        """
        adapter_params = [
            p for n, p in self.hybrid.named_parameters() 
            if p.requires_grad and not n.startswith("rwkv") and not n.startswith("knowledge_bank")
        ]
        rwkv_params = [
            p for n, p in self.rwkv.named_parameters() 
            if p.requires_grad
        ]

        param_groups = [
            {"params": adapter_params, "lr": self.lr, "weight_decay": 0.01}
        ]
        if len(rwkv_params) > 0 and self.phase == 3:
            param_groups.append({
                "params": rwkv_params,
                "lr": self.lr * self.rwkv_lr_ratio,
                "weight_decay": 0.01
            })

        if self.use_8bit_adam and HAS_BITSANDBYTES:
            print("[Optimizer] Используется bitsandbytes.optim.AdamW8bit (экономия VRAM ~75%)")
            optimizer = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.98))
        else:
            print("[Optimizer] Используется стандартный torch.optim.AdamW")
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

        # Косинусный планировщик темпа обучения
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=10000, eta_min=self.lr * 0.05
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step"
            }
        }


# =============================================================================
# 4. ТОЧКА ВХОДА И УПРАВЛЕНИЕ ЭКСПЕРИМЕНТОМ (CLI)
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Обучение гибридной системы RWKV-7 (1.5B) + K2-Horizon (0.9B) на RTX 3060 12GB")
    parser.add_argument("--phase", type=int, default=2, choices=[1, 2, 3], help="Фаза обучения (1: прогрев софт-промпта, 2: выравнивание адаптеров, 3: совместный тюнинг)")
    parser.add_argument("--batch_size", type=int, default=2, help="Размер микробатча (2 или 4 для RTX 3060)")
    parser.add_argument("--accumulate_grad_batches", type=int, default=16, help="Накопление градиентов (эффективный батч = batch_size * accumulate)")
    parser.add_argument("--chunk_size", type=int, default=128, help="Длина одного чанка C токенов (по умолчанию 128)")
    parser.add_argument("--num_chunks", type=int, default=4, help="Число чанков в окне TBPTT (4 * 128 = 512 токенов)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Скорость обучения для адаптеров")
    parser.add_argument("--max_epochs", type=int, default=5, help="Количество эпох")
    parser.add_argument("--synthetic_count", type=int, default=500, help="Количество примеров для генерации")
    parser.add_argument("--use_8bit_adam", action="store_true", help="Включить 8-битный AdamW (требует bitsandbytes)")
    parser.add_argument("--disable_knowledge_bank", action="store_true", help="Контрольный бейзлайн: принудительно обнулить Delta S (Ablation)")
    parser.add_argument("--shuffle_bank", action="store_true", help="Тест перемешивания выходов банка между примерами батча (Shuffle-Bank)")
    parser.add_argument("--k2_horizon_path", type=str, default="IFM/K2-Horizon-0.9B", help="Путь или имя чекпоинта K2-Horizon")
    parser.add_argument("--rwkv_checkpoint", type=str, default=None, help="Путь к чекпоинту весов RWKV-7")
    parser.add_argument("--check_only", action="store_true", help="Только проверить запуск одного шага и выйти")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print("ГИБРИДНАЯ СИСТЕМА: RWKV-7 (1.5B) + IFM/K2-Horizon-0.9B")
    print(f"Режим: Фаза {args.phase} | Микробатч: {args.batch_size} | Чанки: {args.num_chunks}x{args.chunk_size}")
    print(f"Контрольный бейзлайн (Ablation Delta S = 0): {args.disable_knowledge_bank}")
    print(f"Тест перемешивания (Shuffle-Bank): {args.shuffle_bank}")
    print("=" * 70)

    # Проверка доступности GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"Устройство: {gpu_name} ({total_vram_gb:.2f} ГБ VRAM)")
        torch.set_float32_matmul_precision('high')

    # 1. Создание датасета математических цепочек рассуждений
    dataset = MathReasoningDataset(
        chunk_size=args.chunk_size,
        num_chunks=args.num_chunks,
        is_synthetic=True,
        synthetic_count=args.synthetic_count
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda")
    )

    # 2. Создание обучающего модуля Lightning
    model_module = HybridRWKV7LightningModule(
        phase=args.phase,
        lr=args.lr,
        use_8bit_adam=args.use_8bit_adam,
        disable_knowledge_bank=args.disable_knowledge_bank,
        shuffle_bank=args.shuffle_bank,
        k2_horizon_path=args.k2_horizon_path,
        rwkv_checkpoint_path=args.rwkv_checkpoint
    )

    if device == "cuda":
        model_module.to(dtype=torch.bfloat16)

    # 3. Режим быстрой проверки (check_only)
    if args.check_only:
        print("[Check-Only] Проверка одного шага forward и backward...")
        batch = next(iter(dataloader))
        if device == "cuda":
            batch = {k: v.to(device) for k, v in batch.items()}
            model_module.to(device)
        loss = model_module.training_step(batch, 0)
        loss.backward()
        print(f"[Check-Only] Успешно! Loss: {loss.item():.4f}")
        return

    # 4. Настройка чекпоинтов и тренера
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints",
        filename="hybrid_rwkv7_phase" + str(args.phase) + "_{epoch:02d}_{val_loss:.4f}",
        save_top_k=2,
        monitor="val/ce_loss",
        mode="min"
    )

    trainer = pl.Trainer(
        accelerator="gpu" if device == "cuda" else "cpu",
        devices=1,
        precision="bf16-mixed" if device == "cuda" else "32-true",
        max_epochs=args.max_epochs,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=[checkpoint_callback],
        enable_checkpointing=True,
        logger=True
    )

    print("[Trainer] Запуск процесса обучения...")
    trainer.fit(model_module, dataloader)


if __name__ == "__main__":
    main()
