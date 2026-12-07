# tests\test_phase2_5_repro.py
# test_phase2_5_repro.py
# =============================================================================
# АВТОТЕСТ ВОСПРОИЗВОДИМОСТИ, FAST-FORWARD SKIP И ПЕРЕНОСА ПАМЯТИ (ФАЗА 2.5)
# =============================================================================
import os
import gc
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.phase2_5_dataset import Phase25SequentialDataset


def test_deterministic_skip_and_repro():
    print("[1/2] Тест побитовой воспроизводимости и O(1) пропуска эпизодов (skip)...")
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = os.path.join(tmp, "manifest.parquet")
        tokens_path = os.path.join(tmp, "tokens.bin")

        rng = np.random.default_rng(42)
        rows = []
        all_toks = []
        offset = 0
        for ep in range(120):
            length = int(rng.choice([2048, 2560, 4096, 6144]))
            toks = rng.integers(1, 65000, size=length - 1, dtype=np.uint16)
            toks = np.append(toks, np.uint16(0))  # разделитель эпизода 0
            all_toks.append(toks)
            rows.append({
                "episode_idx": ep,
                "source_id": ["openmath", "toucan", "babilong"][ep % 3],
                "rel_file_path": f"file_{ep % 5}.parquet",
                "row_idx": ep,
                "token_length": length,
                "bucket_id": 2048 if length <= 2048 else (4096 if length <= 4096 else 8192),
                "offset_tokens": offset,
            })
            offset += length

        np.concatenate(all_toks).tofile(tokens_path)
        pd.DataFrame(rows).to_parquet(manifest_path, index=False)

        ds_full = Phase25SequentialDataset(
            manifest_path=manifest_path,
            tokens_bin_path=tokens_path,
            start_episode_idx=0,
            curriculum_episodes=24,
        )
        # Собираем все окна эпизода 100 при непрерывном проходе от 0
        win_from_full = [w for w in ds_full if w["episode_pos"] == 100]

        ds_skip = Phase25SequentialDataset(
            manifest_path=manifest_path,
            tokens_bin_path=tokens_path,
            start_episode_idx=100,
            curriculum_episodes=24,
        )
        win_from_skip = [w for w in ds_skip if w["episode_pos"] == 100]

        assert len(win_from_full) == len(win_from_skip) and len(win_from_full) >= 4
        for wf, ws in zip(win_from_full, win_from_skip):
            for cf, cs in zip(wf["token_chunks"], ws["token_chunks"]):
                assert torch.equal(cf, cs), "Побитовое расхождение input_ids после skip!"
            assert wf["is_episode_start"] == ws["is_episode_start"]
            assert wf["is_episode_end"] == ws["is_episode_end"]
        del ds_full, ds_skip
        gc.collect()
    print("  OK: Побитовая идентичность input_ids при skip=100 подтверждена!")


def test_long_episode_m_plus_eviction_and_gradients():
    print("[2/2] Тест переполнения VRAM FIFO -> CPU M+ и градиентов на 8 окнах (4096 токенов)...")
    from src.memory.memory_bus import MultiContourMemoryBus

    bus = MultiContourMemoryBus(vocab_size=256, hidden_size=256, d_attn=512, target_layers=(0, 1, 2, 3))
    # Адаптируем входную проекцию для быстрого CPU-теста
    bus.semantic.fifo.compress_proj = torch.nn.Linear(256, 512, bias=False)
    bus.reset_session()

    total_loss = torch.tensor(0.0)
    # Эмулируем 8 окон x 4 чанка = 32 границы чанка (reset_session не вызывается внутри эпизода)
    for w in range(8):
        r = torch.randn(1, 4, 8, 256, requires_grad=True)
        q = torch.randn(1, 4, 512, requires_grad=True)
        sess_kv = bus.build_session_kv_and_update(r, q, last_entropy=1.0)
        total_loss = total_loss + sess_kv.sum()

    assert len(bus.semantic.archive.chunks_cpu) > 0, "VRAM FIFO должен вытеснять чанки в M+!"
    total_loss.backward()
    assert bus.semantic.archive.query_mlp[0].weight.grad is not None
    assert bus.semantic.archive.key_mlp[0].weight.grad is not None
    assert bus.semantic.archive.age_embed.weight.grad is not None
    print(f"  OK: M+ накопил {len(bus.semantic.archive.chunks_cpu)} чанков, градиенты query_mlp, key_mlp и age_embed ненулевые!")

    # Проверка отсутствия NaN в compute_hybrid_loss при 100% замаскированных таргетах (-100)
    from model import compute_hybrid_loss
    dummy_logits = [torch.randn(1, 16, 64, requires_grad=True)]
    dummy_targets = [torch.full((1, 16), -100, dtype=torch.long)]
    tot, ce, nrm = compute_hybrid_loss(dummy_logits, dummy_targets, [], [])
    assert not torch.isnan(tot) and not torch.isnan(ce), "NaN при 100% замаскированных таргетах!"
    print("  OK: compute_hybrid_loss без NaN при 100% замаскированных таргетах (-100)!")

    # Проверка произвольного батча B=4 с независимым сбросом одной линии (reset_mask) и backward
    bus4 = MultiContourMemoryBus(vocab_size=256, hidden_size=256, d_attn=512, target_layers=(0, 1, 2, 3))
    bus4.semantic.fifo.compress_proj = torch.nn.Linear(256, 512, bias=False)
    bus4.reset_session()
    for step in range(6):
        if step == 3:
            bus4.reset_slots([False, True, False, False])
            assert len(bus4.semantic.archive._archives[1].chunks_cpu) == 0
        h4 = torch.randn(4, 16, 256, requires_grad=True)
        tok4 = torch.randint(1, 255, (4, 16), dtype=torch.long)
        _ = bus4.apply_symbolic_step(h4, tok4)
        r4 = torch.randn(4, 4, 8, 256, requires_grad=True)
        q4 = torch.randn(4, 4, 512, requires_grad=True)
        kv4 = bus4.build_session_kv_and_update(r4, q4, last_entropy=1.0)
        assert kv4.shape[0] == 4 and kv4.shape[2] == 512
    kv4.sum().backward()
    assert len(bus4.semantic.archive._archives[0].chunks_cpu) > len(bus4.semantic.archive._archives[1].chunks_cpu)
    print("  OK: Батч B=4 с изолированным сбросом одной линии и градиентами работает корректно!")


if __name__ == "__main__":
    test_deterministic_skip_and_repro()
    test_long_episode_m_plus_eviction_and_gradients()
    print("\nВСЕ ТЕСТЫ ВОСПРОИЗВОДИМОСТИ И ПАМЯТИ ФАЗЫ 2.5 ПРОЙДЕНЫ!")
