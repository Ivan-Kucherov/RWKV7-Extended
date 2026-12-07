# scripts\smoke_test_phase3_ckpt.py
# smoke_test_phase3_ckpt.py
import os
import sys
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
from model import HybridRWKV7KnowledgeBank
from train_phase3 import migrate_ukb_v2_checkpoint_weights


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-тест чекпоинта Фазы 3 v2.1")
    parser.add_argument(
        "--ckpt",
        type=str,
        default=os.path.join(ROOT, "checkpoints", "phase3_v2", "phase3_mb_000650.pt"),
    )
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Чекпоинт не найден: {args.ckpt}")

    print(f"[1/4] Загрузка {args.ckpt}...")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    print(
        f"  ✓ step={ck.get('step')}, microbatch_idx={ck.get('microbatch_idx')}, "
        f"reward={ck.get('reward')}, consumed_prompts={ck.get('consumed_prompts')}"
    )

    required_top = ("memory_probes", "query_proj", "ukb", "memory_bus", "rwkv_lora")
    missing_top = [k for k in required_top if k not in ck]
    assert not missing_top, f"Отсутствуют ключи верхнего уровня: {missing_top}"

    print("[2/4] Проверка сборки гибрида и миграции весов UKB...")
    hybrid = HybridRWKV7KnowledgeBank(enable_memory_bus=True, enable_ukb_v2=True).eval()
    for key in ("memory_probes", "query_proj", "ukb", "memory_bus"):
        miss, unexp = getattr(hybrid, key).load_state_dict(ck[key], strict=False)
        print(f"  ✓ {key}: missing={len(miss)}, unexpected={len(unexp)}")
    migrate_ukb_v2_checkpoint_weights(hybrid, ck.get("ukb"))

    mod_rms = float(hybrid.ukb.module_id_embed.weight.detach().float().pow(2).mean().sqrt().item())
    assert mod_rms <= 0.10, f"Ожидался масштабированный module_id_embed RMS <= 0.10, получено {mod_rms:.4f}"
    print(f"  ✓ ukb.module_id_embed RMS = {mod_rms:.4f}")

    print("[3/4] Проверка раннего выхода (zero delta) при ABSTAIN...")
    st = hybrid.rwkv.get_initial_states(2, "cpu", dtype=torch.bfloat16)
    for s in st:
        s["att"]["att"] = s["att"]["att"].float()
    hids = [torch.randn(2, 2048, dtype=torch.bfloat16) for _ in range(24)]
    _, ds = hybrid.ukb.forward_chunk(st, hids, disable_plugins=True, disable_memory_bus=True)
    ds_l1 = sum(float(d.abs().sum().item()) for d in ds)
    assert ds_l1 == 0.0, f"Ожидалась нулевая дельта при ABSTAIN, получено {ds_l1}"
    print("  ✓ ABSTAIN возвращает строго нулевую дельту (||ΔS||_1 == 0.0)")

    print("[4/4] Проверка символьного контура и rollback_chunk в режиме eval()...")
    sym = hybrid.memory_bus.symbolic.eval()
    sym.reset_session()
    toks_1 = torch.tensor([[10, 20, 30, 40, 10, 20, 30]], dtype=torch.long)
    _ = sym(torch.randn(1, 7, 2048, dtype=torch.bfloat16), toks_1, chunk_tag=1)
    toks_2 = torch.tensor([[99, 88, 77, 66]], dtype=torch.long)
    _ = sym(torch.randn(1, 4, 2048, dtype=torch.bfloat16), toks_2, chunk_tag=2)
    sym.rollback_to_chunk(2)
    assert len(sym.engram._pending_writes) == 0, "Очередь _pending_writes должна быть пуста после rollback"
    print("  ✓ Символьный контур и rollback_chunk в eval() прошли проверку")

    print("\n[SUCCESS] Чекпоинт phase3_mb_000650.pt валиден и готов к бенчмарку.")


if __name__ == "__main__":
    main()