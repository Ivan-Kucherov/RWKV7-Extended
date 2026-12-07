# tests\test_memory_bus.py
# test_memory_bus.py
# =============================================================================
# ТЕСТЫ МНОГОКОНТУРНОЙ ПОДСИСТЕМЫ ПАМЯТИ (MULTI-CONTOUR MEMORY BUS)
# =============================================================================
import os
import sys

import torch
import torch.nn as nn

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.memory import (
    TokenRosaModule,
    DynamicSessionEngram,
    SymbolicMemoryContour,
    VRAMFifoBuffer,
    SemanticMemoryContour,
    LarimarEpisodicMemory,
    GatedKalmaNetOrthogonalizer,
    CoveragePenalty,
    MultiContourMemoryBus,
)
from model import RWKV7aLM, HybridRWKV7KnowledgeBank, compute_hybrid_loss


class _DummyKnowledgeBank(nn.Module):
    """Лёгкая заглушка K2-Horizon для быстрой проверки интеграции шины памяти."""

    def __init__(self, d_llm: int = 128):
        super().__init__()
        self.d_llm = d_llm
        self.proj = nn.Linear(d_llm, d_llm)

    def get_embed_tokens_norm(self) -> float:
        return 1.0

    def forward(self, inputs_embeds: torch.Tensor):
        # Имитация 4 слоёв банка: [B, 4*K, D]
        out = self.proj(inputs_embeds).repeat(1, 4, 1)
        return out, None


def test_symbolic_contour_and_rollback():
    print("[1/5] Тест символьного контура (ROSA + DynamicSessionEngram + undo-log)...")
    rosa = TokenRosaModule(vocab_size=256, hidden_size=64)
    h = torch.randn(1, 5, 64, requires_grad=True)
    t1 = torch.tensor([[10, 20, 30, 10, 20]], dtype=torch.long)
    out1 = rosa(h, t1, chunk_tag=1)
    assert out1.shape == (1, 5, 64)
    assert len(rosa._sams[0].tokens) == 5

    h2 = torch.randn(1, 2, 64, requires_grad=True)
    t2 = torch.tensor([[99, 88]], dtype=torch.long)
    rosa(h2, t2, chunk_tag=2)
    assert len(rosa._sams[0].tokens) == 7

    rosa.rollback_session(2)
    assert len(rosa._sams[0].tokens) == 5

    engram = DynamicSessionEngram(num_slots=128, engram_dim=64, hidden_size=64)
    h_e = torch.randn(1, 5, 64, requires_grad=True)
    e_out = engram.prefetch_and_update(t1, h_e, chunk_tag=1)
    assert e_out.shape == (1, 5, 64)
    e_out.sum().backward()
    assert h_e.grad is not None

    sym = SymbolicMemoryContour(vocab_size=256, hidden_size=64)
    h_s = torch.randn(1, 5, 64, requires_grad=True)
    y = sym(h_s, t1, chunk_tag=1)
    assert y.shape == (1, 5, 64)
    y.sum().backward()
    sym.rollback_to_chunk(1)
    print("  OK")


def test_semantic_contour_vram_and_cpu_defrag():
    print("[2/5] Тест семантического контура (VRAM FIFO 144 КиБ + CPU M+/MemDefrag + tombstone)...")
    fifo = VRAMFifoBuffer(max_chunks=4, slots_per_layer=4, slot_dim=512)
    assert fifo.fifo_vram.numel() * 2 == 144 * 1024, "Размер VRAM FIFO должен составлять ровно 144 КиБ в BF16"

    sem = SemanticMemoryContour()
    for c in range(1, 8):
        r = torch.randn(1, 24, 8, 2048)
        q = torch.randn(1, 24, 512)
        slots = sem.step_and_retrieve(r, q, chunk_tag=c)
        assert slots is not None and slots.shape[0] == 1 and slots.shape[2] == 512

    active_before = sum(1 for t in sem.archive.tombstones if not t)
    assert active_before > 0
    sem.rollback_to_chunk(1)
    for tag, tomb in zip(sem.archive.chunk_tags, sem.archive.tombstones):
        if tag >= 1:
            assert tomb is True
    print("  OK")


def test_stabilization_contour_and_kalmanet():
    print("[3/5] Тест трёхбарьерной стабилизации (Larimar + ShadowLedger + KalmaNet + CoveragePenalty)...")
    larimar = LarimarEpisodicMemory(key_dim=64, val_dim=64)
    k = torch.randn(2, 64)
    v = torch.randn(2, 64)
    larimar.record_step(chunk_tag=1, key=k, val=v, entropy=1.2)
    m_before = larimar.M_ep.clone()
    larimar.record_step(chunk_tag=2, key=k * 0.5, val=v * 0.5, entropy=3.5)
    larimar.rollback_from_ledger(target_chunk_tag=2)
    assert torch.allclose(larimar.M_ep, m_before, atol=1e-5)

    kalma = GatedKalmaNetOrthogonalizer(dim=64)
    sess_kv = torch.randn(2, 8, 64, requires_grad=True)
    orth = kalma(sess_kv)
    assert orth.shape == (2, 8, 64)
    orth.sum().backward()
    assert sess_kv.grad is not None

    cov = CoveragePenalty(penalty_scale=0.5, decay=0.9)
    bias0 = cov.compute_bias(8, torch.device("cpu"), torch.float32, batch_size=2)
    assert torch.allclose(bias0, torch.zeros((2, 8)))
    cov.update(torch.full((2, 8), 0.25))
    bias1 = cov.compute_bias(8, torch.device("cpu"), torch.float32, batch_size=2)
    assert (bias1 < 0).all()
    print("  OK")


def test_memory_bus_end_to_end():
    print("[4/5] Тест оркестратора MultiContourMemoryBus (прямой/обратный проход + 4-шаговый откат)...")
    bus = MultiContourMemoryBus(vocab_size=256, hidden_size=128, d_attn=64, target_layers=(0, 1, 2, 3))
    bus.reset_session()
    toks = torch.tensor([[1, 2, 3, 1, 2]], dtype=torch.long)
    h = torch.randn(1, 5, 128, requires_grad=True)
    h_sym = bus.apply_symbolic_step(h, toks)
    r_all = torch.randn(1, 4, 8, 128, requires_grad=True)
    # Адаптируем compress_proj под in_dim=128 для компактного unit-теста
    bus.semantic.fifo.compress_proj = nn.Linear(128, 512, bias=False)
    bus.semantic.archive.query_proj = nn.Linear(64, 128, bias=False)
    # Проверим совместимые размерности d_attn=512 на полном шинном тесте ниже, здесь проверим 512
    bus_full = MultiContourMemoryBus(vocab_size=256, hidden_size=2048, d_attn=512, target_layers=(0, 1, 2, 3))
    bus_full.reset_session()
    h_f = torch.randn(1, 5, 2048, requires_grad=True)
    h_sym_f = bus_full.apply_symbolic_step(h_f, toks)
    r_f = torch.randn(1, 4, 8, 2048, requires_grad=True)
    q_f = torch.randn(1, 4, 512, requires_grad=True)
    sess_kv = bus_full.build_session_kv_and_update(r_f, q_f, last_entropy=1.0)
    assert sess_kv is not None and sess_kv.shape[0] == 1 and sess_kv.shape[2] == 512

    loss = h_sym.sum() + h_sym_f.sum() + sess_kv.sum()
    loss.backward()
    assert h_f.grad is not None and r_f.grad is not None and q_f.grad is not None

    bus_full.atomic_rollback(target_chunk_tag=1)
    print("  OK")


def test_hybrid_integration_cpu_and_cuda():
    print("[5/5] Тест интеграции HybridRWKV7KnowledgeBank (enable_memory_bus=True/False)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Проверяем обратную совместимость v0.1 (enable_memory_bus=False)
    rwkv_v01 = RWKV7aLM(vocab_size=256, n_embd=128, n_layer=4, head_size=64)
    bank_v01 = _DummyKnowledgeBank(d_llm=64)
    hybrid_v01 = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv_v01,
        knowledge_bank=bank_v01,
        n_layer=4,
        n_heads=2,
        head_dim=64,
        hidden_size=128,
        d_llm=64,
        d_attn=64,
        k_tokens=4,
        n_probes=4,
        rank=2,
        enable_memory_bus=False,
    ).to(device)
    assert hybrid_v01.memory_bus is None

    # Проверяем новую конфигурацию с многоконтурной шиной памяти (d_attn=512, hidden_size=2048 для полного совпадения шины)
    rwkv = RWKV7aLM(vocab_size=256, n_embd=2048, n_layer=4, head_size=64)
    bank = _DummyKnowledgeBank(d_llm=1536)
    target_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    hybrid = HybridRWKV7KnowledgeBank(
        rwkv_model=rwkv,
        knowledge_bank=bank,
        n_layer=4,
        n_heads=32,
        head_dim=64,
        hidden_size=2048,
        d_llm=1536,
        d_attn=512,
        k_tokens=4,
        n_probes=8,
        rank=2,
        enable_memory_bus=True,
    ).to(device=device, dtype=target_dtype)
    assert hybrid.memory_bus is not None
    counts = hybrid.count_adapter_parameters()
    assert "memory_bus" in counts and counts["memory_bus"] > 0

    chunks = [
        torch.randint(0, 256, (2, 16), device=device),
        torch.randint(0, 256, (2, 16), device=device),
        torch.randint(0, 256, (2, 16), device=device),
    ]
    targets = [
        torch.randint(0, 256, (2, 16), device=device),
        torch.randint(0, 256, (2, 16), device=device),
        torch.randint(0, 256, (2, 16), device=device),
    ]

    hybrid.train()
    logits_list, final_states, deltas, currents = hybrid.forward_tbptt(chunks)
    assert len(logits_list) == 3
    loss, l_ce, l_norm = compute_hybrid_loss(logits_list, targets, deltas, currents)
    loss.backward()

    # Проверяем, что градиенты дошли до шины памяти
    assert hybrid.memory_bus.source_type_embed.weight.grad is not None
    assert hybrid.memory_bus.larimar.slot_proj.weight.grad is not None
    assert hybrid.memory_bus.symbolic.rosa.out_proj.weight.grad is not None
    print(f"  OK (device={device}, loss={loss.item():.4f}, memory_bus_params={counts['memory_bus']:,})")


if __name__ == "__main__":
    test_symbolic_contour_and_rollback()
    test_semantic_contour_vram_and_cpu_defrag()
    test_stabilization_contour_and_kalmanet()
    test_memory_bus_end_to_end()
    test_hybrid_integration_cpu_and_cuda()
    print("\nВСЕ ТЕСТЫ МНОГОКОНТУРНОЙ ПАМЯТИ ПРОЙДЕНЫ УСПЕШНО!")
