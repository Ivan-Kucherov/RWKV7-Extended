# tests\test_gate_sweep.py
# test_gate_sweep.py
# -*- coding: utf-8 -*-
import asyncio
from app.engine.hybrid_engine import HybridProductionEngine
from app.engine.base import GenerationParams

async def main():
    engine = HybridProductionEngine(
        adapter_ckpt_path="checkpoints/phase2/phase2_adapter_best.pt",
        lazy_load=False
    )
    
    messages = [
        {"role": "user", "content": "Solve the linear equation: 3*x + 7 = 22. Explain each step."}
    ]
    
    for g in [0.0, 0.1, 0.5, 1.0]:
        print("=" * 70)
        print(f"ТЕСТ: Gate multiplier = {g:.1f} (enable_bank={g > 0})")
        print("=" * 70)
        engine.reset_session_state(f"session_g_{g}")
        params = GenerationParams(
            max_tokens=50,
            temperature=0.7,
            top_p=0.85,
            presence_penalty=0.2,
            gate_multiplier=g,
            enable_knowledge_bank=(g > 0),
            stop_sequences=["\n\nUser:"]
        )
        
        async for token, tel in engine.generate_stream(messages, params=params, session_id=f"session_g_{g}"):
            print(token, end="", flush=True)
        print("\n")

if __name__ == "__main__":
    asyncio.run(main())
