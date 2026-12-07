# tests\test_math_cot.py
# test_math_cot.py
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
    
    print("=" * 70)
    print("ТЕСТ С АДАПТЕРАМИ (Gate = 1.0, K2 = True):")
    print("=" * 70)
    params = GenerationParams(
        max_tokens=80,
        temperature=0.7,
        top_p=0.85,
        presence_penalty=0.3,
        frequency_penalty=0.3,
        gate_multiplier=1.0,
        enable_knowledge_bank=True,
        stop_sequences=["\n\nUser:"]
    )
    
    async for token, tel in engine.generate_stream(messages, params=params, session_id="math_1"):
        print(token, end="", flush=True)
    print("\n")

if __name__ == "__main__":
    asyncio.run(main())
