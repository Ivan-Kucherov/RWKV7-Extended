# tests\debug_rwkv_generation.py
# debug_rwkv_generation.py
# -*- coding: utf-8 -*-
import os
import torch
from model import RWKV7aLM, load_rwkv7_from_safetensors
from main import RWKV_TOKENIZER

device = "cuda" if torch.cuda.is_available() else "cpu"
rwkv_path = r"G:\models\RWKV7-G1k-1.5B-20260930"
tok = RWKV_TOKENIZER("rwkv_vocab_v20230424.txt")

model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
load_rwkv7_from_safetensors(model, rwkv_path, device="cpu")
model.to(dtype=torch.bfloat16, device=device)
model.eval()

# Формируем стандартный промпт RWKV
prompt = "User: What is 2 + 3?\n\nAssistant:"
# Попробуем без [0] и с [0]
for use_bos in [True, False]:
    raw_ids = tok.encode(prompt)
    input_ids = ([0] + raw_ids) if use_bos else raw_ids
    print(f"\n--- ТЕСТ: use_bos={use_bos}, длина={len(input_ids)} ---")
    
    input_tensor = torch.tensor([input_ids], device=device, dtype=torch.long)
    states = model.get_initial_states(1, device, dtype=torch.bfloat16)
    
    with torch.no_grad():
        logits, states, _, _, _ = model(idx=input_tensor, states=states)
    
    # Генерируем 20 токенов через greedy (argmax)
    generated = []
    cur_logits = logits[0, -1, :]
    for step in range(20):
        next_tok = torch.argmax(cur_logits).item()
        generated.append(next_tok)
        tok_str = tok.decode([next_tok])
        top5 = torch.topk(cur_logits, 5)
        top5_str = [f"{tok.decode([i])}({v:.2f})" for i, v in zip(top5.indices.tolist(), top5.values.tolist())]
        print(f"Step {step}: chosen '{tok_str}' | Top5: {top5_str}")
        
        # Шаг
        next_in = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        with torch.no_grad():
            next_logits, states, _, _, _ = model(idx=next_in, states=states)
        cur_logits = next_logits[0, -1, :]
        
    print("Результат:", repr(tok.decode(generated)))
