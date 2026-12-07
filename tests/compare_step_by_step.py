# tests\compare_step_by_step.py
# compare_step_by_step.py
# -*- coding: utf-8 -*-
import sys
import os
import importlib.util

orig_find_spec = importlib.util.find_spec
def patched_find_spec(name, package=None):
    if name == 'torchaudio':
        return None
    return orig_find_spec(name, package)
importlib.util.find_spec = patched_find_spec

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from model import RWKV7aLM, load_rwkv7_from_safetensors

model_dir = r"G:\models\RWKV7-G1k-1.5B-20260930"
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

# 1. Загружаем официальную модель HuggingFace
print("Загрузка официальной модели HuggingFace...")
official_model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True
)
official_model.eval()

# 2. Загружаем нашу реализацию из model.py
print("Загрузка нашей реализации model.py...")
our_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
load_rwkv7_from_safetensors(our_model, model_dir, device="cpu")
our_model.to(dtype=torch.bfloat16, device="cuda")
our_model.eval()

messages = [{"role": "user", "content": "What is 2 + 3?"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, thinking=False)
inputs = tok(prompt, return_tensors="pt").to("cuda")
input_ids = inputs['input_ids']

print("\n--- ШАГ 0 (ПРЕФИКС) ---")
with torch.no_grad():
    # Официальная
    out_off = official_model(input_ids, use_cache=True)
    logits_off = out_off.logits[0, -1, :]
    cache_off = out_off.state
    
    # Наша
    logits_our, states_our, _, _, _ = our_model(input_ids)
    logits_our_last = logits_our[0, -1, :]

tok0 = 51  # Выбираем токен '2'
print(f"Выбран токен 0: id={tok0} ({repr(tok.decode([tok0]))})")

# Подаем этот токен на следующем шаге
next_in = torch.tensor([[tok0]], device="cuda", dtype=torch.long)

print("\n--- ШАГ 1 (ГЕНЕРАЦИЯ 1 ТОКЕНА С СОХРАНЕННЫМ STATE) ---")
with torch.no_grad():
    # Официальная с carried state
    out_off_1 = official_model(next_in, state=cache_off, use_cache=True)
    logits_off_1 = out_off_1.logits[0, -1, :]
    
    # Наша с carried state
    logits_our_1, states_our_1, _, _, _ = our_model(next_in, states=states_our)
    logits_our_1_last = logits_our_1[0, -1, :]

top5_off_1 = torch.topk(logits_off_1, 5)
top5_our_1 = torch.topk(logits_our_1_last, 5)

print("\nTop-5 Официальная на шаге 1:")
for idx, val in zip(top5_off_1.indices.tolist(), top5_off_1.values.tolist()):
    print(f"  {idx} ({repr(tok.decode([idx]))}): {val:.4f}")

print("\nTop-5 Наша (CUDA) на шаге 1:")
for idx, val in zip(top5_our_1.indices.tolist(), top5_our_1.values.tolist()):
    print(f"  {idx} ({repr(tok.decode([idx]))}): {val:.4f}")

diff_1 = (logits_off_1.float() - logits_our_1_last.float()).abs().max().item()
print(f"\nМакс. расхождение логитов на шаге 1: {diff_1:.6f}")
