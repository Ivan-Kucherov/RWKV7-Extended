# tests\compare_implementations.py
# compare_implementations.py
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

# Тестовый промпт с официальным chat-шаблоном
messages = [{"role": "user", "content": "What is 2 + 3?"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, thinking=False)
print("Промпт:", repr(prompt))

inputs = tok(prompt, return_tensors="pt").to("cuda")
input_ids = inputs['input_ids']
print(f"Длина входной последовательности: {input_ids.shape[1]}")

# Сравниваем выходные логиты первого прямого прохода
with torch.no_grad():
    # Официальная модель
    out_official = official_model(input_ids)
    logits_official = out_official.logits[0, -1, :]
    
    # Наша модель (с вызовом CUDA ядра)
    out_our, states_our, _, _, _ = our_model(input_ids)
    logits_our = out_our[0, -1, :]
    
    # Наша модель (принудительный PyTorch JIT fallback)
    from model import rwkv7_op
    # Временно выключим CUDA ядро для проверки
    import model as m
    orig_cuda = m._cuda_kernels.get(64, {}).get('op')
    if 64 in m._cuda_kernels:
        m._cuda_kernels[64]['op'] = None
    out_jit, states_jit, _, _, _ = our_model(input_ids)
    logits_jit = out_jit[0, -1, :]
    if 64 in m._cuda_kernels:
        m._cuda_kernels[64]['op'] = orig_cuda

print("\n" + "=" * 60)
print("СРАВНЕНИЕ ЛОГИТОВ ПРЕФИКСА:")
print("=" * 60)
diff_cuda = (logits_official.float() - logits_our.float()).abs().max().item()
diff_jit = (logits_official.float() - logits_jit.float()).abs().max().item()
print(f"Макс. разница (Официальная vs Наша с CUDA ядром): {diff_cuda:.6f}")
print(f"Макс. разница (Официальная vs Наша с JIT fallback): {diff_jit:.6f}")

# Top-5 токенов
top5_official = torch.topk(logits_official, 5)
top5_our = torch.topk(logits_our, 5)
top5_jit = torch.topk(logits_jit, 5)

print("\nTop-5 Официальная:")
for idx, val in zip(top5_official.indices.tolist(), top5_official.values.tolist()):
    print(f"  {idx} ({repr(tok.decode([idx]))}): {val:.4f}")

print("\nTop-5 Наша (CUDA):")
for idx, val in zip(top5_our.indices.tolist(), top5_our.values.tolist()):
    print(f"  {idx} ({repr(tok.decode([idx]))}): {val:.4f}")

print("\nTop-5 Наша (JIT fallback):")
for idx, val in zip(top5_jit.indices.tolist(), top5_jit.values.tolist()):
    print(f"  {idx} ({repr(tok.decode([idx]))}): {val:.4f}")
