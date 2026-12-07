# tests\compare_states.py
# compare_states.py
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

official_model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True
)
official_model.eval()

our_model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
load_rwkv7_from_safetensors(our_model, model_dir, device="cpu")
our_model.to(dtype=torch.bfloat16, device="cuda")
our_model.eval()

messages = [{"role": "user", "content": "What is 2 + 3?"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, thinking=False)
inputs = tok(prompt, return_tensors="pt").to("cuda")
input_ids = inputs['input_ids']

with torch.no_grad():
    out_off = official_model(input_ids, use_cache=True)
    cache_off = out_off.state
    
    logits_our, states_our, _, _, _ = our_model(input_ids)

print("=" * 70)
print("СРАВНЕНИЕ СОСТОЯНИЙ НА СЛОЕ 0:")
print("=" * 70)
# Официальное состояние слоя 0
att_shift_off, ffn_shift_off, wkv_off = cache_off.read(0)

# Наше состояние слоя 0
att_shift_our = states_our[0]['att']['shift']
ffn_shift_our = states_our[0]['ffn']['shift']
wkv_our = states_our[0]['att']['att']

print(f"Форма wkv_off: {wkv_off.shape}, норма: {wkv_off.norm().item():.4f}")
print(f"Форма wkv_our: {wkv_our.shape}, норма: {wkv_our.norm().item():.4f}")

# Проверяем транспонирование или оси:
diff_direct = (wkv_off.float() - wkv_our.float()).abs().max().item()
diff_trans = (wkv_off.float() - wkv_our.transpose(-2, -1).float()).abs().max().item()
print(f"Разница WKV прямая: {diff_direct:.6f}")
print(f"Разница WKV с транспонированием: {diff_trans:.6f}")

print("\n--- Сравнение Shift ---")
print(f"att_shift_off shape: {att_shift_off.shape}, our shape: {att_shift_our.shape}")
diff_att_shift = (att_shift_off.float() - att_shift_our.squeeze(0).squeeze(0).float()).abs().max().item()
diff_ffn_shift = (ffn_shift_off.float() - ffn_shift_our.squeeze(0).squeeze(0).float()).abs().max().item()
print(f"Разница att_shift: {diff_att_shift:.6f}")
print(f"Разница ffn_shift: {diff_ffn_shift:.6f}")
