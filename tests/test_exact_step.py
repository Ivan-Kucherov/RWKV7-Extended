# tests\test_exact_step.py
# test_exact_step.py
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

messages = [{"role": "user", "content": "What is 2 + 3?"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, thinking=False)
inputs = tok(prompt, return_tensors="pt").to("cuda")

print("Генерация 30 токенов через официальную модель...")
with torch.no_grad():
    out = official_model.generate(
        **inputs,
        max_new_tokens=30,
        temperature=0.7,
        top_p=0.85,
        do_sample=True
    )

res = tok.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
print("\n" + "=" * 60)
print("СГЕНЕРИРОВАННЫЙ ТЕКСТ:")
print("=" * 60)
print(res)
print("=" * 60)
