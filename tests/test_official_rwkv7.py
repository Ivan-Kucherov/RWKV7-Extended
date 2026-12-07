# tests\test_official_rwkv7.py
# test_official_rwkv7.py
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
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = r"G:\models\RWKV7-G1k-1.5B-20260930"
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True
)
model.eval()

messages = [
    {"role": "user", "content": "What is 2 + 3?"}
]

# Тест 1: thinking=False
prompt_no_think = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, thinking=False)
print("ПРОМПТ 1 (no think):\n", repr(prompt_no_think))

inputs = tok(prompt_no_think, return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=60,
        temperature=0.7,
        top_p=0.85,
        do_sample=True
    )
print("\n" + "=" * 60)
print("ОТВЕТ (no think):")
print(tok.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True))
print("=" * 60)

# Тест 2: thinking=True
prompt_think = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, thinking=True)
print("\nПРОМПТ 2 (think):\n", repr(prompt_think))

inputs_think = tok(prompt_think, return_tensors="pt").to("cuda")
with torch.no_grad():
    out_think = model.generate(
        **inputs_think,
        max_new_tokens=100,
        temperature=0.7,
        top_p=0.85,
        do_sample=True
    )
print("\n" + "=" * 60)
print("ОТВЕТ (think):")
print(tok.decode(out_think[0][inputs_think['input_ids'].shape[1]:], skip_special_tokens=True))
print("=" * 60)
