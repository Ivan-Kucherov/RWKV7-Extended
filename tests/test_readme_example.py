# tests\test_readme_example.py
# test_readme_example.py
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

model_id = r"G:\models\RWKV7-G1k-1.5B-20260930"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    dtype=torch.bfloat16,
).to("cuda")

messages = [{"role": "user", "content": "Explain why RWKV uses constant state."}]
thinking = False
max_new_tokens = 150
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    thinking=thinking,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

output = model.generate(
    **inputs,
    max_new_tokens=max_new_tokens,
    do_sample=True,
    temperature=1.0,
    top_p=0.5,
    eos_token_id=0,
    pad_token_id=0,
    tokenizer=tokenizer,
)
completion = tokenizer.decode(
    output[0, inputs["input_ids"].shape[1]:],
    skip_special_tokens=True,
)
print("=" * 60)
print("ОТВЕТ RWKV-7 G1k (из README.md):")
print("=" * 60)
print(completion)
print("=" * 60)
