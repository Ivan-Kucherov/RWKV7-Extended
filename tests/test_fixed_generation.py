# tests\test_fixed_generation.py
# test_fixed_generation.py
# -*- coding: utf-8 -*-
import sys
import os
import torch
import torch.nn.functional as F

from model import RWKV7aLM, load_rwkv7_from_safetensors
from main import RWKV_TOKENIZER

device = "cuda" if torch.cuda.is_available() else "cpu"
model_dir = r"G:\models\RWKV7-G1k-1.5B-20260930"
tok = RWKV_TOKENIZER("rwkv_vocab_v20230424.txt")

model = RWKV7aLM(vocab_size=65536, n_embd=2048, n_layer=24, head_size=64, dim_ffn=8192)
load_rwkv7_from_safetensors(model, model_dir, device="cpu")
model.to(dtype=torch.bfloat16, device=device)
model.eval()

# Промпт в формате, как в chat_template
prompt = "User: What is 2 + 3?\n\nAssistant: <think></think>\n"
input_ids = tok.encode(prompt)
print("Промпт:", repr(prompt))
print("Длина префикса:", len(input_ids))

input_tensor = torch.tensor([input_ids], device=device, dtype=torch.long)
states = model.get_initial_states(1, device, dtype=torch.bfloat16)

def forward_one_token(token_id, states):
    """Точный рекуррентный инференс одного токена по эталону BlinkDL RWKV-7"""
    idx_tensor = torch.tensor([[token_id]], device=device, dtype=torch.long)
    x = model.emb(idx_tensor) # [1, 1, 2048]
    
    v_first = None
    next_states = []
    
    for i, block in enumerate(model.blocks):
        if i == 0:
            x = block.ln0(x)
            
        # LN1
        x_ln1 = block.ln1(x) # [1, 1, 2048]
        att_state = states[i]['att']
        x_prev_att = att_state['shift'] # [1, 1, 2048]
        state_att = att_state['att']    # [1, 32, 64, 64]
        
        # TimeMix one
        att = block.att
        C = att.embed_dim
        H = att.n_head
        N = att.head_size
        
        xx_shift = x_prev_att - x_ln1 # [1, 1, C]
        xr = x_ln1 + xx_shift * att.x_r
        xw = x_ln1 + xx_shift * att.x_w
        xk = x_ln1 + xx_shift * att.x_k
        xv = x_ln1 + xx_shift * att.x_v
        xa = x_ln1 + xx_shift * att.x_a
        xg = x_ln1 + xx_shift * att.x_g
        
        r = att.receptance(xr) # [1, 1, C]
        w = torch.tanh(xw @ att.w1) @ att.w2 # [1, 1, C]
        k = att.key(xk)
        v = att.value(xv)
        
        a = torch.sigmoid(att.a0 + (xa @ att.a1) @ att.a2)
        g = torch.sigmoid(xg @ att.g1) @ att.g2
        
        kk = F.normalize((k * att.k_k).view(H, N), dim=-1, p=2.0).view(1, 1, H * N)
        k = k * (1 + (a - 1) * att.k_a)
        
        if i == 0:
            v_first = v
        else:
            v12 = (xv @ att.v1) @ att.v2
            v = v + (v_first - v) * torch.sigmoid(att.v0 + v12)
            
        w_decay = torch.exp(-0.606531 * torch.sigmoid((att.w0 + w).float())) # [1, 1, C]
        
        # Рекуррентное обновление WKV состояния [1, H, N, N]
        v_3d = v.view(H, N, 1)
        k_3d = k.view(H, 1, N)
        kk_3d = kk.view(H, N, 1)
        kka_3d = (kk * a).view(H, 1, N)
        
        vk = v_3d @ k_3d # [H, N, N]
        ab = (-kk_3d) @ kka_3d # [H, N, N]
        
        w_mat = w_decay.view(H, 1, N)
        s_cur = state_att[0] # [H, N, N]
        
        new_s = s_cur.float() * w_mat + torch.matmul(s_cur.float(), ab.float()) + vk.float()
        
        # Выход
        r_3d = r.view(H, N, 1)
        out_wkv = torch.matmul(new_s.to(dtype=x.dtype), r_3d).view(1, 1, H * N)
        
        # GroupNorm + bonus
        out_gn = F.group_norm(out_wkv.view(1, C), H, att.ln_x.weight, att.ln_x.bias, eps=64e-5).view(1, 1, C)
        bonus = ((r.view(H, N) * k.view(H, N) * att.r_k).sum(dim=-1, keepdim=True) * v.view(H, N)).view(1, 1, C)
        out_att = att.output((out_gn + bonus) * g)
        
        x = x + out_att
        
        # ChannelMix one
        ffn = block.ffn
        x_ln2 = block.ln2(x)
        ffn_state = states[i]['ffn']
        x_prev_ffn = ffn_state['shift']
        
        xx_ffn = x_prev_ffn - x_ln2
        k_ffn = x_ln2 + xx_ffn * ffn.x_k
        k_ffn = torch.relu(ffn.key(k_ffn)) ** 2
        out_ffn = ffn.value(k_ffn)
        
        x = x + out_ffn
        
        next_states.append({
            'att': {
                'shift': x_ln1.clone(),
                'att': new_s.unsqueeze(0).to(dtype=torch.bfloat16)
            },
            'ffn': {
                'shift': x_ln2.clone()
            }
        })
        
    x_out = model.ln_out(x)
    logits = model.head(x_out)
    return logits[0, -1, :], next_states

print("\nПрогон префикса токен-за-токеном через эталонный forward_one...")
cur_states = states
cur_logits = None
for idx in input_ids:
    cur_logits, cur_states = forward_one_token(idx, cur_states)

print("Префикс завершен. Проверяем Top-5 следующих токенов:")
top5 = torch.topk(cur_logits, 5)
for idx, val in zip(top5.indices.tolist(), top5.values.tolist()):
    print(f"  {idx} ({repr(tok.decode([idx]))}): {val:.4f}")

# Генерируем 20 токенов
print("\nГенерация 20 токенов:")
generated = []
for step in range(20):
    next_tok = torch.argmax(cur_logits).item()
    generated.append(next_tok)
    print(tok.decode([next_tok]), end="", flush=True)
    cur_logits, cur_states = forward_one_token(next_tok, cur_states)

print("\n\nПолный сгенерированный текст:", repr(tok.decode(generated)))
