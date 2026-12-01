import os
import shutil
import py_compile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def backup_file(path: str) -> None:
    bak = path + ".bak_pre_p3_arith_v2"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
        print(f"  [Backup] {os.path.relpath(bak, ROOT)}")


def replace_exact(text: str, old: str, new: str, label: str) -> str:
    if new in text:
        print(f"  [Skip] Уже применено: {label}")
        return text
    if old not in text:
        raise RuntimeError(f"Не найден фрагмент для замены: {label}")
    if text.count(old) > 1:
        raise RuntimeError(f"Найдено более одного совпадения ({text.count(old)}) для: {label}")
    print(f"  [OK] {label}")
    return text.replace(old, new, 1)


def patch_train_phase3_arith() -> None:
    path = os.path.join(ROOT, "train_phase3_arith.py")
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # 1. Синхронизация длины локального окна (win_len = 32) в generate_grpo_group_arith
    text = replace_exact(
        text,
        """            if (g_act > 0.5).any():
                recent_ids = torch.cat(
                    [
                        torch.tensor(
                            (gen_tokens_per_b[orig_b][-23:] if len(gen_tokens_per_b[orig_b]) >= 23 else enc[-(23 - len(gen_tokens_per_b[orig_b])):] + gen_tokens_per_b[orig_b])
                            + [int(tok_list[local_b])],
                            device=device,
                            dtype=torch.long,
                        ).unsqueeze(0)
                        for local_b, orig_b in enumerate(active_orig)
                    ],
                    dim=0,
                )""",
        """            if (g_act > 0.5).any():
                win_prev = getattr(hybrid.arith_module, "win_len", 32) - 1
                recent_ids = torch.cat(
                    [
                        torch.tensor(
                            (gen_tokens_per_b[orig_b][-win_prev:] if len(gen_tokens_per_b[orig_b]) >= win_prev else enc[-(win_prev - len(gen_tokens_per_b[orig_b])):] + gen_tokens_per_b[orig_b])
                            + [int(tok_list[local_b])],
                            device=device,
                            dtype=torch.long,
                        ).unsqueeze(0)
                        for local_b, orig_b in enumerate(active_orig)
                    ],
                    dim=0,
                )""",
        "win_len=32 в generate_grpo_group_arith",
    )

    # 2. Синхронизация win_len = 32 в compute_batch_logprobs_arith_replay
    text = replace_exact(
        text,
        """                abs_pos = c_start + pos
                win_w = getattr(hybrid.arith_module, "win_len", 24)
                w_start = max(0, abs_pos + 1 - win_w)""",
        """                abs_pos = c_start + pos
                win_w = getattr(hybrid.arith_module, "win_len", 32)
                w_start = max(0, abs_pos + 1 - win_w)""",
        "win_len=32 в compute_batch_logprobs_arith_replay",
    )

    # 3. Заморозка новых слоёв экстрактора (win_conv, win_self_attn, b_to_a_proj, mHC-параметры)
    text = replace_exact(
        text,
        """    # Замораживаем ВСЁ, кроме state_gate, result_encoder и reinjection внутри arith_module
    for p in hybrid.parameters():
        p.requires_grad = False
    hybrid.arith_module.float()
    hybrid.arith_module.tf_prob = 0.0
    for p in hybrid.arith_module.parameters():
        p.requires_grad = True
    for sub_name in (
        "state_reader", "hiddens_proj", "win_proj", "win_attn", "win_norm",
        "mlp_op", "mlp_a", "mlp_b", "head_a", "head_b", "op_head", "arith_probes",
    ):
        sub = getattr(hybrid.arith_module, sub_name, None)
        if sub is not None:
            for p in sub.parameters():
                p.requires_grad = False
    for p_name in ("hidden_layer_weights", "win_pos_emb", "win_queries"):
        p_obj = getattr(hybrid.arith_module, p_name, None)
        if p_obj is not None:
            p_obj.requires_grad = False""",
        """    # Замораживаем ВСЁ, кроме state_gate (и опционально result_encoder + reinjection)
    for p in hybrid.parameters():
        p.requires_grad = False
    hybrid.arith_module.float()
    hybrid.arith_module.tf_prob = 0.0
    for p in hybrid.arith_module.parameters():
        p.requires_grad = True
    for sub_name in (
        "state_reader", "hiddens_proj",
        "win_proj", "win_conv", "win_self_attn", "win_self_norm", "win_attn", "win_norm",
        "mlp_op", "mlp_a", "mlp_b", "b_to_a_proj", "head_a", "head_b", "op_head", "arith_probes",
        # Раскомментируйте строки ниже, чтобы учить ТОЛЬКО state_gate + LoRA:
        # "result_encoder", "reinjection",
    ):
        sub = getattr(hybrid.arith_module, sub_name, None)
        if sub is not None:
            for p in sub.parameters():
                p.requires_grad = False
    for p_name in ("hidden_layer_weights", "win_pos_emb", "win_queries", "win_ctx_gate", "stream_mhc_logits"):
        p_obj = getattr(hybrid.arith_module, p_name, None)
        if p_obj is not None:
            p_obj.requires_grad = False""",
        "заморозка новых слоёв и параметров экстрактора в train_phase3_arith",
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    py_compile.compile(path, doraise=True)


if __name__ == "__main__":
    patch_train_phase3_arith()
    print("\nПравки для Фазы 3 успешно применены и прошли проверку синтаксиса (py_compile).")