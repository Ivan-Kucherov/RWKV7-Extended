import os
import shutil
import py_compile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def backup_file(path: str) -> None:
    bak = path + ".bak_pre_lora_p2"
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


def patch_phase2_memory_module() -> None:
    path = os.path.join(ROOT, "src", "phase2_memory_module.py")
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # 1. Разморозка LoRA при --train_arith --use_lora (если не стоит --freeze_lora)
    text = replace_exact(
        text,
        """            # Подхватываем LoRA из ckpt/mem_ckpt если присутствует, но держим полностью замороженной
            lora_src = mem_ckpt if (mem_ckpt is not None and "rwkv_lora" in mem_ckpt) else (ckpt if "rwkv_lora" in ckpt else None)
            if lora_src is not None:
                from src.rwkv_lora import apply_lora_to_rwkv, load_lora_state_dict
                apply_lora_to_rwkv(self.rwkv_model, r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0)
                n_l = load_lora_state_dict(self.rwkv_model, lora_src["rwkv_lora"])
                for p in self.rwkv_model.parameters():
                    p.requires_grad = False
                print(f"  ✓ LoRA ({n_l} тензоров) загружена из чекпоинта и ЗАМОРОЖЕНА")""",
        """            # Подхватываем LoRA из ckpt/mem_ckpt (или инициализируем при --use_lora)
            lora_src = mem_ckpt if (mem_ckpt is not None and "rwkv_lora" in mem_ckpt) else (ckpt if "rwkv_lora" in ckpt else None)
            if lora_src is not None or self.use_lora:
                from src.rwkv_lora import apply_lora_to_rwkv, load_lora_state_dict
                rwkv_tr, rwkv_tot = apply_lora_to_rwkv(self.rwkv_model, r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0)
                n_l = load_lora_state_dict(self.rwkv_model, lora_src["rwkv_lora"]) if lora_src is not None else 0
                if self.use_lora and not self.freeze_lora:
                    for n, p in self.rwkv_model.named_parameters():
                        p.requires_grad = ("lora_A." in n or "lora_B." in n)
                    print(f"  ✓ LoRA ({n_l} тензоров) РАЗМОРОЖЕНА для совместного обучения ({rwkv_tr / 1e6:.2f}M / {rwkv_tot / 1e6:.2f}M, lr={self.lora_lr})")
                else:
                    for p in self.rwkv_model.parameters():
                        p.requires_grad = False
                    print(f"  ✓ LoRA ({n_l} тензоров) загружена из чекпоинта и ЗАМОРОЖЕНА")""",
        "разморозка LoRA в ветке train_arith",
    )

    # 2. Добавление lora_params в optimizer при self.train_arith
    text = replace_exact(
        text,
        """            return torch.optim.AdamW(
                [
                    {"params": arith_matrix, "lr": self.arith_lr, "weight_decay": self.weight_decay},
                    {"params": arith_scalars, "lr": self.arith_lr * 5.0, "weight_decay": 0.0},
                ],
                betas=(0.9, 0.98),
                eps=1e-8,
            )""",
        """            lora_params = [
                p for n, p in self.rwkv_model.named_parameters()
                if p.requires_grad and ("lora_A." in n or "lora_B." in n)
            ]
            opt_groups = [
                {"params": arith_matrix, "lr": self.arith_lr, "weight_decay": self.weight_decay},
                {"params": arith_scalars, "lr": self.arith_lr * 5.0, "weight_decay": 0.0},
            ]
            if lora_params:
                opt_groups.append({"params": lora_params, "lr": self.lora_lr, "weight_decay": 0.01})
            return torch.optim.AdamW(
                opt_groups,
                betas=(0.9, 0.98),
                eps=1e-8,
            )""",
        "добавление lora_params в AdamW при train_arith",
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    py_compile.compile(path, doraise=True)


def patch_model_py() -> None:
    path = os.path.join(ROOT, "model.py")
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    text = replace_exact(
        text,
        """        sym_hook = self.memory_bus.apply_symbolic_step if use_memory else None
        num_chunks = len(token_chunks)

        prev_tail_ids = None
        for c_idx, chunk_idx in enumerate(token_chunks):
            trig_ev = (
                chunk_trigger_events[c_idx]
                if chunk_trigger_events is not None and c_idx < len(chunk_trigger_events)
                else None
            )

            # Если чанк 0 стартует с нулей и в нём нет триггеров/символьного обучения,
            # граф градиентов на этом прогоне не нужен.
            skip_grad_chunk0 = (
                c_idx == 0
                and initial_states is None
                and self.training
                and not symbolic_only
                and not trig_ev
            )
            if skip_grad_chunk0:
                with torch.no_grad():
                    logits_c, states, _, _, layer_hiddens = self.rwkv(
                        idx=chunk_idx,
                        states=states,
                        return_layer_hiddens=True,
                        symbolic_contour=sym_hook,
                    )
            else:
                # Прогон чанка с разбиением по точкам арифметических триггеров.
                # При detach_chunk_boundary=True префикс до первого триггера считается без графа.
                logits_c, states, layer_hiddens, c_arith_pairs, c_arith_losses = self.forward_chunk_with_triggers(
                    chunk_idx=chunk_idx,
                    states=states,
                    sym_hook=sym_hook,
                    trigger_events=trig_ev,
                    rwkv_frozen=detach_chunk_boundary,
                    prev_tail_ids=prev_tail_ids,
                )""",
        """        sym_hook = self.memory_bus.apply_symbolic_step if use_memory else None
        num_chunks = len(token_chunks)
        rwkv_trainable = any(p.requires_grad for p in self.rwkv.parameters())

        prev_tail_ids = None
        for c_idx, chunk_idx in enumerate(token_chunks):
            trig_ev = (
                chunk_trigger_events[c_idx]
                if chunk_trigger_events is not None and c_idx < len(chunk_trigger_events)
                else None
            )

            # Если чанк 0 стартует с нулей и в нём нет триггеров/символьного обучения/обучаемой LoRA,
            # граф градиентов на этом прогоне не нужен.
            skip_grad_chunk0 = (
                c_idx == 0
                and initial_states is None
                and self.training
                and not symbolic_only
                and not trig_ev
                and not rwkv_trainable
            )
            if skip_grad_chunk0:
                with torch.no_grad():
                    logits_c, states, _, _, layer_hiddens = self.rwkv(
                        idx=chunk_idx,
                        states=states,
                        return_layer_hiddens=True,
                        symbolic_contour=sym_hook,
                    )
            else:
                # Прогон чанка с разбиением по точкам арифметических триггеров.
                # При detach_chunk_boundary=True и замороженном RWKV префикс до первого триггера идёт без графа.
                logits_c, states, layer_hiddens, c_arith_pairs, c_arith_losses = self.forward_chunk_with_triggers(
                    chunk_idx=chunk_idx,
                    states=states,
                    sym_hook=sym_hook,
                    trigger_events=trig_ev,
                    rwkv_frozen=(detach_chunk_boundary and not rwkv_trainable),
                    prev_tail_ids=prev_tail_ids,
                )""",
        "сохранение градиента для размороженной LoRA в forward_tbptt",
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    py_compile.compile(path, doraise=True)


if __name__ == "__main__":
    patch_phase2_memory_module()
    patch_model_py()
    print("\nПравки для совместного обучения arith_module + LoRA успешно применены.")