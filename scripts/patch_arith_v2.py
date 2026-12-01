import os
import re
import shutil
import py_compile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def backup_file(path: str) -> None:
    bak = path + ".bak_pre_arith_v2"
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


def patch_model_py() -> None:
    path = os.path.join(ROOT, "model.py")
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    text = replace_exact(
        text,
        """        self.arith_module = ArithmeticStateModule(
            reinjection=arith_reinj,
            n_layer=n_layer,
            n_heads=n_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
            n_probes=n_probes,
            group_size=arith_group_size,
            d_latent=arith_d_latent,
            d_attn=arith_d_attn,
        )
        self.arith_module.arith_probes = DynamicMemoryProbes(
            n_layer=n_layer,
            n_heads=n_heads,
            head_dim=head_dim,
            n_probes=n_probes,
            hidden_size=hidden_size,
        )""",
        """        arith_n_probes = 12
        self.arith_module = ArithmeticStateModule(
            reinjection=arith_reinj,
            n_layer=n_layer,
            n_heads=n_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
            n_probes=arith_n_probes,
            group_size=arith_group_size,
            d_latent=arith_d_latent,
            d_attn=arith_d_attn,
        )
        self.arith_module.arith_probes = DynamicMemoryProbes(
            n_layer=n_layer,
            n_heads=n_heads,
            head_dim=head_dim,
            n_probes=arith_n_probes,
            hidden_size=hidden_size,
        )""",
        "n_probes=12 для arith_module и arith_probes",
    )

    text = replace_exact(
        text,
        """            # Окно последних 24 токенов до pos включительно (из замороженных rwkv.emb)
            win_len = getattr(self.arith_module, "win_len", 24)""",
        """            # Окно последних W=32 токенов до pos включительно (из замороженных rwkv.emb)
            win_len = getattr(self.arith_module, "win_len", 32)""",
        "win_len=32 в forward_chunk_with_triggers",
    )

    text = replace_exact(
        text,
        """            prev_tail_ids = chunk_idx[:, -24:].detach()""",
        """            win_len = getattr(self.arith_module, "win_len", 32) if getattr(self, "arith_module", None) is not None else 32
            prev_tail_ids = chunk_idx[:, -win_len:].detach()""",
        "prev_tail_ids под win_len=32 в forward_tbptt",
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    py_compile.compile(path, doraise=True)


def patch_arith_module_py() -> None:
    path = os.path.join(ROOT, "src", "arith_module.py")
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    text = replace_exact(
        text,
        """UNARY_OP_IDS = (OP_SQRT, OP_LOG, OP_SIGN, OP_ABS)""",
        """UNARY_OP_IDS = (OP_SQRT, OP_LOG, OP_SIGN, OP_ABS)


def sinkhorn_knopp(logits: torch.Tensor, n_iters: int = 15, eps: float = 1e-6) -> torch.Tensor:
    \"\"\"Проекция на многогранник Биркгофа (дважды стохастическая матрица, mHC).\"\"\"
    x = logits.float()
    x = x - x.amax(dim=-1, keepdim=True)
    m = torch.exp(x.clamp(-20.0, 20.0))
    for _ in range(n_iters):
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
    return m""",
        "добавление sinkhorn_knopp",
    )

    text = replace_exact(
        text,
        """        # 3 раздельных вектора пулинга групп слоёв для (op, a, b): +12 параметров
        self.group_pool_weights = nn.Parameter(torch.zeros(3, self.num_groups))
        self.out_norm = nn.LayerNorm(d_latent)""",
        """        # 3 раздельных вектора пулинга групп слоёв для (op, a, b) + slack-строки для Sinkhorn-Knopp
        self.group_pool_weights = nn.Parameter(torch.zeros(3, self.num_groups))
        self.group_pool_slack = nn.Parameter(torch.zeros(max(0, self.num_groups - 3), self.num_groups))
        self.out_norm = nn.LayerNorm(d_latent)""",
        "group_pool_slack в GroupedStateReader.__init__",
    )

    text = replace_exact(
        text,
        """        g_w = F.softmax(self.group_pool_weights.float(), dim=-1).to(dtype=g_latents.dtype)  # [3, G]
        latent = torch.einsum("bgo,kg->bko", g_latents, g_w)  # [B, 3, d_latent]
        return self.out_norm(latent)""",
        """        if self.num_groups > 3:
            full_logits = torch.cat([self.group_pool_weights, self.group_pool_slack], dim=0)
            g_w = sinkhorn_knopp(full_logits, n_iters=15)[:3].to(dtype=g_latents.dtype)
        elif self.num_groups == 3:
            g_w = sinkhorn_knopp(self.group_pool_weights, n_iters=15).to(dtype=g_latents.dtype)
        else:
            g_w = F.softmax(self.group_pool_weights.float(), dim=-1).to(dtype=g_latents.dtype)
        latent = torch.einsum("bgo,kg->bko", g_latents, g_w)  # [B, 3, d_latent]
        return self.out_norm(latent)""",
        "Sinkhorn-Knopp пулинг в GroupedStateReader.forward",
    )

    text = replace_exact(
        text,
        """        out_digits: int = 12,
        gate_layer_idx: int = 18,
        win_len: int = 24,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.num_digits = num_digits
        self.min_exp = min_exp
        self.max_exp = max_exp
        self.num_exps = max_exp - min_exp + 1
        self.out_digits = out_digits
        self.gate_layer_idx = min(gate_layer_idx, n_layer - 1)
        self.win_len = win_len
        self.win_dropout = 0.20""",
        """        out_digits: int = 12,
        gate_layer_idx: int = 18,
        win_len: int = 32,
    ):
        super().__init__()
        self.n_layer = n_layer
        self.num_digits = num_digits
        self.min_exp = min_exp
        self.max_exp = max_exp
        self.num_exps = max_exp - min_exp + 1
        self.out_digits = out_digits
        self.gate_layer_idx = min(gate_layer_idx, n_layer - 1)
        self.win_len = win_len
        self.win_dropout = 0.15""",
        "win_len=32 и win_dropout=0.15 в ArithmeticStateModule.__init__",
    )

    text = replace_exact(
        text,
        """        # Локальное окно последних W=24 эмбеддингов (Cross-Attention с 3 запросами [op, a, b])
        self.win_proj = nn.Linear(hidden_size, d_latent)
        self.win_pos_emb = nn.Parameter(torch.randn(win_len, d_latent) * 0.02)
        self.win_queries = nn.Parameter(torch.randn(3, d_latent) * 0.02)
        self.win_attn = nn.MultiheadAttention(d_latent, num_heads=4, batch_first=True)
        self.win_norm = nn.LayerNorm(d_latent)""",
        """        # 3x3 mHC-миксер потоков (op, a, b): старт близок к I_3
        self.stream_mhc_logits = nn.Parameter(torch.eye(3) * 4.0)

        # Локальное окно последних W=32 эмбеддингов с контекстуализацией (Conv1d + Self-Attn)
        self.win_proj = nn.Linear(hidden_size, d_latent)
        self.win_pos_emb = nn.Parameter(torch.randn(win_len, d_latent) * 0.02)
        self.win_conv = nn.Conv1d(d_latent, d_latent, kernel_size=3, padding=1)
        self.win_self_attn = nn.MultiheadAttention(d_latent, num_heads=4, batch_first=True)
        self.win_self_norm = nn.LayerNorm(d_latent)
        self.win_ctx_gate = nn.Parameter(torch.tensor(0.0))
        self.win_queries = nn.Parameter(torch.randn(3, d_latent) * 0.02)
        self.win_attn = nn.MultiheadAttention(d_latent, num_heads=4, batch_first=True)
        self.win_norm = nn.LayerNorm(d_latent)""",
        "stream_mhc_logits и контекстуализация окна в ArithmeticStateModule.__init__",
    )

    text = replace_exact(
        text,
        """        self.head_a = OperandHead(d_latent * 2, num_digits=num_digits, min_exp=min_exp, max_exp=max_exp)
        self.head_b = OperandHead(d_latent * 2, num_digits=num_digits, min_exp=min_exp, max_exp=max_exp)""",
        """        # Residual-каскад (op, b) -> a с нулевой инициализацией выхода
        b_cond_dim = d_latent * 2 + 2 + self.num_exps
        self.b_to_a_proj = nn.Sequential(
            nn.Linear(b_cond_dim, d_latent),
            nn.SiLU(),
            nn.Linear(d_latent, d_latent * 2),
        )
        nn.init.zeros_(self.b_to_a_proj[-1].weight)
        nn.init.zeros_(self.b_to_a_proj[-1].bias)

        self.head_a = OperandHead(d_latent * 2, num_digits=num_digits, min_exp=min_exp, max_exp=max_exp)
        self.head_b = OperandHead(d_latent * 2, num_digits=num_digits, min_exp=min_exp, max_exp=max_exp)""",
        "b_to_a_proj в ArithmeticStateModule.__init__",
    )

    text = replace_exact(
        text,
        """        latent_3 = self.state_reader(r_in)  # [B, 3, d_latent] для (op, a, b)

        if layer_hiddens_stack is not None:
            hw = F.softmax(self.hidden_layer_weights.float(), dim=-1).to(dtype=target_dtype)  # [3, L]
            h_pooled_3 = torch.einsum("bld,kl->bkd", layer_hiddens_stack.to(dtype=target_dtype), hw)
            h_ctx_3 = self.hiddens_proj(h_pooled_3)  # [B, 3, d_latent*2]
        else:
            h_ctx_3 = torch.zeros((B_sz, 3, latent_3.shape[-1] * 2), device=latent_3.device, dtype=target_dtype)

        use_win = recent_embeds is not None and recent_embeds.shape[1] > 0
        if use_win and self.training and random.random() < self.win_dropout:
            use_win = False
        if use_win:
            w_len = min(recent_embeds.shape[1], self.win_len)
            kv = self.win_proj(recent_embeds[:, -w_len:, :].to(dtype=target_dtype))
            kv = kv + self.win_pos_emb[-w_len:].unsqueeze(0).to(dtype=target_dtype)
            q_win = self.win_queries.unsqueeze(0).expand(B_sz, -1, -1).to(dtype=target_dtype)
            win_ctx_3, _ = self.win_attn(q_win, kv, kv, need_weights=False)
            win_ctx_3 = self.win_norm(win_ctx_3)  # [B, 3, d_latent]
        else:
            win_ctx_3 = torch.zeros((B_sz, 3, latent_3.shape[-1]), device=latent_3.device, dtype=target_dtype)

        joint_3 = torch.cat([latent_3, h_ctx_3, win_ctx_3], dim=-1)  # [B, 3, d_latent*4]
        op_logits = self.op_head(self.mlp_op(joint_3[:, 0]))
        op_probs = F.softmax(op_logits.float(), dim=-1)
        op_st = (F.one_hot(op_probs.argmax(dim=-1), NUM_OPS).float() - op_probs.detach() + op_probs).double()

        op_cond = op_probs.to(dtype=target_dtype)
        out_a = self.head_a(self.mlp_a(torch.cat([joint_3[:, 1], op_cond], dim=-1)))
        out_b = self.head_b(self.mlp_b(torch.cat([joint_3[:, 2], op_cond], dim=-1)))""",
        """        latent_3 = self.state_reader(r_in)  # [B, 3, d_latent] для (op, a, b)
        mhc_w = sinkhorn_knopp(self.stream_mhc_logits, n_iters=15).to(dtype=target_dtype)
        latent_3 = torch.einsum("ij,bjd->bid", mhc_w, latent_3)

        if layer_hiddens_stack is not None:
            hw = F.softmax(self.hidden_layer_weights.float(), dim=-1).to(dtype=target_dtype)  # [3, L]
            h_pooled_3 = torch.einsum("bld,kl->bkd", layer_hiddens_stack.to(dtype=target_dtype), hw)
            h_ctx_3 = self.hiddens_proj(h_pooled_3)  # [B, 3, d_latent*2]
        else:
            h_ctx_3 = torch.zeros((B_sz, 3, latent_3.shape[-1] * 2), device=latent_3.device, dtype=target_dtype)

        if recent_embeds is not None and recent_embeds.shape[1] > 0:
            w_len = min(recent_embeds.shape[1], self.win_len)
            kv = self.win_proj(recent_embeds[:, -w_len:, :].to(dtype=target_dtype))
            kv = kv + self.win_pos_emb[-w_len:].unsqueeze(0).to(dtype=target_dtype)
            kv_c = kv + F.silu(self.win_conv(kv.transpose(1, 2)).transpose(1, 2))
            kv_sa, _ = self.win_self_attn(kv_c, kv_c, kv_c, need_weights=False)
            ctx_g = torch.tanh(self.win_ctx_gate.float()).to(dtype=target_dtype)
            kv = kv + ctx_g * (self.win_self_norm(kv_c + kv_sa) - kv)

            q_win = self.win_queries.unsqueeze(0).expand(B_sz, -1, -1).to(dtype=target_dtype)
            win_ctx_3, _ = self.win_attn(q_win, kv, kv, need_weights=False)
            win_ctx_3 = self.win_norm(win_ctx_3)  # [B, 3, d_latent]
            if self.training and self.win_dropout > 0.0:
                keep_mask = (torch.rand(B_sz, 1, 1, device=win_ctx_3.device) >= self.win_dropout).to(dtype=target_dtype)
                win_ctx_3 = win_ctx_3 * keep_mask
        else:
            win_ctx_3 = torch.zeros((B_sz, 3, latent_3.shape[-1]), device=latent_3.device, dtype=target_dtype)

        joint_3 = torch.cat([latent_3, h_ctx_3, win_ctx_3], dim=-1)  # [B, 3, d_latent*4]
        op_logits = self.op_head(self.mlp_op(joint_3[:, 0]))
        op_probs = F.softmax(op_logits.float(), dim=-1)
        op_st = (F.one_hot(op_probs.argmax(dim=-1), NUM_OPS).float() - op_probs.detach() + op_probs).double()

        op_cond = op_probs.to(dtype=target_dtype)
        feat_b = self.mlp_b(torch.cat([joint_3[:, 2], op_cond], dim=-1))
        out_b = self.head_b(feat_b)

        b_sign_p = F.softmax(out_b["sign_logits"].float(), dim=-1).to(dtype=target_dtype)
        b_exp_p = F.softmax(out_b["exp_logits"].float(), dim=-1).to(dtype=target_dtype)
        bin_prob = (op_probs[:, :OP_SQRT].sum(dim=-1) + op_probs[:, OP_MOD]).unsqueeze(-1).to(dtype=target_dtype)
        feat_a = self.mlp_a(torch.cat([joint_3[:, 1], op_cond], dim=-1))
        feat_a = feat_a + bin_prob * self.b_to_a_proj(torch.cat([feat_b, b_sign_p, b_exp_p], dim=-1))
        out_a = self.head_a(feat_a)""",
        "mHC-миксер, контекстное окно, поэлементный dropout и каскад (op,b)->a в forward",
    )

    text = replace_exact(
        text,
        """            active = valid_op & (target_op != OP_NOP)
            if active.any():
                total = total + 0.5 * self._operand_loss(extracted["a"], target_a[active].to(device), active)

            is_binary = active & ((target_op < OP_SQRT) | (target_op == OP_MOD))
            if is_binary.any():
                total = total + 0.5 * self._operand_loss(extracted["b"], target_b[is_binary].to(device), is_binary)""",
        """            active = valid_op & (target_op != OP_NOP)
            if active.any():
                total = total + 0.65 * self._operand_loss(extracted["a"], target_a[active].to(device), active)

            is_binary = active & ((target_op < OP_SQRT) | (target_op == OP_MOD))
            if is_binary.any():
                total = total + 0.45 * self._operand_loss(extracted["b"], target_b[is_binary].to(device), is_binary)""",
        "баланс весов лосса 0.65*a / 0.45*b в compute_loss",
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    py_compile.compile(path, doraise=True)


def patch_phase2_memory_module_py() -> None:
    path = os.path.join(ROOT, "src", "phase2_memory_module.py")
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # 1. Безопасная инициализация arith_probes (12) из memory_probes (8) при отсутствии в чекпоинте
    old_probe_init = "self.hybrid.arith_module.arith_probes.load_state_dict(self.hybrid.memory_probes.state_dict())"
    new_probe_init = "self._load_arith_state_compat(self.hybrid.arith_module.arith_probes, self.hybrid.memory_probes.state_dict())"
    if old_probe_init in text:
        text = replace_exact(text, old_probe_init, new_probe_init, "совместимая инициализация arith_probes из memory_probes")
    elif new_probe_init in text:
        print("  [Skip] Уже применено: совместимая инициализация arith_probes")

    # 2. Замена метода _load_arith_state_compat целиком с расширением 8->12 зондов и 24->32 win_pos_emb
    new_compat_method = '''    def _load_arith_state_compat(self, arith_mod, sd: dict):
        cur_sd = arith_mod.state_dict()
        fixed_sd = {}
        expanded = []
        skipped = []
        for k, v in sd.items():
            if k not in cur_sd:
                continue
            cur = cur_sd[k]
            if cur.shape == v.shape:
                fixed_sd[k] = v
                continue

            # 1) Расширение win_pos_emb [24, D] -> [32, D] (старые 24 в хвосте, новые 8 = нули)
            if k == "win_pos_emb" and v.ndim == 2 and cur.shape[1] == v.shape[1] and cur.shape[0] > v.shape[0]:
                padded = torch.zeros_like(cur)
                padded[-v.shape[0] :] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            # 2) Расширение arith_probes.p_base [L, 8, H, D] -> [L, 12, H, D]
            # Старые 8 сохраняем; новые 4 оставляем со штатной малой инициализацией (0.02),
            # чтобы при нулевых новых столбцах head_proj не возникло седловой точки 0*0
            if k.endswith("p_base") and v.ndim == 4 and cur.shape[0] == v.shape[0] and cur.shape[2:] == v.shape[2:] and cur.shape[1] > v.shape[1]:
                padded = cur.clone()
                padded[:, : v.shape[1]] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            # 3) Расширение arith_probes.layer_scales [L, 1, 8, 1, D] -> [L, 1, 12, 1, D]
            if k.endswith("layer_scales") and v.ndim == 5 and cur.shape[:2] == v.shape[:2] and cur.shape[3:] == v.shape[3:] and cur.shape[2] > v.shape[2]:
                padded = cur.clone()
                padded[:, :, : v.shape[2]] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            # 4) Расширение arith_probes.delta_proj.weight [512, 256] -> [768, 256] (новые строки = нули)
            if k.endswith("delta_proj.weight") and v.ndim == 2 and cur.shape[1] == v.shape[1] and cur.shape[0] > v.shape[0]:
                padded = torch.zeros_like(cur)
                padded[: v.shape[0]] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            # 5) Расширение arith_probes.delta_proj.bias [512] -> [768] (новые элементы = нули)
            if k.endswith("delta_proj.bias") and v.ndim == 1 and cur.shape[0] > v.shape[0]:
                padded = torch.zeros_like(cur)
                padded[: v.shape[0]] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            # 6) Расширение state_reader.head_proj.weight [64, 512] -> [64, 768] (новые столбцы = нули)
            # Гарантирует 100% совпадение выхода со старым 8-зондовым чекпоинтом на шаге 0
            if k.endswith("head_proj.weight") and v.ndim == 2 and cur.shape[0] == v.shape[0] and cur.shape[1] > v.shape[1]:
                padded = torch.zeros_like(cur)
                padded[:, : v.shape[1]] = v.to(dtype=padded.dtype)
                fixed_sd[k] = padded
                expanded.append(f"{k}: {tuple(v.shape)}->{tuple(cur.shape)}")
                continue

            skipped.append(k)

        arith_mod.load_state_dict(fixed_sd, strict=False)
        if expanded:
            print(f"  • _load_arith_state_compat: расширены слои ({len(expanded)}): {', '.join(expanded)}")
        if skipped:
            print(f"  • _load_arith_state_compat: пропущены {len(skipped)} слоёв с новой формой")

'''
    pattern = re.compile(
        r"    def _load_arith_state_compat\(self,\s*arith_mod,\s*sd:\s*dict\):.*?(?=\n    def training_step\()",
        flags=re.DOTALL,
    )
    if not pattern.search(text):
        raise RuntimeError("Не найден метод _load_arith_state_compat перед training_step в src/phase2_memory_module.py")
    text = pattern.sub(new_compat_method.rstrip("\n") + "\n", text, count=1)
    print("  [OK] обновлён _load_arith_state_compat (поддержка n_probes 8->12 и win_pos_emb 24->32)")

    # 3. Исключение новых скаляров/mHC-матриц из weight_decay
    old_wd = 'if name.endswith("reinjection.alpha") or p.ndim < 2:'
    new_wd = 'if name.endswith(("reinjection.alpha", "stream_mhc_logits", "group_pool_slack", "win_ctx_gate")) or p.ndim < 2:'
    if old_wd in text:
        text = replace_exact(text, old_wd, new_wd, "weight_decay=0.0 для stream_mhc_logits / group_pool_slack / win_ctx_gate")
    elif new_wd in text:
        print("  [Skip] Уже применено: weight_decay=0.0 для mHC-параметров")

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    py_compile.compile(path, doraise=True)


if __name__ == "__main__":
    patch_model_py()
    patch_arith_module_py()
    patch_phase2_memory_module_py()
    print("\nВсе правки успешно применены и прошли проверку синтаксиса (py_compile).")