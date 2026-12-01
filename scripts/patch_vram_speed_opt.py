import os
import re
import shutil
import py_compile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def backup_file(path: str) -> None:
    bak = path + ".bak_pre_vram_opt"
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


def patch_train_phase2_memory() -> None:
    path = os.path.join(ROOT, "train_phase2_memory.py")
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    text = replace_exact(
        text,
        'os.environ["HF_HOME"] = "G:/hf_cache"',
        'os.environ["HF_HOME"] = "G:/hf_cache"\nos.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")',
        "PYTORCH_CUDA_ALLOC_CONF",
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    py_compile.compile(path, doraise=True)


def patch_symbolic_contour() -> None:
    path = os.path.join(ROOT, "src", "memory", "symbolic_contour.py")
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    text = replace_exact(
        text,
        "        grad_active = self.training and torch.is_grad_enabled()",
        "        grad_active = self.training and torch.is_grad_enabled() and self.write_proj.weight.requires_grad",
        "отключение автограда у замороженного Engram",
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

    # 1. ckpt_stride в RWKV7aLM.__init__
    text = replace_exact(
        text,
        """        self.gradient_checkpointing = True
        self.use_cuda_graph = True""",
        """        self.gradient_checkpointing = True
        self.ckpt_stride = 1
        self.use_cuda_graph = True""",
        "ckpt_stride в RWKV7aLM.__init__",
    )

    # 2. compute_logits в RWKV7aLM.forward и _forward_eager
    text = replace_exact(
        text,
        """    def forward(
        self,
        idx: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        states: Optional[List[Dict[str, Any]]] = None,
        targets: Optional[torch.Tensor] = None,
        return_layer_hiddens: bool = True,
        symbolic_contour: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]], Optional[torch.Tensor], torch.Tensor, List[torch.Tensor]]:""",
        """    def forward(
        self,
        idx: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        states: Optional[List[Dict[str, Any]]] = None,
        targets: Optional[torch.Tensor] = None,
        return_layer_hiddens: bool = True,
        symbolic_contour: Optional[Any] = None,
        compute_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], List[Dict[str, Any]], Optional[torch.Tensor], torch.Tensor, List[torch.Tensor]]:""",
        "compute_logits в RWKV7aLM.forward",
    )

    text = replace_exact(
        text,
        "        return self._forward_eager(idx, inputs_embeds, states, targets, return_layer_hiddens, symbolic_contour)",
        "        return self._forward_eager(idx, inputs_embeds, states, targets, return_layer_hiddens, symbolic_contour, compute_logits=compute_logits)",
        "проброс compute_logits в _forward_eager",
    )

    text = replace_exact(
        text,
        """    def _forward_eager(
        self,
        idx: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        states: Optional[List[Dict[str, Any]]] = None,
        targets: Optional[torch.Tensor] = None,
        return_layer_hiddens: bool = True,
        symbolic_contour: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]], Optional[torch.Tensor], torch.Tensor, List[torch.Tensor]]:""",
        """    def _forward_eager(
        self,
        idx: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        states: Optional[List[Dict[str, Any]]] = None,
        targets: Optional[torch.Tensor] = None,
        return_layer_hiddens: bool = True,
        symbolic_contour: Optional[Any] = None,
        compute_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], List[Dict[str, Any]], Optional[torch.Tensor], torch.Tensor, List[torch.Tensor]]:""",
        "сигнатура _forward_eager с compute_logits",
    )

    text = replace_exact(
        text,
        """        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        for i, block in enumerate(self.blocks):
            st_i = states[i]
            if use_ckpt:""",
        """        ckpt_stride = max(1, int(getattr(self, "ckpt_stride", 1)))
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        for i, block in enumerate(self.blocks):
            st_i = states[i]
            if use_ckpt and (i % ckpt_stride == 0):""",
        "селективный ckpt_stride в _forward_eager",
    )

    text = replace_exact(
        text,
        """        x_out = self.ln_out(x)
        logits = self.head(x_out)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, next_states, loss, x_out, layer_hiddens""",
        """        x_out = self.ln_out(x)
        logits = self.head(x_out) if (compute_logits or targets is not None) else None

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, next_states, loss, x_out, layer_hiddens""",
        "пропуск self.head при compute_logits=False",
    )

    # 3. Обход lm_head в K2HorizonKnowledgeBank.forward (если ещё не применён)
    if "self.hf_model.model(" not in text:
        text = replace_exact(
            text,
            """            outputs = self.hf_model(
                inputs_embeds=inputs_device,
                position_ids=pos_device,
                output_hidden_states=True,
                return_dict=True
            )
            # Извлекаем состояния выбранных слоев (0..28) и возвращаем на устройство запроса
            hidden_states = outputs.hidden_states
            selected_states = [hidden_states[l + 1].to(device=orig_device, dtype=inputs_embeds.dtype) for l in self.selected_layers]
            # Конкатенируем по оси токенов: [B, 4 * K = 32, 1536]
            o_bank = torch.cat(selected_states, dim=1)
            logits = outputs.logits.to(device=orig_device, dtype=inputs_embeds.dtype)
            return o_bank, logits""",
            """            if hasattr(self.hf_model, "model"):
                outputs = self.hf_model.model(
                    inputs_embeds=inputs_device,
                    position_ids=pos_device,
                    output_hidden_states=True,
                    return_dict=True,
                )
                hidden_states = outputs.hidden_states
                selected_states = [
                    hidden_states[l + 1].to(device=orig_device, dtype=inputs_embeds.dtype)
                    for l in self.selected_layers
                ]
                o_bank = torch.cat(selected_states, dim=1)
                return o_bank, None

            outputs = self.hf_model(
                inputs_embeds=inputs_device,
                position_ids=pos_device,
                output_hidden_states=True,
                return_dict=True
            )
            # Извлекаем состояния выбранных слоев (0..28) и возвращаем на устройство запроса
            hidden_states = outputs.hidden_states
            selected_states = [hidden_states[l + 1].to(device=orig_device, dtype=inputs_embeds.dtype) for l in self.selected_layers]
            # Конкатенируем по оси токенов: [B, 4 * K = 32, 1536]
            o_bank = torch.cat(selected_states, dim=1)
            logits = outputs.logits.to(device=orig_device, dtype=inputs_embeds.dtype)
            return o_bank, logits""",
            "обход lm_head в K2HorizonKnowledgeBank.forward",
        )
    else:
        print("  [Skip] Уже применено: обход lm_head в K2HorizonKnowledgeBank.forward")

    # 4. Поддержка return_x_out и compute_logits в forward_chunk_with_triggers
    text = replace_exact(
        text,
        """    def forward_chunk_with_triggers(
            self,
            chunk_idx: torch.Tensor,
            states: List[Dict[str, Any]],
            sym_hook: Optional[Any],
            trigger_events: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
            rwkv_frozen: bool = False,
            prev_tail_ids: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, List[Dict[str, Any]], List[torch.Tensor], List[Tuple[List[torch.Tensor], List[torch.Tensor]]], List[torch.Tensor]]:
        \"\"\"
        Разбивает чанк [B, C] по позициям триггеров ('=', ')', ' ') из trigger_events.
        В каждой такой позиции запускает state_gate и при срабатывании обновляет S_l.
        \"\"\"
        C = chunk_idx.shape[1]
        if not trigger_events or not self.enable_arith_module:
            logits_c, states, _, _, layer_hiddens = self.rwkv(
                idx=chunk_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook
            )
            return logits_c, states, layer_hiddens, [], []

        split_points = sorted(p for p in trigger_events.keys() if 0 <= p < C)
        if not split_points:
            logits_c, states, _, _, layer_hiddens = self.rwkv(
                idx=chunk_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook
            )
            return logits_c, states, layer_hiddens, [], []

        logits_parts = []
        arith_deltas = []
        arith_losses = []
        last_hiddens = []
        start = 0

        for pos in split_points:
            sub_idx = chunk_idx[:, start : pos + 1]
            no_grad_sub = rwkv_frozen and (not states[0]['att']['att'].requires_grad)
            if no_grad_sub:
                with torch.no_grad():
                    logits_sub, states, _, _, last_hiddens = self.rwkv(
                        idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook
                    )
            else:
                logits_sub, states, _, _, last_hiddens = self.rwkv(
                    idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook
                )
            logits_parts.append(logits_sub)

            # Окно последних W=32 токенов до pos включительно (из замороженных rwkv.emb)
            win_len = getattr(self.arith_module, "win_len", 32)
            with torch.no_grad():
                if pos + 1 >= win_len:
                    win_ids = chunk_idx[:, pos + 1 - win_len : pos + 1]
                elif prev_tail_ids is not None:
                    need_prev = win_len - (pos + 1)
                    win_ids = torch.cat([prev_tail_ids[:, -need_prev:], chunk_idx[:, : pos + 1]], dim=1)
                else:
                    win_ids = chunk_idx[:, : pos + 1]
                recent_embeds = self.rwkv.emb(win_ids).detach()

            pre_s_list = [s['att']['att'].detach() for s in states]
            states, d_list, l_arith = self.apply_arithmetic_step(
                states, last_hiddens, step_targets=trigger_events[pos], recent_embeds=recent_embeds
            )
            arith_deltas.append((d_list, pre_s_list))
            if l_arith is not None:
                arith_losses.append(l_arith)
            start = pos + 1

        if start < C:
            sub_idx = chunk_idx[:, start:C]
            logits_sub, states, _, _, last_hiddens = self.rwkv(
                idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook
            )
            logits_parts.append(logits_sub)

        return torch.cat(logits_parts, dim=1), states, last_hiddens, arith_deltas, arith_losses""",
        """    def forward_chunk_with_triggers(
            self,
            chunk_idx: torch.Tensor,
            states: List[Dict[str, Any]],
            sym_hook: Optional[Any],
            trigger_events: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
            rwkv_frozen: bool = False,
            prev_tail_ids: Optional[torch.Tensor] = None,
            return_x_out: bool = False,
            compute_logits: bool = True,
        ):
        \"\"\"
        Разбивает чанк [B, C] по позициям триггеров из trigger_events.
        В каждой такой позиции запускает state_gate и при срабатывании обновляет S_l.
        \"\"\"
        C = chunk_idx.shape[1]
        if not trigger_events or not self.enable_arith_module:
            logits_c, states, _, x_out_c, layer_hiddens = self.rwkv(
                idx=chunk_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook,
                compute_logits=compute_logits,
            )
            if return_x_out:
                return logits_c, x_out_c, states, layer_hiddens, [], []
            return logits_c, states, layer_hiddens, [], []

        split_points = sorted(p for p in trigger_events.keys() if 0 <= p < C)
        if not split_points:
            logits_c, states, _, x_out_c, layer_hiddens = self.rwkv(
                idx=chunk_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook,
                compute_logits=compute_logits,
            )
            if return_x_out:
                return logits_c, x_out_c, states, layer_hiddens, [], []
            return logits_c, states, layer_hiddens, [], []

        logits_parts = []
        x_out_parts = []
        arith_deltas = []
        arith_losses = []
        last_hiddens = []
        start = 0

        for pos in split_points:
            sub_idx = chunk_idx[:, start : pos + 1]
            no_grad_sub = rwkv_frozen and (not states[0]['att']['att'].requires_grad)
            if no_grad_sub:
                with torch.no_grad():
                    logits_sub, states, _, x_out_sub, last_hiddens = self.rwkv(
                        idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook,
                        compute_logits=compute_logits,
                    )
            else:
                logits_sub, states, _, x_out_sub, last_hiddens = self.rwkv(
                    idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook,
                    compute_logits=compute_logits,
                )
            if compute_logits:
                logits_parts.append(logits_sub)
            if return_x_out:
                x_out_parts.append(x_out_sub)

            # Окно последних W=32 токенов до pos включительно (из замороженных rwkv.emb)
            win_len = getattr(self.arith_module, "win_len", 32)
            with torch.no_grad():
                if pos + 1 >= win_len:
                    win_ids = chunk_idx[:, pos + 1 - win_len : pos + 1]
                elif prev_tail_ids is not None:
                    need_prev = win_len - (pos + 1)
                    win_ids = torch.cat([prev_tail_ids[:, -need_prev:], chunk_idx[:, : pos + 1]], dim=1)
                else:
                    win_ids = chunk_idx[:, : pos + 1]
                recent_embeds = self.rwkv.emb(win_ids).detach()

            pre_s_list = [s['att']['att'].detach() for s in states]
            states, d_list, l_arith = self.apply_arithmetic_step(
                states, last_hiddens, step_targets=trigger_events[pos], recent_embeds=recent_embeds
            )
            arith_deltas.append((d_list, pre_s_list))
            if l_arith is not None:
                arith_losses.append(l_arith)
            start = pos + 1

        if start < C:
            sub_idx = chunk_idx[:, start:C]
            logits_sub, states, _, x_out_sub, last_hiddens = self.rwkv(
                idx=sub_idx, states=states, return_layer_hiddens=True, symbolic_contour=sym_hook,
                compute_logits=compute_logits,
            )
            if compute_logits:
                logits_parts.append(logits_sub)
            if return_x_out:
                x_out_parts.append(x_out_sub)

        cat_logits = torch.cat(logits_parts, dim=1) if compute_logits else None
        if return_x_out:
            cat_x = torch.cat(x_out_parts, dim=1)
            return cat_logits, cat_x, states, last_hiddens, arith_deltas, arith_losses
        return cat_logits, states, last_hiddens, arith_deltas, arith_losses""",
        "return_x_out и compute_logits в forward_chunk_with_triggers",
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    py_compile.compile(path, doraise=True)


def patch_phase2_memory_module() -> None:
    path = os.path.join(ROOT, "src", "phase2_memory_module.py")
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # 1. ckpt_stride = 2 в режиме train_arith
    text = replace_exact(
        text,
        "            self.rwkv_model.gradient_checkpointing = True\n            # Держим arith_module строго в float32",
        "            self.rwkv_model.gradient_checkpointing = True\n            self.rwkv_model.ckpt_stride = 2\n            # Держим arith_module строго в float32",
        "ckpt_stride=2 при train_arith",
    )

    # 2. Замена training_step на почанковый backward + head только на valid_mask + сниженная синхронизация
    new_training_step = '''    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        token_chunks = [c.to(self.device) for c in batch["token_chunks"]]
        target_chunks = [c.to(self.device) for c in batch["target_chunks"]]
        chunk_trigger_events = batch.get("chunk_trigger_events")
        if chunk_trigger_events is not None:
            chunk_trigger_events = [
                {
                    pos: {k: v.to(self.device) for k, v in ev_dict.items()}
                    for pos, ev_dict in c_map.items()
                }
                for c_map in chunk_trigger_events
            ]

        accum = max(1, int(getattr(self.trainer, "accumulate_grad_batches", 1)))
        is_accum_end = ((batch_idx + 1) % accum == 0)
        diag_step = self.global_step + 1
        need_full_logits = is_accum_end and (diag_step % self.log_window_steps == 0 or self.global_step == 0)

        # Быстрый почанковый backward для train_arith (освобождает 3/4 графов VRAM на лету)
        if self.train_arith and ("teacher_probs" not in batch):
            B = token_chunks[0].shape[0]
            num_chunks = len(token_chunks)
            use_memory = self.hybrid.memory_bus is not None

            if "reset_mask" in batch:
                reset_mask = batch["reset_mask"]
                if isinstance(reset_mask, torch.Tensor):
                    reset_mask = [bool(x) for x in reset_mask.tolist()]
                if use_memory:
                    self.hybrid.memory_bus.reset_slots(reset_mask)
                if self._carry_states is not None:
                    if all(reset_mask):
                        self._carry_states = None
                    elif any(reset_mask):
                        for l in range(len(self._carry_states)):
                            for b, do_reset in enumerate(reset_mask):
                                if do_reset:
                                    self._carry_states[l]["att"]["shift"][b].zero_()
                                    self._carry_states[l]["att"]["att"][b].zero_()
                                    self._carry_states[l]["ffn"]["shift"][b].zero_()
                states = self._carry_states if self._carry_states is not None else self.hybrid.rwkv.get_initial_states(B, self.device)
            else:
                if use_memory:
                    self.hybrid.memory_bus.reset_session()
                states = self.hybrid.rwkv.get_initial_states(B, self.device)

            n_valid_ce_chunks = max(1, sum(1 for tc in target_chunks if (tc != -100).any().item()))
            n_pos_total = 0
            n_neg_total = 0
            if chunk_trigger_events is not None:
                for c_idx_cnt in range(num_chunks):
                    c_map = chunk_trigger_events[c_idx_cnt] if c_idx_cnt < len(chunk_trigger_events) else None
                    if not c_map:
                        continue
                    c_len_cnt = token_chunks[c_idx_cnt].shape[1]
                    for pos_cnt in sorted(p for p in c_map.keys() if 0 <= p < c_len_cnt):
                        if bool((c_map[pos_cnt]["gate"] > 0.5).any().item()):
                            n_pos_total += 1
                        else:
                            n_neg_total += 1

            rwkv_trainable = any(p.requires_grad for p in self.hybrid.rwkv.parameters())
            sym_hook = self.hybrid.memory_bus.apply_symbolic_step if use_memory else None
            win_len = getattr(self.hybrid.arith_module, "win_len", 32)
            prev_tail_ids = None

            ce_losses_det: List[torch.Tensor] = []
            norm_losses_det: List[torch.Tensor] = []
            pos_losses_det: List[torch.Tensor] = []
            neg_losses_det: List[torch.Tensor] = []
            total_loss_val = 0.0
            last_logits_for_diag = None
            last_x_for_diag = None
            diag_logits_chunks: List[torch.Tensor] = []
            loss_last_for_pl = None

            for c_idx, chunk_idx in enumerate(token_chunks):
                tgt_c = target_chunks[c_idx]
                trig_ev = (
                    chunk_trigger_events[c_idx]
                    if chunk_trigger_events is not None and c_idx < len(chunk_trigger_events)
                    else None
                )
                skip_grad_chunk0 = (
                    c_idx == 0
                    and ("reset_mask" not in batch or self._carry_states is None)
                    and self.training
                    and not self.symbolic_only
                    and not trig_ev
                    and not rwkv_trainable
                )
                if skip_grad_chunk0:
                    with torch.no_grad():
                        logits_c, states, _, x_out_c, layer_hiddens = self.hybrid.rwkv(
                            idx=chunk_idx,
                            states=states,
                            return_layer_hiddens=True,
                            symbolic_contour=sym_hook,
                            compute_logits=need_full_logits,
                        )
                    c_arith_pairs = []
                    c_arith_losses = []
                else:
                    logits_c, x_out_c, states, layer_hiddens, c_arith_pairs, c_arith_losses = self.hybrid.forward_chunk_with_triggers(
                        chunk_idx=chunk_idx,
                        states=states,
                        sym_hook=sym_hook,
                        trigger_events=trig_ev,
                        rwkv_frozen=(not rwkv_trainable),
                        prev_tail_ids=prev_tail_ids,
                        return_x_out=True,
                        compute_logits=need_full_logits,
                    )

                prev_tail_ids = chunk_idx[:, -win_len:].detach()
                if need_full_logits and logits_c is not None:
                    diag_logits_chunks.append(logits_c.detach())

                loss_c = None
                valid_mask = tgt_c != -100
                if valid_mask.any():
                    if need_full_logits and logits_c is not None:
                        ce_c = F.cross_entropy(
                            logits_c.reshape(-1, logits_c.size(-1)), tgt_c.reshape(-1), ignore_index=-100
                        )
                    else:
                        valid_logits = self.hybrid.rwkv.head(x_out_c[valid_mask])
                        ce_c = F.cross_entropy(valid_logits.float(), tgt_c[valid_mask])
                    ce_losses_det.append(ce_c.detach())
                    loss_c = ce_c / n_valid_ce_chunks

                if c_arith_pairs:
                    denom_norm = max(1, (n_pos_total + n_neg_total) * self.hybrid.n_layer)
                    for d_l, s_l in c_arith_pairs:
                        for delta_s, s in zip(d_l, s_l):
                            nl = torch.sum(delta_s.pow(2)) / (torch.sum(s.pow(2)) + 1e-6)
                            norm_losses_det.append(nl.detach())
                            term_n = (self.beta_norm / denom_norm) * nl
                            loss_c = term_n if loss_c is None else (loss_c + term_n)

                if c_arith_losses and trig_ev is not None:
                    sorted_pos = sorted(p for p in trig_ev.keys() if 0 <= p < chunk_idx.shape[1])
                    for l_step, pos_ev in zip(c_arith_losses, sorted_pos):
                        l_f32 = l_step.float()
                        if not torch.isfinite(l_f32):
                            continue
                        has_pos = bool((trig_ev[pos_ev]["gate"] > 0.5).any().item())
                        if has_pos:
                            pos_losses_det.append(l_f32.detach())
                            w_a = self.beta_arith / max(1, n_pos_total)
                        else:
                            neg_losses_det.append(l_f32.detach())
                            w_a = self.beta_arith * 0.25 / max(1, n_neg_total)
                        term_a = w_a * l_f32
                        loss_c = term_a if loss_c is None else (loss_c + term_a)

                if c_idx < num_chunks - 1:
                    last_entropy = 0.0
                    if use_memory:
                        with torch.no_grad():
                            last_tok_logits = (
                                logits_c[:, -1, :]
                                if (logits_c is not None)
                                else self.hybrid.rwkv.head(x_out_c[:, -1, :].detach())
                            )
                            probs = F.softmax(last_tok_logits.float(), dim=-1)
                            last_entropy = float(-(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1).mean().item())
                    with torch.no_grad():
                        states, _ = self.hybrid.forward_chunk_knowledge(
                            states,
                            layer_hiddens,
                            modality_dropout=0.0,
                            disable_knowledge_bank=False,
                            shuffle_bank=False,
                            last_entropy=last_entropy,
                            disable_memory_bus=False,
                        )
                        states = [
                            {
                                "att": {"shift": s["att"]["shift"].detach(), "att": s["att"]["att"].detach()},
                                "ffn": {"shift": s["ffn"]["shift"].detach()},
                            }
                            for s in states
                        ]
                else:
                    if "reset_mask" in batch:
                        self._carry_states = [
                            {
                                "att": {"shift": s["att"]["shift"].detach(), "att": s["att"]["att"].detach()},
                                "ffn": {"shift": s["ffn"]["shift"].detach()},
                            }
                            for s in states
                        ]
                    if use_memory:
                        self.hybrid.memory_bus.semantic.fifo.detach_session()
                        self.hybrid.memory_bus.symbolic.engram.detach_session()
                    if need_full_logits:
                        last_logits_for_diag = logits_c.detach() if logits_c is not None else self.hybrid.rwkv.head(x_out_c.detach())
                        last_x_for_diag = x_out_c.detach()

                if loss_c is not None:
                    total_loss_val += float(loss_c.detach().item())

                if c_idx < num_chunks - 1:
                    if loss_c is not None and loss_c.requires_grad:
                        (loss_c / accum).backward()
                    del logits_c, x_out_c, loss_c, c_arith_losses, c_arith_pairs
                else:
                    if loss_c is not None and loss_c.requires_grad:
                        loss_last_for_pl = loss_c
                    else:
                        loss_last_for_pl = next(p for p in self.parameters() if p.requires_grad).sum() * 0.0

            with torch.no_grad():
                ce_val = float(torch.stack(ce_losses_det).mean().item()) if ce_losses_det else 0.0
                norm_val = float(torch.stack(norm_losses_det).mean().item()) if norm_losses_det else 0.0
                if pos_losses_det and neg_losses_det:
                    l_pos_v = float(torch.stack(pos_losses_det).mean().item())
                    l_neg_v = float(torch.stack(neg_losses_det).mean().item())
                    arith_loss_val = l_pos_v + 0.25 * l_neg_v
                    arith_pos_loss_val = l_pos_v
                elif pos_losses_det:
                    arith_loss_val = float(torch.stack(pos_losses_det).mean().item())
                    arith_pos_loss_val = arith_loss_val
                elif neg_losses_det:
                    arith_loss_val = 0.25 * float(torch.stack(neg_losses_det).mean().item())
                    arith_pos_loss_val = None
                else:
                    arith_loss_val = 0.0
                    arith_pos_loss_val = None

                mb = self.hybrid.memory_bus
                engram_gate = torch.tanh(mb.symbolic.engram.gate.float()).item()
                cur_metrics: Dict[str, float] = {
                    "01_loss/train_total": float(total_loss_val),
                    "01_loss/train_ce": float(ce_val),
                    "01_loss/train_ppl": float(math.exp(min(ce_val, 20.0))),
                    "01_loss/norm_penalty": float(norm_val),
                    "01_loss/arith_total": float(arith_loss_val),
                }
                if arith_pos_loss_val is not None:
                    cur_metrics["05_arith/loss_active_pos"] = arith_pos_loss_val

                am = getattr(self.hybrid.arith_module, "last_metrics", {})
                for k_am in (
                    "op_acc", "gate_f1",
                    "sign_acc_a", "exp_acc_a", "digit_acc_a", "exact_acc_a",
                    "sign_acc_b", "exp_acc_b", "digit_acc_b", "exact_acc_b",
                    "loss_a", "loss_b",
                ):
                    if k_am in am and math.isfinite(float(am[k_am])):
                        cur_metrics[f"05_arith/{k_am}"] = float(am[k_am])

                reinj = self.hybrid.arith_module.reinjection
                a_tanh = torch.tanh(reinj.alpha.detach().float())
                a_abs = a_tanh.abs()
                cur_metrics["05_arith/reinj_alpha_abs"] = float(a_abs.mean().item())
                cur_metrics["05_arith/reinj_alpha_max"] = float(a_abs.max().item())
                cur_metrics["05_arith/reinj_alpha_signed"] = float(a_tanh.mean().item())
                if a_abs.numel() >= 24:
                    cur_metrics["05_arith/reinj_alpha_early_0_7"] = float(a_abs[:8].mean().item())
                    cur_metrics["05_arith/reinj_alpha_mid_8_15"] = float(a_abs[8:16].mean().item())
                    cur_metrics["05_arith/reinj_alpha_late_16_23"] = float(a_abs[16:24].mean().item())
                cur_metrics["05_arith/delta_s_norm"] = float(getattr(self.hybrid, "_last_arith_delta_norm", 0.0))
                cur_metrics["05_arith/reinj_rel_delta"] = float(getattr(self.hybrid, "_last_arith_rel_delta", 0.0))
                cur_metrics["05_arith/reinj_cos_sim_batch"] = float(getattr(self.hybrid, "_last_arith_cos_sim", 0.0))
                g_logits = getattr(self.hybrid, "_last_arith_gate_logits", None)
                if g_logits is not None:
                    cur_metrics["05_arith/gate_prob_mean"] = float(torch.sigmoid(g_logits.detach().float()).mean().item())

                if is_accum_end:
                    vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    vram_res = torch.cuda.memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    vram_peak = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
                    cur_metrics["04_perf/vram_allocated_gb"] = float(vram_alloc)
                    cur_metrics["04_perf/vram_reserved_gb"] = float(vram_res)
                    cur_metrics["04_perf/vram_peak_gb"] = float(vram_peak)
                    cur_metrics["04_perf/ram_mb"] = float(ram_mb)

                if need_full_logits and diag_logits_chunks and last_logits_for_diag is not None:
                    corr_tok = 0
                    tot_tok = 0
                    for lc, tc in zip(diag_logits_chunks, target_chunks):
                        vm = tc != -100
                        if vm.any():
                            preds = lc.argmax(dim=-1)
                            corr_tok += int((preds[vm] == tc[vm]).sum().item())
                            tot_tok += int(vm.sum().item())
                    if tot_tok > 0:
                        cur_metrics["top1"] = corr_tok / tot_tok * 100.0

                    sample_logits = last_logits_for_diag[0, ::4, :].float()
                    cur_metrics["02_stability/logit_max"] = float(sample_logits.abs().max().item())
                    cur_metrics["02_stability/logit_std"] = float(sample_logits.std().item())
                    probs = F.softmax(sample_logits, dim=-1)
                    cur_metrics["03_hybrid_gates/output_entropy"] = float(-(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean().item())

                    per_tok_losses = [
                        F.cross_entropy(lc[0].float(), tc[0], reduction="none", ignore_index=-100).detach().cpu()
                        for lc, tc in zip(diag_logits_chunks, target_chunks)
                    ]
                    self._last_diag = {
                        "tokens": torch.cat([c[0].detach().cpu() for c in token_chunks], dim=0),
                        "targets": torch.cat([c[0].detach().cpu() for c in target_chunks], dim=0),
                        "losses": torch.cat(per_tok_losses, dim=0),
                        "last_logits_0": last_logits_for_diag[0].detach().cpu(),
                        "chunk_lens": [c.shape[1] for c in token_chunks],
                    }

                for mk, mv in cur_metrics.items():
                    self._win_buf.setdefault(mk, []).append(mv)

                pos_hist = self._win_buf.get("05_arith/loss_active_pos", [])
                disp_arith = (sum(pos_hist) / len(pos_hist)) if pos_hist else arith_loss_val
                self.log("arith", disp_arith, prog_bar=True, on_step=True, on_epoch=False)
                if arith_pos_loss_val is not None:
                    self.log("arith_pos", arith_pos_loss_val, prog_bar=False, on_step=True, on_epoch=False)

                win_loss = sum(self._win_buf["01_loss/train_total"]) / len(self._win_buf["01_loss/train_total"])
                top1_hist = self._win_buf.get("top1", [])
                win_top1 = (sum(top1_hist) / len(top1_hist)) if top1_hist else 0.0

            self.log("01_loss/train_total", win_loss, on_step=True, on_epoch=False, prog_bar=True, logger=False)
            self.log("loss/total", win_loss, on_step=True, on_epoch=False, logger=False)
            self.log("gate", engram_gate, on_step=True, on_epoch=False, prog_bar=True, logger=False)
            if top1_hist:
                self.log("top1", win_top1, on_step=True, on_epoch=False, prog_bar=True, logger=False)

            return loss_last_for_pl
'''

    # Вставляем новый блок в начало training_step, сохраняя исходный путь как ветку else
    old_sig = '''    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        token_chunks = [c.to(self.device) for c in batch["token_chunks"]]
        target_chunks = [c.to(self.device) for c in batch["target_chunks"]]
        chunk_trigger_events = batch.get("chunk_trigger_events")
        if chunk_trigger_events is not None:
            chunk_trigger_events = [
                {
                    pos: {k: v.to(self.device) for k, v in ev_dict.items()}
                    for pos, ev_dict in c_map.items()
                }
                for c_map in chunk_trigger_events
            ]'''

    if "Быстрый почанковый backward для train_arith" not in text:
        text = replace_exact(
            text,
            old_sig,
            new_training_step.rstrip("\n"),
            "почанковый backward в training_step",
        )
    else:
        print("  [Skip] Уже применено: почанковый backward в training_step")

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    py_compile.compile(path, doraise=True)


def patch_phase2_callbacks() -> None:
    path = os.path.join(ROOT, "src", "phase2_callbacks.py")
    if not os.path.exists(path):
        return
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    if "torch.cuda.memory_allocated()" in text:
        text = text.replace("torch.cuda.memory_allocated()", "torch.cuda.memory_reserved()")
        print("  [OK] замена memory_allocated() -> memory_reserved() в прогресс-баре")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(path, doraise=True)
    else:
        print("  [Skip] memory_allocated() не найден в phase2_callbacks.py")


def patch_phase2_dataset() -> None:
    path = os.path.join(ROOT, "src", "phase2_dataset.py")
    if not os.path.exists(path):
        return
    print(f"\n=== Патч {os.path.relpath(path, ROOT)} ===")
    backup_file(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    old_rng = "        rng = random.Random(self.seed)"
    new_rng = "        wi = torch.utils.data.get_worker_info()\n        rng = random.Random(self.seed + (wi.id if wi is not None else 0))"
    if old_rng in text:
        text = text.replace(old_rng, new_rng)
        print("  [OK] независимый seed по воркерам DataLoader")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        py_compile.compile(path, doraise=True)
    else:
        print("  [Skip] уже применено или не найдено в phase2_dataset.py")


if __name__ == "__main__":
    patch_train_phase2_memory()
    patch_symbolic_contour()
    patch_model_py()
    patch_phase2_memory_module()
    patch_phase2_callbacks()
    patch_phase2_dataset()
    print("\nВсе оптимизации VRAM и скорости успешно применены и проверены.")