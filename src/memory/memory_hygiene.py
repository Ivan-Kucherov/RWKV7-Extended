# src\memory\memory_hygiene.py
# =============================================================================
# АНТИОТРАВЛЕНИЕ ПЕРСИСТЕНТНОЙ ПАМЯТИ БЕЗ ЗАТУХАНИЯ И БЕЗ ОБРЕЗКИ СТАРОГО ХВОСТА
#   1) Write-Time Quarantine: проверка здоровья и откат при срыве (мусор не пишется)
#   2) Redundancy-Only Deduplication для архива M+ (_ContigSlotArchive и archive_slot0):
#      - Редкие/уникальные задачи, формулы и фразы (MaxSim / CosSim < sim_thresh)
#        сохраняются неограниченно долго независимо от возраста.
#      - В кластерах из > keep_per_cluster похожих записей удаляются НАИБОЛЕЕ СТАРЫЕ,
#        сохраняются самые свежие keep_per_cluster (несут актуальную информацию + хвост).
#   3) Нулевое затухание на ROSA, Engram, Larimar и S_l.
# =============================================================================
import re
import copy
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from src.phase3_verifier import detect_degeneration_and_loop, _extract_boxed


_CJK_GLITCH_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u2700-\u27bf]")
_ROLE_CONFUSION_RE = re.compile(
    r"(?:^|\n)\s*(?:User|Assistant|System|Вопрошен)\s*:|</user>|User-user",
    flags=re.IGNORECASE,
)


class MemoryHygiene:
    """Статические утилиты антиотравления и дедупликации без забывания редких данных."""

    @staticmethod
    def count_cjk_glitches(text: str, prompt_text: str = "") -> int:
        if not text:
            return 0
        prompt_cjk = set(_CJK_GLITCH_RE.findall(prompt_text or ""))
        return sum(1 for ch in _CJK_GLITCH_RE.findall(text) if ch not in prompt_cjk)

    @staticmethod
    def has_role_confusion(text: str) -> bool:
        if not text:
            return False
        think_part = text.split("</think>", 1)[0] if "</think>" in text else text
        return bool(_ROLE_CONFUSION_RE.search(think_part))

    @staticmethod
    def check_trajectory_health(
        completion: str,
        prompt_text: str = "",
        eval_mode: str = "exact_or_judge",
        max_len_hit: bool = False,
        state_norm: Optional[float] = None,
        max_state_norm: float = 650.0,
    ) -> Tuple[bool, str, Dict[str, float]]:
        cjk_cnt = MemoryHygiene.count_cjk_glitches(completion, prompt_text)
        role_bad = MemoryHygiene.has_role_confusion(completion)
        is_loop, loop_reason = detect_degeneration_and_loop(completion, prompt_text=prompt_text)

        metrics = {
            "cjk_count": float(cjk_cnt),
            "cjk_glitch": 1.0 if cjk_cnt >= 2 else 0.0,
            "role_confusion": 1.0 if role_bad else 0.0,
            "loop": 1.0 if is_loop else 0.0,
            "max_len_hit": 1.0 if max_len_hit else 0.0,
        }

        if state_norm is not None and (not (state_norm == state_norm) or state_norm > max_state_norm):
            return False, f"state_norm={state_norm:.1f}", metrics
        if cjk_cnt >= 2:
            return False, f"cjk_glitch({cjk_cnt})", metrics
        if is_loop:
            return False, f"loop({loop_reason})", metrics
        if role_bad:
            return False, "role_confusion", metrics

        if eval_mode == "exact_str":
            if max_len_hit or not (completion or "").strip():
                return False, "empty_or_truncated_exact_str", metrics
            return True, "ok", metrics

        has_close = "</think>" in (completion or "")
        has_box = bool(_extract_boxed(completion or ""))
        if max_len_hit and not has_close:
            return False, "max_len_no_think", metrics
        if not has_close and not has_box:
            return False, "missing_think_and_boxed", metrics
        if (completion or "").count("</think>") > 1 or "<think>" in (completion or ""):
            return False, "malformed_think_tags", metrics

        return True, "ok", metrics

    @staticmethod
    @torch.no_grad()
    def clone_states_snap(states: List[Dict[str, Any]], batch_idx: Optional[int] = None) -> List[Dict[str, Any]]:
        out = []
        for st in states:
            if batch_idx is None:
                out.append({
                    "att": {"shift": st["att"]["shift"].detach().clone(), "att": st["att"]["att"].detach().clone()},
                    "ffn": {"shift": st["ffn"]["shift"].detach().clone()},
                })
            else:
                out.append({
                    "att": {
                        "shift": st["att"]["shift"][batch_idx : batch_idx + 1].detach().clone(),
                        "att": st["att"]["att"][batch_idx : batch_idx + 1].detach().clone(),
                    },
                    "ffn": {"shift": st["ffn"]["shift"][batch_idx : batch_idx + 1].detach().clone()},
                })
        return out

    @staticmethod
    def clone_mem_obj(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach().clone()
        if isinstance(obj, dict):
            return {k: MemoryHygiene.clone_mem_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [MemoryHygiene.clone_mem_obj(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(MemoryHygiene.clone_mem_obj(v) for v in obj)
        return copy.deepcopy(obj)

    @staticmethod
    def _select_keep_indices_from_keys(
        keys_tensor: torch.Tensor,
        sim_thresh: float = 0.90,
        keep_per_cluster: int = 2,
    ) -> Tuple[List[int], int, int]:
        """
        Кластеризует ключи (2D [N, D] или мульти-векторные 3D [N, K, D] через MaxSim):
        - Уникальные/редкие записи (кластер <= keep_per_cluster) сохраняются на 100%,
          независимо от возраста.
        - При переполнении кластера (> keep_per_cluster) удаляются НАИБОЛЕЕ СТАРЫЕ,
          остаются самые свежие keep_per_cluster (несут актуальную информацию + хвост).
        """
        n = int(keys_tensor.shape[0])
        if n <= 1:
            return list(range(n)), 0, n

        kt = F.normalize(keys_tensor.detach().float().cpu(), dim=-1, eps=1e-6)
        is_multi = (kt.ndim == 3)
        keep_k = max(1, int(keep_per_cluster))

        anchors: List[torch.Tensor] = []
        clusters: List[List[int]] = []

        for idx in range(n):
            v = kt[idx]
            if not anchors:
                anchors.append(v)
                clusters.append([idx])
                continue

            anc_stack = torch.stack(anchors, dim=0)
            if is_multi:
                # Симметричный MaxSim между новым [K, D] и якорями [C, K, D]
                sim_mat = torch.einsum("gd,cmd->cgm", v, anc_stack)
                s_fwd = sim_mat.max(dim=-1).values.mean(dim=-1)
                s_bwd = sim_mat.max(dim=-2).values.mean(dim=-1)
                sims = 0.5 * (s_fwd + s_bwd)
            else:
                sims = torch.mv(anc_stack, v)

            best_sim, best_c = sims.max(dim=0)
            if float(best_sim.item()) >= sim_thresh:
                c_i = int(best_c.item())
                clusters[c_i].append(idx)
                # Обновляем якорь кластера на наиболее свежий представитель
                anchors[c_i] = v
            else:
                anchors.append(v)
                clusters.append([idx])

        keep_idxs: List[int] = []
        unique_cnt = 0
        for members in clusters:
            if len(members) <= keep_k:
                keep_idxs.extend(members)
                if len(members) == 1:
                    unique_cnt += 1
            else:
                # Удаляем наиболее старые, оставляем keep_k самых новых записей кластера
                keep_idxs.extend(members[-keep_k:])

        keep_idxs.sort()
        removed = n - len(keep_idxs)
        return keep_idxs, removed, unique_cnt

    @staticmethod
    @torch.no_grad()
    def _dedup_archive_slot_dict(
        arch_dict: Dict[str, Any],
        sim_thresh: float,
        keep_per_cluster: int,
        min_chunks_to_dedup: int,
        stats: Dict[str, int],
    ) -> Dict[str, Any]:
        """Дедупликация снимка archive_slot0 (формат export_slot0 с непрерывными тензорами)."""
        n = int(arch_dict.get("n_items", 0))
        keys = arch_dict.get("keys")
        alive = arch_dict.get("alive")
        if n < min_chunks_to_dedup or keys is None or alive is None:
            return arch_dict

        alive_idx = torch.nonzero(alive[:n].bool(), as_tuple=False).squeeze(-1)
        if int(alive_idx.numel()) < min_chunks_to_dedup:
            return arch_dict

        # Сортируем по tag (от самых старых к самым новым), чтобы members[-keep_k:] всегда были самыми свежими
        tags = arch_dict.get("tags")
        if tags is not None:
            order = torch.argsort(tags[alive_idx], stable=True)
            alive_idx = alive_idx[order]

        keep_rel, removed, uniq_cnt = MemoryHygiene._select_keep_indices_from_keys(
            keys[alive_idx],
            sim_thresh=sim_thresh,
            keep_per_cluster=keep_per_cluster,
        )
        stats["unique_preserved"] += uniq_cnt
        if removed <= 0:
            return arch_dict

        keep_abs = alive_idx[torch.tensor(keep_rel, dtype=torch.long)]
        for t_key in ("chunks", "keys", "alive", "tags", "imp", "attn_ema", "write_redundancy"):
            if t_key in arch_dict and isinstance(arch_dict[t_key], torch.Tensor):
                arch_dict[t_key] = arch_dict[t_key][keep_abs].clone()
        arch_dict["n_items"] = int(keep_abs.numel())
        if "tag_coverage" in arch_dict and tags is not None:
            kept_tags = set(arch_dict["tags"].tolist())
            arch_dict["tag_coverage"] = {
                int(k): float(v) for k, v in arch_dict["tag_coverage"].items() if int(k) in kept_tags
            }
        stats["dedup_removed"] += removed
        return arch_dict

    @staticmethod
    @torch.no_grad()
    def deduplicate_redundant_archive(
        mem_snap: Optional[Dict[str, Any]],
        sim_thresh: float = 0.90,
        keep_per_cluster: int = 2,
        min_chunks_to_dedup: int = 32,
        inplace: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, int]]:
        stats = {"dedup_removed": 0, "unique_preserved": 0}
        if mem_snap is None:
            return None, stats
        target = mem_snap if inplace else MemoryHygiene.clone_mem_obj(mem_snap)
        if isinstance(target, dict) and isinstance(target.get("archive_slot0"), dict):
            target["archive_slot0"] = MemoryHygiene._dedup_archive_slot_dict(
                target["archive_slot0"],
                sim_thresh=sim_thresh,
                keep_per_cluster=keep_per_cluster,
                min_chunks_to_dedup=min_chunks_to_dedup,
                stats=stats,
            )
        return target, stats

    @staticmethod
    @torch.no_grad()
    def deduplicate_live_memory_bus(
        memory_bus: Any,
        sim_thresh: float = 0.90,
        keep_per_cluster: int = 2,
        min_chunks_to_dedup: int = 32,
    ) -> Dict[str, int]:
        """
        Прямая дедупликация живого _ContigSlotArchive M+ на CPU без дорогого экспорта ROSA/Engram.
        Удаляет наиболее старые дубликаты в кластере, сохраняя уникальные и самые свежие копии.
        """
        stats = {"dedup_removed": 0, "unique_preserved": 0}
        if memory_bus is None or not getattr(memory_bus, "enable_semantic", False):
            return stats
        arch_mod = getattr(getattr(memory_bus, "semantic", None), "archive", None)
        archives = getattr(arch_mod, "_archives", None) if arch_mod is not None else None
        if not archives:
            return stats

        for arch in archives:
            n = int(getattr(arch, "n_items", 0))
            if n < min_chunks_to_dedup or arch.alive_mask is None or arch.keys_contig is None:
                continue
            alive_idx = torch.nonzero(arch.alive_mask[:n], as_tuple=False).squeeze(-1)
            if int(alive_idx.numel()) < min_chunks_to_dedup:
                continue

            order = torch.argsort(arch.tags_contig[alive_idx], stable=True)
            alive_idx = alive_idx[order]

            keep_rel, removed, uniq_cnt = MemoryHygiene._select_keep_indices_from_keys(
                arch.keys_contig[alive_idx],
                sim_thresh=sim_thresh,
                keep_per_cluster=keep_per_cluster,
            )
            stats["unique_preserved"] += uniq_cnt
            if removed <= 0:
                continue

            keep_abs = alive_idx[torch.tensor(keep_rel, dtype=torch.long)]
            k_len = int(keep_abs.numel())
            arch.chunks_contig[:k_len].copy_(arch.chunks_contig[keep_abs].clone())
            arch.keys_contig[:k_len].copy_(arch.keys_contig[keep_abs].clone())
            arch.tags_contig[:k_len].copy_(arch.tags_contig[keep_abs].clone())
            arch.imp_contig[:k_len].copy_(arch.imp_contig[keep_abs].clone())
            arch.attn_ema_contig[:k_len].copy_(arch.attn_ema_contig[keep_abs].clone())
            if getattr(arch, "write_redundancy_contig", None) is not None:
                arch.write_redundancy_contig[:k_len].copy_(arch.write_redundancy_contig[keep_abs].clone())
                arch.write_redundancy_contig[k_len:n].zero_()
            arch.alive_mask[:k_len] = True
            arch.alive_mask[k_len:n] = False
            arch.n_items = k_len
            arch.rebuild_macro_index()
            stats["dedup_removed"] += removed

        return stats