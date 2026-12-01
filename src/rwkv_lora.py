import math
from typing import Any, Dict, Iterable, Tuple

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """
    Лёгкий LoRA-адаптер поверх замороженного nn.Linear для RWKV-7.
    Базовые веса не дублируются и не обучаются (requires_grad=False).
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r должен быть > 0, получено: {r}")

        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = int(r)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(self.lora_alpha) / float(self.r)
        self.dropout = nn.Dropout(lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        w = base_layer.weight
        self.lora_A = nn.Linear(
            self.in_features, self.r, bias=False, device=w.device, dtype=w.dtype
        )
        self.lora_B = nn.Linear(
            self.r, self.out_features, bias=False, device=w.device, dtype=w.dtype
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """Сливает веса LoRA в исходный nn.Linear для чистого инференса."""
        delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        self.base_layer.weight.data.add_(delta.to(self.base_layer.weight.dtype))
        return self.base_layer


def apply_lora_to_rwkv(
    rwkv_model: nn.Module,
    r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.0,
    att_targets: Iterable[str] = ("receptance", "key", "value", "output"),
    ffn_targets: Iterable[str] = ("key", "value"),
) -> Tuple[int, int]:
    """
    Замораживает все параметры RWKV7aLM и оборачивает линейные слои att/ffn в LoRALinear.
    Возвращает (trainable_params, total_params) внутри rwkv_model.
    """
    for p in rwkv_model.parameters():
        p.requires_grad = False

    att_set = tuple(att_targets)
    ffn_set = tuple(ffn_targets)
    replaced = 0

    blocks = getattr(rwkv_model, "blocks", [])
    for block in blocks:
        if hasattr(block, "att"):
            for name in att_set:
                layer = getattr(block.att, name, None)
                if isinstance(layer, nn.Linear):
                    setattr(
                        block.att,
                        name,
                        LoRALinear(layer, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout),
                    )
                    replaced += 1
        if hasattr(block, "ffn"):
            for name in ffn_set:
                layer = getattr(block.ffn, name, None)
                if isinstance(layer, nn.Linear):
                    setattr(
                        block.ffn,
                        name,
                        LoRALinear(layer, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout),
                    )
                    replaced += 1

    if replaced == 0:
        raise RuntimeError("Не найдено ни одного целевого nn.Linear в rwkv_model.blocks для LoRA")

    trainable = sum(p.numel() for p in rwkv_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in rwkv_model.parameters())
    return trainable, total


def get_lora_state_dict(rwkv_model: nn.Module) -> Dict[str, torch.Tensor]:
    """Возвращает только веса LoRA-адаптеров (lora_A / lora_B) на CPU."""
    return {
        k: v.detach().cpu()
        for k, v in rwkv_model.state_dict().items()
        if "lora_A." in k or "lora_B." in k
    }


def load_lora_state_dict(rwkv_model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> int:
    """Загружает веса LoRA-адаптеров в уже обёрнутую модель. Возвращает число загруженных тензоров."""
    if not state_dict:
        return 0
    model_sd = rwkv_model.state_dict()
    loaded = 0
    for k, v in state_dict.items():
        if k in model_sd:
            model_sd[k].copy_(v.to(device=model_sd[k].device, dtype=model_sd[k].dtype))
            loaded += 1
    return loaded


def merge_lora_in_rwkv(rwkv_model: nn.Module) -> int:
    """Сливает все LoRALinear обратно в обычные nn.Linear (для инференса/экспорта)."""
    merged = 0
    for block in getattr(rwkv_model, "blocks", []):
        for sub_name in ("att", "ffn"):
            sub = getattr(block, sub_name, None)
            if sub is None:
                continue
            for attr, mod in list(sub.named_children()):
                if isinstance(mod, LoRALinear):
                    setattr(sub, attr, mod.merge_to_linear())
                    merged += 1
    return merged


def load_rwkv_and_lora_from_ckpt(
    rwkv_model: nn.Module,
    ckpt: Dict[str, Any],
    base_rwkv_ckpt: str = r"checkpoints/phase2_5/phase2_5_step_02000.pt",
) -> None:
    """
    Загружает веса RWKV-7 (полные 'rwkv' или 'rwkv_lora' поверх base_rwkv_ckpt)
    и при наличии LoRA автоматически сливает их в базовые nn.Linear для инференса.
    """
    import os

    if "rwkv" in ckpt:
        rwkv_model.load_state_dict(ckpt["rwkv"], strict=False)
        print("  ✓ Веса RWKV-7 загружены из чекпоинта", flush=True)
    elif "rwkv_lora" in ckpt:
        if base_rwkv_ckpt and os.path.exists(base_rwkv_ckpt):
            base_ckpt = torch.load(base_rwkv_ckpt, map_location="cpu", weights_only=True)
            if "rwkv" in base_ckpt:
                rwkv_model.load_state_dict(base_ckpt["rwkv"], strict=False)
                print(f"  ✓ Базовые веса RWKV-7 подгружены из {base_rwkv_ckpt}", flush=True)
        lora_sd = ckpt["rwkv_lora"]
        r = 64
        for k, v in lora_sd.items():
            if "lora_A." in k and v.ndim == 2:
                r = int(v.shape[0])
                break
        apply_lora_to_rwkv(rwkv_model, r=r, lora_alpha=r * 2, lora_dropout=0.0)
        n_loaded = load_lora_state_dict(rwkv_model, lora_sd)
        merged = merge_lora_in_rwkv(rwkv_model)
        print(f"  ✓ LoRA (r={r}, {n_loaded} тензоров) загружена и слита в {merged} слоёв RWKV-7", flush=True)

