"""
Single AdamW optimizer for end-to-end PPO.

Weight decay is applied only to 2-D+ parameters (matmul / conv weights). Biases,
LayerNorm gains and embeddings get weight_decay=0.
"""

import torch.nn as nn
from torch.optim import AdamW


# Module-name prefix that identifies the visual encoder. Matched against
# clean_name (torch.compile's "_orig_mod." prefix stripped).
_VISUAL_PREFIX: str = "visual."


def make_optimizer(
    model: nn.Module,
    visual_lr: float,
    temporal_lr: float,
    weight_decay: float,
    eps: float = 1e-8,
) -> AdamW:
    """One AdamW over all params: CNN @ visual_lr, everything else @ temporal_lr.

    Each band is further split decay / no-decay by parameter rank, so the four
    resulting param groups are (visual decay, visual no-decay, rest decay,
    rest no-decay) — empty groups dropped.
    """
    bands = (
        (lambda n: n.startswith(_VISUAL_PREFIX), visual_lr),
        (lambda n: not n.startswith(_VISUAL_PREFIX), temporal_lr),
    )

    groups: list[dict] = []
    for predicate, lr in bands:
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            clean_name = name.replace("_orig_mod.", "")
            if not predicate(clean_name):
                continue
            (decay if param.dim() >= 2 else no_decay).append(param)
        if decay:
            groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})

    assert groups, "make_optimizer: no trainable params matched"
    return AdamW(groups, eps=eps)
