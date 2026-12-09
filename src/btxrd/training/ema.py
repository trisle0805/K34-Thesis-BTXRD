"""Exponential moving average of model parameters and buffers."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.model = deepcopy(model).eval()
        self.decay = decay
        self.num_updates = 0
        self.model.requires_grad_(False)

    @property
    def effective_decay(self) -> float:
        return min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        decay = self.effective_decay
        model_state = model.state_dict()
        for name, ema_value in self.model.state_dict().items():
            value = model_state[name].detach()
            if (getattr(self.model, 'fusion', None) == 'kcsra'
                    and name in {'proposition_branch.Q', 'concat.class_queries'}):
                ema_value.copy_(value)
            elif ema_value.is_floating_point():
                ema_value.mul_(decay).add_(value, alpha=1 - decay)
            else:
                ema_value.copy_(value)

    def load_state_dict(self, state: dict[str, torch.Tensor], num_updates: int) -> None:
        self.model.load_state_dict(state)
        self.num_updates = num_updates
