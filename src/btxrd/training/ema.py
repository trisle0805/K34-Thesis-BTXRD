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
        self.averaged_names = set()
        self.aliased_names = set()
        seen = set()

        def add_averaged(name, tensor):
            if id(tensor) in seen:
                self.aliased_names.add(name)
            else:
                seen.add(id(tensor))
                self.averaged_names.add(name)

        for name, parameter in model.named_parameters(remove_duplicate=False):
            add_averaged(name, parameter)
        for name, module in model.named_modules(remove_duplicate=False):
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                prefix = f'{name}.' if name else ''
                for buffer in ('running_mean', 'running_var'):
                    value = getattr(module, buffer)
                    if value is not None:
                        add_averaged(prefix + buffer, value)

    @property
    def effective_decay(self) -> float:
        return min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        decay = self.effective_decay
        model_state = model.state_dict()
        for name, ema_value in self.model.state_dict().items():
            if name in self.aliased_names:
                continue
            value = model_state[name].detach()
            if name in self.averaged_names:
                ema_value.mul_(decay).add_(value, alpha=1 - decay)
            else:
                ema_value.copy_(value)

    def load_state_dict(self, state: dict[str, torch.Tensor], num_updates: int) -> None:
        self.model.load_state_dict(state)
        self.num_updates = num_updates
