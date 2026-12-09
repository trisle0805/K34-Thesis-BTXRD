"""EMA invariants for training and resume."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from btxrd.config import load_config
from btxrd.training.ema import ModelEMA
from btxrd.training.trainer import train


class TinyEMA(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0]))
        self.register_buffer('running', torch.tensor([2.0]))
        self.register_buffer('updates', torch.tensor(3, dtype=torch.long))


def test_model_ema_decay_and_state_dict_tensors():
    model = TinyEMA()
    ema = ModelEMA(model, decay=.999)
    with torch.no_grad():
        model.weight.fill_(11)
        model.running.fill_(22)
        model.updates.fill_(7)
    ema.update(model)
    decay = 2 / 11
    assert torch.allclose(ema.model.weight, torch.tensor([1.]) * decay + 11 * (1 - decay))
    assert torch.allclose(ema.model.running, torch.tensor([2.]) * decay + 22 * (1 - decay))
    assert torch.equal(ema.model.updates, torch.tensor(7))
    assert ema.num_updates == 1
    assert all(not parameter.requires_grad for parameter in ema.model.parameters())


def _assert_same_model_state(left, right):
    assert left.keys() == right.keys()
    assert all(torch.equal(left[name], right[name]) for name in left)


def test_ema_does_not_change_training_and_resumes_exactly(
        config_overrides, tmp_path, monkeypatch):
    from test_integration import TinyImageEncoder

    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    common = {'train.epochs': 2, 'train.amp': False, 'data.batch_size': 4}

    disabled_cfg = load_config(
        'configs/b0_image.yaml',
        config_overrides(output_dir=tmp_path, run_name='ema-off', **common),
    )
    enabled_cfg = load_config(
        'configs/b0_image.yaml',
        config_overrides(
            output_dir=tmp_path, run_name='ema-on',
            **(common | {'train.ema.enabled': True}),
        ),
    )
    train(disabled_cfg)
    train(enabled_cfg)

    off = tmp_path / 'ema-off'
    on = tmp_path / 'ema-on'
    for checkpoint_name in ('best.pt', 'last.pt'):
        disabled = torch.load(off / checkpoint_name, map_location='cpu', weights_only=False)
        enabled = torch.load(on / checkpoint_name, map_location='cpu', weights_only=False)
        _assert_same_model_state(disabled['model_state'], enabled['model_state'])
    assert (on / 'best_ema.pt').is_file()
    assert {'ema_state', 'ema_updates'} <= set(
        torch.load(on / 'last.pt', map_location='cpu', weights_only=False))

    partial_cfg = load_config(
        'configs/b0_image.yaml',
        config_overrides(
            output_dir=tmp_path, run_name='ema-resume',
            **({'train.epochs': 1, 'train.amp': False, 'data.batch_size': 4,
                'train.ema.enabled': True}),
        ),
    )
    train(partial_cfg)
    resumed_cfg = load_config(
        'configs/b0_image.yaml',
        config_overrides(
            output_dir=tmp_path, run_name='ema-resume',
            **(common | {'train.ema.enabled': True, 'train.resume': True}),
        ),
    )
    train(resumed_cfg)
    continuous = torch.load(on / 'last.pt', map_location='cpu', weights_only=False)
    resumed = torch.load(
        tmp_path / 'ema-resume' / 'last.pt', map_location='cpu', weights_only=False)
    _assert_same_model_state(continuous['model_state'], resumed['model_state'])
    _assert_same_model_state(continuous['ema_state'], resumed['ema_state'])
    assert continuous['ema_updates'] == resumed['ema_updates']
