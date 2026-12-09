"""EMA invariants for training and resume."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
from torch import nn

from btxrd.config import load_config
from btxrd.data.locations import LOCATION_IDS, location_definition
from btxrd.training.ema import ModelEMA
from btxrd.training.trainer import train
from btxrd.utils.io import sha256_file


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
    assert torch.equal(ema.model.running, torch.tensor([22.]))
    assert torch.equal(ema.model.updates, torch.tensor(7))
    assert ema.num_updates == 1
    assert all(not parameter.requires_grad for parameter in ema.model.parameters())


def test_model_ema_batchnorm_statistics_and_other_buffers():
    model = nn.Sequential(nn.BatchNorm1d(2), TinyEMA())
    ema = ModelEMA(model, decay=.999)
    with torch.no_grad():
        model[0].running_mean.fill_(11)
        model[0].running_var.fill_(6)
        model[0].num_batches_tracked.fill_(8)
        model[1].running.fill_(13)
    ema.update(model)
    decay = 2 / 11
    assert torch.allclose(ema.model[0].running_mean, torch.full((2,), 11 * (1 - decay)))
    assert torch.allclose(ema.model[0].running_var, torch.full((2,), decay + 6 * (1 - decay)))
    assert ema.model[0].num_batches_tracked.item() == 8
    assert torch.equal(ema.model[1].running, model[1].running)


def test_model_ema_averages_shared_tensors_once():
    model = nn.Module()
    model.first = nn.BatchNorm1d(2)
    model.second = model.first
    ema = ModelEMA(model, decay=.999)
    with torch.no_grad():
        model.first.weight.fill_(11)
        model.first.running_mean.fill_(11)
    ema.update(model)
    decay = 2 / 11
    assert torch.allclose(ema.model.first.weight, torch.full((2,), decay + 11 * (1 - decay)))
    assert torch.allclose(ema.model.first.running_mean, torch.full((2,), 11 * (1 - decay)))
    assert ema.model.first is ema.model.second


@pytest.mark.parametrize('fusion', ['concat_pool', 'kcsra'])
def test_multitask_ema_preserves_fixed_queries(fusion, config_overrides, monkeypatch):
    from btxrd.models.model import BTXRDModel
    from test_attn_heads import _inputs
    from test_integration import TinyImageEncoder

    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    cfg = load_config('configs/cv/m1_densenet169_kbmt.yaml',
                      config_overrides(**{'model.fusion': fusion, 'train.ema.enabled': True}))
    _, queries, ids, mapping = _inputs('btxrd')
    model = BTXRDModel(cfg, queries, mapping, ids, pretrained=False)
    ema = ModelEMA(model, .999)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for _ in range(300):
            ema.update(model)
    finally:
        torch.set_num_threads(threads)
    assert torch.equal(ema.model.proposition_branch.Q, model.proposition_branch.Q)
    if fusion == 'kcsra':
        assert torch.equal(ema.model.concat.class_queries, model.concat.class_queries)
    model.load_state_dict(ema.model.state_dict())


def test_multitask_ema_checkpoint_prediction(
        config_overrides, synthetic_assets, tmp_path, monkeypatch):
    from btxrd.training.predict import predict
    from test_integration import TinyImageEncoder

    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    frame = pd.read_csv(synthetic_assets['splits_csv'])
    ids = frame.image_id.tolist()
    text_csv, text_cache, labels, loc_cache = [
        tmp_path / name for name in ('text.csv', 'text.pt', 'labels.csv', 'loc.pt')
    ]
    pd.DataFrame({'image_id': ids, 'text': ['synthetic'] * len(ids)}).to_csv(text_csv, index=False)
    torch.save(dict(image_ids=ids, tokens=torch.randn(len(ids), 64, 768).half(),
                    mask=torch.ones(len(ids), 64, dtype=torch.bool),
                    encoder_name='ncbi/MedCPT-Query-Encoder', max_length=64,
                    text_csv_sha256=sha256_file(text_csv)), text_cache)
    pd.DataFrame({
        'image_id': ids,
        **{key: [int(str(label).lower() != 'normal') for label in frame.class8]
           for key in LOCATION_IDS},
    }).to_csv(labels, index=False)
    definition = 'kb/location_propositions_v1.csv'
    torch.save(location_definition(definition) | {'embeddings': torch.randn(15, 768)}, loc_cache)
    cfg = load_config('configs/cv/m1_densenet169_kbmt.yaml', config_overrides(
        output_dir=tmp_path, run_name='m1-ema',
        **{'train.epochs': 2, 'train.amp': False, 'train.ema.enabled': True,
           'data.batch_size': 2, 'paths.text_csv': str(text_csv),
           'paths.text_token_cache': str(text_cache), 'paths.location_csv': definition,
           'paths.location_labels_csv': str(labels), 'knowledge.location_query_cache': str(loc_cache)},
    ))
    train(cfg)
    checkpoint = tmp_path / 'm1-ema' / 'best_ema.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert torch.equal(saved['model_state']['proposition_branch.Q'],
                       saved['model_buffers']['text_embeddings'])
    prediction, extras = predict(cfg, checkpoint, split='test', return_extras=True)
    assert len(prediction) == 8
    assert extras['proposition_scores'].shape == (8, 80)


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
