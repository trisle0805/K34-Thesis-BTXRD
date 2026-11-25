from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
import pytest

from btxrd.config import load_config, migrate_config
from btxrd.datasets import get_dataset_spec


ROOT = Path(__file__).resolve().parents[1]


def test_mimic_templates_and_config_validation():
    for path in (ROOT / 'configs/mimic9').glob('*.yaml'):
        cfg = load_config(path)
        assert cfg.data.dataset == 'mimic9'
        assert cfg.text.max_length == 256
        assert cfg.model.aux_image_only is True
    cfg = load_config(ROOT / 'configs/mimic9/m1_densenet169_kbmt.yaml')
    assert migrate_config(cfg.to_dict())['model']['aux_image_only'] is True
    with pytest.raises(ValueError, match='Unknown dataset'):
        load_config(ROOT / 'configs/mimic9/b0_densenet169.yaml', {'data.dataset': 'unknown'})
    with pytest.raises(ValueError, match='boolean'):
        load_config(ROOT / 'configs/mimic9/m1_densenet169_kbmt.yaml', {'model.aux_image_only': 'yes'})
    with pytest.raises(ValueError, match='text length'):
        load_config(ROOT / 'configs/mimic9/m1_densenet169_kbmt.yaml', {'data.dataset': 'btxrd'})


def test_evaluate_uses_dataset_classes(monkeypatch, tmp_path):
    import btxrd.training.predict as prediction

    names = get_dataset_spec('mimic9').class_names
    frame = pd.DataFrame({'image_id': ['x'], 'y_true': [8], 'y_pred': [8],
                          **{f'p_{name}': [float(i == 8)] for i, name in enumerate(names)}})
    monkeypatch.setattr(prediction, 'predict', lambda *args, **kwargs: (frame, {}))
    monkeypatch.setattr(sys, 'argv', ['evaluate.py', '--config', str(ROOT / 'configs/mimic9/b0_densenet169.yaml'),
                                      '--checkpoint', 'unused', '--out', str(tmp_path)])
    runpy.run_path(str(ROOT / 'scripts/evaluate.py'), run_name='__main__')
    import json
    metrics = json.loads((tmp_path / 'metrics_test.json').read_text())
    assert metrics[f'{names[-1]}_support'] == 1
    assert np.isclose(metrics['accuracy'], 1)


def test_legacy_defaults_and_btxrd_length():
    overrides = {'paths.image_dir': 'images', 'paths.splits_csv': 'splits.csv',
                 'paths.output_dir': 'out'}
    cfg = load_config(ROOT / 'configs/cv/m1_densenet169_kbmt.yaml', overrides)
    assert cfg.data.dataset == 'btxrd'
    assert cfg.model.aux_image_only is False
    assert cfg.text.max_length == 64
    with pytest.raises(ValueError, match='text length'):
        load_config(ROOT / 'configs/cv/m1_densenet169_kbmt.yaml', {**overrides, 'text.max_length': 256})


def test_cache_scripts_forward_dataset(monkeypatch, tmp_path):
    import btxrd.data.locations as locations
    import btxrd.knowledge.kb as kb_module
    import btxrd.knowledge.text_encoder as encoder
    import torch
    from types import SimpleNamespace

    seen = {}
    monkeypatch.setattr(locations, 'location_definition', lambda path, dataset: (
        seen.update(location_dataset=dataset) or {'texts': ['query'], 'encoder_name': 'encoder'}))
    monkeypatch.setattr(encoder, 'encode_texts', lambda *args: torch.zeros(1, 768))
    monkeypatch.setattr(sys, 'argv', ['cache_proposition_queries.py', '--csv', 'definitions.csv',
                                      '--out', str(tmp_path / 'loc.pt'), '--dataset', 'mimic9'])
    runpy.run_path(str(ROOT / 'scripts/cache_proposition_queries.py'), run_name='__main__')
    assert seen['location_dataset'] == 'mimic9'
    monkeypatch.setattr(kb_module, 'load_kb', lambda path, excluded, names: (
        seen.update(classes=names) or SimpleNamespace(all_texts=['query'])))
    monkeypatch.setattr(encoder, 'save_text_embedding_cache', lambda *args: None)
    monkeypatch.setattr(sys, 'argv', ['cache_text_embeddings.py', '--kb', 'kb.json', '--out', 'out.pt',
                                      '--dataset', 'mimic9'])
    runpy.run_path(str(ROOT / 'scripts/cache_text_embeddings.py'), run_name='__main__')
    assert seen['classes'] == list(get_dataset_spec('mimic9').class_names)


def test_mimic_locations_missing_values_and_train_mask(tmp_path):
    import torch
    from btxrd.data.locations import load_locations, location_train_mask

    ids = list(get_dataset_spec('mimic9').location_ids)
    frame = pd.DataFrame({'image_id': ['a', 'b', 'c'], 'label': ['pneumonia'] * 3})
    table = pd.DataFrame({'image_id': ['a', 'b', 'c'], **{key: [0, 0, 0] for key in ids}})
    table['L01'] = [0, 1, np.nan]
    table['L02'] = [np.nan, 1, 0]
    table['L03'] = [np.nan, np.nan, 1]
    path = tmp_path / 'labels.csv'
    table.to_csv(path, index=False)
    locations = load_locations(path, frame, 'image_id', 'label', 'mimic9')
    assert torch.isnan(locations['c'][0])
    assert location_train_mask(locations, ['a', 'b'], 'mimic9').tolist() == [True] + [False] * 11
    assert location_train_mask(locations, ['a', 'b', 'c'], 'mimic9').tolist() == [True, True] + [False] * 10
    assert not location_train_mask(locations, [], 'mimic9').any()
    table.loc[0, 'L01'] = .5
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match='0, 1, or missing'):
        load_locations(path, frame, 'image_id', 'label', 'mimic9')


def test_mimic_multitask_loss_masks_missing_and_no_normal():
    from types import SimpleNamespace
    import torch
    from torch.nn import functional as F
    from btxrd.models.kb_multitask import multitask_loss

    scores = torch.zeros(2, 15, requires_grad=True)
    logits = torch.zeros(2, 9, requires_grad=True)
    locations = torch.full((2, 12), float('nan'))
    locations[0, 0], locations[1, 1] = 1, 0
    branch = SimpleNamespace(normal_index=None, n_lit=3,
                             location_mask=torch.tensor([True, True] + [False] * 10))
    cfg = SimpleNamespace(lit_weight=0., loc_weight=1.)
    output = {'logits': logits, 'proposition_scores': scores}
    total, parts = multitask_loss(output, torch.tensor([0, 8]), branch, locations, cfg)
    assert torch.equal(parts['loss_bce_loc'], F.binary_cross_entropy_with_logits(
        torch.tensor([0., 0.]), torch.tensor([1., 0.])))
    total.backward()
    assert scores.grad[0, 3] != 0 and scores.grad[1, 4] != 0
    assert scores.grad.count_nonzero() == 2
    locations.fill_(float('nan'))
    assert multitask_loss(output, torch.tensor([0, 8]), branch, locations, cfg)[1]['loss_bce_loc'] == 0


@pytest.mark.parametrize('image_only', [False, True])
def test_mimic_proposition_branch_shapes_and_image_only(image_only):
    import torch
    from btxrd.models.kb_multitask import PropositionBranch

    spec = get_dataset_spec('mimic9')
    ids = [f'P{i:02d}' for i in range(9)] + list(spec.location_ids)
    mapping = {name: [ids[i]] for i, name in enumerate(spec.class_names)}
    torch.manual_seed(1)
    branch = PropositionBranch(torch.randn(len(ids), 768), mapping, ids,
                               dataset='mimic9', aux_image_only=image_only).eval()
    visual = torch.randn(2, 2, 1664)
    tokens = torch.randn(2, 3, 768)
    mask = torch.ones(2, 3, dtype=torch.bool)
    with torch.no_grad():
        out = branch(visual, tokens, mask)
        changed = branch(visual, tokens + 3, mask)
    assert out['proposition_scores'].shape == (2, 21)
    assert out['kb_class_scores'].shape == (2, 9)
    assert out['attn_img'].shape == (2, 8, 21, 2)
    assert out['attn_txt'].shape == (2, 8, 21, 3)
    if image_only:
        assert torch.equal(out['proposition_scores'][:, 9:], changed['proposition_scores'][:, 9:])
    assert not torch.equal(out['proposition_scores'][:, :9], changed['proposition_scores'][:, :9])


def test_mimic_image_dataloader_and_classifier(config_overrides, synthetic_assets, monkeypatch):
    import torch
    from PIL import Image
    from btxrd.data.dataset import build_dataloaders
    from btxrd.models.model import BTXRDModel
    from test_integration import TinyImageEncoder

    names = get_dataset_spec('mimic9').class_names
    image_dir = synthetic_assets['image_dir']
    rows = []
    for split in ('train', 'val'):
        for i, name in enumerate(names):
            image_id = f'mimic_{split}_{i}'
            Image.new('L', (32, 32), color=i * 10).save(image_dir / f'{image_id}.png')
            rows.append({'image_id': image_id, 'class8': name, 'split': split})
    pd.DataFrame(rows).to_csv(synthetic_assets['splits_csv'], index=False)
    pd.DataFrame({'class8': names, 'weight_sqrt_inv': [1.] * 9}).to_csv(
        synthetic_assets['weights_csv'], index=False)
    cfg = load_config(ROOT / 'configs/mimic9/b0_densenet169.yaml', config_overrides())
    bundle = build_dataloaders(cfg, ('train', 'val'))
    batch = next(iter(bundle.loaders['val']))
    assert bundle.loaders['val'].dataset.class_to_index == dict(zip(names, range(9)))
    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    model = BTXRDModel(cfg, pretrained=False).eval()
    with torch.no_grad():
        logits = model(batch['image'])['logits']
    assert logits.shape == (len(batch['label']), 9)
    assert torch.isfinite(torch.nn.functional.cross_entropy(logits, batch['label']))