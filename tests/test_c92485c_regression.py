"""Offline comparisons against the actual pre-MIMIC9 Git revision.

The image encoder is deliberately replaced in both versions; this checks the
remaining model and loss, not pretrained DenseNet weights or training dynamics.
"""
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from btxrd.config import load_config
from btxrd.constants import CLASS_NAMES
from btxrd.models.model import BTXRDModel
from test_integration import TinyImageEncoder

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'c92485c'
CONFIGS = ('b0_densenet169', 'k0_densenet169_imgtxt',
           'm1_densenet169_kbmt', 'm2_densenet169_kbmt_shuffled',
           'm3_densenet169_kbmt_noloc', 'm4_densenet169_kbmt_nolit')


@pytest.fixture(scope='module')
def historical_modules():
    modules = []
    for name in ('kb_multitask', 'model'):
        path = f'src/btxrd/models/{name}.py'
        source = subprocess.check_output(['git', 'show', f'{REVISION}:{path}'], cwd=ROOT, text=True)
        module = types.ModuleType(f'btxrd.models._c92485c_{name}')
        module.__package__ = 'btxrd.models'
        exec(compile(source, f'{REVISION}:{path}', 'exec'), module.__dict__)
        modules.append(module)
    return modules


@pytest.mark.parametrize('name', CONFIGS)
def test_model_and_checkpoint_match_c92485c(name, historical_modules, config_overrides, monkeypatch, tmp_path):
    old_kb, old_model = historical_modules
    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    monkeypatch.setattr(old_model, 'DenseNet169Encoder', TinyImageEncoder)
    cfg = load_config(ROOT / 'configs/cv' / f'{name}.yaml', config_overrides())
    generator = torch.Generator().manual_seed(111)
    queries = torch.randn(80, 768, generator=generator)
    ids = [f'P{i:03d}' for i in range(65)] + [f'L{i:02d}' for i in range(1, 16)]
    mapping = {class_name: [ids[i], ids[i + 8]] for i, class_name in enumerate(CLASS_NAMES)}
    torch.manual_seed(123)
    with monkeypatch.context() as context:
        context.setitem(sys.modules, 'btxrd.models.kb_multitask', old_kb)
        reference = old_model.BTXRDModel(cfg, queries, mapping, ids, pretrained=False).eval()
    torch.manual_seed(123)
    actual = BTXRDModel(cfg, queries, mapping, ids, pretrained=False).eval()
    assert sum(p.numel() for p in actual.parameters()) == sum(p.numel() for p in reference.parameters())
    assert [(n, tuple(p.shape)) for n, p in actual.named_parameters()] == [
        (n, tuple(p.shape)) for n, p in reference.named_parameters()]
    expected_state, actual_state = reference.state_dict(), actual.state_dict()
    assert list(expected_state) == list(actual_state)
    for key in expected_state:
        assert torch.equal(expected_state[key], actual_state[key]), key

    # Save and reload a checkpoint produced by the historical model, not a
    # current model relabelled as historical. Check strict state compatibility.
    checkpoint = tmp_path / 'old.pt'
    torch.save({'model_state': expected_state}, checkpoint)
    loaded = torch.load(checkpoint, map_location='cpu', weights_only=False)
    actual.load_state_dict(loaded['model_state'], strict=True)
    image = torch.randn(2, 3, 32, 32, generator=generator)
    tokens = torch.randn(2, 4, 768, generator=generator)
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    with torch.no_grad():
        expected = reference(image, text_tokens=tokens, text_mask=mask)
        observed = actual(image, text_tokens=tokens, text_mask=mask)
    assert expected.keys() == observed.keys()
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, observed[key], rtol=0, atol=0, msg=key)
        else:
            assert value == observed[key], key
    labels = torch.tensor([0, 1])
    if name.startswith('m'):
        reference.proposition_branch.location_mask[:2] = True
        actual.proposition_branch.location_mask[:2] = True
        locations = torch.zeros(2, 15)
        expected_loss = old_kb.multitask_loss(expected, labels, reference.proposition_branch, locations, cfg.loss)
        from btxrd.models.kb_multitask import multitask_loss
        observed_loss = multitask_loss(observed, labels, actual.proposition_branch, locations, cfg.loss)
        torch.testing.assert_close(expected_loss[0], observed_loss[0], rtol=0, atol=0)
        for key in expected_loss[1]:
            torch.testing.assert_close(expected_loss[1][key], observed_loss[1][key], rtol=0, atol=0)
    else:
        torch.testing.assert_close(F.cross_entropy(expected['logits'], labels),
                                   F.cross_entropy(observed['logits'], labels), rtol=0, atol=0)