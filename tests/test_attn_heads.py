"""Attention-head experiments and compatibility invariants."""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from btxrd.config import Config, load_config, migrate_config
from btxrd.datasets import get_dataset_spec
from btxrd.knowledge.permutation import permute_embeddings
from btxrd.models.image_encoder import DenseNet169Encoder
from btxrd.models.kb_multitask import (
    JointFixedQueryAttention, PropositionBranch, multitask_loss,
)
from btxrd.models.model import BTXRDModel
from btxrd.models.proposition_guided import (
    CSRAImageTextConcat, ECAGapImageTextConcat, ImageTextConcat,
    KnowledgeCSRAImageTextConcat, TokenAttentionHead,
)

ROOT = Path(__file__).resolve().parents[1]
EXPLORE = (
    'k0a_densenet169_attnhead',
    'm1a_densenet169_kbmt_attn',
    'm1b_densenet169_kbmt_jointkv',
)


def _inputs(dataset: str):
    spec = get_dataset_spec(dataset)
    literature = 65 if dataset == 'btxrd' else 9
    ids = [f'P{i:03d}' for i in range(literature)] + list(spec.location_ids)
    mapping = {
        name: [ids[i], ids[(i + len(spec.class_names)) % literature]]
        for i, name in enumerate(spec.class_names)
    }
    return spec, torch.randn(len(ids), 768), ids, mapping


@pytest.mark.parametrize('classes', [8, 9])
@pytest.mark.parametrize('length', [64, 256])
def test_token_attention_shape_and_padding(classes, length):
    head = TokenAttentionHead(classes).eval()
    image = torch.randn(2, 49, 1664)
    tokens = torch.randn(2, length, 768)
    mask = torch.ones(2, length, dtype=torch.bool)
    mask[0, 41:] = False
    with torch.no_grad():
        result = head(image, tokens, mask)
    assert result['logits'].shape == (2, classes)
    assert result['diag_attn'].shape == (2, classes, 49 + length)
    assert torch.equal(result['diag_attn'][0, :, 49 + 41:], torch.zeros_like(
        result['diag_attn'][0, :, 49 + 41:]))
    assert torch.allclose(result['diag_attn'].sum(-1), torch.ones(2, classes), atol=1e-6)


def test_token_attention_has_no_knowledge_inputs_or_buffers():
    signature = inspect.signature(TokenAttentionHead.forward)
    assert tuple(signature.parameters) == ('self', 'image_tokens', 'text_tokens', 'text_mask')
    names = dict(TokenAttentionHead(8).named_buffers())
    assert not {'Q', 'A', 'membership'} & names.keys()


@pytest.mark.parametrize('length', [64, 256])
def test_joint_fixed_query_attention_masks_padding(length):
    module = JointFixedQueryAttention().eval()
    image = torch.randn(2, 49, 1664)
    tokens = torch.randn(2, length, 768)
    mask = torch.ones(2, length, dtype=torch.bool)
    mask[0, 37:] = False
    with torch.no_grad():
        output, attn_img, attn_txt = module(torch.randn(12, 768), image, tokens, mask)
    assert output.shape == (2, 12, 768)
    assert attn_img.shape == (2, 8, 12, 49)
    assert attn_txt.shape == (2, 8, 12, length)
    assert torch.equal(attn_txt[0, :, :, 37:], torch.zeros_like(attn_txt[0, :, :, 37:]))
    total = torch.cat((attn_img, attn_txt), dim=-1).sum(-1)
    assert torch.allclose(total, torch.ones_like(total), atol=1e-6)


@pytest.mark.parametrize('dataset', ['btxrd', 'mimic9'])
def test_joint_m2_permutation_preserves_case_queries_and_membership(dataset):
    spec, original, ids, mapping = _inputs(dataset)
    seed = 17
    permuted, _ = permute_embeddings(original[:65] if dataset == 'btxrd' else original[:9], ids[:65] if dataset == 'btxrd' else ids[:9], seed)
    n_lit = permuted.shape[0]
    queries = torch.cat((permuted, original[n_lit:]))
    baseline = PropositionBranch(original, mapping, ids, dataset=spec.name, evidence_kv='joint')
    branch = PropositionBranch(queries, mapping, ids, dataset=spec.name, evidence_kv='joint')
    assert torch.equal(branch.Q[:n_lit], permuted)
    assert torch.equal(branch.Q[n_lit:], original[n_lit:])
    assert torch.equal(branch.membership, baseline.membership)
    assert tuple(branch.Q.shape) == (len(ids), 768)


def _load_explore(dataset, name, config_overrides, output_dir):
    folder = 'cv' if dataset == 'btxrd' else dataset
    path = ROOT / 'configs' / folder / 'explore' / f'{name}.yaml'
    cfg = load_config(path, config_overrides(output_dir=output_dir, run_name=name))
    return cfg


@pytest.mark.parametrize('dataset', ['btxrd', 'mimic9'])
@pytest.mark.parametrize('name', EXPLORE)
def test_one_cpu_train_step_and_encoder_gradient(
        dataset, name, config_overrides, tmp_path, monkeypatch):
    from test_integration import TinyImageEncoder

    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    cfg = _load_explore(dataset, name, config_overrides, tmp_path)
    spec, queries, ids, mapping = _inputs(dataset)
    model = BTXRDModel(cfg, queries, mapping, ids, pretrained=False)
    length = cfg.text.max_length
    image = torch.randn(2, 3, 32, 32)
    tokens = torch.randn(2, length, 768)
    mask = torch.ones(2, length, dtype=torch.bool)
    mask[0, -1] = False
    labels = torch.tensor([0, 1])
    output = model(image, text_tokens=tokens, text_mask=mask)
    if cfg.model.architecture == 'kb_multitask':
        model.proposition_branch.location_mask[:] = True
        locations = torch.zeros(2, spec.n_aux if hasattr(spec, 'n_aux') else len(spec.location_ids))
        loss, _ = multitask_loss(output, labels, model.proposition_branch, locations, cfg.loss)
    else:
        loss = F.cross_entropy(output['logits'], labels)
    assert torch.isfinite(loss)
    loss.backward()
    gradient = model.image_encoder.channel_scale.grad
    assert gradient is not None and gradient.count_nonzero() > 0


def test_m1a_checkpoint_round_trip(config_overrides, tmp_path, monkeypatch):
    from test_integration import TinyImageEncoder

    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    cfg = _load_explore('btxrd', 'm1a_densenet169_kbmt_attn', config_overrides, tmp_path)
    _, queries, ids, mapping = _inputs('btxrd')
    torch.manual_seed(7)
    model = BTXRDModel(cfg, queries, mapping, ids, pretrained=False).eval()
    image = torch.randn(2, 3, 32, 32)
    tokens = torch.randn(2, 64, 768)
    mask = torch.ones(2, 64, dtype=torch.bool)
    with torch.no_grad():
        expected = model(image, text_tokens=tokens, text_mask=mask)
    path = tmp_path / 'm1a.pt'
    torch.save(model.state_dict(), path)
    restored = BTXRDModel(cfg, queries, mapping, ids, pretrained=False).eval()
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    with torch.no_grad():
        observed = restored(image, text_tokens=tokens, text_mask=mask)
    assert torch.equal(observed['logits'], expected['logits'])


def test_old_checkpoint_config_defaults(config_overrides):
    cfg = load_config(ROOT / 'configs/cv/k0_densenet169_imgtxt.yaml',
                      config_overrides(), require_training_assets=False).to_dict()
    cfg['model'].pop('fusion')
    cfg['model'].pop('csra')
    cfg['model'].pop('evidence_kv')
    cfg['train'].pop('ema')
    migrated = migrate_config(cfg)
    assert migrated['model']['fusion'] == 'concat_pool'
    assert migrated['model']['csra'] == {'lam': 0.1, 'temperature': 1.0}
    assert migrated['model']['evidence_kv'] == 'separate'
    assert migrated['train']['ema'] == {'enabled': False, 'decay': 0.999}
    assert Config(migrated).model.fusion == 'concat_pool'


@pytest.mark.parametrize('dataset', ['btxrd', 'mimic9'])
def test_explore_parameter_counts(dataset, config_overrides, tmp_path, monkeypatch):
    from test_integration import TinyImageEncoder

    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    _, queries, ids, mapping = _inputs(dataset)
    encoder = sum(parameter.numel() for parameter in DenseNet169Encoder(pretrained=False).parameters())
    for name in EXPLORE:
        cfg = _load_explore(dataset, name, config_overrides, tmp_path)
        model = BTXRDModel(cfg, queries, mapping, ids, pretrained=False)
        diagnosis = sum(parameter.numel() for parameter in model.concat.parameters())
        proposition = (sum(parameter.numel() for parameter in model.proposition_branch.parameters())
                       if hasattr(model, 'proposition_branch') else 0)
        print(f'{dataset} {name}: encoder={encoder}, diagnosis={diagnosis}, proposition={proposition}')
        assert encoder > 0 and diagnosis > 0 and proposition >= 0


@pytest.mark.parametrize('overrides, message', [
    ({'model.fusion': 'token_attention'}, 'requires image_text_concat'),
    ({'model.evidence_kv': 'joint'}, 'requires kb_multitask'),
])
def test_experiment_switch_validation(overrides, message, config_overrides):
    values = config_overrides(**overrides)
    with pytest.raises(ValueError, match=message):
        load_config(ROOT / 'configs/cv/b0_densenet169.yaml', values)


def test_joint_aux_image_only_masks_text_and_gradients(config_overrides, tmp_path):
    _, queries, ids, mapping = _inputs('mimic9')
    branch = PropositionBranch(
        queries, mapping, ids, dataset='mimic9',
        aux_image_only=True, evidence_kv='joint').eval()
    image = torch.randn(2, 49, 1664, requires_grad=True)
    tokens = torch.randn(2, 64, 768, requires_grad=True)
    mask = torch.ones(2, 64, dtype=torch.bool)
    mask[0, -3:] = False
    output = branch(image, tokens, mask)
    case_weights = output['attn_txt'][:, :, branch.n_lit:, :]
    assert torch.equal(case_weights, torch.zeros_like(case_weights))
    case_image_mass = output['attn_img'][:, :, branch.n_lit:, :].sum(-1)
    assert torch.allclose(case_image_mass, torch.ones_like(case_image_mass), atol=1e-6)
    text_gradient, image_gradient = torch.autograd.grad(
        output['proposition_scores'][:, branch.n_lit:].sum(),
        (tokens, image))
    assert torch.equal(text_gradient, torch.zeros_like(text_gradient))
    assert image_gradient.count_nonzero() > 0
    for name in ('m1a_densenet169_kbmt_attn', 'm1b_densenet169_kbmt_jointkv'):
        cfg = _load_explore('mimic9', name, config_overrides, tmp_path)
        assert cfg.model.aux_image_only is True


def test_csra_zero_lambda_matches_concat():
    torch.manual_seed(7)
    concat = ImageTextConcat().eval()
    csra = CSRAImageTextConcat(lam=0.).eval()
    csra.load_state_dict(concat.state_dict())
    image = torch.randn(2, 49, 1664)
    tokens = torch.randn(2, 4, 768)
    mask = torch.tensor([[True, True, False, False]] * 2)
    with torch.no_grad():
        expected = concat(image.mean(1), tokens, mask)['logits']
        output = csra(image, tokens, mask)
    assert torch.allclose(output['logits'], expected)
    assert output['diag_attn'].shape == (2, 8, 49)


@pytest.mark.parametrize('tokens', [49, 144])
def test_csra_shapes_at_protocol_resolutions(tokens):
    head = CSRAImageTextConcat()
    output = head(
        torch.randn(2, tokens, 1664),
        torch.randn(2, 4, 768),
        torch.ones(2, 4, dtype=torch.bool),
    )
    assert output['logits'].shape == (2, 8)
    assert output['diag_attn'].shape == (2, 8, tokens)
    assert torch.allclose(output['diag_attn'].sum(-1), torch.ones(2, 8), atol=1e-6)


def test_eca_gap_shape_and_parameter_delta():
    baseline = ImageTextConcat()
    eca = ECAGapImageTextConcat()
    output = eca(
        torch.randn(2, 1664),
        torch.randn(2, 4, 768),
        torch.ones(2, 4, dtype=torch.bool),
    )
    assert output['logits'].shape == (2, 8)
    assert (sum(p.numel() for p in eca.parameters())
            == sum(p.numel() for p in baseline.parameters()) + 5)


@pytest.mark.parametrize(
    'name', ['k0c_densenet169_csra', 'k0e_densenet169_eca'])
def test_new_head_parameter_counts(name, config_overrides, monkeypatch):
    from test_integration import TinyImageEncoder

    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    base = BTXRDModel(
        load_config(ROOT / 'configs/cv/k0_densenet169_imgtxt.yaml', config_overrides()),
        pretrained=False,
    )
    model = BTXRDModel(
        load_config(ROOT / f'configs/cv/explore/{name}.yaml', config_overrides()),
        pretrained=False,
    )
    delta = 0 if name.endswith('csra') else 5
    assert (sum(p.numel() for p in model.parameters())
            == sum(p.numel() for p in base.parameters()) + delta)


@pytest.mark.parametrize('name, fusion, size, batch, accum', [
    ('k0c_densenet169_csra', 'csra', 224, 32, 1),
    ('m1c_densenet169_kbmt_csra', 'csra', 224, 32, 1),
    ('k0e_densenet169_eca', 'eca_gap', 224, 32, 1),
    ('m1e_densenet169_kbmt_eca', 'eca_gap', 224, 32, 1),
    ('k0r_densenet169_r384', 'concat_pool', 384, 16, 2),
    ('m1r_densenet169_kbmt_r384', 'concat_pool', 384, 16, 2),
])
def test_new_explore_configs(name, fusion, size, batch, accum, config_overrides):
    path = ROOT / f'configs/cv/explore/{name}.yaml'
    assert path.read_text(encoding='utf-8').splitlines()[0] == (
        '# EXPLORE — không dùng cho kết quả luận văn đã khóa')
    overrides = config_overrides()
    overrides.pop('data.batch_size')
    cfg = load_config(path, overrides)
    assert cfg.model.fusion == fusion
    assert cfg.data.input_size == size
    assert cfg.data.batch_size == batch
    assert cfg.train.grad_accum == accum
    assert cfg.train.ema.enabled is True


@pytest.mark.parametrize('overrides, message', [
    ({'model.fusion': 'csra', 'model.backbone': 'resnet50'},
     'requires densenet169'),
    ({'model.csra.lam': -1}, 'model.csra.lam'),
    ({'model.csra.temperature': 0}, 'model.csra.temperature'),
    ({'train.ema.decay': 1}, 'train.ema.decay'),
])
def test_explore_numeric_validation(overrides, message, config_overrides):
    with pytest.raises(ValueError, match=message):
        load_config(
            ROOT / 'configs/cv/k0_densenet169_imgtxt.yaml',
            config_overrides(**overrides),
        )


@pytest.mark.parametrize('num_tokens', [49, 144])
def test_kcsra_attention_and_logits(num_tokens):
    _, queries, ids, mapping = _inputs('btxrd')
    branch = PropositionBranch(queries, mapping, ids)
    head = KnowledgeCSRAImageTextConcat(
        branch.Q, branch.membership, lam=.3, temperature=1.7)
    image = torch.randn(2, num_tokens, 1664)
    tokens = torch.randn(2, 4, 768)
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    result = head(image, tokens, mask)
    expected_queries = torch.stack([
        branch.Q[:branch.n_lit][row].mean(0) for row in branch.membership
    ])
    assert torch.equal(head.class_queries, expected_queries)
    assert dict(head.named_buffers())['class_queries'] is head.class_queries
    assert not head.class_queries.requires_grad
    assert all(parameter is not head.class_queries for parameter in head.parameters())
    guidance = torch.einsum('cd,bnd->bcn', head.projection(expected_queries), image) / (1664 ** .5)
    expected_attn = (1.7 * guidance).softmax(-1)
    scores = torch.einsum('cd,bnd->bcn', head.classifier.weight[:, :1664], image)
    base = ImageTextConcat.forward(head, image.mean(1), tokens, mask)['logits']
    assert result['diag_attn'].shape == (2, 8, num_tokens)
    assert result['logits'].shape == (2, 8)
    assert torch.allclose(result['diag_attn'], expected_attn)
    assert torch.allclose(result['diag_attn'].sum(-1), torch.ones(2, 8), atol=1e-6)
    assert torch.allclose(result['logits'], base + .3 * (expected_attn * scores).sum(-1))
    result['logits'].sum().backward()
    assert head.projection.weight.grad is not None
    assert head.projection.weight.grad.count_nonzero() > 0


def test_kcsra_zero_lambda_matches_concat():
    _, queries, ids, mapping = _inputs('btxrd')
    branch = PropositionBranch(queries, mapping, ids)
    concat = ImageTextConcat().eval()
    head = KnowledgeCSRAImageTextConcat(branch.Q, branch.membership, lam=0.).eval()
    head.text.load_state_dict(concat.text.state_dict())
    head.classifier.load_state_dict(concat.classifier.state_dict())
    image = torch.randn(2, 49, 1664)
    tokens = torch.randn(2, 4, 768)
    mask = torch.tensor([[True, True, False, False]] * 2)
    with torch.no_grad():
        expected = concat(image.mean(1), tokens, mask)['logits']
        actual = head(image, tokens, mask)['logits']
    assert torch.equal(actual, expected)


def test_kcsra_model_config_and_parameter_delta(config_overrides, monkeypatch):
    from btxrd.training.ema import ModelEMA
    from test_integration import TinyImageEncoder

    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    _, queries, ids, mapping = _inputs('btxrd')
    base_cfg = load_config(ROOT / 'configs/cv/m1_densenet169_kbmt.yaml', config_overrides())
    path = ROOT / 'configs/cv/explore/m1k_densenet169_kbmt_kcsra.yaml'
    assert path.read_text(encoding='utf-8').splitlines()[0] == (
        '# EXPLORE — không dùng cho kết quả luận văn đã khóa')
    cfg = load_config(path, config_overrides())
    assert cfg.model.fusion == 'kcsra' and cfg.train.ema.enabled
    base = BTXRDModel(base_cfg, queries, mapping, ids, pretrained=False)
    model = BTXRDModel(cfg, queries, mapping, ids, pretrained=False)
    assert (sum(p.numel() for p in model.parameters())
            == sum(p.numel() for p in base.parameters()) + 768 * 1664 + 1664)
    image = torch.randn(2, 3, 32, 32)
    tokens = torch.randn(2, 4, 768)
    mask = torch.ones(2, 4, dtype=torch.bool)
    output = model(image, text_tokens=tokens, text_mask=mask)
    assert output['diag_attn'].shape == (2, 8, 49)
    output['logits'].sum().backward()
    assert model.image_encoder.channel_scale.grad.count_nonzero() > 0
    restored = BTXRDModel(cfg, queries, mapping, ids, pretrained=False)
    restored.load_state_dict(model.state_dict())
    assert torch.equal(restored.concat.class_queries, model.concat.class_queries)
    ema = ModelEMA(model, .999)
    for _ in range(5):
        ema.update(model)
    assert torch.equal(ema.model.proposition_branch.Q, model.proposition_branch.Q)
    assert torch.equal(ema.model.concat.class_queries, model.concat.class_queries)
    restored.load_state_dict(ema.model.state_dict())


@pytest.mark.parametrize('base, overrides, message', [
    ('k0_densenet169_imgtxt', {'model.fusion': 'kcsra'}, 'requires kb_multitask'),
    ('b0_densenet169', {'model.fusion': 'kcsra'}, 'requires kb_multitask'),
    ('m1_densenet169_kbmt', {'model.fusion': 'kcsra', 'model.backbone': 'resnet50'},
     'requires densenet169'),
])
def test_kcsra_validation(base, overrides, message, config_overrides):
    with pytest.raises(ValueError, match=message):
        load_config(ROOT / f'configs/cv/{base}.yaml', config_overrides(**overrides))


def test_kcsra_queries_follow_configured_permutation(config_overrides, monkeypatch):
    from btxrd.training.trainer import _build_model_inputs
    from test_integration import TinyImageEncoder

    monkeypatch.setattr('btxrd.models.model.DenseNet169Encoder', TinyImageEncoder)
    monkeypatch.setattr('btxrd.data.locations.load_location_embeddings',
                        lambda *args, **kwargs: torch.randn(15, 768))
    path = ROOT / 'configs/cv/explore/m1k_densenet169_kbmt_kcsra.yaml'
    models = []
    for seed in (None, 17):
        cfg = load_config(path, config_overrides(**{'knowledge.embedding_permutation_seed': seed}))
        queries, ids, mapping, _ = _build_model_inputs(cfg)
        models.append(BTXRDModel(cfg, queries, mapping, ids, pretrained=False))
    original, shuffled = models
    assert torch.equal(original.proposition_branch.membership, shuffled.proposition_branch.membership)
    assert not torch.equal(original.concat.class_queries, shuffled.concat.class_queries)
    for model in models:
        branch = model.proposition_branch
        expected = torch.stack([branch.Q[:branch.n_lit][row].mean(0) for row in branch.membership])
        assert torch.equal(model.concat.class_queries, expected)
