"""Checkpoint-driven prediction isolated from training and test leakage."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from btxrd.config import Config, migrate_config
from btxrd.datasets import resolve_dataset_spec
from btxrd.data.dataset import build_dataloaders
from btxrd.knowledge.kb import load_kb
from btxrd.knowledge.text_encoder import load_text_embeddings
from btxrd.knowledge.permutation import permute_embeddings
from btxrd.models.model import BTXRDModel
from btxrd.training.checkpoint import load_checkpoint


_ARCHITECTURE_KEYS = (
    "model",
    "metadata",
    "knowledge",
    "data.columns",
    "data.image_ext",
    "data.input_size",
    "data.preprocessing",
)
_RUNTIME_KEYS = (
    "paths",
    "data.batch_size",
    "data.num_workers",
    "data.pin_memory",
    "data.expected_split_counts",
    "debug",
)


def _get_dotted(data: dict[str, Any], key: str) -> Any:
    value: Any = data
    for part in key.split("."):
        value = value[part]
    return value


def _set_dotted(data: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    current = data
    for part in parts[:-1]:
        current = current[part]
    current[parts[-1]] = value


def _prediction_config(runtime_cfg, checkpoint_config: dict[str, Any]) -> Config:
    checkpoint_config = migrate_config(checkpoint_config)
    runtime = runtime_cfg.to_dict()
    if runtime['model']['backbone'] == 'skelex':
        runtime['model']['skelex']['vit_config'] = checkpoint_config['model']['skelex']['vit_config']
    mismatches = [key for key in _ARCHITECTURE_KEYS if _get_dotted(runtime, key) != _get_dotted(checkpoint_config, key)]
    for key, default in (('data.dataset', 'btxrd'), ('text.max_length', 64)):
        if runtime_cfg.get_path(key, default) != Config(checkpoint_config).get_path(key, default):
            mismatches.append(key)
    if mismatches:
        raise ValueError(f"Prediction architecture differs from checkpoint at: {', '.join(mismatches)}")
    resolved = copy.deepcopy(checkpoint_config)
    for key in _RUNTIME_KEYS:
        _set_dotted(resolved, key, copy.deepcopy(_get_dotted(runtime, key)))
    return Config(resolved, runtime_cfg.source_path)


def _verify_optional_knowledge(cfg, checkpoint: dict[str, Any]) -> None:
    kb_path = cfg.paths.kb_json
    cache_path = cfg.paths.text_embedding_cache
    if kb_path:
        spec = resolve_dataset_spec(cfg)
        kb = load_kb(kb_path, cfg.knowledge.exclude_ids, list(spec.class_names), dataset=spec.name)
        if kb.ids != checkpoint.get("kb_ids") or kb.sha256 != checkpoint.get("kb_sha256"):
            raise ValueError("Provided KB does not match checkpoint kb_ids/sha256")
        if cache_path:
            cached = load_text_embeddings(cache_path, kb, cfg.knowledge.text_encoder_name)
            cached, _ = permute_embeddings(cached, kb.ids, cfg.knowledge.embedding_permutation_seed)
            expected = checkpoint["model_buffers"]["text_embeddings"]
            if cached.shape != expected.shape or not torch.equal(cached, expected):
                raise ValueError("Provided text embedding cache does not match checkpoint embeddings")
    elif cache_path:
        raise ValueError("paths.text_embedding_cache cannot be verified without paths.kb_json")


def predict(cfg, checkpoint_path: str | Path, split: str = "test", return_extras: bool = False):
    checkpoint = load_checkpoint(checkpoint_path, "cpu")
    resolved = _prediction_config(cfg, checkpoint["config"])
    spec = resolve_dataset_spec(resolved)
    if spec.name == 'skincap' and checkpoint.get('class_names') != list(spec.class_names):
        raise ValueError('SkinCAP checkpoint class order mismatch')
    if resolved.get_path('model.architecture', 'legacy') == 'pg':
        buffers = checkpoint.get('model_buffers', {})
        state = checkpoint['model_state']
        for name in ('Q', 'A'):
            if name not in buffers or f'pg.{name}' not in state or not torch.equal(buffers[name], state[f'pg.{name}']):
                raise ValueError(f'Checkpoint PG {name} buffers disagree')
        if not torch.equal(buffers['Q'], buffers['text_embeddings']):
            raise ValueError('Checkpoint PG query embeddings disagree')
    if resolved.model.backbone == 'skelex':
        saved = resolved.to_dict()
        saved['model']['skelex']['vit_config'] = checkpoint['vit_config']
        resolved = Config(saved, resolved.source_path)
    if resolved.get_path('model.architecture') == 'kb_multitask':
        from btxrd.training.trainer import _build_model_inputs
        embeddings, _, _, _ = _build_model_inputs(resolved, checkpoint)
    elif resolved.model.use_knowledge or resolved.model.use_pecl:
        _verify_optional_knowledge(resolved, checkpoint)
        embeddings = checkpoint.get("model_buffers", {}).get("text_embeddings")
        if embeddings is None:
            raise ValueError("Knowledge checkpoint is missing embedded text_embeddings")
    else:
        embeddings = None
    data = build_dataloaders(resolved, (split,), checkpoint.get("metadata_stats"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BTXRDModel(
        resolved,
        embeddings,
        checkpoint.get("class_to_ids"),
        checkpoint.get("kb_ids"),
        pretrained=False,
    ).to(device)
    if model.architecture == 'kb_multitask':
        buffers = checkpoint['model_buffers']
        for name in ('membership', 'location_mask'):
            value = buffers.get(name)
            saved = checkpoint['model_state'].get(f'proposition_branch.{name}')
            if value is None or saved is None or not torch.equal(value, saved):
                raise ValueError(f'Checkpoint multitask {name} mismatch')
        mask = buffers['location_mask']
        if mask.dtype != torch.bool or mask.shape != (len(spec.location_ids),):
            raise ValueError('Checkpoint multitask location_mask mismatch')
        model.proposition_branch.location_mask.copy_(mask)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image_ids: list[str] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    probabilities: list[np.ndarray] = []
    cross_attn: list[np.ndarray] = []
    aggregation: list[np.ndarray] = []
    decoder_extras = {key: [] for key in ('class_attn_weights', 'logits_img', 'logits_kb', 'proposition_scores', 'class_pool_weights', 'kb_class_scores')}
    with torch.no_grad():
        for batch in data.loaders[split]:
            image = batch["image"].to(device, non_blocking=True)
            metadata = batch.get("meta")
            if metadata is not None:
                metadata = metadata.to(device, non_blocking=True)
            text_kwargs = {key: batch[key].to(device) for key in ('text_tokens', 'text_mask') if key in batch}
            output = model(image, metadata, **text_kwargs)
            for key, values in decoder_extras.items():
                if key in output:
                    values.append(output[key].cpu().numpy())
            prob = output["logits"].softmax(dim=1)
            prediction = prob.argmax(dim=1)
            image_ids.extend(batch["image_id"])
            y_true.extend(batch["label"].tolist())
            y_pred.extend(prediction.cpu().tolist())
            probabilities.append(prob.cpu().numpy())
            if "cross_attn_weights" in output:
                cross_attn.append(output["cross_attn_weights"].cpu().numpy())
            if output.get("aggregation_weights") is not None:
                aggregation.append(output["aggregation_weights"].cpu().numpy())

    probability_array = np.concatenate(probabilities, axis=0)
    frame = pd.DataFrame({
        "image_id": image_ids,
        "y_true": y_true,
        "y_pred": y_pred,
        "true_class": [spec.class_names[index] for index in y_true],
        "pred_class": [spec.class_names[index] for index in y_pred],
    })
    for index, name in enumerate(spec.class_names):
        frame[f"p_{name}"] = probability_array[:, index]
    if not return_extras:
        return frame
    extras = {
        "aggregation_weights": np.concatenate(aggregation) if aggregation else None,
        "cross_attn_weights": np.concatenate(cross_attn) if cross_attn else None,
        "kb_ids": checkpoint.get("kb_ids") if resolved.model.use_knowledge else None,
    }
    extras.update({key: np.concatenate(values) for key, values in decoder_extras.items() if values})
    if model.architecture == 'kb_multitask':
        from btxrd.training.proposition_metrics import auxiliary_auroc
        locations = np.stack([data.loaders[split].dataset.locations[item].numpy() for item in image_ids])
        tumor = np.asarray([spec.class_names[i] != spec.normal_class for i in y_true])
        scores = extras['proposition_scores']
        from sklearn.metrics import accuracy_score, f1_score
        kb_predictions = extras['kb_class_scores'].argmax(1)
        extras['auxiliary_metrics'] = {'kb_set': {'accuracy': float(accuracy_score(y_true, kb_predictions)),
                          'macro_f1': float(f1_score(y_true, kb_predictions, labels=list(range(len(spec.class_names))), average='macro', zero_division=0))},
                                      'location': auxiliary_auroc(locations[tumor], scores[tumor, model.proposition_branch.n_lit:])}
    if hasattr(model, 'knowledge_logit_scale'):
        extras['beta'] = model.knowledge_logit_scale.detach().cpu().numpy()
    return frame, extras
