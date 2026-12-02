import json
from pathlib import Path

import pandas as pd
import pytest

from btxrd.config import load_config
from btxrd.datasets import SKINCAP_CLASS_NAMES, get_dataset_spec, resolve_dataset_spec


ROOT = Path(__file__).resolve().parents[1]


def test_skincap_registry_and_protocol(config_overrides, tmp_path):
    spec = get_dataset_spec("skincap")
    assert spec.class_names == SKINCAP_CLASS_NAMES
    assert len(spec.class_names) == 47
    assert spec.location_ids == ()
    assert spec.normal_class is None
    for name in ("b0_densenet169.yaml", "k0_densenet169_imgtxt.yaml", "m1_densenet169_kbmt.yaml"):
        cfg = load_config(ROOT / "configs" / "skincap" / name, config_overrides(output_dir=tmp_path))
        assert cfg.data.dataset == "skincap"
        assert cfg.data.columns.split == "split"
        assert cfg.train.epochs == 30
        assert cfg.train.step_size == 8
        assert cfg.text.max_length == 256


def test_skincap_resolves_dynamic_location_ids_and_rejects_wrong_kb_order(
    config_overrides, tmp_path
):
    splits = tmp_path / "splits.csv"
    pd.DataFrame({
        "image_id": ["sample"],
        "class8": [SKINCAP_CLASS_NAMES[0]],
        "split": ["train"],
    }).to_csv(splits, index=False)
    locations = tmp_path / "locations.csv"
    pd.DataFrame({
        "id": ["L01", "L02"],
        "name": ["Plaque", "Pustule"],
        "text": ["A plaque is present.", "A pustule is present."],
    }).to_csv(locations, index=False)
    kb_path = tmp_path / "kb.json"
    kb_path.write_text(json.dumps({"classes": list(SKINCAP_CLASS_NAMES)}), encoding="utf-8")
    cfg = load_config(
        ROOT / "configs" / "skincap" / "m1_densenet169_kbmt.yaml",
        config_overrides(**{
            "paths.splits_csv": str(splits),
            "paths.location_csv": str(locations),
            "paths.kb_json": str(kb_path),
        }),
    )
    spec = resolve_dataset_spec(cfg)
    assert spec.class_names == SKINCAP_CLASS_NAMES
    assert spec.location_ids == ("L01", "L02")

    kb_path.write_text(
        json.dumps({"classes": list(reversed(SKINCAP_CLASS_NAMES))}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="registry order"):
        resolve_dataset_spec(cfg)


def test_skincap_b0_requires_kb_and_ignores_split_row_order(config_overrides, tmp_path):
    splits = tmp_path / 'splits.csv'
    pd.DataFrame({'image_id': [str(i) for i in range(47)],
                  'class8': list(reversed(SKINCAP_CLASS_NAMES)),
                  'split': ['train'] * 47}).to_csv(splits, index=False)
    path = ROOT / 'configs' / 'skincap' / 'b0_densenet169.yaml'
    with pytest.raises(ValueError, match='paths.kb_json'):
        load_config(path, config_overrides(**{'paths.kb_json': None}))
    kb = tmp_path / 'prepared_skincap_kb.json'
    cfg = load_config(path, config_overrides(**{'paths.kb_json': str(kb), 'paths.splits_csv': str(splits)}))
    with pytest.raises(ValueError, match='prepared paths.kb_json'):
        resolve_dataset_spec(cfg)
    kb.write_text(json.dumps({'classes': list(SKINCAP_CLASS_NAMES)}), encoding='utf-8')
    assert resolve_dataset_spec(cfg).class_names == SKINCAP_CLASS_NAMES
