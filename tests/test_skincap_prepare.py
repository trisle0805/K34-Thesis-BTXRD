import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from btxrd.datasets import SKINCAP_CLASS_NAMES
from scripts.skincap.prepare import _convert_kb, _select_skincon, prepare


CLASSES = list(SKINCAP_CLASS_NAMES)
SKINCON = ["Vesicle", *[f"Sign {index:02d}" for index in range(2, 48)], "Cyst"]


def _p1_kb():
    result = []
    for index, class_name in enumerate(CLASSES):
        propositions = []
        if index == 0:
            propositions.append({
                "proposition_id": "negative",
                "category": "absent",
                "canonicalDescription": "This finding is absent.",
                "polarity": -1,
                "sourceExcerpt": "not present",
            })
        propositions.append({
            "proposition_id": f"shared-{index}",
            "category": "clinical",
            "canonicalDescription": "A   shared finding is present.",
            "polarity": 1,
            "sourceExcerpt": [f"excerpt {index}"],
        } if index < 2 else {
            "proposition_id": f"positive-{index}",
            "category": "clinical",
            "canonicalDescription": f"Finding {index} is present.",
            "polarity": 1,
            "sourceExcerpt": f"excerpt {index}",
        })
        result.append({
            "disease_id": class_name,
            "sourceReference": {"title": f"Source {index}"},
            "propositions": propositions,
        })
    return result


def _prepare_inputs(root: Path):
    split_dir = root / "splits"
    image_dir = root / "images"
    split_dir.mkdir()
    image_dir.mkdir()
    rows = {
        "train": [
            ("train_0.png", CLASSES[0], "caption   zero"),
            ("train_1.png", CLASSES[1], "caption one"),
            ("train_2.png", CLASSES[2], "caption two"),
            ("train_3.png", CLASSES[3], "caption three"),
        ],
        "val": [("val_0.png", CLASSES[0], "validation caption")],
        "test": [("test_0.png", CLASSES[1], "test caption")],
    }
    for split, items in rows.items():
        table = {
            "skincap_file_path": [item[0] for item in items],
            "caption_zh_polish_en": [item[2] for item in items],
        }
        for class_name in CLASSES:
            table[class_name] = [int(item[1] == class_name) for item in items]
        pd.DataFrame(table).to_csv(split_dir / f"skincap_47_{split}.csv", index=False)
        for index, item in enumerate(items):
            size = (14 + index, 8 + index)
            Image.new("RGB", size, (200, 20 + index, 40)).save(image_dir / item[0])

    master_rows = []
    for split_items in rows.values():
        for filename, _, _ in split_items:
            values = [1 if Path(filename).stem.endswith(("0", "2")) else 0 for _ in SKINCON]
            master_rows.append({
                "skincap_file_path": filename,
                **dict(zip(SKINCON, values)),
                "Do not consider this image": 0,
            })
    master = root / "master.csv"
    pd.DataFrame(master_rows).to_csv(master, index=False)
    p1 = root / "kb.json"
    p1.write_text(json.dumps(_p1_kb()), encoding="utf-8")
    return split_dir, master, p1, image_dir


def test_prepare_converts_kb_and_preserves_rgb_cache(tmp_path):
    split_dir, master, p1, image_dir = _prepare_inputs(tmp_path)
    out = tmp_path / "drive-output"
    manifest = prepare(split_dir, master, p1, image_dir, out, min_count=1)

    splits = pd.read_csv(out / "01_prep" / "splits.csv")
    assert splits["image_id"].tolist() == [
        "train_0", "train_1", "train_2", "train_3", "val_0", "test_0"
    ]
    assert pd.read_csv(out / "01_prep" / "text_caption.csv").text.iloc[0] == "caption zero"
    labels = pd.read_csv(out / "01_prep" / "skincon_labels.csv")
    assert list(labels.columns[1:]) == [f"L{index:02d}" for index in range(1, 49)]
    assert manifest["skincon_columns_dropped"] == []

    kb = json.loads((out / "02_kb" / "skincap_kb_47class.json").read_text(encoding="utf-8"))
    assert kb["classes"] == CLASSES
    assert not any(item["id"] == "negative" for item in kb["propositions"])
    shared = next(item for item in kb["propositions"] if item["text"] == "A shared finding is present.")
    assert shared["role"] == "shared"
    assert shared["classes"] == CLASSES[:2]
    assert shared["source_proposition_ids"] == ["shared-0", "shared-1"]
    assert manifest["propositions_dropped"] == 1
    excerpt_frame = pd.read_csv(out / "02_kb" / "propositions_skincap.csv")
    assert len(excerpt_frame) == len(kb["propositions"])
    assert json.loads(excerpt_frame.loc[0, "source_excerpt"]) == ["excerpt 0", "excerpt 1"]

    with Image.open(out / "03_cache" / "images_512" / "train_0.png") as cached:
        assert cached.mode == "RGB"
        assert cached.size == (512, 512)
        assert cached.getpixel((0, 0)) == (0, 0, 0)
    assert set(manifest["sha256"]) == {
        "01_prep/splits.csv",
        "01_prep/text_caption.csv",
        "01_prep/skincon_labels.csv",
        "02_kb/skincon_propositions_v1.csv",
        "02_kb/skincap_kb_47class.json",
        "02_kb/propositions_skincap.csv",
    }
    assert manifest["cache_images_created"] == 6
    assert prepare(split_dir, master, p1, image_dir, out, min_count=1)["cache_images_skipped"] == 6


def test_skincon_threshold_selects_by_train_counts():
    split_frame = pd.DataFrame({
        "source_file": ["a", "b", "c", "d"],
        "split": ["train", "train", "val", "test"],
    })
    master = pd.DataFrame({
        "one": [0, 1, 1, 0],
        "two": [1, 1, 0, 0],
        "three": [0, 0, 1, 1],
    }, index=["a", "b", "c", "d"])
    kept, dropped = _select_skincon(split_frame, master, list(master.columns), min_count=1)
    assert kept == ["one"]
    assert dropped == ["two", "three"]


def test_convert_kb_rejects_wrong_class_order(tmp_path):
    kb = _p1_kb()
    kb[0], kb[1] = kb[1], kb[0]
    with pytest.raises(ValueError, match="disease_id order"):
        # The public prepare path must reject this before loading KB output.
        from scripts.skincap.prepare import _load_p1_kb

        target = tmp_path / "_wrong-order.json"
        target.write_text(json.dumps(kb), encoding="utf-8")
        try:
            _load_p1_kb(target, CLASSES)
        finally:
            target.unlink()


def test_convert_kb_drops_negative_and_merges_exact_text():
    kb, excerpts, dropped = _convert_kb(_p1_kb(), CLASSES)
    assert dropped == 1
    assert len(kb["propositions"]) == 46
    assert kb["prototypes"][CLASSES[0]] == kb["prototypes"][CLASSES[1]][:1]
    assert json.loads(excerpts.iloc[0]["classes"]) == CLASSES[:2]


@pytest.mark.parametrize(
    "config_name",
    ["b0_densenet169.yaml", "m1_densenet169_kbmt.yaml"],
)
def test_skincap_cpu_one_epoch_and_evaluation(tmp_path, monkeypatch, config_name):
    import sys

    import torch

    from btxrd.config import load_config
    from btxrd.data.locations import location_definition
    from btxrd.knowledge.kb import load_kb
    from btxrd.knowledge.text_encoder import save_text_embedding_cache
    from btxrd.training.trainer import train
    from btxrd.utils.io import sha256_file
    from scripts.evaluate import main as evaluate
    from test_integration import TinyImageEncoder

    split_dir, master, p1, image_dir = _prepare_inputs(tmp_path)
    out = tmp_path / "drive-output"
    prepare(split_dir, master, p1, image_dir, out, min_count=1)
    kb_path = out / "02_kb" / "skincap_kb_47class.json"
    text_path = out / "01_prep" / "text_caption.csv"
    ids = pd.read_csv(text_path).image_id.astype(str).tolist()
    token_cache = tmp_path / "text_tokens_256.pt"
    torch.save({
        "image_ids": ids,
        "tokens": torch.zeros(len(ids), 256, 768, dtype=torch.float16),
        "mask": torch.ones(len(ids), 256, dtype=torch.bool),
        "encoder_name": "ncbi/MedCPT-Query-Encoder",
        "max_length": 256,
        "text_csv_sha256": sha256_file(text_path),
    }, token_cache)
    kb = load_kb(kb_path, [], CLASSES, dataset="skincap")
    embedding_cache = tmp_path / "text_embeddings.pt"
    save_text_embedding_cache(
        embedding_cache,
        kb,
        torch.zeros(len(kb.all_ids), 768),
        "ncbi/MedCPT-Query-Encoder",
        64,
    )
    location_csv = out / "02_kb" / "skincon_propositions_v1.csv"
    location_cache = tmp_path / "location_queries.pt"
    location_payload = location_definition(location_csv, "skincap")
    location_payload["embeddings"] = torch.zeros(len(location_payload["ids"]), 768)
    torch.save(location_payload, location_cache)

    root = Path(__file__).resolve().parents[1]
    run_root = tmp_path / "runs"
    run_name = config_name.removesuffix(".yaml")
    overrides = {
        "paths.image_dir": str(out / "03_cache" / "images_512"),
        "paths.splits_csv": str(out / "01_prep" / "splits.csv"),
        "paths.output_dir": str(run_root),
        "paths.kb_json": str(kb_path),
        "paths.text_csv": str(text_path),
        "paths.text_token_cache": str(token_cache),
        "paths.text_embedding_cache": str(embedding_cache),
        "paths.location_csv": str(location_csv),
        "paths.location_labels_csv": str(out / "01_prep" / "skincon_labels.csv"),
        "knowledge.location_query_cache": str(location_cache),
        "run.name": run_name,
        "train.epochs": 1,
        "train.amp": False,
        "model.pretrained": False,
        "data.batch_size": 2,
        "data.num_workers": 0,
        "data.pin_memory": False,
        "debug.limit_per_split": 2,
    }
    if config_name == "b0_densenet169.yaml":
        for key in (
            "paths.text_csv",
            "paths.text_token_cache",
            "paths.text_embedding_cache",
            "paths.location_csv",
            "paths.location_labels_csv",
            "knowledge.location_query_cache",
        ):
            overrides.pop(key)
    cfg = load_config(root / "configs" / "skincap" / config_name, overrides)
    monkeypatch.setattr("btxrd.models.model.DenseNet169Encoder", TinyImageEncoder)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = train(cfg)
    run_dir = Path(result["run_dir"])
    assert {"best.pt", "run_info.json"} <= {path.name for path in run_dir.iterdir()}
    evaluation_dir = run_dir / "evaluation_best"
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py",
        "--config", str(root / "configs" / "skincap" / config_name),
        "--checkpoint", str(run_dir / "best.pt"),
        "--out", str(evaluation_dir),
        "--set", *[f"{key}={json.dumps(value)}" for key, value in overrides.items()],
    ])
    evaluate()
    assert {"predictions_test.csv", "metrics_test.json"} <= {
        path.name for path in evaluation_dir.iterdir()
    }
