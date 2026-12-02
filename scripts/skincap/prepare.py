"""Prepare SkinCAP splits, knowledge, captions, labels, and RGB image cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageOps

from btxrd.datasets import SKINCAP_CLASS_NAMES
from btxrd.knowledge.kb import load_kb


SPLITS = ("train", "val", "test")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _collapse_whitespace(value: Any) -> str:
    return " ".join(str(value).split())


def _source_excerpts(value: Any) -> list[str]:
    values = value if isinstance(value, list) else [value]
    if not values or any(not isinstance(item, str) or not item.strip() for item in values):
        raise ValueError("P1 KB sourceExcerpt must be a string or a nonempty list of strings")
    return [str(item) for item in values]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_split(path: Path, split: str, expected_classes: list[str] | None) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(path)
    if len(frame.columns) < 3:
        raise ValueError(f"{path.name} must contain image, caption, and class columns")
    if list(frame.columns[:2]) != ["skincap_file_path", "caption_zh_polish_en"]:
        raise ValueError(f"{path.name} has unexpected leading columns")
    filename_column, caption_column = ("skincap_file_path", "caption_zh_polish_en")
    classes = [str(column) for column in frame.columns[2:]]
    if len(classes) != 47:
        raise ValueError(f"{path.name} must define exactly 47 classes")
    if len(classes) != len(set(classes)):
        raise ValueError(f"{path.name} has duplicate class columns")
    if expected_classes is not None and classes != expected_classes:
        raise ValueError("SkinCAP split files do not have the same class-column order")
    numeric = frame.iloc[:, 2:].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not numeric.isin([0, 1]).all().all():
        raise ValueError(f"{path.name} class columns must contain strict 0/1 values")
    if not numeric.sum(axis=1).eq(1).all():
        raise ValueError(f"{path.name} must contain exactly one positive class per row")
    captions = frame[caption_column]
    if captions.isna().any() or not captions.astype(str).map(str.strip).ne("").all():
        raise ValueError(f"{path.name} contains an empty caption")
    filenames = frame[filename_column]
    if filenames.isna().any() or not filenames.astype(str).map(str.strip).ne("").all():
        raise ValueError(f"{path.name} contains an empty image filename")
    if filenames.astype(str).duplicated().any():
        raise ValueError(f"{path.name} contains duplicate image filenames")
    result = pd.DataFrame({
        "source_file": filenames.astype(str),
        "image_id": filenames.astype(str).map(lambda value: Path(value).stem),
        "class8": numeric.idxmax(axis=1),
        "split": split,
        "text": captions.astype(str).map(_collapse_whitespace),
    })
    if result["image_id"].duplicated().any():
        raise ValueError(f"{path.name} image IDs collide after removing extensions")
    return result, classes


def _load_splits(split_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    combined: list[pd.DataFrame] = []
    classes: list[str] | None = None
    for split in SPLITS:
        frame, found = _read_split(split_dir / f"skincap_47_{split}.csv", split, classes)
        classes = found
        combined.append(frame)
    joined = pd.concat(combined, ignore_index=True)
    if joined["image_id"].duplicated().any() or joined["source_file"].duplicated().any():
        raise ValueError("SkinCAP train, validation, and test splits must not overlap")
    assert classes is not None
    if classes != list(SKINCAP_CLASS_NAMES):
        raise ValueError("SkinCAP split class columns must match the registry order")
    return joined, classes


def _load_master(path: Path, split_frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(path)
    if "skincap_file_path" not in frame:
        raise ValueError("Master CSV is missing skincap_file_path")
    if frame["skincap_file_path"].isna().any() or frame["skincap_file_path"].astype(str).duplicated().any():
        raise ValueError("Master CSV image filenames must be non-null and unique")
    if "Vesicle" not in frame or "Cyst" not in frame:
        raise ValueError("Master CSV must contain the Vesicle-to-Cyst SkinCon range")
    start = frame.columns.get_loc("Vesicle")
    end = frame.columns.get_loc("Cyst")
    if end < start:
        raise ValueError("Master CSV SkinCon columns are out of order")
    columns = [
        str(column) for column in frame.columns[start:end + 1]
        if column != "Do not consider this image"
    ]
    if len(columns) != 48 or len(columns) != len(set(columns)):
        raise ValueError("Master CSV must define exactly 48 ordered SkinCon columns")
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not numeric.isin([0, 1]).all().all():
        raise ValueError("Master CSV SkinCon columns must contain strict 0/1 values")
    selected = frame[["skincap_file_path", *columns]].copy()
    selected["skincap_file_path"] = selected["skincap_file_path"].astype(str)
    split_files = set(split_frame["source_file"])
    master_files = set(selected["skincap_file_path"])
    if not split_files.issubset(master_files):
        missing = sorted(split_files - master_files)[:5]
        raise ValueError(f"Split images missing from master CSV: {missing}")
    selected = selected[selected["skincap_file_path"].isin(split_files)]
    return selected.set_index("skincap_file_path"), columns


def _select_skincon(
    split_frame: pd.DataFrame,
    master: pd.DataFrame,
    columns: list[str],
    min_count: int,
) -> tuple[list[str], list[str]]:
    train_files = split_frame.loc[split_frame["split"] == "train", "source_file"]
    train_values = master.loc[train_files, columns]
    positive = train_values.eq(1).sum(axis=0)
    negative = train_values.eq(0).sum(axis=0)
    kept = [column for column in columns if positive[column] >= min_count and negative[column] >= min_count]
    dropped = [column for column in columns if column not in set(kept)]
    if not kept:
        raise ValueError(f"No SkinCon columns meet min_count={min_count} in train")
    return kept, dropped


def _load_p1_kb(path: Path, class_names: list[str]) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != 47:
        raise ValueError("P1 KB must be a list containing exactly 47 diseases")
    diseases = [item.get("disease_id") for item in raw]
    if diseases != class_names:
        raise ValueError("P1 KB disease_id order does not match split class columns")
    for item in raw:
        if not item.get("sourceReference") or not isinstance(item.get("propositions"), list):
            raise ValueError(f"P1 KB disease {item.get('disease_id')!r} is incomplete")
    return raw


def _convert_kb(raw: list[dict[str, Any]], class_names: list[str]) -> tuple[dict[str, Any], pd.DataFrame, int]:
    sources: list[dict[str, Any]] = []
    disease_sources: dict[str, str] = {}
    for index, disease in enumerate(raw, 1):
        source_id = f"S{index:03d}"
        disease_id = str(disease["disease_id"])
        disease_sources[disease_id] = source_id
        sources.append({
            "id": source_id,
            "disease_id": disease_id,
            "reference": disease["sourceReference"],
        })

    ordered: dict[str, dict[str, Any]] = {}
    dropped = 0
    for disease in raw:
        disease_id = str(disease["disease_id"])
        for proposition in disease["propositions"]:
            required = ("proposition_id", "category", "canonicalDescription", "polarity", "sourceExcerpt")
            if any(key not in proposition for key in required):
                raise ValueError(f"P1 KB proposition for {disease_id} is incomplete")
            polarity = proposition["polarity"]
            if polarity not in (-1, 1):
                raise ValueError(f"P1 KB proposition {proposition['proposition_id']} has invalid polarity")
            if polarity == -1:
                dropped += 1
                continue
            description = proposition["canonicalDescription"]
            source_excerpts = _source_excerpts(proposition["sourceExcerpt"])
            if not isinstance(description, str) or not description.strip():
                raise ValueError(f"P1 KB proposition {proposition['proposition_id']} has empty text")
            text = _collapse_whitespace(description)
            merged = ordered.setdefault(text, {
                "text": text,
                "category": proposition["category"],
                "classes": [],
                "role": "characteristic",
                "source_ids": [],
                "source_proposition_ids": [],
                "source_excerpts": [],
            })
            if disease_id not in merged["classes"]:
                merged["classes"].append(disease_id)
            source_id = disease_sources[disease_id]
            if source_id not in merged["source_ids"]:
                merged["source_ids"].append(source_id)
            source_proposition_id = str(proposition["proposition_id"])
            if source_proposition_id not in merged["source_proposition_ids"]:
                merged["source_proposition_ids"].append(source_proposition_id)
            for excerpt in source_excerpts:
                if excerpt not in merged["source_excerpts"]:
                    merged["source_excerpts"].append(excerpt)

    propositions: list[dict[str, Any]] = []
    excerpts: list[dict[str, Any]] = []
    class_order = {name: index for index, name in enumerate(class_names)}
    prototypes = {name: [] for name in class_names}
    for index, values in enumerate(ordered.values(), 1):
        values["classes"].sort(key=class_order.__getitem__)
        proposition_id = f"P{index:04d}"
        role = "shared" if len(values["classes"]) > 1 else "characteristic"
        item = {
            "id": proposition_id,
            "text": values["text"],
            "category": values["category"],
            "classes": values["classes"],
            "role": role,
            "source_ids": values["source_ids"],
            "source_proposition_ids": values["source_proposition_ids"],
        }
        propositions.append(item)
        for class_name in values["classes"]:
            prototypes[class_name].append(proposition_id)
        excerpts.append({
            "id": proposition_id,
            "text": values["text"],
            "classes": json.dumps(values["classes"], ensure_ascii=False),
            "source_excerpt": json.dumps(values["source_excerpts"], ensure_ascii=False),
        })
    if not propositions or any(not values for values in prototypes.values()):
        raise ValueError("P1 KB conversion must leave at least one proposition for every class")
    kb = {
        "classes": class_names,
        "meta": {
            "version": "skincap-v1",
            "sources": sources,
        },
        "propositions": propositions,
        "query_ids": [item["id"] for item in propositions],
        "prototypes": prototypes,
    }
    return kb, pd.DataFrame(excerpts), dropped


def _valid_cached_rgb(path: Path, size: int) -> bool:
    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.mode == "RGB" and image.size == (size, size)
    except (OSError, ValueError):
        return False


def _cache_images(split_frame: pd.DataFrame, image_dir: Path, cache_dir: Path, size: int = 512) -> tuple[int, int]:
    created = skipped = 0
    cache_dir.mkdir(parents=True, exist_ok=True)
    for row in split_frame[["source_file", "image_id"]].itertuples(index=False):
        source = image_dir / row.source_file
        if not source.is_file():
            raise FileNotFoundError(f"Missing SkinCAP image: {source}")
        try:
            with Image.open(source) as opened:
                opened.verify()
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid SkinCAP image: {source}") from exc
        target = cache_dir / f"{row.image_id}.png"
        if _valid_cached_rgb(target, size):
            skipped += 1
            continue
        with Image.open(source) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
            rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (size, size), (0, 0, 0))
            canvas.paste(rgb, ((size - rgb.width) // 2, (size - rgb.height) // 2))
            canvas.save(target, format="PNG")
        created += 1
    return created, skipped


def prepare(
    split_dir: Path,
    master_csv: Path,
    p1_kb: Path,
    image_dir: Path,
    out_root: Path,
    min_count: int = 20,
) -> dict[str, Any]:
    if min_count < 1:
        raise ValueError("--min-count must be positive")
    resolved_out = out_root.resolve()
    if resolved_out == REPOSITORY_ROOT or REPOSITORY_ROOT in resolved_out.parents:
        raise ValueError("--out-root must be outside the repository")
    split_frame, class_names = _load_splits(split_dir)
    master, all_skincon = _load_master(master_csv, split_frame)
    kept_skincon, dropped_skincon = _select_skincon(split_frame, master, all_skincon, min_count)
    raw_kb = _load_p1_kb(p1_kb, class_names)
    kb, excerpts, dropped_propositions = _convert_kb(raw_kb, class_names)

    prep_dir = resolved_out / "01_prep"
    kb_dir = resolved_out / "02_kb"
    prep_dir.mkdir(parents=True, exist_ok=True)
    kb_dir.mkdir(parents=True, exist_ok=True)
    splits_path = prep_dir / "splits.csv"
    captions_path = prep_dir / "text_caption.csv"
    labels_path = prep_dir / "skincon_labels.csv"
    skincon_path = kb_dir / "skincon_propositions_v1.csv"
    kb_path = kb_dir / "skincap_kb_47class.json"
    excerpts_path = kb_dir / "propositions_skincap.csv"

    split_frame[["image_id", "class8", "split"]].to_csv(splits_path, index=False)
    split_frame[["image_id", "text"]].to_csv(captions_path, index=False)
    labels = pd.DataFrame({"image_id": split_frame["image_id"]})
    for number, column in enumerate(kept_skincon, 1):
        labels[f"L{number:02d}"] = master.loc[split_frame["source_file"], column].to_numpy(dtype=int)
    labels.to_csv(labels_path, index=False)
    definitions = pd.DataFrame({
        "id": [f"L{index:02d}" for index in range(1, len(kept_skincon) + 1)],
        "name": kept_skincon,
        "text": [f"A {column.lower()} is present." for column in kept_skincon],
    })
    definitions.to_csv(skincon_path, index=False)
    kb_path.write_text(json.dumps(kb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    excerpts.to_csv(excerpts_path, index=False)
    created, skipped = _cache_images(
        split_frame, image_dir, resolved_out / "03_cache" / "images_512"
    )

    loaded = load_kb(kb_path, [], class_names, dataset="skincap")
    if list(loaded.class_to_ids) != list(kb["prototypes"]):
        raise ValueError("Prepared SkinCAP KB class mapping is inconsistent")
    artifacts = [splits_path, captions_path, labels_path, skincon_path, kb_path, excerpts_path]
    split_counts = {
        split: int(split_frame["split"].eq(split).sum()) for split in SPLITS
    }
    class_counts = {
        split: {
            name: int(((split_frame["split"] == split) & (split_frame["class8"] == name)).sum())
            for name in class_names
        }
        for split in SPLITS
    }
    manifest = {
        "min_count": min_count,
        "sha256": {
            path.relative_to(resolved_out).as_posix(): _sha256(path) for path in artifacts
        },
        "split_image_counts": split_counts,
        "split_class_counts": class_counts,
        "skincon_columns_kept": kept_skincon,
        "skincon_columns_dropped": dropped_skincon,
        "propositions_dropped": dropped_propositions,
        "cache_images_created": created,
        "cache_images_skipped": skipped,
    }
    manifest_path = prep_dir / "prep_manifest_skincap.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Kept SkinCon columns:", kept_skincon)
    print("Dropped SkinCon columns:", dropped_skincon)
    print("Dropped negative propositions:", dropped_propositions)
    for class_name in class_names:
        counts = ", ".join(f"{split}={class_counts[split][class_name]}" for split in SPLITS)
        print(f"{class_name}: {counts}; {len(loaded.class_to_ids[class_name])} propositions")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--master-csv", type=Path, required=True)
    parser.add_argument("--p1-kb", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--min-count", type=int, default=20)
    args = parser.parse_args()
    prepare(
        args.split_dir,
        args.master_csv,
        args.p1_kb,
        args.image_dir,
        args.out_root,
        args.min_count,
    )


if __name__ == "__main__":
    main()
