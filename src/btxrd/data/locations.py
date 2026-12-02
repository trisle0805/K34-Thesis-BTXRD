"""Strict location annotations and proposition cache contracts."""
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from btxrd.datasets import get_dataset_spec
from btxrd.utils.io import sha256_file

LOCATION_IDS = [f'L{i:02d}' for i in range(1, 16)]


def load_locations(path, frame, image_column, label_column, dataset='btxrd', location_ids=None):
    spec = get_dataset_spec(dataset)
    location_ids = list(spec.location_ids if location_ids is None else location_ids)
    if not location_ids:
        raise ValueError('Location proposition IDs are required')
    table = pd.read_csv(path, dtype={image_column: str})
    if image_column not in table:
        raise ValueError('Location image IDs are required')
    table = table[table[image_column].isin(frame[image_column].astype(str))]
    if image_column not in table or table[image_column].isna().any() or table[image_column].duplicated().any():
        raise ValueError('Location image IDs must be non-null and unique')
    if not set(location_ids).issubset(table.columns):
        raise ValueError(f'Location labels require {location_ids[0]} through {location_ids[-1]}')
    values = table[location_ids].to_numpy()
    if spec.name == 'btxrd':
        if not np.isin(values, [0, 1]).all():
            raise ValueError('Location labels must be strict binary values without missing entries')
    else:
        numeric = table[location_ids].apply(pd.to_numeric, errors='coerce')
        if (numeric.isna() & table[location_ids].notna()).any().any() or not (numeric.isna() | numeric.isin([0, 1])).all().all():
            raise ValueError('Location labels must be 0, 1, or missing')
        table = table.copy()
        table[location_ids] = numeric
    indexed = table.set_index(image_column)
    ids = frame[image_column].astype(str)
    if not set(ids).issubset(indexed.index):
        raise ValueError('Location labels do not cover every split image')
    selected = indexed.loc[ids, location_ids].to_numpy(dtype=np.float32)
    if spec.name == 'btxrd':
        normal = frame[label_column].astype(str).str.lower().eq('normal').to_numpy()
        if (selected[normal].sum(1) != 0).any() or (selected[~normal].sum(1) < 1).any():
            raise ValueError('Normal images require zero locations; tumors require at least one')
    return dict(zip(ids, torch.from_numpy(selected)))


def location_train_mask(locations, image_ids, dataset='btxrd', location_ids=None):
    """Columns with both observed classes in the training fold (NaNs ignored)."""
    count = len(get_dataset_spec(dataset).location_ids if location_ids is None else location_ids)
    rows = [locations[str(image_id)] for image_id in image_ids]
    if not rows:
        return torch.zeros(count, dtype=torch.bool)
    values = torch.stack(rows)
    if values.ndim != 2 or values.shape[1] != count:
        raise ValueError('Location labels do not match the dataset contract')
    return (values == 0).any(dim=0) & (values == 1).any(dim=0)


def location_definition(path, dataset='btxrd'):
    location_ids = list(get_dataset_spec(dataset).location_ids)
    frame = pd.read_csv(path)
    if dataset == 'skincap':
        if 'id' not in frame or frame['id'].isna().any():
            raise ValueError('SkinCAP auxiliary IDs are required')
        location_ids = frame['id'].tolist()
        if not location_ids or any(not isinstance(item, str) or not item.strip() for item in location_ids) or len(set(location_ids)) != len(location_ids):
            raise ValueError('SkinCAP auxiliary IDs must be nonempty and unique')
    if list(frame.get('id', [])) != location_ids or 'text' not in frame or frame.text.isna().any() or not frame.text.str.strip().ne('').all():
        raise ValueError(f'Location CSV must define ordered {location_ids[0]}..{location_ids[-1]} and nonempty texts')
    if dataset in {'mimic9', 'skincap'} and ('name' not in frame or frame.name.isna().any() or not frame.name.astype(str).str.strip().ne('').all()):
        raise ValueError(f'{dataset.upper()} auxiliary propositions require nonempty names')
    return dict(ids=location_ids, texts=frame.text.tolist(), encoder_name='ncbi/MedCPT-Query-Encoder',
                max_length=64, pooling='cls', csv_sha256=sha256_file(path))


def load_location_embeddings(cache_path, csv_path, dataset='btxrd'):
    cache = torch.load(cache_path, map_location='cpu', weights_only=False)
    for key, value in location_definition(csv_path, dataset).items():
        if cache.get(key) != value:
            raise ValueError(f'Location embedding cache mismatch: {key}')
    embeddings = cache.get('embeddings')
    count = len(location_definition(csv_path, dataset)['ids'])
    if not isinstance(embeddings, torch.Tensor) or embeddings.shape != (count, 768) or not torch.isfinite(embeddings).all():
        raise ValueError(f'Location embeddings must be finite {count}x768')
    return embeddings.float()