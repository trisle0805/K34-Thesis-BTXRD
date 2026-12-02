"""Dataset-specific label and auxiliary annotation contracts."""

from dataclasses import dataclass

from btxrd.constants import CLASS_NAMES, EXPECTED_KB_PROPOSITIONS


def resolve_dataset_spec(cfg):
    """Resolve SkinCAP's data-dependent auxiliary IDs from prepared assets."""
    spec = get_dataset_spec(cfg.get_path('data.dataset', 'btxrd'))
    if spec.name != 'skincap':
        return spec
    from pathlib import Path
    import pandas as pd

    splits_path = Path(cfg.paths.splits_csv)
    splits = pd.read_csv(splits_path)
    label = cfg.data.columns.label
    if label not in splits or splits[label].isna().any():
        raise ValueError('SkinCAP splits require non-null class labels')
    labels = set(splits[label].astype(str))
    if not labels.issubset(spec.class_names):
        raise ValueError(f'SkinCAP split contains unknown class labels: {sorted(labels - set(spec.class_names))}')
    kb_path = cfg.get_path('paths.kb_json')
    if not kb_path or not Path(kb_path).is_file():
        raise ValueError('SkinCAP requires the prepared paths.kb_json')
    import json
    classes = json.loads(Path(kb_path).read_text(encoding='utf-8')).get('classes')
    if classes != list(spec.class_names):
        raise ValueError('SkinCAP KB classes must match the registry order')
    location_path = cfg.get_path('paths.location_csv')
    ids = ()
    if location_path and Path(location_path).is_file():
        from btxrd.data.locations import location_definition
        ids = tuple(location_definition(location_path, 'skincap')['ids'])
    return DatasetSpec('skincap', spec.class_names, ids, None, None)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    class_names: tuple[str, ...]
    location_ids: tuple[str, ...]
    normal_class: str | None
    expected_kb_propositions: int | None


MIMIC9_CLASS_NAMES = (
    'pneumonia', 'heart_failure_edema', 'copd_emphysema',
    'pleural_effusion_empyema', 'pneumothorax_hemothorax',
    'thoracic_malignancy', 'rib_sternum_tspine_fracture',
    'interstitial_lung_disease', 'thoracic_aortic_disease',
)

SKINCAP_CLASS_NAMES = (
    'acne',
    'actinic keratosis',
    'allergic contact dermatitis',
    'basal cell carcinoma',
    'dermatofibroma',
    'dermatomyositis',
    'drug eruption',
    'eczema',
    'epidermal-cyst',
    'erythema multiforme',
    'folliculitis',
    'granuloma annulare',
    'hailey hailey disease',
    'juvenile xanthogranuloma',
    'keloid',
    'lichen planus',
    'lupus erythematosus',
    'lupus subacute',
    'lyme disease',
    'melanocytic-nevi',
    'melanoma',
    'mycosis fungoides',
    'necrobiosis lipoidica',
    'nematode infection',
    'neutrophilic dermatoses',
    'pediculosis lids',
    'photodermatoses',
    'pilar cyst',
    'pityriasis rosea',
    'pityriasis rubra pilaris',
    'porokeratosis actinic',
    'porphyria',
    'prurigo nodularis',
    'psoriasis',
    'sarcoidosis',
    'scabies',
    'scleroderma',
    'seborrheic dermatitis',
    'seborrheic-keratosis',
    'squamous cell carcinoma',
    'squamous-cell-carcinoma-in-situ',
    'stevens johnson syndrome',
    'telangiectases',
    'tuberous sclerosis',
    'urticaria',
    'verruca-vulgaris',
    'vitiligo',
)

DATASET_REGISTRY = {
    'btxrd': DatasetSpec('btxrd', tuple(CLASS_NAMES), tuple(f'L{i:02d}' for i in range(1, 16)), 'normal', EXPECTED_KB_PROPOSITIONS),
    'mimic9': DatasetSpec('mimic9', MIMIC9_CLASS_NAMES, tuple(f'L{i:02d}' for i in range(1, 13)), None, None),
    'skincap': DatasetSpec('skincap', SKINCAP_CLASS_NAMES, (), None, None),
}


def get_dataset_spec(name: str = 'btxrd') -> DatasetSpec:
    """Return the dataset contract; reject unknown names instead of falling back."""
    try:
        return DATASET_REGISTRY[name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f'Unknown dataset: {name!r}') from exc