"""Dataset-specific label and auxiliary annotation contracts."""

from dataclasses import dataclass

from btxrd.constants import CLASS_NAMES, EXPECTED_KB_PROPOSITIONS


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

DATASET_REGISTRY = {
    'btxrd': DatasetSpec('btxrd', tuple(CLASS_NAMES), tuple(f'L{i:02d}' for i in range(1, 16)), 'normal', EXPECTED_KB_PROPOSITIONS),
    'mimic9': DatasetSpec('mimic9', MIMIC9_CLASS_NAMES, tuple(f'L{i:02d}' for i in range(1, 13)), None, None),
}


def get_dataset_spec(name: str = 'btxrd') -> DatasetSpec:
    """Return the dataset contract; reject unknown names instead of falling back."""
    try:
        return DATASET_REGISTRY[name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f'Unknown dataset: {name!r}') from exc