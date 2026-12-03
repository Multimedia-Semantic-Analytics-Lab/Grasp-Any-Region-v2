"""Single ms-swift dataset registration for native GAR-Lite SFT."""
from pathlib import Path
import sys

# swift loads external plugins by file path; use the package-qualified import
# so the GAR-v2 dataset module cannot shadow this one.
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.dataset_meta import BaseDatasetLoader
from train.sft.gar_lite.dataset import build_dataset_from_env


class GarLiteLoader(BaseDatasetLoader):
    def __init__(self, *args, **kwargs):
        pass

    def load(self, *args, **kwargs):
        return build_dataset_from_env()


register_dataset(
    DatasetMeta(dataset_name='gar-lite-sft', ms_dataset_id='gar-lite-sft',
                hf_dataset_id='gar-lite-sft', loader=GarLiteLoader,
                tags=['caption', 'region', 'bbox', 'crop']),
    exist_ok=True,
)
