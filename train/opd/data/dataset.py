"""verl dataset adapter. The prepared order already encodes balanced batches."""
from verl.utils.dataset.rl_dataset import RLHFDataset
from train.opd.data.crop import sample_student_row


class Crop50MoPDDataset(RLHFDataset):
    def _build_messages(self, example, key):
        if key == self.prompt_key:
            example.update(sample_student_row(example))
        return super()._build_messages(example, key)

    def __getitem__(self, item):
        result = super().__getitem__(item)
        result.pop("crop_candidates", None)
        result.pop("crop_force", None)
        return result
