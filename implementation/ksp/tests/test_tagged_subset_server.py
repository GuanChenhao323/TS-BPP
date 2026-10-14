"""Server test: ksp.data.ksp_batching._TaggedSubset tags every query row also when the DataLoader fetches through
Subset.__getitems__ (torch >= 2.x), which bypasses __getitem__. Symptom before the fix: KSP7 training batches raised
KeyError: ksp_query_index in ksp7.data.KSP7CrossEpisodeBatchedByTaskDataset.__getitem__.

Run: cd $CODE/implementation && python -m pytest -q ksp/tests/test_tagged_subset_server.py
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("behavior_prompting")

from torch.utils.data import DataLoader, Dataset  # noqa: E402

from ksp.data.ksp_batching import _TaggedSubset  # noqa: E402


class _Items(Dataset):
    def __len__(self):
        return 10

    def __getitem__(self, i):
        return {"x": torch.tensor([float(i)]), "metadata": {"i": i}}


@pytest.mark.parametrize("num_workers", [0, 2])
def test_tagged_subset_tags_rows_through_dataloader(num_workers):
    idx = [7, 2, 5, 9]
    loader = DataLoader(_TaggedSubset(_Items(), idx), batch_size=4, num_workers=num_workers, shuffle=False,
                        multiprocessing_context="fork" if num_workers else None)
    batch = next(iter(loader))
    assert batch["metadata"]["ksp_query_index"].tolist() == idx
    assert batch["x"].reshape(-1).tolist() == [float(i) for i in idx]


def test_tagged_subset_getitems_matches_getitem():
    sub = _TaggedSubset(_Items(), [3, 1])
    assert [r["metadata"]["ksp_query_index"] for r in sub.__getitems__([0, 1])] == [3, 1]
