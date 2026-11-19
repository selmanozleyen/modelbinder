"""``Stream(sampler=...)``: a custom annbatch sampler decides the rows of each batch, overlaps and sizes included."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
from annbatch.abc import Sampler
from anndata.acc import A

from scfit.data import EvalLoader, Loader, Stream


class _Fixed(Sampler):
    """Yields the given row sets in order, one batch each, so batches may differ in size and share rows."""

    def __init__(self, batches: list[np.ndarray]) -> None:
        self._batches = batches

    @property
    def batch_size(self) -> None:
        return None

    @property
    def shuffle(self) -> bool:
        return False

    def n_batches(self, n_obs: int) -> int:
        return len(self._batches)

    def validate(self, n_obs: int) -> None:
        pass

    def _sample(self, n_obs: int):
        for rows in self._batches:
            yield {"requests": rows, "splits": [np.arange(rows.size)]}


def _adata(n: int = 10) -> ad.AnnData:
    """``X[:, 0]`` and ``obsm["two"][:, 1]`` are each cell's id, so a batch shows which cells it read."""
    ids = np.arange(n, dtype=np.float32)
    return ad.AnnData(X=ids[:, None], obsm={"two": np.stack([-ids, ids], axis=1)})


BATCHES = [np.array([4, 5, 6, 3]), np.array([3, 2]), np.array([7, 8, 9, 0, 1])]  # row 3 in two batches


def test_batches_are_the_requested_rows_in_order():
    loader = Loader(
        {"d": _adata()}, primary=Stream("d", reps=(A.X, A.obsm["two"]), group_by=(), sampler=_Fixed(BATCHES))
    )
    assert loader.n_batches == len(BATCHES)
    for want in BATCHES * 2:  # a second pass rolls a fresh epoch of the same schedule
        batch = next(loader)
        np.testing.assert_array_equal(batch["rows"]["primary"], want)
        np.testing.assert_array_equal(np.asarray(batch["primary"][A.X])[:, 0], want)
        np.testing.assert_array_equal(np.asarray(batch["primary"][A.obsm["two"]])[:, 1], want)  # reps aligned


def test_a_custom_sampler_takes_no_weights():
    with pytest.raises(ValueError, match="no weights"):
        Stream("d", reps=A.X, group_by=(), weights={(): 1.0}, sampler=_Fixed(BATCHES))


def test_eval_loader_refuses_a_custom_sampler():
    with pytest.raises(ValueError, match="own sampler"):
        EvalLoader({"d": _adata()}, primary=Stream("d", reps=A.X, group_by=(), sampler=_Fixed(BATCHES)))


def test_a_stream_without_sampler_still_needs_sampler_params():
    with pytest.raises(ValueError, match="needs `sampler=`"):
        Loader({"d": _adata()}, primary=Stream("d", reps=A.X, group_by=()))
