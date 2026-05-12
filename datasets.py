"""
MARTA dataset utilities.

This module defines a unified ``ConnectomeDataset`` that loads paired
FC--SC connectomes (and a binary diagnosis label) from a simple
``.npz`` cache layout, plus a site-aware group-stratified
cross-validation splitter that mirrors the protocol described in the
paper.

The expected on-disk layout under ``cfg.data.root`` is::

    <root>/<DATASET_NAME>/
        fc.npy        (N, R, R)  float32   functional connectivity
        sc.npy        (N, R, R)  float32   structural connectivity (MIND)
        labels.npy    (N,)       int64     binary diagnosis label
        sites.npy     (N,)       int32     site / scanner identifiers (optional)

If the cache is absent, ``ConnectomeDataset`` falls back to a small
synthetic generator so that the rest of the pipeline can still be
exercised end-to-end without releasing protected data. Public download
links for the three cohorts are listed in ``README.md``.
"""
from __future__ import annotations

import os
from typing import Iterator, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold


# ---------------------------------------------------------------------------
# Core dataset
# ---------------------------------------------------------------------------

class ConnectomeDataset(Dataset):
    """Paired FC--SC connectome dataset.

    Each item is a tuple ``(A_fc, A_sc, y)`` where ``A_*`` are
    ``(R, R)`` float tensors and ``y`` is a long scalar.
    """

    def __init__(
        self,
        cfg,
        split: str = "all",
        cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
        synthetic_n: int = 200,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.split = split

        if cache is not None:
            fc, sc, y, sites = cache
        else:
            fc, sc, y, sites = self._load_or_synth(synthetic_n)

        if cfg.data.standardize:
            fc = self._zscore_per_subject(fc)
            sc = self._zscore_per_subject(sc)

        self.fc = torch.from_numpy(fc.astype(np.float32))
        self.sc = torch.from_numpy(sc.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        self.sites = sites  # numpy, used only by the splitter

    # ------------------------------------------------------------------
    # I/O helpers
    # ------------------------------------------------------------------
    def _load_or_synth(self, n: int):
        """Try to load .npy cache; otherwise produce reproducible synthetic data."""
        root = os.path.join(self.cfg.data.root, self.cfg.data.name)
        files = ["fc.npy", "sc.npy", "labels.npy"]
        if all(os.path.isfile(os.path.join(root, f)) for f in files):
            fc = np.load(os.path.join(root, "fc.npy"))
            sc = np.load(os.path.join(root, "sc.npy"))
            y = np.load(os.path.join(root, "labels.npy"))
            sites_path = os.path.join(root, "sites.npy")
            sites = (
                np.load(sites_path)
                if os.path.isfile(sites_path)
                else np.zeros_like(y, dtype=np.int32)
            )
            return fc, sc, y, sites

        # Synthetic fallback: lets `python main.py --smoke-test` work.
        rng = np.random.default_rng(self.cfg.data.seed)
        r = self.cfg.data.n_rois
        y = rng.integers(0, 2, size=n)
        fc = np.empty((n, r, r), dtype=np.float32)
        sc = np.empty((n, r, r), dtype=np.float32)
        for i in range(n):
            base = rng.standard_normal((r, r)).astype(np.float32)
            base = (base + base.T) / 2
            np.fill_diagonal(base, 1.0)
            fc[i] = np.tanh(base) + 0.05 * y[i]
            sc[i] = np.abs(np.tanh(0.7 * base)) + 0.03 * y[i]
        sites = rng.integers(0, 4, size=n).astype(np.int32)
        return fc, sc, y, sites

    @staticmethod
    def _zscore_per_subject(x: np.ndarray) -> np.ndarray:
        mu = x.mean(axis=(1, 2), keepdims=True)
        sd = x.std(axis=(1, 2), keepdims=True) + 1e-6
        return (x - mu) / sd

    # ------------------------------------------------------------------
    # PyTorch Dataset protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, idx: int):
        return self.fc[idx], self.sc[idx], self.y[idx]


# ---------------------------------------------------------------------------
# Cross-validation splitter
# ---------------------------------------------------------------------------

def kfold_splits(
    dataset: ConnectomeDataset,
    n_splits: int = 5,
    site_aware: bool = True,
    seed: int = 42,
) -> Iterator[Tuple[Subset, Subset]]:
    """Yield ``(train_subset, test_subset)`` for each fold.

    When ``site_aware`` is true and site labels are non-trivial,
    ``StratifiedGroupKFold`` is used so that the test fold respects
    site groupings as well as label balance, mirroring the protocol
    described in the paper.
    """
    y = dataset.y.numpy()
    sites = dataset.sites
    use_groups = site_aware and len(np.unique(sites)) > 1

    if use_groups:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        iterator = splitter.split(np.zeros_like(y), y, groups=sites)
    else:
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        iterator = splitter.split(np.zeros_like(y), y)

    for tr_idx, te_idx in iterator:
        yield Subset(dataset, tr_idx.tolist()), Subset(dataset, te_idx.tolist())


__all__ = ["ConnectomeDataset", "kfold_splits"]
