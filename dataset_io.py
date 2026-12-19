"""Shared data loading, validation, saving, and reproducible split helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split

CPG_PATTERN = re.compile(r"cg\d{8}")
AGE_GROUP_BINS = (0.0, 40.0, 55.0, 70.0, 150.0)
AGE_GROUP_LABELS = ("<40", "40-54", "55-69", "70+")


@dataclass(frozen=True)
class MethylationDataset:
    """Validated sample-by-CpG methylation dataset."""

    sample_ids: np.ndarray  # shape (n_samples,), dtype str
    age_years: np.ndarray   # shape (n_samples,), dtype float64
    probe_ids: np.ndarray   # shape (n_probes,), dtype str
    beta: np.ndarray        # shape (n_samples, n_probes), dtype float32

    @property
    def n_samples(self) -> int:
        return int(self.beta.shape[0])

    @property
    def n_probes(self) -> int:
        return int(self.beta.shape[1])


def validate_dataset(
    sample_ids: np.ndarray,
    age_years: np.ndarray,
    probe_ids: np.ndarray,
    beta: np.ndarray,
) -> MethylationDataset:
    """Validate shapes, IDs, age values, and methylation beta bounds [0, 1]."""
    sample_ids = np.asarray(sample_ids, dtype=str)
    age_years = np.asarray(age_years, dtype=np.float64)
    probe_ids = np.asarray(probe_ids, dtype=str)
    beta = np.asarray(beta, dtype=np.float32)

    if beta.ndim != 2:
        raise ValueError("Expected a 2D methylation matrix (samples x probes).")
    if beta.shape != (len(sample_ids), len(probe_ids)):
        raise ValueError("Matrix shape does not match sample_ids and probe_ids lengths.")
    if len(sample_ids) == 0 or np.any(sample_ids == "") or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Sample IDs must be present and unique.")
    if len(probe_ids) == 0 or any(not CPG_PATTERN.fullmatch(name) for name in probe_ids):
        raise ValueError("Expected only CpG columns (such as cg00000001) after the identifiers and age.")
    if len(set(probe_ids)) != len(probe_ids):
        raise ValueError("CpG probe IDs must be unique.")

    # Sort deterministically by sample_id for reproducible splitting.
    order = np.argsort(sample_ids)
    if not np.array_equal(order, np.arange(len(sample_ids))):
        sample_ids = sample_ids[order]
        age_years = age_years[order]
        beta = np.ascontiguousarray(beta[order])

    if (
        len(age_years) < 15
        or not np.isfinite(age_years).all()
        or (age_years < 0).any()
        or len(np.unique(age_years)) < 2
    ):
        raise ValueError("Expected at least 15 samples with valid ages and more than one distinct age.")

    with np.errstate(invalid="ignore"):
        out_of_bounds = np.any((beta < 0.0) | (beta > 1.0))
    if out_of_bounds:
        raise ValueError("CpG values must be between 0 and 1 or missing.")

    return MethylationDataset(
        sample_ids=sample_ids,
        age_years=age_years,
        probe_ids=probe_ids,
        beta=beta,
    )


def load_dataset(path: Path) -> MethylationDataset:
    """Load a validated methylation dataset from .npz or .csv."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            required = {"sample_ids", "age_years", "probe_ids", "beta"}
            if not required.issubset(archive.files):
                raise ValueError(f"Expected arrays {sorted(required)} in {path}.")
            return validate_dataset(
                sample_ids=archive["sample_ids"],
                age_years=archive["age_years"],
                probe_ids=archive["probe_ids"],
                beta=archive["beta"],
            )

    if suffix == ".csv":
        columns = pd.read_csv(path, nrows=0).columns
        if not {"sample_id", "age_years"}.issubset(columns):
            raise ValueError("Expected sample_id and age_years columns.")
        features = columns.drop(["sample_id", "age_years"])
        if features.empty or any(not CPG_PATTERN.fullmatch(str(name)) for name in features):
            raise ValueError("Expected only CpG columns (such as cg00000001) after the identifiers and age.")

        types: dict[str, str] = {str(name): "float32" for name in features}
        types.update(sample_id="string", age_years="float64")
        table = pd.read_csv(path, dtype=types)
        if table["sample_id"].isna().any():
            raise ValueError("Sample IDs must be present and unique.")
        sample_ids = table["sample_id"].to_numpy(dtype=str)
        age_years = table["age_years"].to_numpy(dtype=np.float64)
        probe_ids = np.asarray([str(name) for name in features], dtype=str)
        beta = table[list(features)].to_numpy(dtype=np.float32, copy=True)
        return validate_dataset(sample_ids, age_years, probe_ids, beta)

    raise ValueError(f"Unsupported dataset format '{path.suffix}'. Use .npz or .csv.")


def save_dataset(path: Path, dataset: MethylationDataset, *, compress: bool = False) -> None:
    """Save a dataset to .npz (fast binary for 450K matrices) or .csv (small pilots)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        saver = np.savez_compressed if compress else np.savez
        saver(
            path,
            sample_ids=dataset.sample_ids,
            age_years=dataset.age_years,
            probe_ids=dataset.probe_ids,
            beta=dataset.beta,
        )
        return

    if suffix == ".csv":
        table = pd.DataFrame(dataset.beta, columns=dataset.probe_ids)
        table.insert(0, "age_years", dataset.age_years)
        table.insert(0, "sample_id", dataset.sample_ids)
        table.to_csv(path, index=False)
        return

    raise ValueError(f"Unsupported output format '{path.suffix}'. Use .npz or .csv.")


def compute_age_strata(ages: np.ndarray, *, max_bins: int = 5, min_per_bin: int = 2) -> np.ndarray | None:
    """Create quantile-based age strata suitable for stratified splitting/CV."""
    n_samples = len(ages)
    for n_bins in range(min(max_bins, n_samples // min_per_bin), 1, -1):
        try:
            bins = pd.qcut(ages, q=n_bins, labels=False, duplicates="drop")
        except ValueError:
            continue
        bins_arr = np.asarray(bins, dtype=int)
        _, counts = np.unique(bins_arr, return_counts=True)
        if len(counts) >= 2 and counts.min() >= min_per_bin:
            return bins_arr
    return None


def make_dev_test_indices(
    ages: np.ndarray,
    *,
    test_size: float = 0.20,
    seed: int = 42,
    stratify: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return reproducible development and held-out test indices."""
    indices = np.arange(len(ages))
    strata = compute_age_strata(ages, max_bins=5, min_per_bin=5) if stratify else None
    dev_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=strata,
    )
    return np.sort(dev_idx), np.sort(test_idx)


def make_cv_splits(
    dev_ages: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
    stratify: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return deterministic CV fold splits for the development set."""
    strata = compute_age_strata(dev_ages, max_bins=5, min_per_bin=n_splits) if stratify else None
    if strata is not None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(dev_ages)), strata))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(dev_ages))))


def assign_age_groups(ages: np.ndarray) -> pd.Categorical:
    """Assign chronological ages to standard interpretable age brackets."""
    return pd.cut(
        ages,
        bins=list(AGE_GROUP_BINS),
        labels=list(AGE_GROUP_LABELS),
        right=False,
    )
