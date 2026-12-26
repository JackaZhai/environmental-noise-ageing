"""Independent MRI age calibration and keyed replacement in the seven-domain clinical cohort."""

from __future__ import annotations
import numpy as np
import pandas as pd
from ..common import read_table, require, unique_eid

DOMAINS = [
    "overall",
    "cardiovascular",
    "hepatic",
    "pulmonary",
    "renal",
    "metabolic",
    "musculoskeletal",
]


def recover_folds(master):
    """Recreate the original 1-based labels before restricting the historical cohort."""
    unique_eid(master)
    rng = np.random.default_rng(20261103)
    for track in (1, 2, 3):
        for domain in DOMAINS + (["brain"] if track == 3 else []):
            age = "mri_age" if domain == "brain" else "chronological_age"
            valid = (
                master[[age, f"t{track}_{domain}_age", "sex_code"]].notna().all(axis=1)
            )
            perm = rng.permutation(int(valid.sum()))
    out = master.loc[valid, ["eid"]].reset_index(drop=True)
    labels = np.empty(len(out), dtype=int)
    for k, test in enumerate(np.array_split(perm, 5), 1):
        labels[test] = k
    out["paper_fold_1to5"] = labels
    return out


def calibrate(frame):
    """Use the saved study folds and all complete targets, including non-reference scans."""
    unique_eid(frame)
    keys = ["eid", "age_at_mri", "sex_code", "brain_age", "paper_fold_1to5"]
    require(frame, keys)
    if "status" in frame and not frame.status.eq("valid").all():
        raise ValueError("Resolve failed requests before calibration")
    result = frame[keys].copy()
    x = result[keys[1:]].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not (x == np.floor(x)).all():
        raise ValueError("Missing or noninteger calibration values")
    age, sex, pred, fold = x.T
    if (
        not np.isin(age, range(45, 84)).all()
        or not np.isin(sex, [0, 1]).all()
        or (pred <= 0).any()
        or set(fold) != set(range(1, 6))
    ):
        raise ValueError("Invalid age, sex or paper fold")
    centered = age - age.mean()
    design = np.column_stack(
        [np.ones(len(age)), centered, centered**2, sex, centered * sex]
    )
    expected = np.full(len(age), np.nan)
    for k in range(1, 6):
        train = fold != k
        coefs, _, rank, _ = np.linalg.lstsq(design[train], pred[train], rcond=None)
        if rank != design.shape[1]:
            raise ValueError(f"Insufficient calibration support outside fold {k}")
        expected[~train] = np.einsum("ij,j->i", design[~train], coefs)
    raw = pred - age
    result["gap"] = raw
    result["expected_brain_age_oof"] = expected
    result["brain_cal_gap_oof"] = pred - expected
    result["brain_gap_linear_age"] = raw - np.polyval(np.polyfit(age, raw, 1), age)
    return result


def attach(frame, paths, require_all=True):
    """Refresh only the imaging outcome from the explicit, controlled V1-B file."""
    file = paths.get("brain_estimates")
    if not file:
        return frame
    unique_eid(frame)
    brain = calibrate(read_table(file)).set_index("eid")
    if require_all and not brain.index.isin(frame.eid).all():
        raise ValueError("The analysis cohort is missing imaging participants")
    data = frame.copy()
    matched = brain.reindex(data.eid).set_axis(data.index)
    mask = matched.brain_age.notna()
    if not mask.any():
        raise ValueError("No linked MRI participants")
    if "brain_imaging_sample" in frame and not frame.brain_imaging_sample.eq(1).equals(
        mask
    ):
        raise ValueError("Imaging membership differs from the supplied V1-B cohort")
    if "sex_code" in data:
        codes = data.sex_code.map({0: 0, 1: 1, "Female": 0, "Male": 1, "0": 0, "1": 1})
        if not codes[mask].eq(matched.sex_code[mask]).all():
            raise ValueError("MRI sex mismatch")
    for col in ("age_at_mri", "21003-2.0", "mri_age"):
        if col in data and not data.loc[mask, col].eq(matched.age_at_mri[mask]).all():
            raise ValueError("MRI age mismatch")
    data["brain_imaging_sample"] = mask.astype(int)
    for name, source in [
        ("age_at_mri", "age_at_mri"),
        ("nervous_biological_age", "brain_age"),
        ("nervous_raw_age_gap", "gap"),
        ("nervous_age_gap", "brain_cal_gap_oof"),
        ("nervous_linear_age_gap", "brain_gap_linear_age"),
    ]:
        data[name] = matched[source]
    return data
