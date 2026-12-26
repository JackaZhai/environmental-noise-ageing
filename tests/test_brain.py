"""Deterministic, entirely synthetic checks for the two distinct MRI folds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from noise_agegap_pipeline.age_inference.clinical import KEYS, parse_clinical
from noise_agegap_pipeline.brain.calibration import calibrate, attach
from noise_agegap_pipeline.brain.lifestyle import panel_c
from noise_agegap_pipeline.brain.matrix import (
    ATLAS,
    BANDS,
    percentiles,
    parse_brain,
    request_body,
)
from noise_agegap_pipeline.brain.reference import (
    SCAN,
    QC,
    reference_pool,
    history_flags,
)
from noise_agegap_pipeline.clinical_outcomes.outcomes import build_riskset
from noise_agegap_pipeline.common import read_config, noise_frame
from noise_agegap_pipeline.correlation_structure.structure import partial_edges
from noise_agegap_pipeline.noise_agegap.paper import continuous
from noise_agegap_pipeline.proteomics.core import fit_ols_terms

ROOT = Path(__file__).resolve().parents[1]
CFG = read_config(ROOT / "config/analysis.yaml")


def test_cutoff_and_sources():
    day = "2020-01-01"
    dates = pd.Series(pd.Timestamp(day), index=range(9))
    evt = pd.DataFrame(
        [
            [0, "hospital", "G30.1", day],
            [1, "hospital", "G30.1", "2020-01-02"],
            [2, "20002", "1289", day],
            [3, "registry", "C79.3", day],
            [4, "first", "F00", "1900-01-01"],
            [5, "first", "F31", "1902-02-02"],
            [6, "6150", 3, day],
            [7, "20001", 1032, day],
            [8, "hospital", "F32", day],
        ],
        columns=["eid", "source", "code", "date"],
    )
    flags = history_flags(dates, evt)
    assert list(flags.index[flags.neuro]) == [0, 3, 6, 7]
    assert list(flags.index[flags.psy]) == [2, 5]
    assert list(flags.index[flags.unknown]) == [4]
    assert not flags.loc[[1, 8]].any().any()


def test_screen_requires_one_motion_bilateral_counts_and_interview():
    scans = pd.DataFrame(
        {
            SCAN: "2020-01-01",
            "12188-2.0": 1,
            "134-2.0": 0,
            "135-2.0": 0,
            **{col: 1.0 for col in QC},
        },
        index=range(110),
    )
    scans.loc[0, QC[0]] = np.nan
    scans.loc[1, QC[:2]] = np.nan
    scans.loc[2, QC[2]] = np.nan
    scans.loc[3, QC[1]] = 8
    scans.loc[4, "135-2.0"] = -1
    scans.loc[5, "12188-2.0"] = 0
    ok, flow, limits = reference_pool(
        scans, pd.DataFrame(columns=["eid", "source", "code", "date"])
    )
    assert ok.iloc[0] and not ok.iloc[1:6].any()
    assert flow["known_dates"] == 105 and limits[QC[1]] == 1


def test_fold_exclusion_ties_missing_and_nonreference_targets():
    fold, sex, ages = map(
        np.array,
        zip(*[(k, s, lo) for k in range(5) for s in (0, 1) for lo, _ in BANDS]),
    )
    x = np.ones((len(ages), len(ATLAS)))
    x[sex == 1] = 99
    eligible = np.ones(len(x), dtype=bool)
    eligible[1] = False
    x[1, 2] = np.nan

    def score(values):
        return percentiles(values, ages, sex, fold, eligible, ATLAS, min_valid=1)

    a, atlas = score(x)
    assert len(atlas) == 60 and a[1, 2] == 255 and a[1, 0] == 50
    x[(fold == 0) & (sex == 0), 0] = 3
    b, atlas2 = score(x)
    assert b[0, 0] == 100 and b[12, 0] < 50 and b[6, 0] == 50
    pd.testing.assert_frame_equal(atlas.iloc[:12], atlas2.iloc[:12])


def test_validate_output_variants_and_retry():
    body = request_body("synthetic", CFG["brain"])
    assert body["max_tokens"] == 256
    assert (
        request_body("synthetic", CFG["brain"], "truncated")["messages"]
        == body["messages"]
    )
    assert request_body("synthetic", CFG["brain"], "format")["max_tokens"] == 1024
    rec = {"brain age": 64, "inference process": "Synthetic data"}
    assert parse_brain(json.dumps([rec])) == 64 and parse_brain(json.dumps(rec)) == 64
    for bad in [
        {"brain age": True, "inference process": "x"},
        dict(rec, extra=2),
        [rec, rec],
        [],
        {"inference process 8": "x", "brain age": 55},
    ]:
        with pytest.raises(ValueError):
            parse_brain(json.dumps(bad))
    with pytest.raises(ValueError):
        parse_brain('{"brain age":61,"inference process":"x","brain age":60}')


def test_clinical_schema_and_all_zero_filter():
    rec = {f"inference process {j}": "synthetic" for j in range(1, 8)}
    rec.update({k: 55 for k in KEYS})
    res = parse_clinical(json.dumps(rec))
    assert len(res) == 7 and "nervous_biological_age" not in res
    rec.update({k: 0 for k in KEYS})
    with pytest.raises(ValueError):
        parse_clinical(json.dumps(rec))


def samples():
    rng = np.random.default_rng(22)
    return pd.DataFrame(
        {
            "eid": np.arange(200),
            "age_at_mri": rng.integers(45, 84, 200),
            "brain_age": rng.integers(50, 80, 200),
            "sex_code": rng.integers(0, 2, 200),
            "paper_fold_1to5": np.arange(200) % 5 + 1,
        }
    )


def test_calibration_no_heldout_leakage():
    a = samples()
    b = calibrate(a)
    k = a.paper_fold_1to5 == 1
    a.loc[k, "brain_age"] += 5
    c = calibrate(a)
    np.testing.assert_allclose(
        b.loc[k, "expected_brain_age_oof"], c.loc[k, "expected_brain_age_oof"]
    )
    np.testing.assert_allclose(
        c.loc[k, "brain_cal_gap_oof"] - b.loc[k, "brain_cal_gap_oof"], 5
    )
    assert b.gap.eq(b.brain_age - b.age_at_mri).all()
    assert abs(np.corrcoef(b.age_at_mri, b.brain_gap_linear_age)[0, 1]) < 1e-12
    with pytest.raises(ValueError):
        calibrate(a.assign(paper_fold_1to5=1))


def test_keyed_join_overwrites_only_brain(tmp_path):
    a = samples()
    path = tmp_path / "ages.csv"
    a.to_csv(path, index=False)
    clinical = pd.concat(
        [a[["eid", "sex_code"]], pd.DataFrame({"eid": [300], "sex_code": [0]})],
        ignore_index=True,
    )
    clinical["nervous_age_gap"] = 88
    clinical["overall_age_gap"] = 4
    frame = attach(
        clinical.sample(frac=1, random_state=12), {"brain_estimates": path}
    ).sort_index()
    assert frame.overall_age_gap.eq(4).all() and pd.isna(frame.nervous_age_gap.iloc[-1])
    np.testing.assert_allclose(
        frame.nervous_age_gap.iloc[:-1], calibrate(a).brain_cal_gap_oof
    )
    with pytest.raises(ValueError):
        attach(clinical.assign(age_at_mri=12), {"brain_estimates": path})


def test_inverse_selection_ignores_p_and_large_positive_effects():
    data = pd.DataFrame(
        [
            dict(
                organ=str(k),
                factor=str(j),
                beta=(-0.2 if j == 4 else -0.08 if j == 10 else 0.8),
                p_value=0.8 if j == 4 else 0.01,
            )
            for j in range(16)
            for k in range(8)
        ]
    )
    got = panel_c(data)
    assert len(got) == 16 and list(got.factor.unique()) == ["4", "10"]
    with pytest.raises(ValueError):
        panel_c(data.iloc[1:])


def test_noise_mri_missingness_other_domains_unchanged():
    df = pd.DataFrame({"townsend": [0.0, 1.0], "townsend_imaging": [np.nan, 1.0]})
    assert noise_frame(df, ["nervous_age_gap"]).townsend.isna().sum() == 1
    assert noise_frame(df, ["overall_age_gap"]).townsend.notna().all()


def test_study_splines_and_partial_pairs(synthetic_data_dir):
    df = pd.read_csv(synthetic_data_dir / "participants.csv")
    summary, curves = continuous(df, CFG)
    assert len(summary) == 16 and len(curves) == 3280
    assert curves.loc[curves.Lden == 55, "beta"].eq(0).all()
    df.loc[:29, "nervous_age_gap"] = np.nan
    pairs = partial_edges(
        df, ["renal_age_gap", "metabolic_age_gap", "nervous_age_gap"], CFG, "Primary"
    )
    assert pairs.n.iloc[0] > pairs.n.iloc[-1]
    assert all(
        "ethnicity_group" not in x["categorical"] for x in CFG["models"].values()
    )


def test_cox_starts_at_mri_and_uses_regional_cutoff():
    df = pd.DataFrame(
        {
            "eid": [0, 1, 2],
            "53-2.0": ["2019-01-01"] * 3,
            "54-0.0": [11003, 10003, 10003],
            "event": ["2022-10-01", "2022-10-01", "2018-03-03"],
        }
    )
    cfg = {"clinical": dict(CFG["clinical"], baseline_column="53-2.0")}
    risk, _ = build_riskset(df, "event", cfg)
    assert risk.event.tolist() == [0, 1]


def test_hc3_matches_statsmodels():
    rng = np.random.default_rng(9)
    x = pd.DataFrame(rng.normal(size=(120, 2)), columns=["exposure", "covariate"])
    y = x.exposure.values + rng.normal(size=len(x))
    ref = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HC3")
    est = fit_ols_terms(y, x, ["exposure"], hc3=True)["exposure"]
    np.testing.assert_allclose(
        [est["beta"], est["se"]], [ref.params.exposure, ref.bse.exposure]
    )
