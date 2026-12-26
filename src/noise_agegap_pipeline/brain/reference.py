"""Select reference participants at the scan date, independently of prediction eligibility."""

from __future__ import annotations
import numpy as np
import pandas as pd

SCAN = "53-2.0"
AGE = "21003-2.0"
QC = ["25741-2.0", "25742-2.0", "26568-2.0", "26599-2.0"]
NEURO = {
    "1081",
    "1082",
    "1083",
    "1086",
    "1244",
    "1245",
    "1246",
    "1247",
    "1258",
    "1259",
    "1261",
    "1262",
    "1263",
    "1264",
    "1266",
    "1397",
    "1425",
    "1433",
    "1491",
    "1583",
    "1659",
}
FIRST = {
    "F00",
    "F01",
    "F02",
    "F03",
    "F20",
    "F31",
    "G20",
    "G30",
    "G35",
    "G40",
    "G45",
    "I60",
    "I61",
    "I62",
    "I63",
    "I64",
}
TUMOUR = r"^(?:C7[012]|C79[34]|D3[23]|D4[23])"
NEURO_ICD = r"^(?:F0[0-4679]|G(?:0[0-9]|1[0-4]|2[0-3]|3[012567]|4[015]|80|9[134])|I6[0-9]|S06|T905)"
PSY_ICD = r"^F(?:2[0-9]|3[01])"
UNKNOWN = {"1900-01-01", "1901-01-01", "1909-09-09", "2037-07-07"}
PREEXISTING = {"1902-02-02", "1903-03-03"}
SOURCES = {"hospital", "registry", "first", "20001", "20002", "6150"}


def select_targets(scans, fields):
    """Start with the ordered noise-linked first-scan parent sample. Split before coverage filtering."""
    if len(fields) != 1705 or len(set(fields)) != 1705:
        raise ValueError("Expected all 1,705 unique imaging fields")
    if scans.index.hasnans or not scans.index.is_unique:
        raise ValueError("Each participant must have one first scan")
    visits = scans.loc[scans[AGE].notna()].sort_index()
    assignment = (
        visits["imaging_fold"].to_numpy()
        if "imaging_fold" in visits
        else np.random.default_rng(20261223).permutation(len(visits)) % 5
    )
    if not np.isin(assignment, range(5)).all():
        raise ValueError("Imaging folds must be 0 through 4")
    x = visits[fields].to_numpy(dtype=np.float32)
    keep = visits.sex_code.isin([0, 1]).to_numpy() & (
        np.isfinite(x).sum(axis=1) >= 1364
    )
    meta = visits.loc[
        keep, [SCAN, AGE, "sex_code", "12188-2.0", "134-2.0", "135-2.0", *QC]
    ].copy()
    meta["imaging_fold"] = assignment[keep].astype(int)
    if (
        not meta[AGE].isin(range(45, 84)).all()
        or pd.to_datetime(meta[SCAN], errors="coerce").isna().any()
    ):
        raise ValueError(
            "Require a dated first scan and whole-year age in the study range"
        )
    return meta, x[keep]


def history_flags(index_dates, events):
    """Events are long, dated positive records. Self-report date is the date of that visit."""
    flags = pd.DataFrame(
        False, index=index_dates.index, columns=["neuro", "psy", "unknown"]
    )
    if not {"eid", "source", "code", "date"} <= set(events):
        raise ValueError("Supply eid, source, code and date for linked records")
    ev = events.loc[
        events.eid.isin(index_dates.index), ["eid", "source", "code", "date"]
    ].copy()
    source = ev.source.astype(str)
    if not source.isin(SOURCES).all() or ev.code.isna().any():
        raise ValueError("Unknown event source or missing code")
    code = (
        ev.code.astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"^(\d+)\.0$", r"\1", regex=True)
    )
    code = code.str.replace(".", "", regex=False)
    first = source.eq("first") & code.isin(FIRST)
    hosp = source.eq("hospital")
    registry = source.eq("registry")
    date = pd.to_datetime(ev.date, errors="raise")
    if date.isna().any():
        raise ValueError("Resolve undated positive records before screening")
    before = date.le(ev.eid.map(pd.to_datetime(index_dates)))
    linked = (hosp & before) | (
        first
        & (
            (date.dt.year.ge(1920) & before)
            | date.isin(pd.to_datetime(list(PREEXISTING)))
        )
    )
    neuro = (linked & code.str.match(NEURO_ICD)) | (
        (linked | (registry & before & date.dt.year.ge(1902))) & code.str.match(TUMOUR)
    )
    neuro |= before & (
        (source.eq("20002") & code.isin(NEURO))
        | (source.eq("20001") & code.isin(["1031", "1032", "1033"]))
        | (source.eq("6150") & code.eq("3"))
    )
    psy = (linked & code.str.match(PSY_ICD)) | (
        before & source.eq("20002") & code.isin(["1289", "1291"])
    )
    unknown = first & date.isin(pd.to_datetime(list(UNKNOWN)))
    for name, mask in zip(flags, [neuro, psy, unknown]):
        flags.loc[ev.loc[mask, "eid"].unique(), name] = True
    return flags


def reference_pool(scans, events):
    """Use full-cohort, available-case P99 cutoffs before any quality or disease exclusions."""
    q = scans[QC[:2]].copy()
    q["defects"] = scans[QC[2]] + scans[QC[3]]
    thresholds = q.quantile(0.99)
    flags = history_flags(scans[SCAN], events)
    checks = [
        ("completion", scans["12188-2.0"].eq(1)),
        ("qc_available", q.defects.notna() & q[QC[:2]].notna().any(axis=1)),
        ("qc_limits", ~q.gt(thresholds).any(axis=1)),
        ("interview", scans["134-2.0"].ge(0) & scans["135-2.0"].ge(0)),
        ("neurological", ~flags.neuro),
        ("psychiatric", ~flags.psy),
        ("known_dates", ~flags.unknown),
    ]
    eligible = pd.Series(True, index=scans.index)
    counts = {"target": len(scans)}
    for name, check in checks:
        eligible &= check.fillna(False)
        counts[name] = int(eligible.sum())
    return eligible, counts, thresholds.to_dict()
