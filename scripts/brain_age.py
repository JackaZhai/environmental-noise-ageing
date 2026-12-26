#!/usr/bin/env python3
"""Offline, controlled-environment tools for MRI Template 4B and Figure 6c."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import secrets
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from noise_agegap_pipeline.brain import reference, matrix
from noise_agegap_pipeline.brain.calibration import calibrate, recover_folds
from noise_agegap_pipeline.brain.lifestyle import panel_c
from noise_agegap_pipeline.common import (
    read_config,
    read_table,
    csv,
    json_write,
    unique_eid,
)


def prepare(args):
    layout = matrix.load_layout(args.catalog)
    scans = read_table(args.scans)
    unique_eid(scans)
    meta, x = reference.select_targets(
        scans.set_index("eid"), layout.udi_instance2.tolist()
    )
    eligible, flow, limits = reference.reference_pool(meta, read_table(args.events))
    pct, atlas = matrix.percentiles(
        x,
        meta[reference.AGE],
        meta.sex_code,
        meta.imaging_fold,
        eligible,
        layout.field_id,
        args.min_valid,
    )
    link = (
        meta[[reference.AGE, "sex_code", "imaging_fold"]]
        .rename(columns={reference.AGE: "age_at_mri"})
        .reset_index()
    )
    link["reference_eligible"] = eligible.to_numpy()
    link["request_id"] = [secrets.token_hex(16) for _ in range(len(link))]
    if args.paper_folds:
        folds = read_table(args.paper_folds)[["eid", "paper_fold_1to5"]]
    else:
        folds = recover_folds(read_table(args.fold_master))
    link = link.merge(folds, on="eid", how="left", validate="one_to_one")
    if not link.paper_fold_1to5.isin(range(1, 6)).all():
        raise ValueError("Missing original calibration folds")
    csv(link, args.out / "private_link.csv")
    csv(atlas, args.out / "reference.csv")
    json_write(
        {
            "flow": flow,
            "limits": limits,
            "missing_positions": int((pct == matrix.MISSING).sum()),
            "min_valid": args.min_valid,
        },
        args.out / "screen.json",
    )
    if args.write_requests:
        template = (ROOT / "config/brain_prompt.txt").read_text()
        cfg = read_config(ROOT / "config/analysis.yaml")["brain"]
        messages = matrix.render(layout, atlas, meta, pct, template)
        with (args.out / "requests.jsonl").open("x") as stream:
            for ref, txt in zip(link.request_id, messages):
                obj = {"custom_id": ref, "body": matrix.request_body(txt, cfg)}
                stream.write(json.dumps(obj, ensure_ascii=False) + "\n")


def collect(link, records):
    unique_eid(link)
    if link.request_id.isna().any() or link.request_id.duplicated().any():
        raise ValueError("Request identifiers must be unique")
    parsed = {}
    expected = set(link.request_id)
    for line in records:
        item = json.loads(line)
        key = item["custom_id"]
        if key not in expected or key in parsed:
            raise ValueError("Unexpected or duplicate response")
        parsed[key] = matrix.parse_brain(item["content"])
    if set(parsed) != expected:
        raise ValueError("Incomplete response set")
    return calibrate(link.assign(brain_age=link.request_id.map(parsed)))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    build = sub.add_parser("prepare")
    for key in ("scans", "events", "catalog"):
        build.add_argument("--" + key, type=Path, required=True)
    folds = build.add_mutually_exclusive_group(required=True)
    folds.add_argument("--paper-folds", type=Path)
    folds.add_argument("--fold-master", type=Path)
    build.add_argument("--min-valid", type=int, default=501)
    build.add_argument("--write-requests", action="store_true")
    ingest = sub.add_parser("collect")
    ingest.add_argument("--link", type=Path, required=True)
    ingest.add_argument("--responses", type=Path, required=True)
    for cmd in [build, ingest, sub.add_parser("calibrate"), sub.add_parser("fig6c")]:
        cmd.add_argument("--out", type=Path, required=True)
        if cmd not in (build, ingest):
            cmd.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if ROOT in (args.out, *args.out.parents):
        raise ValueError(
            "Use a controlled output directory outside the code repository"
        )
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    if args.stage == "prepare":
        prepare(args)
    elif args.stage == "fig6c":
        csv(panel_c(read_table(args.input)), args.out / "panel_c_top2_inverse.csv")
    else:
        if args.stage == "calibrate":
            ages = calibrate(read_table(args.input))
        else:
            with args.responses.open() as stream:
                ages = collect(read_table(args.link), stream)
        csv(ages, args.out / "brain_estimates.csv")


if __name__ == "__main__":
    main()
