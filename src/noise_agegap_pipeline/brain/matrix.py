"""Build Template 4B from the public column definitions and protected measurements."""

from __future__ import annotations
from pathlib import Path
import re
import json
import hashlib

import numpy as np
import pandas as pd

from .reference import AGE

ATLAS = [
    25009,
    25005,
    25007,
    25003,
    26755,
    26856,
    25019,
    25020,
    25011,
    25012,
    25781,
    25058,
    25106,
    25346,
]
BANDS = [(45, 54), (55, 59), (60, 64), (65, 69), (70, 74), (75, 83)]
MISSING = 255
FORMAT_REMINDER = (
    'Return only the completed JSON object. Fill "inference process" with one brief MRI '
    'summary and "brain age" with one integer. Do not return an array, field definitions or a schema.'
)


# The row layout is determined by the ordered field definitions, never by a participant's values.
def load_layout(path):
    table = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    if "Catalog section" in table:
        table = table[
            table["Catalog section"].eq("UK Biobank brain MRI (1,705 IDPs)")
        ].rename(
            columns={
                "Order / Cycle": "slot",
                "Category / Domain": "block",
                "Field / Variable ID": "field_id",
                "UDI / Source": "udi_instance2",
                "Description / Indicator name": "label",
            }
        )
    table = table[["field_id", "slot", "block", "udi_instance2", "label"]].copy()
    for key in ("slot", "field_id"):
        table[key] = pd.to_numeric(table[key], errors="raise")
        if not (table[key] % 1 == 0).all():
            raise ValueError("Expected integer field and slot identifiers")
        table[key] = table[key].astype(int)
    table = table.sort_values("slot").reset_index(drop=True)
    if table.slot.tolist() != list(range(1, 1706)) or not table.field_id.is_unique:
        raise ValueError("Require 1,705 unique MRI slots in the published order")
    if not (table.udi_instance2 == table.field_id.astype(str) + "-2.0").all():
        raise ValueError("Only instance 2 imaging measurements are allowed")
    signature = hashlib.sha256(
        table.to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()
    if signature != "0d80e5a4e23b7a1fd5ef4749e6af2138e3cc27e6d25135df214959dbbb3706e9":
        raise ValueError(
            "Field identifiers, order or labels differ from the reviewed MRI layout"
        )
    return table


def _cell(block, label):
    side = re.search(r" \((left|right)(?: hemisphere)?\)$", label)
    suffix = (" " + side[1][0].upper()) if side else ""
    region = re.sub(
        r" \((?:left|right)(?: hemisphere)?\)$| \(whole brain\)$", "", label
    )
    if block == "T1 global volumes":
        norm = " (normalised for head size)"
        return label.removeprefix("Volume of ").removesuffix(norm), (
            "Head-size normalized" if norm in label else "Unadjusted"
        )
    if block.startswith("T2 FLAIR"):
        return (
            label.removeprefix("Total volume of ").removesuffix(
                " (from T1 and T2_FLAIR images)"
            ),
            "Vol",
        )
    if block.startswith("FIRST "):
        return region.removeprefix("Volume of "), "Vol" + suffix
    if block.startswith("FAST "):
        return region.removeprefix("Volume of grey matter in "), "Vol" + suffix
    if block == "FreeSurfer Desikan grey-white contrast":
        return region.removeprefix("Grey-white contrast in "), "Contrast" + suffix
    if block == "FreeSurfer subsegment volumes":
        return region.removeprefix("Volume of "), "Vol" + suffix
    if block.startswith("Technical quality only:") and not block.endswith("FreeSurfer"):
        return label, "Value"
    if block == "Susceptibility MRI medians":
        metric, name = region.removeprefix("Median ").split(" in ", 1)
        return (
            name,
            metric.replace("magnetic susceptibility", "Susceptibility") + suffix,
        )
    if block.startswith("Task fMRI activation"):
        prefix = "amygdala " if "amygdala" in label else ""
        stat = "Median" if label.startswith("Median") else "p90"
        return prefix + label.split(" for ")[-1], stat + (
            " BOLD" if "BOLD" in label else " Z"
        )
    if block.startswith("Diffusion"):
        metric, name = (
            region.removeprefix("Mean ")
            .removesuffix(" on FA skeleton")
            .split(" in ", 1)
        )
        return name + suffix, metric
    metric, name = region.split(" of ", 1)
    if block == "FreeSurfer ASEG":
        return name, ("Vol" if metric == "Volume" else "Ratio") + suffix
    units = {
        "Area": "Area",
        "Volume": "Vol",
        "Mean thickness": "Thickness",
        "Number": "Count",
        "Mean intensity": "Intensity",
    }
    return (
        name.replace("GlobalMeanMean thickness", "Global mean thickness"),
        units[metric] + suffix,
    )


def matrix_template(layout):
    lines = []
    seq = []
    row_count = 0
    for block, part in layout.groupby("block", sort=False):
        lines.extend(["", f"[{block}]"])
        rows = {}
        for r in part.itertuples():
            name, col = _cell(block, r.label)
            cell = rows.setdefault(name, {})
            if col in cell:
                raise ValueError("Duplicate matrix position")
            cell[col] = r.slot - 1
        group_row = 0
        prev = None
        for name, values in rows.items():
            cols = list(values)
            if block == "T1 global volumes":
                cols = ["Head-size normalized", "Unadjusted"]
            if block in {
                "FreeSurfer Desikan white",
                "FreeSurfer a2009s",
                "FreeSurfer BA exvivo",
            }:
                cols = [
                    "Area L",
                    "Area R",
                    "Thickness L",
                    "Thickness R",
                    "Vol L",
                    "Vol R",
                ]
            if prev != cols or group_row % 20 == 0:
                lines.append("Measure|" + "|".join(cols))
                group_row = 0
            lines.append(
                name + "|" + "|".join("%s" if c in values else "-" for c in cols)
            )
            seq.extend(values[c] for c in cols if c in values)
            prev = cols
            group_row += 1
            row_count += 1
    if layout.block.nunique() != 17 or row_count != 482 or seq != list(range(1705)):
        raise ValueError("Unexpected MRI matrix")
    return "\n".join(lines)


def percentiles(values, age, sex, fold, eligible, ids, min_valid=501):
    """Midrank percentiles, including ties. Unrounded reference ranks feed the band medians."""
    ids = list(ids)
    x = np.asarray(values)
    age, sex, fold, eligible = map(np.asarray, (age, sex, fold, eligible))
    if x.shape != (len(age), len(ids)) or any(
        v.shape != (len(x),) for v in (sex, fold, eligible)
    ):
        raise ValueError("Inputs must share one ordering")
    if not (
        np.isin(age, range(45, 84)).all()
        and np.isin(sex, [0, 1]).all()
        and np.isin(fold, range(5)).all()
        and np.isin(eligible, [0, 1]).all()
        and min_valid >= 1
    ):
        raise ValueError("Invalid stratification inputs")
    out = np.full(x.shape, MISSING, dtype=np.uint8)
    atlas = []
    cols = [ids.index(a) for a in ATLAS]
    for k in range(5):
        for s in (0, 1):
            sel = (sex == s) & (fold != k) & eligible.astype(bool)
            target = np.flatnonzero((sex == s) & (fold == k))
            if not len(target):
                continue
            data = x[sel]
            ref = pd.DataFrame(data[:, cols], columns=ATLAS)
            ranks = 100 * (ref.rank(method="average") - 0.5) / ref.count()
            for low, high in BANDS:
                mask = (age[sel] >= low) & (age[sel] <= high)
                block = ranks.loc[mask]
                count = int(block.count().min())
                if count < min_valid:
                    raise ValueError(
                        f"Insufficient reference support in fold {k}, sex {s}, band {low}-{high}"
                    )
                atlas.append(
                    dict(
                        fold=k,
                        sex_code=s,
                        band=f"{low}-{high}",
                        n=len(block),
                        min_valid=count,
                        **{str(i): round(v, 1) for i, v in block.median().items()},
                    )
                )
            for j, col in enumerate(data.T):
                refcol = np.sort(col[np.isfinite(col)])
                if not len(refcol):
                    raise ValueError("Empty reference for an imaging phenotype")
                y = x[target, j]
                valid = np.isfinite(y)
                l = refcol.searchsorted(y[valid], "left")
                r = refcol.searchsorted(y[valid], "right")
                out[target[valid], j] = np.rint(50.0 * (l + r) / len(refcol)).astype(
                    np.uint8
                )
    return out, pd.DataFrame(atlas)


def render(layout, atlas, scans, pct, template):
    """Yield one age-aware string per ordered scan. No IDs, histories or clinical scores."""
    pattern = matrix_template(layout)
    labels = layout.set_index("field_id").label
    panels = {}
    for key, group in atlas.groupby(["fold", "sex_code"]):
        if group.band.tolist() != [f"{l}-{h}" for l, h in BANDS]:
            raise ValueError("Invalid reference bands")
        lines = ["Measure|" + "|".join(group.band)]
        for field in ATLAS:
            label = labels[field].replace("GlobalMeanMean thickness", "global cortex")
            lines.append(label + "|" + "|".join(f"{x:.1f}" for x in group[str(field)]))
        panels[key] = "\n".join(lines)
    if (
        pct.shape != (len(scans), 1705)
        or not np.isin(pct, [*range(101), MISSING]).all()
    ):
        raise ValueError("Invalid percentile grid")
    lookup = tuple(map(str, range(101))) + ("",) * 154 + ("NA",)
    for (_, row), values in zip(scans.iterrows(), pct):
        key = (row.imaging_fold, row.sex_code)
        yield template.format(
            reference=panels[key],
            mri_age=int(row[AGE]),
            profile=pattern % tuple(map(lookup.__getitem__, values.tolist())),
        )


def request_body(message, config, retry=None):
    """Construct a request body offline. No transport or credentials."""
    if retry not in (None, "truncated", "format"):
        raise ValueError("Invalid retry type")
    if retry == "format":
        message = message.rstrip() + "\n" + FORMAT_REMINDER + "\n"
    keys = {"inference process": {"type": "string"}, "brain age": {"type": "integer"}}
    return dict(
        model=config["model"],
        temperature=config["temperature"],
        enable_thinking=config["enable_thinking"],
        max_tokens=config["retry_max_tokens"] if retry else config["max_tokens"],
        messages=[dict(role="user", content=message)],
        response_format={
            "type": "json_schema",
            "json_schema": dict(
                name="ukb_mri_age_prediction",
                strict=True,
                schema=dict(
                    type="object",
                    properties=keys,
                    required=list(keys),
                    additionalProperties=False,
                ),
            ),
        },
    )


def parse_brain(text):
    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("Duplicate output field")
        return dict(pairs)

    data = json.loads(text, object_pairs_hook=unique)
    # Historical batch validator unwrapped only a single complete object.
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    if not isinstance(data, dict) or set(data) != {"inference process", "brain age"}:
        raise ValueError("Expected exactly the two MRI response fields")
    if (
        not isinstance(data["inference process"], str)
        or not data["inference process"].strip()
    ):
        raise ValueError("Empty MRI summary")
    age = data["brain age"]
    if type(age) is not int or age <= 0:
        raise ValueError("Expected a positive integer brain age")
    return age
