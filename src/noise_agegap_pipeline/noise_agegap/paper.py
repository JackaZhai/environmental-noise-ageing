"""Primary and expanded continuous Lden models (Table S5, Fig. 3a, Fig. S2)."""

from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm
from ..common import covariates, gap_columns, rhs, noise_frame


def rcs(values, knots):
    x = np.asarray(values, dtype=float)
    a, b, c, d = knots
    if not a < b < c < d:
        raise ValueError("Non-increasing knots")

    def cubic(k):
        return np.maximum(x - k, 0) ** 3

    def nonlinear(k):
        return (
            cubic(k) - cubic(c) * (d - k) / (d - c) + cubic(d) * (c - k) / (d - c)
        ) / (d - a) ** 2

    return np.column_stack([x, nonlinear(a), nonlinear(b)])


def continuous(df, cfg):
    spec = cfg["exposure_spline"]
    ref = spec["reference"]
    grid = np.unique(np.r_[np.linspace(*spec["limits"], 201), ref, 60.0, 65.0, 70.0])
    delta = rcs(grid, spec["knots"]) - rcs([ref], spec["knots"])
    terms = ["rcs1", "rcs2", "rcs3"]
    rows, curves = [], []
    z = norm.ppf(0.975)
    for model in cfg["models"]:
        num, cat = covariates(cfg, model)
        for gap in gap_columns(cfg):
            block = (
                noise_frame(df, [gap]).dropna(subset=[gap, "Lden", *num, *cat]).copy()
            )
            info = {
                "gap_column": gap,
                "n": len(block),
                "model": model,
                "reference_Lden": ref,
            }
            if len(block) < 30 or block.Lden.nunique() < 6:
                rows.append(dict(info, status="not_estimated"))
                continue
            block[terms] = rcs(block.Lden, spec["knots"])
            block["Lden10"] = block.Lden / 10

            def fit(x):
                return smf.ols(
                    f"{gap} ~ {x} + {rhs(cfg,model)}", block, missing="raise"
                ).fit(cov_type="HC3")

            linear = fit("Lden10")
            full = fit(" + ".join(terms))
            cov = full.cov_params().loc[terms, terms].to_numpy()
            y = np.einsum("ij,j->i", delta, full.params[terms].to_numpy())
            se = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", delta, cov, delta)))
            if not np.isfinite(se).all():
                raise ValueError("Nonfinite spline interval")
            curves.append(
                pd.DataFrame(
                    dict(info, Lden=grid, beta=y, ci_low=y - z * se, ci_high=y + z * se)
                )
            )
            lo, hi = linear.conf_int().loc["Lden10"]
            rows.append(
                dict(
                    info,
                    status="ok",
                    linear_beta_10db=linear.params.Lden10,
                    linear_ci_low=lo,
                    linear_ci_high=hi,
                    linear_p=linear.pvalues.Lden10,
                    overall_p=float(
                        full.wald_test("rcs1=0,rcs2=0,rcs3=0", scalar=True).pvalue
                    ),
                    nonlinear_p=float(
                        full.wald_test("rcs2=0,rcs3=0", scalar=True).pvalue
                    ),
                )
            )
    summary = pd.DataFrame(rows)
    for col in ("linear_p", "overall_p", "nonlinear_p"):
        if col in summary:
            summary[col + "_bonferroni"] = (summary[col] * len(cfg["systems"])).clip(
                upper=1
            )
    return summary, pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
