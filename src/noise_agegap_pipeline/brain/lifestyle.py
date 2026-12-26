"""Rank the two strongest inverse associations in each Fig. 6b column."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


def panel_c(data):
    frame = data.copy()
    if "model" in frame:
        frame = frame.loc[frame.model.eq("Primary")].copy()
    if "cohort" in frame:
        frame = frame.loc[frame.cohort.eq("High")].copy()
    beta = "standardized_beta" if "standardized_beta" in frame else "beta"
    if (
        len(frame) != 128
        or frame.organ.nunique() != 8
        or frame.factor.nunique() != 16
        or frame[["organ", "factor"]].isna().any().any()
        or frame.duplicated(["organ", "factor"]).any()
        or not frame.p_value.between(0, 1).all()
        or not np.isfinite(frame[beta]).all()
    ):
        raise ValueError(
            "Expected 16 factors by eight phenotypes in the primary high-noise analysis"
        )
    frame["q_fdr"] = multipletests(frame.p_value, method="fdr_bh")[1]
    # Drop archive-only absolute ranks. Neither P nor q determines selection.
    frame = frame.drop(columns="rank_abs_effect", errors="ignore")
    ranked = frame.loc[frame[beta] < 0].sort_values(["organ", beta, "factor"]).copy()
    ranked["inverse_rank"] = ranked.groupby("organ").cumcount() + 1
    leading = ranked.loc[ranked.inverse_rank <= 2]
    if len(leading) != 16:
        raise ValueError("Fewer than two inverse estimates for an outcome")
    return leading
