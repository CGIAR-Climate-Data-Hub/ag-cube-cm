"""
ag_cube_cm.spatial.district
===========================

District-level numbers from per-cell results, with each cell weighted by the
fraction of its area inside the district boundary.

Per-cell yields are never scaled by the weight: a cell that is 30 % inside the
district still reports the yield simulated for that cell. The weight only says
how much of the district the cell stands for, so it enters means and rankings.

Weighted mean over the cells that ran successfully (flag 0):

    mean_w = sum(w_i * y_i) / sum(w_i)

``coverage`` is the share of the district's weight carried by those cells
(sum of their weights over the sum of all cells' weights), so a low coverage
flags a district mean resting on a small part of the district.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["WEIGHTING", "district_summary", "rank_treatments"]

#: Recorded in the output metadata.
WEIGHTING = (
    "district means and rankings weight each cell by inside_fraction "
    "(area of cell inside the boundary / cell area), over cells with flag 0; "
    "per-cell values are unweighted"
)


def district_summary(
    records: pd.DataFrame,
    weights: pd.Series,
    by: tuple[str, ...] = ("window_idx", "year"),
) -> pd.DataFrame:
    """Weighted and unweighted district means per treatment group.

    Parameters
    ----------
    records : pandas.DataFrame
        One row per job with ``cell_id``, ``value``, ``flag`` and the *by* columns.
    weights : pandas.Series
        ``inside_fraction`` indexed by ``cell_id``.
    by : tuple of str
        Grouping columns (planting window and year by default; a nitrogen-rate
        column, when a run has one, is grouped the same way).

    Returns
    -------
    pandas.DataFrame
        One row per group: ``mean_weighted``, ``mean_unweighted``, ``n_cells``,
        ``n_ok``, ``coverage``.
    """
    df = records.copy()
    df["w"] = df["cell_id"].map(weights).astype(float)
    ok = (df["flag"] == 0) & np.isfinite(df["value"])
    df["w_ok"] = np.where(ok, df["w"], 0.0)
    df["wy"] = np.where(ok, df["w"] * df["value"], 0.0)
    df["y_ok"] = np.where(ok, df["value"], np.nan)
    g = df.groupby(list(by), sort=True)
    out = pd.DataFrame({
        "n_cells": g.size(),
        "n_ok": g["y_ok"].count(),
        "mean_unweighted": g["y_ok"].mean(),
        "w_sum": g["w"].sum(),
        "w_ok": g["w_ok"].sum(),
        "wy": g["wy"].sum(),
    })
    with np.errstate(invalid="ignore", divide="ignore"):
        out["mean_weighted"] = np.where(out["w_ok"] > 0, out["wy"] / out["w_ok"], np.nan)
        out["coverage"] = np.where(out["w_sum"] > 0, out["w_ok"] / out["w_sum"], np.nan)
    return out[["mean_weighted", "mean_unweighted", "n_cells", "n_ok", "coverage"]].reset_index()


def rank_treatments(
    summary: pd.DataFrame,
    treatment: str = "window_idx",
    value: str = "mean_weighted",
) -> pd.DataFrame:
    """Rank treatment levels (sowing windows, nitrogen rates) by district yield.

    Each level's score is the mean over years of its per-year district mean,
    so every season counts equally. Rank 1 is the highest yield.
    """
    score = summary.groupby(treatment)[value].mean()
    ranks = score.rank(ascending=False, method="min")
    return pd.DataFrame({treatment: score.index, value: score.values,
                         "rank": ranks.astype("Int64").values})
