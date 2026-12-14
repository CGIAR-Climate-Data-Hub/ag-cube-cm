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

Rankings (sowing windows, nitrogen rates) score each level by the mean over
seasons of its district mean. A level is ranked only when it has a district
mean in every season used; a season with no ok cell in any level is left out.
A level without a value in some season is not ranked (rank NA, listed after the
ranked ones) instead of being scored on fewer seasons.

The quality gate counts only the area's cells (``inside_fraction > 0``): the
NetCDF grid also holds fill cells around the boundary, flagged no-data, which
are not part of the district.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["WEIGHTING", "GATE_THRESHOLDS", "district_summary", "rank_treatments",
           "quality_gate", "zero_yield_diagnosis"]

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

    Each level's score is the mean over seasons of its per-season district
    mean (averaged first over any other treatment factor), so every season
    counts equally. Rank 1 is the highest yield.

    A season in which no level has a value is left out. A level that has no
    value in one of the remaining seasons gets rank NA: scoring it on fewer
    seasons would compare it unfairly. ``attrs["seasons_left_out"]`` and
    ``attrs["unranked"]`` (level -> seasons without a value) say which.
    """
    per = summary.groupby([treatment, "year"])[value].mean().unstack("year")
    seasons_out = [int(y) for y in per.columns if per[y].isna().all()]
    per = per.drop(columns=seasons_out)
    complete = per.notna().all(axis=1) if per.shape[1] else pd.Series(False, index=per.index)
    score = per.mean(axis=1)
    ranks = score.where(complete).rank(ascending=False, method="min")
    out = pd.DataFrame({treatment: per.index, value: score.where(complete).values,
                        "rank": ranks.astype("Int64").values})
    out.attrs["seasons_left_out"] = seasons_out
    out.attrs["unranked"] = {
        int(lvl): [int(y) for y in per.columns if pd.isna(per.loc[lvl, y])] or seasons_out
        for lvl in per.index[~complete]}
    return out


#: Defaults catch catastrophic failure only (see the skill's quality gate).
GATE_THRESHOLDS = {"min_ok_fraction": 0.20, "max_fail_fraction": 0.50,
                   "min_mean_yield": 200.0, "min_mean_yield_legume": 150.0}
_LEGUMES = {"bean", "soybean", "peanut", "cowpea", "chickpea", "pigeonpea", "faba bean"}


def quality_gate(records: pd.DataFrame, weights: pd.Series, crop: str = "") -> dict:
    """The skill's quality gate, over the area's cells only.

    Counts jobs (cell x window x season [x rate]) in cells with
    ``inside_fraction > 0``; the fill cells of the NetCDF grid are never in
    *records*, and a cell outside the boundary would have weight 0.

    Returns the counts, the fractions, each check and ``passed``. The mean
    yield threshold drops to 150 kg/ha for legumes.
    """
    df = records.copy()
    df["w"] = df["cell_id"].map(weights).astype(float)
    df = df[df["w"] > 0]
    n = len(df)
    n_ok = int((df["flag"] == 0).sum())
    n_failed = int((df["flag"] == 1).sum())
    n_no_data = int((df["flag"] == 2).sum())
    ok_vals = df.loc[df["flag"] == 0, "value"].astype(float)
    mean_y = float(np.nanmean(ok_vals)) if n_ok and ok_vals.notna().any() else 0.0
    ok_frac = n_ok / n if n else 0.0
    fail_frac = n_failed / max(n_ok + n_failed, 1)
    legume = crop.strip().lower() in _LEGUMES
    min_mean = GATE_THRESHOLDS["min_mean_yield_legume" if legume else "min_mean_yield"]
    checks = {
        "ok_fraction": {"value": round(ok_frac, 4), "min": GATE_THRESHOLDS["min_ok_fraction"],
                        "passed": ok_frac >= GATE_THRESHOLDS["min_ok_fraction"]},
        "fail_fraction": {"value": round(fail_frac, 4),
                          "max": GATE_THRESHOLDS["max_fail_fraction"],
                          "passed": fail_frac <= GATE_THRESHOLDS["max_fail_fraction"]},
        "mean_yield": {"value": round(mean_y, 1), "min": min_mean, "passed": mean_y >= min_mean},
    }
    return {
        "scope": "cells with inside_fraction > 0",
        "n_cells": int(df["cell_id"].nunique()),
        "n_jobs": n, "n_ok": n_ok, "n_failed": n_failed, "n_no_data": n_no_data,
        "checks": checks,
        "passed": all(c["passed"] for c in checks.values()),
    }


def _season_climate(jobs: pd.DataFrame, w_by_cell: dict, season_days: int) -> dict | None:
    """Mean tmax / tmin and rain total from sowing to sowing + *season_days*,
    averaged over *jobs* (``cell_id``, ``planting_date``)."""
    tx, tn, rain = [], [], []
    for row in jobs.itertuples(index=False):
        w = w_by_cell.get(row.cell_id)
        if w is None or not len(w):
            continue
        d = w["date"].to_numpy()
        t0 = np.datetime64(pd.Timestamp(row.planting_date))
        i0, i1 = np.searchsorted(d, [t0, t0 + np.timedelta64(season_days, "D")])
        if i1 <= i0:
            continue
        seg = w.iloc[i0:i1]
        tx.append(float(seg["tasmax"].mean()))
        tn.append(float(seg["tasmin"].mean()))
        rain.append(float(seg["pr"].sum()))
    if not tx:
        return None
    return {"tmax_mean_c": round(float(np.mean(tx)), 1),
            "tmin_mean_c": round(float(np.mean(tn)), 1),
            "rain_total_mm": round(float(np.mean(rain)), 0)}


def zero_yield_diagnosis(records: pd.DataFrame, cells: pd.DataFrame, w_by_cell: dict,
                         season_days: int = 120, max_jobs: int = 1500) -> dict:
    """Which cells yield nothing although the model ran, and how their season
    climate differs from the producing cells.

    A *zero-yield cell* ran (flag 0) and yielded 0 in every job; a producing
    cell yielded more than 0 at least once. The season is sowing to sowing +
    *season_days* (the crop's typical maturity). At most *max_jobs* jobs per
    group are sampled (fixed seed) for the climate means.

    The hint compares the groups: mean temperature 4 degC or more below the
    producing cells -> too cold for the cultivar; rain under 60 % of theirs ->
    too dry; otherwise no clear climate contrast (look at the soil).
    """
    ok = records[(records["flag"] == 0) & records["value"].notna()]
    if ok.empty:
        return {"n_cells": 0, "note": "no successful job"}
    per_cell = ok.groupby("cell_id")["value"].agg(["max", "size"])
    zero_ids = per_cell.index[per_cell["max"] <= 0].tolist()
    prod_ids = per_cell.index[per_cell["max"] > 0].tolist()
    w = cells.set_index("cell_id")["inside_fraction"].astype(float)
    out: dict = {
        "n_cells": len(zero_ids),
        "area_share": round(float(w.reindex(zero_ids).sum() / w.sum()), 4) if len(w) else 0.0,
        "zero_jobs_share_of_ok": round(float((ok["value"] <= 0).mean()), 4),
        "definition": "flag 0 and yield 0 in every job of the cell",
    }
    if not zero_ids:
        return out
    sel = cells.set_index("cell_id").reindex(zero_ids)
    out["extent"] = {"lat": [round(float(sel["lat"].min()), 3), round(float(sel["lat"].max()), 3)],
                     "lon": [round(float(sel["lon"].min()), 3), round(float(sel["lon"].max()), 3)]}
    has_weather = {"tasmax", "tasmin", "pr"} <= set(
        next(iter(w_by_cell.values())).columns) if w_by_cell else False
    if "planting_date" not in ok or not has_weather:
        return out
    rng = np.random.default_rng(0)

    def _sample(ids: list) -> pd.DataFrame:
        jobs = ok[ok["cell_id"].isin(ids)]
        if len(jobs) > max_jobs:
            jobs = jobs.iloc[np.sort(rng.choice(len(jobs), max_jobs, replace=False))]
        return jobs

    zc = _season_climate(_sample(zero_ids), w_by_cell, season_days)
    pc = _season_climate(_sample(prod_ids), w_by_cell, season_days) if prod_ids else None
    out["season_days"] = int(season_days)
    out["zero_cells_climate"] = zc
    out["producing_cells_climate"] = pc
    if zc and pc:
        dt = ((zc["tmax_mean_c"] + zc["tmin_mean_c"]) - (pc["tmax_mean_c"] + pc["tmin_mean_c"])) / 2
        rain_ratio = zc["rain_total_mm"] / pc["rain_total_mm"] if pc["rain_total_mm"] else 1.0
        if dt <= -4:
            hint = (f"colder than the producing cells by {abs(dt):.1f} degC on average: "
                    "likely too cold for the cultivar (highland cells)")
        elif rain_ratio < 0.6:
            hint = (f"drier than the producing cells ({rain_ratio:.0%} of their rain): "
                    "likely water-limited")
        else:
            hint = "no clear climate contrast with the producing cells: check the soil"
        out["hint"] = hint
    return out
