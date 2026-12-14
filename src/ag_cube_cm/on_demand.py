"""
ag_cube_cm.on_demand
====================

``on_demand`` mode: read climate and soil for the cells of an area straight
from the analysis-ready Zarr stores (:mod:`aggeodata.points`), simulate, and
write only the results.

No climate or soil cube is written. The cells come from the admin boundary
(``simulation.feature``) or from ``area.bbox``; by default every cell that
touches the boundary is kept (``area.cell_rule: intersects``) and district
numbers weight each cell by the fraction of its area inside the boundary.

Like :mod:`ag_cube_cm.pipeline`, this module is the only place it imports
aggeodata, and it is loaded only for ``mode: on_demand`` configs.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal

import click
import pandas as pd
import yaml
from pydantic import BaseModel, Field, model_validator

from ag_cube_cm.cli import (
    _DEFAULT_SOIL_DEPTHS,
    _DEFAULT_SOIL_VARS,
    CropSpec,
    ManagementSpec,
    SimSpec,
)

try:
    from aggeodata import points as agpoints
except ImportError as exc:  # pragma: no cover - depends on install extras
    raise ImportError(
        "mode: on_demand requires the aggeodata package (aggeodata.points). "
        "Install it with:  pip install 'ag-cube-cm[pipeline]'  — or use "
        "mode: with_cubes, which reads datacubes already on disk."
    ) from exc

logger = logging.getLogger(__name__)


class OnDemandDates(BaseModel):
    start: Annotated[date, Field(description="First day of weather to read")]
    end: Annotated[date, Field(description="Last day of weather to read")]

    @model_validator(mode="after")
    def _start_before_end(self) -> OnDemandDates:
        if self.start >= self.end:
            raise ValueError(f"dates.start ({self.start}) must be before dates.end ({self.end})")
        return self


class AreaSpec(BaseModel):
    cell_rule: Annotated[
        Literal["intersects", "centre"],
        Field(default="intersects", description=(
            "'intersects' = every 0.05 deg cell with part of its area inside the "
            "boundary (weighted by that fraction); 'centre' = cells whose centre "
            "is inside")),
    ]
    bbox: Annotated[
        list[float] | None,
        Field(default=None, min_length=4, max_length=4, description=(
            "[xmin, ymin, xmax, ymax]; used as the area when simulation.feature "
            "is null")),
    ]
    block_size: Annotated[
        int, Field(default=300, ge=1, description="Cells per block side, bounds memory")
    ]
    boundary_release: Annotated[
        str | None,
        Field(default=None, description=(
            "geoBoundaries release (snapshot id) for simulation.feature; null = the "
            "release pinned in aggeodata (or the GEOBOUNDARIES_RELEASE environment "
            "variable); 'current' = the live API. Recorded in the outputs.")),
    ]


class SoilPointsSpec(BaseModel):
    variables: Annotated[list[str], Field(default_factory=lambda: list(_DEFAULT_SOIL_VARS))]
    depths: Annotated[list[str], Field(default_factory=lambda: list(_DEFAULT_SOIL_DEPTHS))]
    min_valid_pixels: Annotated[
        int,
        Field(default=9, ge=0, le=36, description=(
            "A cell's soil is the mean of the 36 SoilGrids 1 km pixels inside it; "
            "with fewer valid pixels than this (weakest layer and variable) the "
            "cell is no-data (flag 2). 0 disables the check.")),
    ]


class OnDemandConfig(BaseModel):
    """Config for on_demand: read point tables, simulate, write results only."""

    mode: Literal["on_demand"]
    output_dir: Annotated[str, Field(description="Folder for the yield NetCDF and CSV")]
    suffix: Annotated[str, Field(description="Label in the output file names")]
    dates: OnDemandDates
    area: AreaSpec = Field(default_factory=AreaSpec)
    climate: Annotated[
        dict[str, str],
        Field(default_factory=lambda: dict(agpoints.DEFAULT_CLIMATE),
              description="CF variable -> source (chirps, chirts, agera5)"),
    ]
    soil: SoilPointsSpec = Field(default_factory=SoilPointsSpec)
    batch: Annotated[
        bool,
        Field(default=True, description=(
            "DSSAT: run each cell's sowing windows x seasons as treatments of one "
            "X-file, one DSSAT run per cell (same per-cell yields, fewer runs)")),
    ]
    simulation: SimSpec
    crop: CropSpec
    management: ManagementSpec

    @model_validator(mode="before")
    @classmethod
    def _record_tav_amp_by_default(cls, data: object) -> object:
        """on_demand reads the whole record anyway, so TAV/AMP come from it
        unless the config says otherwise (with_cubes keeps 'season'). Measured
        on Huila 2021-2025 the district means moved by under 0.06 %."""
        if isinstance(data, dict) and isinstance(data.get("simulation"), dict):
            data["simulation"].setdefault("tav_amp", "record")
        return data

    @model_validator(mode="after")
    def _check(self) -> OnDemandConfig:
        if not self.simulation.feature and not self.area.bbox:
            raise ValueError("on_demand needs simulation.feature or area.bbox")
        for var, src in self.climate.items():
            spec = agpoints.STORES.get(src)
            if spec is None or var not in spec.variables.values():
                raise ValueError(f"climate.{var}: source {src!r} has no variable {var!r}")
        missing = {"tasmax", "tasmin", "pr", "rsds"} - set(self.climate)
        if self.simulation.model == "dssat" and missing:
            raise ValueError(f"DSSAT needs climate variables {sorted(missing)}")
        return self

    @property
    def yield_path(self) -> Path:
        return Path(self.output_dir) / f"yield_{self.suffix}.nc"


# ---------------------------------------------------------------------------
# Cost estimate (ag-cube-cm validate)
# ---------------------------------------------------------------------------

#: Measured 2026-12-13/14 on an 8-core / 16-thread Windows laptop (Palmira,
#: Musanze, Huila; skill-test report, D:/data/skill_test). Rough: +-30 %.
#: data_s = data_base_s + data_per_cell_year_s * cells * years read;
#: one DSSAT run = run_base_s + run_per_treatment_s * treatments (one core);
#: speedup = measured throughput of the whole simulation step against ncores.
COST_MODEL: dict[str, Any] = {
    "startup_s": 3.0,
    "data_base_s": 9.0,
    "data_per_cell_year_s": 0.009,
    "run_base_s": 0.20,
    "run_per_treatment_s": 0.09,
    "speedup": {1: 1.0, 2: 1.85, 4: 2.9, 8: 3.1, 16: 3.6},
    "warn_above_s": 600,
}


def _speedup(ncores: int) -> float:
    pts = sorted(COST_MODEL["speedup"].items())
    n = max(1, min(int(ncores), os.cpu_count() or ncores))
    for (n0, s0), (n1, s1) in zip(pts, pts[1:], strict=False):
        if n0 <= n <= n1:
            return s0 + (s1 - s0) * (n - n0) / (n1 - n0)
    return pts[-1][1] if n > pts[-1][0] else pts[0][1]


def _fmt_s(sec: float) -> str:
    return f"{sec:.0f} s" if sec < 90 else f"{sec / 60:.0f} min"


def estimate(cfg: OnDemandConfig, n_cells: int | None = None,
             end: date | None = None) -> dict:
    """Jobs, DSSAT runs and an estimated time for an on_demand config.

    *n_cells* and *end* are looked up when not given (the admin boundary,
    cached after the first time, and the stores' end dates, cached for a day).
    """
    from ag_cube_cm.spatial.spatial_cm import (
        _SEASON_SPAN_DAYS,
        _SPINUP_DAYS,
        _window_date,
        batch_runs_per_cell,
        season_years,
    )

    m = cfg.management
    windows = [m.planting_date + timedelta(days=w * m.planting_window_days)
               for w in range(m.n_planting_windows)]
    n_rates = len(m.n_rates) if m.n_rates else 1
    notes: list[str] = []
    if n_cells is None:
        n_cells = len(_cells(cfg))
    end_all, end_per = (None, {})
    if end is None:
        end_all, end_per = agpoints.common_end_date(cfg.climate)
        end = min(cfg.dates.end, end_all)
    years = season_years(windows, cfg.dates.start, end)
    sim_cells = min(n_cells, cfg.simulation.max_pixels or n_cells)
    treatments = len(windows) * n_rates * len(years)
    jobs = sim_cells * treatments
    runs_cell = batch_runs_per_cell(windows, years, n_rates) if cfg.batch else treatments
    runs = sim_cells * runs_cell
    per_run = COST_MODEL["run_base_s"] + COST_MODEL["run_per_treatment_s"] * (
        treatments / runs_cell)
    speed = _speedup(cfg.simulation.ncores)
    sim_s = runs * per_run / speed
    n_days = (end - cfg.dates.start).days + 1
    data_s = COST_MODEL["data_base_s"] + COST_MODEL["data_per_cell_year_s"] * n_cells * (
        n_days / 365.25)
    total = COST_MODEL["startup_s"] + data_s + sim_s

    for k, wd in enumerate(windows):
        if wd.year > windows[0].year:
            notes.append(f"window {k} ({wd:%d %b}) falls in the next calendar year: it is "
                         f"sown in year + 1 of each season")
            break
    # Seasons the dates were meant to cover: the first window's season fits
    # inside dates.start .. dates.end. One of those dropped is worth a note.
    asked = [y for y in range(cfg.dates.start.year, cfg.dates.end.year + 1)
             if _window_date(windows[0], windows[0], y) - timedelta(days=_SPINUP_DAYS)
             >= cfg.dates.start
             and _window_date(windows[0], windows[0], y) + timedelta(days=_SEASON_SPAN_DAYS)
             <= cfg.dates.end]
    dropped = [y for y in asked if y not in years]
    if dropped:
        notes.append(f"season(s) {dropped} left out: the last window's season "
                     f"(sowing + 200 d) ends after {end} (data end), or its 30-day spin-up "
                     f"starts before dates.start")
    if cfg.simulation.max_pixels and cfg.simulation.max_pixels < n_cells:
        notes.append(f"max_pixels={cfg.simulation.max_pixels}: {sim_cells} of {n_cells} "
                     "cells simulated; climate and soil are still read for all cells")
    out = {
        "n_cells": int(n_cells), "n_cells_simulated": int(sim_cells),
        "n_windows": len(windows), "n_rates": n_rates, "seasons": years,
        "jobs": int(jobs), "dssat_runs": int(runs), "ncores": cfg.simulation.ncores,
        "estimate_s": {"data": round(data_s), "simulation": round(sim_s),
                       "total": round(total)},
        "end_date": str(end),
        "notes": notes,
        "over_limit": total > COST_MODEL["warn_above_s"],
    }
    if end_per:
        out["source_end_dates"] = {k: str(v) for k, v in end_per.items()}
    return out


def print_estimate(est: dict, echo=click.echo) -> None:  # noqa: ANN001
    """The cost lines of `ag-cube-cm validate`."""
    e = est["estimate_s"]
    echo(f"  Cells   : {est['n_cells']}"
         + (f" ({est['n_cells_simulated']} simulated)"
            if est["n_cells_simulated"] != est["n_cells"] else ""))
    echo(f"  Seasons : {', '.join(map(str, est['seasons'])) or 'none'} "
         f"(weather to {est['end_date']})")
    echo(f"  Jobs    : {est['n_cells_simulated']} cells x {est['n_windows']} windows x "
         f"{est['n_rates']} N rate(s) x {len(est['seasons'])} seasons = {est['jobs']:,}")
    echo(f"  DSSAT   : {est['dssat_runs']:,} runs (batched)")
    echo(f"  Estimate: ~{_fmt_s(e['total'])} (data ~{_fmt_s(e['data'])}, simulation "
         f"~{_fmt_s(e['simulation'])} at ncores {est['ncores']}); rough, +-30 %")
    for n in est["notes"]:
        echo(f"  Note    : {n}")
    if est["over_limit"]:
        echo(f"  WARNING : over {COST_MODEL['warn_above_s'] // 60} minutes. Use fewer "
             "windows (monthly = 12 over a year), a coarse pass on one season then "
             "refine, fewer seasons, or simulation.max_pixels for a quick check.")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def _cells(cfg: OnDemandConfig):  # noqa: ANN202
    from shapely.geometry import box

    sim = cfg.simulation
    grid = agpoints.grid_from_store("chirps")
    if sim.feature:
        return agpoints.cells_for_admin(grid, sim.country_code, sim.feature, sim.adm_level,
                                        cfg.area.cell_rule, **_release_kw(cfg))
    return agpoints.cells_in_polygon(grid, box(*cfg.area.bbox), cfg.area.cell_rule)


def _release_kw(cfg: OnDemandConfig) -> dict:
    """Pass the boundary release only when the config sets one."""
    return {"release": cfg.area.boundary_release} if cfg.area.boundary_release else {}


def _sim_yaml(cfg: OnDemandConfig) -> dict:
    """The SimulationConfig mapping SpatialCM is built from."""
    sim = cfg.simulation
    sim_yaml: dict = {
        "GENERAL_INFO": {
            "country": sim.country, "country_code": sim.country_code,
            "model": sim.model, "working_path": sim.working_path,
            "dssat_path": sim.dssat_path, "ncores": sim.ncores,
            "tav_amp_from": sim.tav_amp,
        },
        "SPATIAL_INFO": {
            "feature_name": "shapeName", "adm_level": sim.adm_level,
            # The cells are already the area: no second clip.
            "feature": None, "weather_path": None, "soil_path": None,
            "output_path": str(cfg.yield_path), "dem_path": None,
        },
        "CROP": {"name": cfg.crop.name, "cultivar": cfg.crop.cultivar},
        "MANAGEMENT": {
            "planting_date": str(cfg.management.planting_date),
            "n_planting_windows": cfg.management.n_planting_windows,
            "planting_window_days": cfg.management.planting_window_days,
        },
    }
    if cfg.management.fertilizer_schedule:
        sim_yaml["MANAGEMENT"]["fertilizer_schedule"] = [
            {"days_after_planting": e.days_after_planting,
             "n_kg_ha": e.n_kg_ha, "p_kg_ha": e.p_kg_ha}
            for e in cfg.management.fertilizer_schedule
        ]
    if cfg.management.n_rates:
        sim_yaml["MANAGEMENT"]["n_rates"] = [float(r) for r in cfg.management.n_rates]
    return sim_yaml


class _Model:
    """SpatialCM built from an on_demand config (temporary config file)."""

    def __init__(self, cfg: OnDemandConfig) -> None:
        self.cfg = cfg

    def __enter__(self):  # noqa: ANN204
        from ag_cube_cm.config.loader import load_config
        from ag_cube_cm.spatial.spatial_cm import SpatialCM

        self.tmp = Path(self.cfg.simulation.working_path) / "_run_config.yaml"
        self.tmp.parent.mkdir(parents=True, exist_ok=True)
        with open(self.tmp, "w") as fh:
            yaml.dump(_sim_yaml(self.cfg), fh, default_flow_style=False, sort_keys=False)
        try:
            self.cm = SpatialCM(load_config(str(self.tmp)))
        except Exception:
            self.tmp.unlink(missing_ok=True)
            raise
        return self.cm

    def __exit__(self, *exc) -> None:  # noqa: ANN002
        try:
            self.cm.close()
        finally:
            self.tmp.unlink(missing_ok=True)


def _run_on_demand(cfg: OnDemandConfig, dry_run: bool = False) -> dict:
    """Execute mode: on_demand. Returns the run summary plus stage timings.

    The stores' end dates, the climate (one thread per source) and the soil are
    read at the same time; the weather is then cut at the earliest source end.
    """
    from ag_cube_cm.spatial.spatial_cm import PointInputs

    sim = cfg.simulation
    area = sim.feature or f"bbox {cfg.area.bbox}"
    if dry_run:
        click.echo(f"[dry-run] Cells : {area} ({cfg.area.cell_rule}), 0.05 deg CHIRPS grid")
        click.echo(f"[dry-run] Read  : {cfg.climate} + SoilGrids {cfg.soil.variables}")
        click.echo(f"[dry-run] Write : {cfg.yield_path} and .csv (no cubes)")
        return {"status": "dry_run"}

    timings: dict[str, float] = {}

    def timed(name: str, fn, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        t0 = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            timings[name] = round(time.perf_counter() - t0, 2)
            click.echo(f"  {name}: {timings[name]:.1f} s")

    grid = timed("grid", agpoints.grid_from_store, "chirps")
    if sim.feature:
        cells = timed("cells", agpoints.cells_for_admin, grid, sim.country_code, sim.feature,
                      sim.adm_level, cfg.area.cell_rule, **_release_kw(cfg))
    else:
        from shapely.geometry import box

        cells = timed("cells", agpoints.cells_in_polygon, grid, box(*cfg.area.bbox),
                      cfg.area.cell_rule)
    if len(cells) == 0:
        return {"status": "error", "message": f"No cells in {area}"}

    def _part(name: str, fn, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        timings[name] = round(time.perf_counter() - t0, 2)
        return out

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_end = pool.submit(_part, "end_dates", agpoints.common_end_date, cfg.climate)
        f_clim = pool.submit(_part, "climate", agpoints.extract_climate, cells,
                             str(cfg.dates.start), str(cfg.dates.end), sources=cfg.climate,
                             block_size=cfg.area.block_size)
        f_soil = pool.submit(_part, "soil", agpoints.extract_soil, cells, cfg.soil.variables,
                             cfg.soil.depths, units="mapped", block_size=cfg.area.block_size)
        end_all, end_per = f_end.result()
        weather, soil = f_clim.result(), f_soil.result()
    timings["data (parallel)"] = round(time.perf_counter() - t0, 2)
    click.echo(f"  data: {timings['data (parallel)']:.1f} s (end dates "
               f"{timings['end_dates']:.1f}, climate {timings['climate']:.1f}, soil "
               f"{timings['soil']:.1f}, read at the same time)")
    end = min(cfg.dates.end, end_all)
    if end < cfg.dates.end:
        logger.warning("dates.end %s is past the earliest source end %s (%s); "
                       "using weather to %s", cfg.dates.end, end_all, end_per, end)
    weather = weather[weather["date"] <= pd.Timestamp(end)].reset_index(
        drop=True)
    mask = agpoints.validity_mask(cells, weather, soil)

    cells_df = cells.to_frame()[["cell_id", "lat", "lon", "inside_fraction"]]
    inputs = PointInputs(cells=cells_df, weather=weather, soil=soil, end_date=end,
                         cell_rule=cfg.area.cell_rule,
                         min_soil_pixels=cfg.soil.min_valid_pixels,
                         batch=cfg.batch, boundary=getattr(cells, "boundary", None))

    t0 = time.perf_counter()
    with _Model(cfg) as cm:
        result = cm.run_points(inputs, max_pixels=sim.max_pixels)
    timings["simulation"] = round(time.perf_counter() - t0, 2)
    click.echo(f"  simulation: {timings['simulation']:.1f} s")

    from ag_cube_cm.spatial.spatial_cm import records_path

    return {
        "status": "ok",
        **result.summary(),
        "records_path": str(records_path(cfg.yield_path)),
        "n_cells": len(cells),
        "n_cells_all_sources": int(mask["valid"].sum()),
        "end_date": str(end),
        "source_end_dates": {k: str(v) for k, v in end_per.items()},
        "timings_s": timings,
    }


def assemble_on_demand(cfg: OnDemandConfig, records_csv: str | None = None) -> dict:
    """Redo ranking, gridding and writing from a run's saved records."""
    with _Model(cfg) as cm:
        result = cm.assemble_from_records(records_csv)
    return {"status": "ok", **result.summary()}


# ---------------------------------------------------------------------------
# One-call summary (ag-cube-cm run --summary-json)
# ---------------------------------------------------------------------------

def _versions() -> dict:
    import importlib.metadata as md
    import platform

    out = {"python": platform.python_version()}
    for pkg in ("ag-cube-cm", "aggeodata"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def build_summary(cfg: OnDemandConfig, result: dict, est: dict | None,
                  config_path: str) -> dict:
    """The JSON printed by `ag-cube-cm run --summary-json`.

    Everything an agent needs to answer: versions, output paths, flag counts
    over the area's cells, the quality gate, district means per window /
    season / rate with coverage and ranks, the best window (and rate), and the
    zero-yield diagnosis.
    """
    district = result.get("district") or {}
    gate = district.get("quality_gate")
    rows = district.get("per_window_year", [])
    win_rank = {int(k): v for k, v in (district.get("window_rank") or {}).items()}
    rate_rank = {int(k): v for k, v in (district.get("n_rate_rank") or {}).items()}

    def _over_seasons(key: str, level: int) -> float | None:
        vals = [r["mean_weighted"] for r in rows if r.get(key) == level
                and r["mean_weighted"] is not None]
        return round(sum(vals) / len(vals), 1) if vals else None

    windows = []
    for w in sorted({r["planting_window"] for r in rows}):
        windows.append({"planting_window": w,
                        "planting_date": next(r["planting_date"] for r in rows
                                              if r["planting_window"] == w),
                        "mean_weighted_over_seasons": _over_seasons("planting_window", w),
                        "rank": win_rank.get(w)})
    best_w = next((w for w in windows if w["rank"] == 1), None)
    out: dict[str, Any] = {
        "status": result.get("status"),
        "versions": _versions(),
        "config": str(config_path),
        "outputs": {"netcdf": result.get("output_path"),
                    "csv": str(Path(result["output_path"]).with_suffix(".csv"))
                    if result.get("output_path") else None,
                    "records": result.get("records_path")},
        "area": {"feature": cfg.simulation.feature, "bbox": cfg.area.bbox,
                 "adm_level": cfg.simulation.adm_level,
                 "cell_rule": district.get("cell_rule"),
                 "n_cells": result.get("n_cells"),
                 "n_cells_thin_soil": district.get("n_cells_thin_soil"),
                 "boundary": district.get("boundary")},
        "crop": {"name": cfg.crop.name, "cultivar": cfg.crop.cultivar},
        "seasons": result.get("years"),
        "end_date": result.get("end_date"),
        "source_end_dates": result.get("source_end_dates"),
        "flags_in_district": ({k: gate[k] for k in ("n_cells", "n_jobs", "n_ok", "n_failed",
                                                   "n_no_data")} if gate else None),
        "quality_gate": gate,
        "district": {
            "weighting": district.get("weighting"),
            "per_window_season": rows,
            "windows": windows,
            "best_window": best_w,
            "unranked": district.get("unranked"),
            "seasons_left_out_of_ranking": district.get("seasons_left_out_of_ranking"),
        },
        "zero_yield": district.get("zero_yield"),
        "estimate": est,
        "timings_s": result.get("timings_s"),
        "sample_errors": result.get("sample_errors"),
    }
    if district.get("n_rates_kg_ha"):
        rates = district["n_rates_kg_ha"]
        rl = [{"n_rate_kg_ha": r,
               "mean_weighted_over_seasons_windows": _over_seasons("n_rate_kg_ha", r),
               "rank": rate_rank.get(i)} for i, r in enumerate(rates)]
        out["district"]["n_rates"] = rl
        out["district"]["best_n_rate"] = next((r for r in rl if r["rank"] == 1), None)
    return out
