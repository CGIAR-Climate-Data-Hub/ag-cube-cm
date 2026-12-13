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
import time
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import click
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


def _run_on_demand(cfg: OnDemandConfig, dry_run: bool = False) -> dict:
    """Execute mode: on_demand. Returns the run summary plus stage timings."""
    from shapely.geometry import box

    from ag_cube_cm.config.loader import load_config
    from ag_cube_cm.spatial.spatial_cm import PointInputs, SpatialCM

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
                      sim.adm_level, cfg.area.cell_rule)
    else:
        cells = timed("cells", agpoints.cells_in_polygon, grid, box(*cfg.area.bbox),
                      cfg.area.cell_rule)
    if len(cells) == 0:
        return {"status": "error", "message": f"No cells in {area}"}

    end_all, end_per = timed("end_dates", agpoints.common_end_date, cfg.climate)
    end = min(cfg.dates.end, end_all)
    if end < cfg.dates.end:
        logger.warning("dates.end %s is past the earliest source end %s (%s); "
                       "reading to %s", cfg.dates.end, end_all, end_per, end)
    weather = timed("climate", agpoints.extract_climate, cells, str(cfg.dates.start), str(end),
                    sources=cfg.climate, block_size=cfg.area.block_size)
    soil = timed("soil", agpoints.extract_soil, cells, cfg.soil.variables, cfg.soil.depths,
                 units="mapped", block_size=cfg.area.block_size)
    mask = agpoints.validity_mask(cells, weather, soil)

    cells_df = cells.to_frame()[["cell_id", "lat", "lon", "inside_fraction"]]
    inputs = PointInputs(cells=cells_df, weather=weather, soil=soil, end_date=end,
                         cell_rule=cfg.area.cell_rule,
                         min_soil_pixels=cfg.soil.min_valid_pixels,
                         batch=cfg.batch)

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

    tmp_cfg = Path(sim.working_path) / "_run_config.yaml"
    tmp_cfg.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_cfg, "w") as fh:
        yaml.dump(sim_yaml, fh, default_flow_style=False, sort_keys=False)
    try:
        t0 = time.perf_counter()
        with SpatialCM(load_config(str(tmp_cfg))) as cm:
            result = cm.run_points(inputs, max_pixels=sim.max_pixels)
        timings["simulation"] = round(time.perf_counter() - t0, 2)
        click.echo(f"  simulation: {timings['simulation']:.1f} s")
    finally:
        tmp_cfg.unlink(missing_ok=True)

    return {
        "status": "ok",
        **result.summary(),
        "n_cells": len(cells),
        "n_cells_all_sources": int(mask["valid"].sum()),
        "end_date": str(end),
        "source_end_dates": {k: str(v) for k, v in end_per.items()},
        "timings_s": timings,
    }
