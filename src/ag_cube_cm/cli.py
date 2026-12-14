"""
ag-cube-cm CLI
==============

Three execution modes, selected by the ``mode`` key in the YAML config:

  with_cubes    Weather + soil NetCDF datacubes already exist on disk.
                Skips all data acquisition; runs DSSAT directly.

  full_pipeline Downloads climate (CHIRPS / CHIRTS / AgERA5) and soil
                (SoilGrids) data via aggeodata, builds both datacubes,
                then runs the crop model simulation.

  on_demand     Reads climate and soil for the area's cells straight from
                the Zarr stores (aggeodata.points), simulates, and writes
                only the results — no cubes.

Usage
-----
    ag-cube-cm run       CONFIG.yaml [--dry-run] [--summary-json]
    ag-cube-cm validate  CONFIG.yaml | - [--no-estimate]
    ag-cube-cm assemble  CONFIG.yaml [--records RECORDS.csv]
    ag-cube-cm template  with_cubes | full_pipeline | on_demand

Entry point
-----------
    Registered as ``ag-cube-cm`` in pyproject.toml [project.scripts].
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import click
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# `full_pipeline` mode lives in ag_cube_cm.pipeline, which is the only module
# that imports aggeodata. It is loaded on demand (see _full_pipeline_config)
# so `with_cubes` runs — and the CLI itself — work without the data-acquisition
# dependencies installed.

# ---------------------------------------------------------------------------
# Shared sub-models
# ---------------------------------------------------------------------------

_DEFAULT_SOIL_VARS = [
    "clay", "sand", "silt", "bdod", "cfvo",
    "soc", "phh2o", "wv0010", "wv0033", "wv1500",
]
_DEFAULT_SOIL_DEPTHS = ["0-5", "5-15", "15-30", "30-60", "60-100"]


class FertilizerEvent(BaseModel):
    """Single fertilizer application expressed as days after planting."""

    days_after_planting: Annotated[int, Field(ge=0)]
    n_kg_ha: Annotated[float, Field(ge=0.0, default=0.0)]
    p_kg_ha: Annotated[float, Field(ge=0.0, default=0.0)]


class CropSpec(BaseModel):
    name: Annotated[str, Field(description="Crop name, e.g. 'Maize'")]
    cultivar: Annotated[str | None, Field(default=None, description="DSSAT cultivar ID")]

    @field_validator("name", mode="before")
    @classmethod
    def _title(cls, v: str) -> str:
        return v.strip().title()


class ManagementSpec(BaseModel):
    planting_date: Annotated[date, Field(description="Base planting date (YYYY-MM-DD)")]
    n_planting_windows: Annotated[int, Field(default=1, ge=1)]
    planting_window_days: Annotated[int, Field(default=14, ge=1)]
    fertilizer_schedule: Annotated[list[FertilizerEvent], Field(default_factory=list)]
    n_rates: Annotated[
        list[Annotated[float, Field(ge=0.0)]] | None,
        Field(default=None, min_length=1, description=(
            "N rates to compare (kg N/ha), as treatments of one run (on_demand); "
            "fertilizer_schedule gives the timing and split of each rate")),
    ]

    @model_validator(mode="after")
    def _sort_fert(self) -> ManagementSpec:
        if self.fertilizer_schedule:
            self.fertilizer_schedule = sorted(
                self.fertilizer_schedule, key=lambda e: e.days_after_planting
            )
        if self.n_rates is not None and not self.fertilizer_schedule:
            raise ValueError("management.n_rates needs a fertilizer_schedule: its events "
                             "give the timing and the split of each rate")
        return self


class SimSpec(BaseModel):
    country: str
    country_code: Annotated[str, Field(min_length=2, max_length=5)]
    working_path: Annotated[str, Field(description="Run directory — no spaces (Fortran constraint)")]
    model: Annotated[
        Literal["dssat", "banana_n", "simple_model", "caf"],
        Field(default="dssat"),
    ]
    dssat_path: Annotated[str | None, Field(default=None)]
    ncores: Annotated[int, Field(default=4, ge=1)]
    max_pixels: Annotated[int | None, Field(default=None, ge=1,
        description="Cap pixel count for quick tests; null = all pixels")]
    feature: Annotated[str | None, Field(default=None,
        description="Admin-unit name to restrict simulation (null = full bbox)")]
    adm_level: Annotated[int, Field(default=2, ge=0, le=5)]
    tav_amp: Annotated[
        Literal["season", "record"],
        Field(default="season", description=(
            "TAV/AMP in the DSSAT weather header: 'season' = from the season "
            "written (previous behaviour); 'record' = from the full weather record")),
    ]

    @field_validator("country_code", mode="before")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("working_path", mode="after")
    @classmethod
    def _warn_spaces(cls, v: str) -> str:
        if " " in v:
            logger.warning(
                "working_path '%s' contains spaces — DSSAT will silently fail (rc=99). "
                "Use a path without spaces.",
                v,
            )
        return v


# ---------------------------------------------------------------------------
# Mode 1 — with_cubes
# ---------------------------------------------------------------------------

class WithCubesConfig(BaseModel):
    """Config when weather + soil datacubes already exist on disk."""

    mode: Literal["with_cubes"]
    weather_path: Annotated[str, Field(description="Path to climate NetCDF (CF names: pr/tasmax/tasmin/rsds)")]
    soil_path: Annotated[str, Field(description="Path to soil NetCDF (depth x y x)")]
    output_path: Annotated[str, Field(description="Where to write the yield NetCDF")]
    simulation: SimSpec
    crop: CropSpec
    management: ManagementSpec

    @model_validator(mode="after")
    def _files_exist(self) -> WithCubesConfig:
        for label, p in [("weather_path", self.weather_path), ("soil_path", self.soil_path)]:
            if not Path(p).exists():
                raise ValueError(f"{label} does not exist: {p!r}")
        return self



# ---------------------------------------------------------------------------
# Discriminated union + loader
# ---------------------------------------------------------------------------

def _on_demand_config() -> type[BaseModel]:
    """Return ``OnDemandConfig``, importing the aggeodata-backed module."""
    from ag_cube_cm.on_demand import OnDemandConfig

    return OnDemandConfig


def _full_pipeline_config() -> type[BaseModel]:
    """Return ``FullPipelineConfig``, importing the aggeodata-backed module.

    Kept behind a function so the import cost — and the aggeodata dependency —
    is paid only by configs that actually ask for ``mode: full_pipeline``.
    """
    from ag_cube_cm.pipeline import FullPipelineConfig

    return FullPipelineConfig


def load_run_config(path: str | Path) -> BaseModel:
    """Parse and validate a run-config YAML file.

    The ``mode`` key is read first and only the matching schema is loaded, so a
    ``with_cubes`` config never pulls in the data-acquisition dependencies.

    Returns
    -------
    WithCubesConfig | FullPipelineConfig | OnDemandConfig

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    ValueError
        If ``mode`` is missing or unrecognised.
    ImportError
        If ``mode: full_pipeline`` is requested without the ``pipeline`` extra.
    pydantic.ValidationError
        If the YAML content does not match the expected schema.
    """
    if str(path) == "-":                     # `ag-cube-cm validate -`: YAML on stdin
        raw = yaml.safe_load(sys.stdin.read())
    else:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(config_path) as fh:
            raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a YAML mapping, got {type(raw).__name__}")

    mode = raw.get("mode")
    if mode in ("with_cubes", "full_pipeline") and (raw.get("management") or {}).get("n_rates"):
        raise ValueError("management.n_rates is supported in mode: on_demand only")
    if mode == "with_cubes":
        return WithCubesConfig.model_validate(raw)
    if mode == "full_pipeline":
        return _full_pipeline_config().model_validate(raw)
    if mode == "on_demand":
        return _on_demand_config().model_validate(raw)

    raise ValueError(
        f"Unknown mode {mode!r}. Expected 'with_cubes', 'full_pipeline' or 'on_demand'."
    )


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def _run_with_cubes(cfg: WithCubesConfig, dry_run: bool = False) -> dict:
    """Execute mode: with_cubes.

    Builds a ``SimulationConfig`` YAML from the CLI's own schema, then hands
    it to :class:`~ag_cube_cm.spatial.spatial_cm.SpatialCM` — the same
    orchestrator the MCP server wraps, called directly so there is no JSON
    round-trip through the MCP layer.
    """
    sim = cfg.simulation
    mgmt = cfg.management

    sim_yaml: dict = {
        "GENERAL_INFO": {
            "country":      sim.country,
            "country_code": sim.country_code,
            "model":        sim.model,
            "working_path": sim.working_path,
            "dssat_path":   sim.dssat_path,
            "ncores":       sim.ncores,
            "tav_amp_from": sim.tav_amp,
        },
        "SPATIAL_INFO": {
            "feature_name": "shapeName",
            "adm_level":    sim.adm_level,
            "feature":      sim.feature,
            "weather_path": cfg.weather_path,
            "soil_path":    cfg.soil_path,
            "output_path":  cfg.output_path,
            "dem_path":     None,
        },
        "CROP": {
            "name":     cfg.crop.name,
            "cultivar": cfg.crop.cultivar,
        },
        "MANAGEMENT": {
            "planting_date":        str(mgmt.planting_date),
            "n_planting_windows":   mgmt.n_planting_windows,
            "planting_window_days": mgmt.planting_window_days,
        },
    }

    if mgmt.fertilizer_schedule:
        sim_yaml["MANAGEMENT"]["fertilizer_schedule"] = [
            {"days_after_planting": e.days_after_planting,
             "n_kg_ha": e.n_kg_ha, "p_kg_ha": e.p_kg_ha}
            for e in mgmt.fertilizer_schedule
        ]

    tmp_cfg = Path(sim.working_path) / "_run_config.yaml"
    tmp_cfg.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_cfg, "w") as fh:
        yaml.dump(sim_yaml, fh, default_flow_style=False, sort_keys=False)

    if dry_run:
        click.echo(f"[dry-run] Would run SpatialCM(config_path={tmp_cfg}, "
                   f"max_pixels={sim.max_pixels}, feature={sim.feature!r})")
        return {"status": "dry_run"}

    from ag_cube_cm.config.loader import load_config
    from ag_cube_cm.spatial.spatial_cm import SpatialCM

    try:
        with SpatialCM(load_config(str(tmp_cfg))) as cm:
            result = cm.run(
                feature=sim.feature,
                adm_level=sim.adm_level,
                max_pixels=sim.max_pixels,
            )
        payload = {"status": "ok", **result.summary()}
    finally:
        tmp_cfg.unlink(missing_ok=True)
    return payload




# ---------------------------------------------------------------------------
# Template YAMLs
# ---------------------------------------------------------------------------

_TEMPLATE_WITH_CUBES = """\
mode: with_cubes

# Paths to pre-built NetCDF datacubes (produced by aggeodata)
weather_path: /data/climate_hnd_2020_2022.nc
soil_path:    /data/soil_hnd.nc
output_path:  /data/yield_hnd.nc

simulation:
  country:      Honduras
  country_code: HND
  model:        dssat
  working_path: /dssat_runs   # no spaces in path
  ncores:       4
  max_pixels:   null          # null = all pixels; integer = quick test cap
  feature:      null          # null = entire bbox; e.g. "Comayagua"
  adm_level:    2

crop:
  name:      Maize
  cultivar:  IB1072

management:
  planting_date:        "2021-05-15"
  n_planting_windows:   3
  planting_window_days: 14
  fertilizer_schedule:  []
  # Uncomment to add fertilizer:
  # fertilizer_schedule:
  #   - days_after_planting: 15
  #     n_kg_ha: 60.0
  #     p_kg_ha: 30.0
  #   - days_after_planting: 45
  #     n_kg_ha: 30.0
"""

_TEMPLATE_FULL_PIPELINE = """\
mode: full_pipeline

output_dir: /ag_cube_example/hnd
suffix:     hnd_comayagua

spatial:
  bbox: [-87.8, 14.0, -86.8, 15.0]   # [xmin, ymin, xmax, ymax] WGS-84

dates:
  start: "2020-01-01"
  end:   "2022-12-31"

climate:
  # Same shape as aggeodata's climate-data-download YAML: each variable carries
  # its own source plus any per-variable options (gee_project, gee_dataset_id,
  # chirts_source, agera5_key, nasa_power_param).
  variables:
    pr:
      source: chirps     # precipitation (0.05 deg, no API key)
    tasmax:
      source: chirts     # max temperature (0.05 deg, no API key)
    tasmin:
      source: chirts     # min temperature
    rsds:
      source: agera5     # solar radiation (0.1 deg, CDS API key required)
    # rsds:
    #   source: nasa_power      # alternative: no API key, 0.5 deg
    # pr:
    #   source: gee
    #   gee_project: my-gcp-project   # required for 'gee' sources
  ncores:             2
  agera5_version:     "2_0"
  reference_variable: pr

soil:
  variables: [clay, sand, silt, bdod, cfvo, soc, phh2o, wv0010, wv0033, wv1500]
  depths:    ["0-5", "5-15", "15-30", "30-60", "60-100"]
  reference_variable: wv1500

simulation:
  country:      Honduras
  country_code: HND
  model:        dssat
  working_path: /dssat_runs
  ncores:       4
  max_pixels:   null
  feature:      null
  adm_level:    2

crop:
  name:      Maize
  cultivar:  IB1072

management:
  planting_date:        "2020-05-15"
  n_planting_windows:   3
  planting_window_days: 14
  fertilizer_schedule:  []
"""


_TEMPLATE_ON_DEMAND = """\
mode: on_demand

# Climate and soil are read for the area's cells straight from the Zarr
# stores; only the yield NetCDF and CSV are written.
output_dir: /ag_cube_example/hnd
suffix:     hnd_comayagua

dates:
  start: "2020-01-01"
  end:   "2022-12-31"

area:
  cell_rule: intersects   # every cell touching the boundary, weighted by the
                          # fraction inside; 'centre' = centre inside only
  bbox: null              # [xmin, ymin, xmax, ymax] when simulation.feature is null

climate:                  # CF variable -> source
  tasmax: chirts
  tasmin: chirts
  pr:     chirps
  rsds:   agera5          # needs a CDS key in ~/.cdsapirc

soil:
  variables: [clay, sand, silt, bdod, cfvo, soc, phh2o, wv0010, wv0033, wv1500]
  depths:    ["0-5", "5-15", "15-30", "30-60", "60-100"]
  min_valid_pixels: 9     # of the 36 SoilGrids 1 km pixels in a cell; fewer -> no-data

simulation:
  country:      Honduras
  country_code: HND
  model:        dssat
  working_path: /dssat_runs
  ncores:       4
  max_pixels:   null
  feature:      Comayagua
  adm_level:    2
  tav_amp:      record    # TAV/AMP from the full weather record; 'season' = from each season

crop:
  name:      Maize
  cultivar:  IB1072

management:
  planting_date:        "2020-05-15"
  n_planting_windows:   3
  planting_window_days: 14
  fertilizer_schedule:  []   # e.g. [{days_after_planting: 5, n_kg_ha: 30},
                             #       {days_after_planting: 30, n_kg_ha: 30}]
  n_rates:              null # e.g. [0, 60, 120]: kg N/ha, one run, split as the schedule
"""


# ---------------------------------------------------------------------------
# Click CLI
# ---------------------------------------------------------------------------

@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable INFO logging.")
def main(verbose: bool) -> None:
    """ag-cube-cm -- spatial crop model CLI (DSSAT / Banana-N)."""
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s  %(message)s")


@main.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("--dry-run", is_flag=True,
              help="Validate config and print planned steps without executing.")
@click.option("--summary-json", is_flag=True,
              help=("on_demand: validate (with the cost estimate), run, apply the quality "
                    "gate and print one JSON summary on stdout (progress goes to stderr). "
                    "Exit code 0 = gate passed, 2 = gate failed, 1 = error."))
def run(config: str, dry_run: bool, summary_json: bool) -> None:
    """Run a simulation from CONFIG (YAML).

    Mode is determined by the 'mode' key inside the file:

    \b
      with_cubes     Use pre-built weather + soil datacubes.
      full_pipeline  Download data, build cubes, then simulate.
      on_demand      Read point tables from the Zarr stores, then simulate.
    """
    from pydantic import ValidationError

    try:
        cfg = load_run_config(config)
    except (ValidationError, FileNotFoundError, ValueError) as exc:
        if summary_json:
            click.echo(json.dumps({"status": "error", "stage": "validate",
                                   "message": str(exc)}, indent=1))
        click.echo(f"Config error: {exc}", err=True)
        sys.exit(1)

    if summary_json:
        if cfg.mode != "on_demand":
            click.echo("--summary-json is for mode: on_demand", err=True)
            sys.exit(1)
        _run_summary_json(cfg, config)
        return

    click.echo(f"Mode : {cfg.mode}")
    click.echo(f"Crop : {cfg.crop.name}  ({cfg.crop.cultivar})")
    click.echo(f"Model: {cfg.simulation.model}  | cores={cfg.simulation.ncores}")

    if cfg.mode == "with_cubes":
        click.echo(f"Weather : {cfg.weather_path}")
        click.echo(f"Soil    : {cfg.soil_path}")
        click.echo(f"Output  : {cfg.output_path}")
        result = _run_with_cubes(cfg, dry_run=dry_run)
    elif cfg.mode == "on_demand":
        from ag_cube_cm.on_demand import _run_on_demand

        click.echo(f"Area    : {cfg.simulation.feature or cfg.area.bbox} "
                   f"(cells: {cfg.area.cell_rule})")
        click.echo(f"Period  : {cfg.dates.start} -> {cfg.dates.end}")
        click.echo(f"Output  : {cfg.yield_path} (+ .csv)")
        result = _run_on_demand(cfg, dry_run=dry_run)
    else:
        from ag_cube_cm.pipeline import _run_full_pipeline

        click.echo(f"BBox    : {cfg.spatial.bbox}")
        click.echo(f"Period  : {cfg.dates.start} -> {cfg.dates.end}")
        click.echo(f"OutDir  : {cfg.output_dir}")
        result = _run_full_pipeline(cfg, dry_run=dry_run)

    if dry_run:
        return

    if result.get("status") == "ok":
        click.echo("\nSimulation complete.")
        click.echo(f"  Pixels ok      : {result.get('pixels_ok')}")
        click.echo(f"  Pixels skipped : {result.get('pixels_skipped')}")
        click.echo(f"  Pixels failed  : {result.get('pixels_failed')}")
        click.echo(f"  Mean HWAM      : {result.get('mean_hwam_kg_ha')} kg/ha")
        district = result.get("district")
        if district:
            for row in district["per_window_year"]:
                click.echo(f"  District w{row['planting_window']} {row['year']}: "
                           f"{row['mean_weighted']} kg/ha weighted, "
                           f"{row['mean_unweighted']} unweighted, "
                           f"coverage {row['coverage']}")
        click.echo(f"  Output         : {result.get('output_path')}")
    else:
        click.echo(f"\nSimulation failed: {result.get('message', result)}", err=True)
        sys.exit(1)


def _run_summary_json(cfg: BaseModel, config: str) -> None:
    """validate + estimate, run, gate, one JSON document on stdout."""
    import contextlib

    from ag_cube_cm.on_demand import _run_on_demand, build_summary, estimate, print_estimate

    def err(msg: str) -> None:
        click.echo(msg, err=True)

    est = None
    try:
        est = estimate(cfg)
        err(f"Config OK (on_demand) — {cfg.simulation.feature or cfg.area.bbox}")
        print_estimate(est, echo=err)
    except Exception as exc:  # noqa: BLE001 — the run itself will say what is wrong
        err(f"Estimate unavailable: {type(exc).__name__}: {exc}")
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = _run_on_demand(cfg)
    except Exception as exc:  # noqa: BLE001
        click.echo(json.dumps({"status": "error", "stage": "run",
                               "message": f"{type(exc).__name__}: {exc}",
                               "estimate": est}, indent=1, default=str))
        sys.exit(1)
    if result.get("status") != "ok":
        click.echo(json.dumps({**result, "estimate": est}, indent=1, default=str))
        sys.exit(1)
    summary = build_summary(cfg, result, est, config)
    text = json.dumps(summary, indent=1, default=str)
    out = Path(cfg.yield_path)
    out.with_name(out.stem + "_summary.json").write_text(text, encoding="utf-8")
    click.echo(text)
    gate = summary.get("quality_gate") or {}
    sys.exit(0 if gate.get("passed") else 2)


@main.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("--records", "records_csv", default=None,
              help="Records CSV (default: <output stem>_records.csv next to the NetCDF).")
def assemble(config: str, records_csv: str | None) -> None:
    """on_demand: redo ranking and outputs from a run's saved records (no simulation)."""
    cfg = load_run_config(config)
    if cfg.mode != "on_demand":
        click.echo("assemble is for mode: on_demand", err=True)
        sys.exit(1)
    from ag_cube_cm.on_demand import assemble_on_demand

    result = assemble_on_demand(cfg, records_csv)
    click.echo(json.dumps(result, indent=1, default=str))


@main.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False, allow_dash=True))
@click.option("--no-estimate", is_flag=True,
              help="on_demand: skip the cell count and cost estimate (no network).")
def validate(config: str, no_estimate: bool) -> None:
    """Validate a CONFIG file and print a summary without running anything.

    CONFIG may be '-' to read the YAML from stdin (nothing is written, so a plan
    can be checked before the user confirms it).

    For on_demand it also counts the cells (admin boundary, cached) and prints
    jobs = cells x windows x N rates x seasons, the DSSAT runs and an estimated
    time, with a warning above 10 minutes.
    """
    from pydantic import ValidationError

    try:
        cfg = load_run_config(config)
    except FileNotFoundError as exc:
        click.echo(f"File not found: {exc}", err=True)
        sys.exit(1)
    except ValidationError as exc:
        click.echo(f"Validation failed:\n{exc}", err=True)
        sys.exit(1)
    except ValueError as exc:
        click.echo(f"Config error: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Config OK  (mode={cfg.mode})")
    click.echo(f"  Crop    : {cfg.crop.name}  cultivar={cfg.crop.cultivar}")
    click.echo(f"  Model   : {cfg.simulation.model}")
    click.echo(f"  Planting: {cfg.management.planting_date}  "
               f"x{cfg.management.n_planting_windows} windows "
               f"(step={cfg.management.planting_window_days}d)")
    if cfg.management.fertilizer_schedule:
        total_n = sum(e.n_kg_ha for e in cfg.management.fertilizer_schedule)
        click.echo(f"  Fert    : {len(cfg.management.fertilizer_schedule)} events, "
                   f"total N={total_n} kg/ha")
    else:
        click.echo("  Fert    : none (rainfed baseline)")
    if getattr(cfg.management, "n_rates", None):
        click.echo(f"  N rates : {cfg.management.n_rates} kg N/ha (treatments of one run, "
                   "split as the schedule)")

    if cfg.mode == "with_cubes":
        click.echo(f"  Weather : {cfg.weather_path}")
        click.echo(f"  Soil    : {cfg.soil_path}")
        click.echo(f"  Output  : {cfg.output_path}")
    elif cfg.mode == "on_demand":
        click.echo(f"  Area    : {cfg.simulation.feature or cfg.area.bbox} "
                   f"(cells: {cfg.area.cell_rule})")
        click.echo(f"  Period  : {cfg.dates.start} -> {cfg.dates.end}")
        click.echo(f"  Climate : {cfg.climate}")
        click.echo(f"  OutDir  : {cfg.output_dir}")
        if not no_estimate:
            from ag_cube_cm.on_demand import estimate, print_estimate

            try:
                print_estimate(estimate(cfg))
            except Exception as exc:  # noqa: BLE001 — offline, unknown admin name, ...
                click.echo(f"  Estimate: unavailable ({type(exc).__name__}: {exc})")
    else:
        click.echo(f"  BBox    : {cfg.spatial.bbox}")
        click.echo(f"  Period  : {cfg.dates.start} -> {cfg.dates.end}")
        clim_summary = {
            v: cfg.climate.variables[v].source for v in cfg.climate.variables
        }
        click.echo(f"  Climate : {clim_summary}")
        click.echo(f"  OutDir  : {cfg.output_dir}")


@main.command()
@click.argument("template_mode",
                type=click.Choice(["with_cubes", "full_pipeline", "on_demand"]),
                metavar="MODE")
def template(template_mode: str) -> None:
    """Print a starter YAML template to stdout.

    MODE is 'with_cubes', 'full_pipeline' or 'on_demand'.
    Redirect to a file:  ag-cube-cm template with_cubes > run.yaml
    """
    if template_mode == "with_cubes":
        click.echo(_TEMPLATE_WITH_CUBES)
    elif template_mode == "on_demand":
        click.echo(_TEMPLATE_ON_DEMAND)
    else:
        click.echo(_TEMPLATE_FULL_PIPELINE)


if __name__ == "__main__":
    main()
