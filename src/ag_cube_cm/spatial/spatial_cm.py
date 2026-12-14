"""
ag_cube_cm.spatial.spatial_cm
==============================

Spatial orchestrator for crop models — the single implementation.

:class:`SpatialCM` owns the whole pixel pipeline: open the climate and soil
cubes, clip them to a region of interest, expand the request into one job per
``pixel x planting window x season``, run those jobs in parallel through the
configured :class:`~ag_cube_cm.models.base.CropModel`, and assemble the results
into a ``planting_window x year x y x x`` datacube.

Both front ends are thin adapters over this class:

* :func:`ag_cube_cm.mcp_server.run_simulation` — serialises
  :class:`SimulationResult` to JSON for MCP clients.
* :func:`ag_cube_cm.cli._run_with_cubes` — calls :meth:`SpatialCM.run`
  directly.

Neither holds orchestration logic of its own, so behaviour cannot drift
between them.
"""

from __future__ import annotations

import concurrent.futures
import inspect
import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from ag_cube_cm.config.schemas import SimulationConfig
from ag_cube_cm.models.factory import model_factory
from ag_cube_cm.spatial.data import SpatialData
from ag_cube_cm.spatial.raster_ops import get_roi_data
from ag_cube_cm.spatial.reporter import SpatialReporter

logger = logging.getLogger(__name__)

__all__ = ["SpatialCM", "SimulationResult", "PointInputs"]

#: Days after planting beyond which a season is assumed finished.  Used to
#: decide which seasons the weather record can actually support.
_SEASON_SPAN_DAYS = 200

#: Wider span used when slicing a pixel's weather to one season, so a late
#: maturing cultivar still has weather past its harvest date.
_SEASON_SLICE_DAYS = 250
_SEASON_SLICE_FIXED = True

#: Treatments per batched DSSAT run: the X-file's level columns are 2 wide.
_MAX_TREATMENTS = 99

#: DSSAT starts each simulation this many days before sowing (X-file SDATE),
#: so a season's weather must start that early too.
_SPINUP_DAYS = 30


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    """Outcome of a spatial simulation.

    Attributes
    ----------
    cube : xr.Dataset
        ``planting_window x year x y x x`` cube with the model's yield
        variable and a ``flag`` array (0 = ok, 1 = model error, 2 = no data).
    output_path : str | None
        Where the cube was written, or None if it was not saved.
    yield_variable : str
        Name of the yield variable inside *cube*.
    pixels_ok, pixels_failed, pixels_skipped : int
        Job counts by flag.  These count ``pixel x window x year`` jobs, not
        distinct pixels.
    n_planting_windows : int
        Number of planting windows simulated.
    years : list[int]
        Seasons simulated.
    mean_yield : float | None
        Mean of the yield variable over successful jobs, or None if none.
    """

    cube: xr.Dataset
    output_path: str | None
    yield_variable: str = "HWAM"
    yield_units: str = "kg/ha"
    pixels_ok: int = 0
    pixels_failed: int = 0
    pixels_skipped: int = 0
    n_planting_windows: int = 0
    years: list[int] = field(default_factory=list)
    mean_yield: float | None = None
    errors: list[str] = field(default_factory=list)
    #: on_demand only: weighted district numbers (see spatial.district).
    district: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the run."""
        payload: dict[str, Any] = {
            "output_path": self.output_path,
            "pixels_ok": self.pixels_ok,
            "pixels_skipped": self.pixels_skipped,
            "pixels_failed": self.pixels_failed,
            "n_planting_windows": self.n_planting_windows,
            "n_years": len(self.years),
            "years": self.years,
            "yield_variable": self.yield_variable,
            "yield_units": self.yield_units,
        }
        # Keep the historical key so existing MCP clients keep working.
        mean = round(self.mean_yield, 1) if self.mean_yield is not None else None
        payload["mean_hwam_kg_ha"] = mean
        payload[f"mean_{self.yield_variable.lower()}"] = mean
        if self.district is not None:
            payload["district"] = self.district
        if self.errors:
            payload["sample_errors"] = self.errors[:5]
        return payload


@dataclass
class PointInputs:
    """Per-cell inputs for :meth:`SpatialCM.run_points` (on_demand mode).

    Attributes
    ----------
    cells : pandas.DataFrame
        ``cell_id, lat, lon, inside_fraction`` — one row per cell.
    weather : pandas.DataFrame
        ``cell_id, date, tasmax, tasmin, pr, rsds`` in DSSAT units
        (degC, mm, MJ m-2 d-1).
    soil : pandas.DataFrame
        ``cell_id, depth, <SoilGrids variables>`` in ISRIC's mapped units
        (the units the DSSAT soil writer rescales).
    end_date : date | None
        Last day every weather source covers; seasons must finish by then.
    cell_rule : str
        How the cells were selected (``"intersects"`` or ``"centre"``).
    min_soil_pixels : int
        A cell whose soil rests on fewer valid 1 km pixels than this (its
        weakest layer and variable, the ``n_valid`` column) is no-data
        (flag 2). 0 disables the check.
    """

    cells: pd.DataFrame
    weather: pd.DataFrame
    soil: pd.DataFrame
    end_date: date | None = None
    cell_rule: str = "intersects"
    min_soil_pixels: int = 0
    #: Run each cell's windows x seasons as treatments of one DSSAT run
    #: (models that implement ``prepare_batch``); per-cell yields are the same.
    batch: bool = False
    #: Where the area's polygon came from (geoBoundaries release, URL, unit);
    #: written to the NetCDF attributes and the district summary.
    boundary: dict | None = None


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class SpatialCM:
    """Run a crop model across every pixel of a climate/soil datacube pair.

    Parameters
    ----------
    config : SimulationConfig
        Validated simulation configuration.  Cube paths come from
        ``config.SPATIAL_INFO.weather_path`` / ``.soil_path``.

    Examples
    --------
    >>> from ag_cube_cm.config.loader import load_config
    >>> from ag_cube_cm.spatial import SpatialCM
    >>> cm = SpatialCM(load_config("maize_hnd.yaml"))
    >>> result = cm.run(feature="Comayagua", max_pixels=50)
    >>> result.summary()["mean_hwam_kg_ha"]
    4210.0
    >>> cm.close()
    """

    #: Capped runs sample a regular stride (see _representative_pixels); the
    #: Space checks this flag before patching in its own copy.
    _REGULAR_SAMPLING = True

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.ncores: int = getattr(config.GENERAL_INFO, "ncores", 4) or 4
        self.target_crs: str = getattr(
            config.GENERAL_INFO, "projected_crs", "EPSG:4326"
        ) or "EPSG:4326"

        # Un-chunked: the pixel loop issues one tiny .sel() per job from a
        # thread pool, where Dask's scheduler overhead dominates any benefit.
        self.spatial_data = SpatialData(
            weather_path=config.SPATIAL_INFO.weather_path,
            soil_path=config.SPATIAL_INFO.soil_path,
            dem_path=getattr(config.SPATIAL_INFO, "dem_path", None),
            engine="netcdf4",
        )
        self._chunks: str | dict | None = None

        # A model instance is built per job (state must not be shared across
        # threads); this one exists only to read class-level metadata.
        self._template_model = model_factory(config)
        self.yield_variable: str = getattr(self._template_model, "YIELD_VARIABLE", "HWAM")
        self.yield_units: str = getattr(self._template_model, "YIELD_UNITS", "kg/ha")
        self.yield_long_name: str = getattr(
            self._template_model, "YIELD_LONG_NAME", "Mean grain yield at maturity"
        )

        self.reporter = SpatialReporter(crs=self.target_crs)

        self._weather: xr.Dataset | None = None
        self._soil: xr.Dataset | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        feature: str | None = None,
        adm_level: int | None = None,
        max_pixels: int | None = None,
        save: bool = True,
    ) -> SimulationResult:
        """Simulate every pixel x planting window x season and grid the result.

        Parameters
        ----------
        feature : str | None
            Admin unit to clip to (e.g. ``"Zomba"``).  Overrides
            ``config.SPATIAL_INFO.feature`` when given.
        adm_level : int | None
            Administrative level for the boundary lookup.  Defaults to
            ``config.SPATIAL_INFO.adm_level``.
        max_pixels : int | None
            Cap on pixels simulated — useful for smoke tests.
        save : bool
            Write the cube to ``config.SPATIAL_INFO.output_path``.  Default: True.

        Returns
        -------
        SimulationResult
        """
        weather_ds, soil_ds = self._open_cubes()
        weather_ds, soil_ds = self._apply_roi(weather_ds, soil_ds, feature, adm_level)

        time_dim = next((d for d in weather_ds.dims if d in {"time", "date"}), None)
        planting_dates = self._planting_dates()
        sim_years = self._simulation_years(weather_ds, time_dim)
        jobs = self._build_jobs(weather_ds, planting_dates, sim_years, max_pixels)

        if not jobs:
            raise ValueError(
                "No pixels to simulate — check that the weather cube overlaps "
                "the requested region."
            )

        logger.info(
            "Simulating %d job(s): %d pixel(s) x %d window(s) x %d season(s)",
            len(jobs), len(jobs) // max(len(planting_dates) * len(sim_years), 1),
            len(planting_dates), len(sim_years),
        )

        records = self._execute(jobs, weather_ds, soil_ds, time_dim)
        return self._assemble(records, planting_dates, sim_years, save)

    def close(self) -> None:
        """Release the open cube file handles."""
        for ds in (self._weather, self._soil):
            if ds is not None:
                try:
                    ds.close()
                except Exception:  # noqa: BLE001
                    pass
        self._weather = self._soil = None
        self.spatial_data.close()

    def __enter__(self) -> SpatialCM:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _open_cubes(self) -> tuple[xr.Dataset, xr.Dataset]:
        """Open both cubes, normalise their dims and assert a CRS."""
        import rioxarray  # noqa: F401 — registers the .rio accessor

        weather_ds = SpatialData.open(
            self.config.SPATIAL_INFO.weather_path, chunks=self._chunks
        )
        soil_ds = SpatialData.open(
            self.config.SPATIAL_INFO.soil_path, chunks=self._chunks
        )

        for ds in (weather_ds, soil_ds):
            # A stale grid_mapping pointer makes rioxarray raise on write_crs.
            for name in list(ds.data_vars) + list(ds.coords):
                ds.variables[name].encoding.pop("grid_mapping", None)

        weather_ds = _normalise_dims(weather_ds).rio.write_crs("EPSG:4326")
        soil_ds = _normalise_dims(soil_ds).rio.write_crs("EPSG:4326")

        self._weather, self._soil = weather_ds, soil_ds
        return weather_ds, soil_ds

    def _apply_roi(
        self,
        weather_ds: xr.Dataset,
        soil_ds: xr.Dataset,
        feature: str | None,
        adm_level: int | None,
    ) -> tuple[xr.Dataset, xr.Dataset]:
        """Clip both cubes to an admin boundary, when one is requested."""
        effective_feature = feature or self.config.SPATIAL_INFO.feature
        if not effective_feature:
            return weather_ds, soil_ds

        from ag_cube_cm.ingestion.boundaries import get_admin_boundary

        effective_adm = (
            adm_level if adm_level is not None else self.config.SPATIAL_INFO.adm_level
        )
        logger.info("Clipping to '%s' (adm level %s)", effective_feature, effective_adm)
        boundary: gpd.GeoDataFrame = get_admin_boundary(
            self.config.GENERAL_INFO.country_code,
            effective_feature,
            adm_level=effective_adm,
        )
        return (
            get_roi_data(weather_ds, boundary),
            get_roi_data(soil_ds, boundary),
        )

    def _planting_dates(self) -> list[date]:
        """Return the base planting date for each staggered window."""
        base = self.config.MANAGEMENT.planting_date
        n_windows = self.config.MANAGEMENT.n_planting_windows or 1
        step = self.config.MANAGEMENT.planting_window_days
        return [base + timedelta(days=w * step) for w in range(n_windows)]

    def _simulation_years(
        self, weather_ds: xr.Dataset, time_dim: str | None
    ) -> list[int]:
        """Return the seasons the weather record can actually support.

        A season is kept only when its harvest still falls inside the weather
        record — otherwise DSSAT would force-harvest on the first missing day
        and report a misleadingly low yield.
        """
        base_pdate = self.config.MANAGEMENT.planting_date
        if time_dim is None:
            return [base_pdate.year]

        try:
            raw_times = weather_ds[time_dim].values
            all_years = sorted({int(pd.Timestamp(t).year) for t in raw_times})
        except Exception:  # noqa: BLE001
            return [base_pdate.year]

        if not all_years:
            return [base_pdate.year]

        last_yr = max(all_years)
        sim_years = [
            yr for yr in all_years
            if (_shift_year(base_pdate, yr) + timedelta(days=_SEASON_SPAN_DAYS)).year
            <= last_yr
        ]
        if not sim_years:
            logger.warning(
                "No season fits entirely inside the weather record "
                "(%s..%s); simulating all years anyway.", all_years[0], last_yr,
            )
            return all_years
        return sim_years

    def _representative_pixels(
        self, weather_ds: xr.Dataset, max_pixels: int,
    ) -> list[tuple[float, float]]:
        """Pick *max_pixels* cells spread over the region, skipping empty ones.

        Taking the first N cells of the flattened grid looks reasonable and is
        badly wrong: row-major order starts in a corner of the bounding box, and
        a department is not a rectangle. On Tolima a 6-pixel cap landed entirely
        in the north-west corner, outside the department, so every simulation was
        skipped and the map drew a thin strip nowhere near the area asked about.

        So sample on a coarse lattice across the whole extent, and consider only
        cells that actually carry weather. A capped run is a sample of the
        region, and a sample should look like the region.
        """
        ys, xs = weather_ds.y.values, weather_ds.x.values
        ny, nx = len(ys), len(xs)

        # Cells with weather. A handful of days is enough to tell a land cell
        # from a masked one, and avoids reading the whole cube.
        valid = None
        for name, da in weather_ds.data_vars.items():
            if {"y", "x"}.issubset(da.dims) and da.ndim >= 2:
                probe = da.isel({d: slice(0, 5) for d in da.dims
                                 if d not in ("y", "x")})
                dims = [d for d in probe.dims if d not in ("y", "x")]
                valid = np.isfinite(probe).any(dim=dims) if dims else np.isfinite(probe)
                valid = np.asarray(valid.transpose("y", "x").values, dtype=bool)
                break
        if valid is None or not valid.any():
            valid = np.ones((ny, nx), dtype=bool)

        total = max(int(valid.sum()), 1)
        if max_pixels >= total:
            return [(float(ys[i]), float(xs[j]))
                    for i in range(ny) for j in range(nx) if valid[i, j]]

        # A regular stride: every sy-th row and sx-th column, the pair that keeps
        # the most valid cells within the cap. The sample is then a coarser
        # REGULAR grid, so the output raster has no holes. The earlier lattice
        # (linspace rounding, widened in passes) picked uneven rows and columns;
        # written back onto the union of their coordinates it left an empty
        # column every third or fourth one, which a map shows as stripes.
        best = None
        for s in range(1, max(ny, nx) + 1):
            for sy, sx in ((s, s), (s, s + 1), (s + 1, s)):
                oy, ox = ((ny - 1) % sy) // 2, ((nx - 1) % sx) // 2
                n = int(valid[oy::sy, ox::sx].sum())
                if 0 < n <= max_pixels and (best is None or n > best[0]):
                    best = (n, sy, sx, oy, ox)
            if best is not None and int(valid[::s, ::s].sum()) * 2 < best[0]:
                break                       # strides only get coarser from here
        if best is not None:
            _, sy, sx, oy, ox = best
            picked = [(float(ys[i]), float(xs[j]))
                      for i in range(oy, ny, sy) for j in range(ox, nx, sx)
                      if valid[i, j]]
            logger.info("Sampling %d of %d cells with weather: every %d row(s) "
                        "and %d column(s)", len(picked), total, sy, sx)
            return picked

        # Only reached when the cap is below what any stride can deliver
        # (a handful of pixels on a big grid): fall back to a spread lattice.
        frac = (max_pixels / float(ny * nx)) ** 0.5
        picked: list[tuple[float, float]] = []
        seen: set[tuple[int, int]] = set()
        # Widen the lattice until enough valid cells are found; a sparse region
        # needs more candidates than a dense one to yield the same sample size.
        for scale in (1.0, 1.5, 2.2, 3.5, 6.0):
            n_y = min(ny, max(1, int(round(ny * frac * scale))))
            n_x = min(nx, max(1, int(round(nx * frac * scale))))
            yi = np.unique(np.linspace(0, ny - 1, n_y).round().astype(int))
            xi = np.unique(np.linspace(0, nx - 1, n_x).round().astype(int))
            for i in yi:
                for j in xi:
                    if valid[i, j] and (i, j) not in seen:
                        seen.add((i, j))
                        picked.append((float(ys[i]), float(xs[j])))
            if len(picked) >= max_pixels:
                break
        if len(picked) < max_pixels:      # fall back to any valid cell
            for i in range(ny):
                for j in range(nx):
                    if valid[i, j] and (i, j) not in seen:
                        seen.add((i, j))
                        picked.append((float(ys[i]), float(xs[j])))
                        if len(picked) >= max_pixels:
                            break
                if len(picked) >= max_pixels:
                    break
        logger.info("Sampling %d of %d cells with weather, spread over the extent",
                    min(len(picked), max_pixels), total)
        return picked[:max_pixels]

    def _build_jobs(
        self,
        weather_ds: xr.Dataset,
        planting_dates: list[date],
        sim_years: list[int],
        max_pixels: int | None,
    ) -> list[tuple]:
        """Expand the grid into one job per pixel x window x season."""
        ys, xs = weather_ds.y.values, weather_ds.x.values
        if max_pixels is None:
            pixels = [(float(y), float(x)) for y in ys for x in xs]
        else:
            # Callers arriving through a JSON or protobuf boundary hand over 1.0
            # rather than 1 — Gemini's Struct has one number type and it is a
            # double — and a float is not a valid slice index.
            pixels = self._representative_pixels(weather_ds, int(max_pixels))

        jobs: list[tuple] = []
        for idx, (py, px) in enumerate(pixels):
            for w_idx, base_pd in enumerate(planting_dates):
                for yr in sim_years:
                    jobs.append((idx, w_idx, yr,
                                 _window_date(base_pd, planting_dates[0], yr), py, px))
        return jobs

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def _execute(
        self,
        jobs: list[tuple],
        weather_ds: xr.Dataset,
        soil_ds: xr.Dataset,
        time_dim: str | None,
    ) -> list[dict]:
        """Run every job, in parallel, collecting one record each.

        A thread pool (not a process pool) is used throughout: binary models
        like DSSAT spend their time blocked on a subprocess, and the closure
        below captures open Datasets, which are not picklable.
        """
        from tqdm import tqdm

        def _worker(args: tuple) -> dict:
            return self._run_job(args, weather_ds, soil_ds, time_dim)

        records: list[dict] = []
        with tqdm(total=len(jobs), desc="Simulating", unit="job") as pbar:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.ncores) as pool:
                for record in pool.map(_worker, jobs):
                    records.append(record)
                    pbar.update(1)
        return records

    def _run_job(
        self,
        args: tuple,
        weather_ds: xr.Dataset,
        soil_ds: xr.Dataset,
        time_dim: str | None,
    ) -> dict:
        """Run one pixel x window x season and return a flat record.

        Never raises: a failure is reported through ``flag`` so one bad pixel
        cannot abort the sweep.
        """
        pixel_idx, w_idx, yr, pdate_yr, y, x = args
        record: dict = {
            "pixel_idx": pixel_idx, "window_idx": w_idx, "year": yr,
            "y": y, "x": x, "value": np.nan, "flag": 2, "error": "",
        }

        try:
            w_slice = weather_ds.sel(y=y, x=x, method="nearest")
            s_slice = soil_ds.sel(y=y, x=x, method="nearest")
            prep: dict[str, Any] = {}
            if self._tav_amp_from_record():
                prep["tav"], prep["amp"] = self._record_tav_amp(pixel_idx, w_slice)

            if time_dim is not None:
                w_slice = _slice_season(w_slice, time_dim, yr, pdate_yr)

            if not _has_data(w_slice) or not _has_data(s_slice):
                record["error"] = "no-data pixel"
                return record

            self._simulate(record, pdate_yr, w_slice, s_slice, prep)

        except Exception as exc:  # noqa: BLE001
            record["flag"] = 1
            record["error"] = f"slice: {type(exc).__name__}: {exc}"

        return record

    def _simulate(
        self,
        record: dict,
        pdate_yr: date,
        w_input: xr.Dataset | pd.DataFrame,
        s_input: xr.Dataset | pd.DataFrame,
        prep: dict[str, Any],
        fertilizer: list | None = None,
    ) -> None:
        """Run the model for one job and fill ``value`` / ``flag`` / ``error``.

        Shared by the cube path (xarray slices) and the on_demand path
        (per-cell tables); the model sees the same files either way.
        *fertilizer* replaces the configured schedule (one N rate's schedule).
        """
        pixel_idx, w_idx, yr = record["pixel_idx"], record["window_idx"], record["year"]
        # Each window/season runs with its own planting date.
        upd: dict[str, Any] = {"planting_date": pdate_yr}
        if fertilizer is not None:
            upd["fertilizer_schedule"] = fertilizer
        mgmt = self.config.MANAGEMENT.model_copy(update=upd)
        update = {"MANAGEMENT": mgmt}
        # One job is one season. Left unset, DSSAT derives NYERS from the
        # weather span and averages extra seasons into this year's value.
        if getattr(self.config.GENERAL_INFO, "number_years", None) is None:
            update["GENERAL_INFO"] = self.config.GENERAL_INFO.model_copy(
                update={"number_years": 1}
            )
        cfg_job = self.config.model_copy(update=update)

        model = model_factory(cfg_job)
        r_tag = f"_n{record['rate_idx']}" if record.get("rate_idx") else ""
        model.setup_working_directory(f"px{pixel_idx}_w{w_idx:02d}{r_tag}_y{yr}")
        stage = "prepare_inputs"
        try:
            _prepare_inputs(model, w_input, s_input, **prep)
            stage = "run_simulation"
            model.run_simulation()
            stage = "collect_outputs"
            outputs = model.collect_outputs() or {}

            raw = outputs.get(self.yield_variable) if outputs else None
            record["value"] = (
                float(raw) if raw not in (None, "", "-99") else np.nan
            )
            record["flag"] = 0 if outputs else 1
            if not outputs:
                record["error"] = "model produced no output"
        except Exception as exc:  # noqa: BLE001
            # Naming the stage and the exception type matters: these failures
            # are reported through `flag`, never raised, so this string is the
            # only evidence left of what went wrong.
            record["flag"] = 1
            record["error"] = f"{stage}: {type(exc).__name__}: {exc}"
        finally:
            model.cleanup_working_directory()

    def _tav_amp_from_record(self) -> bool:
        return getattr(self.config.GENERAL_INFO, "tav_amp_from", "season") == "record"

    def _record_tav_amp(self, key: object, weather: xr.Dataset | pd.DataFrame) -> tuple:
        """TAV / AMP of one pixel's full record, computed once per pixel."""
        cache = self.__dict__.setdefault("_tav_amp_cache", {})
        if key not in cache:
            fn = getattr(self._template_model, "record_tav_amp", None)
            cache[key] = fn(weather) if fn is not None else (None, None)
        return cache[key]

    # ------------------------------------------------------------------
    # on_demand: per-cell tables instead of cubes
    # ------------------------------------------------------------------

    def run_points(
        self,
        inputs: PointInputs,
        max_pixels: int | None = None,
        save: bool = True,
    ) -> SimulationResult:
        """Simulate every cell x planting window x season from per-cell tables.

        The rules are those of :meth:`run`: seasons must finish inside the
        weather record (here bounded by ``inputs.end_date``, the earliest end
        across sources), each job's weather is the calendar years of its
        season, a cell with no complete weather or soil row is flag 2, a model
        failure flag 1.

        Writes the yield NetCDF (same layout as :meth:`run`, plus
        ``inside_fraction`` and the district variables) and a per-cell CSV next
        to it.
        """
        import rioxarray  # noqa: F401 — registers the .rio accessor the reporter uses

        cells = inputs.cells.reset_index(drop=True)
        if max_pixels is not None and int(max_pixels) < len(cells):
            take = np.unique(np.linspace(0, len(cells) - 1, int(max_pixels)).round().astype(int))
            cells = cells.iloc[take].reset_index(drop=True)

        weather = inputs.weather.copy()
        weather["date"] = pd.to_datetime(weather["date"])
        last = weather["date"].max()
        if inputs.end_date is not None:
            last = min(last, pd.Timestamp(inputs.end_date))
        weather = weather[weather["date"] <= last]
        w_by_cell = {cid: g.drop(columns="cell_id").reset_index(drop=True)
                     for cid, g in weather.groupby("cell_id", sort=False)}
        s_by_cell = {cid: g.drop(columns="cell_id").reset_index(drop=True)
                     for cid, g in inputs.soil.groupby("cell_id", sort=False)}
        # Valid 1 km soil pixels behind each cell: its weakest layer/variable.
        n_valid = (inputs.soil.groupby("cell_id")["n_valid"].min()
                   if "n_valid" in inputs.soil.columns else pd.Series(dtype=float))
        thin_soil = ({int(c): int(n) for c, n in n_valid.items()
                      if n < inputs.min_soil_pixels}
                     if inputs.min_soil_pixels > 0 else {})
        if thin_soil:
            logger.info("%d cell(s) have fewer than %d valid soil pixels -> flag 2",
                        len(thin_soil), inputs.min_soil_pixels)

        planting_dates = self._planting_dates()
        sim_years = self._simulation_years_to(weather["date"].min(), last)
        rates = self._n_rates()

        jobs: list[tuple] = []
        for idx, row in enumerate(cells.itertuples(index=False)):
            for w_idx, base_pd in enumerate(planting_dates):
                for r_idx in range(len(rates)):
                    for yr in sim_years:
                        jobs.append((idx, w_idx, yr,
                                     _window_date(base_pd, planting_dates[0], yr),
                                     float(row.lat), float(row.lon), r_idx,
                                     int(row.cell_id)))
        if not jobs:
            raise ValueError("No cells to simulate — the cell table is empty.")
        logger.info(
            "Simulating %d job(s): %d cell(s) x %d window(s) x %d N rate(s) x %d season(s)",
            len(jobs), len(cells), len(planting_dates), len(rates), len(sim_years),
        )

        from tqdm import tqdm

        def _thin(args: tuple) -> dict:
            return {"pixel_idx": args[0], "window_idx": args[1], "rate_idx": args[6],
                    "year": args[2], "cell_id": args[-1], "y": args[4], "x": args[5],
                    "value": np.nan, "flag": 2,
                    "error": f"soil: {thin_soil[args[-1]]} valid 1 km pixels "
                             f"< {inputs.min_soil_pixels}"}

        def _worker(args: tuple) -> dict:
            if args[-1] in thin_soil:
                return _thin(args)
            return self._run_point_job(args, w_by_cell, s_by_cell)

        def _cell_worker(cell_jobs: list[tuple]) -> list[dict]:
            if cell_jobs[0][-1] in thin_soil:
                return [_thin(a) for a in cell_jobs]
            return self._run_cell_batch(cell_jobs, w_by_cell, s_by_cell)

        batch = bool(inputs.batch) and hasattr(self._template_model, "prepare_batch")
        records: list[dict] = []
        with tqdm(total=len(jobs), desc="Simulating", unit="job") as pbar:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.ncores) as pool:
                if batch:
                    by_cell: dict[int, list[tuple]] = {}
                    for job in jobs:
                        by_cell.setdefault(job[-1], []).append(job)
                    for recs in pool.map(_cell_worker, by_cell.values()):
                        records.extend(recs)
                        pbar.update(len(recs))
                else:
                    for record in pool.map(_worker, jobs):
                        records.append(record)
                        pbar.update(1)

        for r in records:
            r["planting_date"] = _window_date(planting_dates[r["window_idx"]],
                                              planting_dates[0], r["year"])
        # The raw records go to disk before anything else can fail: ranking and
        # gridding can then be rerun from them (assemble_from_records).
        out_path = self.config.SPATIAL_INFO.output_path if save else None
        if out_path:
            write_records(records, cells, planting_dates, sim_years, rates,
                          inputs.cell_rule, n_valid, inputs.min_soil_pixels, out_path,
                          boundary=inputs.boundary)
        from ag_cube_cm.spatial.district import zero_yield_diagnosis

        diagnosis = zero_yield_diagnosis(pd.DataFrame(records), cells, w_by_cell,
                                         self._season_days())
        return self._assemble_points(records, cells, planting_dates, sim_years,
                                     inputs.cell_rule, save, n_valid,
                                     inputs.min_soil_pixels, rates=rates,
                                     diagnosis=diagnosis, boundary=inputs.boundary)

    def _simulation_years_to(self, first: pd.Timestamp, last: pd.Timestamp) -> list[int]:
        """Seasons every sowing window fits in, inside *first* .. *last*.

        A season (named by the year of its first sowing) is kept when the
        first window's spin-up (30 days before sowing) starts on or after
        *first* and the last window's season (sowing + 200 days) ends by
        *last*, the earliest source end. Fitting on the last window gives
        every window the same seasons, so windows are ranked on the same
        seasons. With one window and a record ending on 31 December this is
        the rule of :meth:`_simulation_years`.
        """
        return season_years(self._planting_dates(), first, last)

    def _n_rates(self) -> list[float | None]:
        """Nitrogen rates to compare (kg N/ha), or ``[None]`` = the schedule as given."""
        rates = getattr(self.config.MANAGEMENT, "n_rates", None)
        return [float(r) for r in rates] if rates else [None]

    def _rate_schedule(self, r_idx: int) -> list | None:
        """Fertilizer schedule of rate *r_idx*, or None when no rates are set."""
        rate = self._n_rates()[r_idx]
        return None if rate is None else schedule_for_rate(
            getattr(self.config.MANAGEMENT, "fertilizer_schedule", []), rate)

    def _season_days(self) -> int:
        """Sowing to maturity, for the season climate of the diagnosis."""
        fn = getattr(self._template_model, "_get_maturity_days", None)
        try:
            return int(fn()) if fn else 120
        except Exception:  # noqa: BLE001
            return 120

    def _run_point_job(self, args: tuple, w_by_cell: dict, s_by_cell: dict) -> dict:
        """One cell x window x season [x N rate] from the tables; never raises."""
        pixel_idx, w_idx, yr, pdate_yr, y, x, r_idx, cell_id = args
        record: dict = {
            "pixel_idx": pixel_idx, "window_idx": w_idx, "rate_idx": r_idx, "year": yr,
            "cell_id": cell_id, "y": y, "x": x, "value": np.nan, "flag": 2, "error": "",
        }
        try:
            w_full = w_by_cell.get(cell_id)
            s_tab = s_by_cell.get(cell_id)
            if w_full is None or s_tab is None:
                record["error"] = "no-data pixel"
                return record
            prep: dict[str, Any] = {"lat": y, "lon": x}
            if self._tav_amp_from_record():
                prep["tav"], prep["amp"] = self._record_tav_amp(cell_id, w_full)
            w_tab = _season_rows(w_full, yr, pdate_yr)

            w_vars = [c for c in w_tab.columns if c != "date"]
            s_vars = [c for c in s_tab.columns if c not in ("depth", "n_valid")]
            if w_tab[w_vars].dropna().empty or s_tab[s_vars].dropna().empty:
                record["error"] = "no-data pixel"
                return record

            self._simulate(record, pdate_yr, w_tab, s_tab, prep,
                           fertilizer=self._rate_schedule(r_idx))
        except Exception as exc:  # noqa: BLE001
            record["flag"] = 1
            record["error"] = f"slice: {type(exc).__name__}: {exc}"
        return record

    def _run_cell_batch(self, cell_jobs: list[tuple], w_by_cell: dict,
                        s_by_cell: dict) -> list[dict]:
        """All windows x seasons of one cell as treatments of one DSSAT run.

        Each treatment gets exactly the inputs its unbatched job would: its
        season's weather slice (with that slice's TAV/AMP, or the record's),
        the cell's soil, its own sowing and start date. Treatments are grouped
        so that no yearly weather file is wanted with two different contents;
        normally one group per cell. A treatment missing from the batch's
        Summary.OUT is run again on its own, so a failure cannot spread to the
        cell's other seasons. Never raises.
        """
        pixel_idx, _, _, _, y, x, _, cell_id = cell_jobs[0]
        records: list[dict] = []
        treats: list[dict] = []
        record_mode = self._tav_amp_from_record()
        try:
            w_full = w_by_cell.get(cell_id)
            s_tab = s_by_cell.get(cell_id)
            for args in cell_jobs:
                _, w_idx, yr, pdate_yr, _, _, r_idx, _ = args
                rec = {"pixel_idx": pixel_idx, "window_idx": w_idx, "rate_idx": r_idx,
                       "year": yr, "cell_id": cell_id, "y": y, "x": x, "value": np.nan,
                       "flag": 2, "error": ""}
                records.append(rec)
                if w_full is None or s_tab is None:
                    rec["error"] = "no-data pixel"
                    continue
                w_tab = _season_rows(w_full, yr, pdate_yr)
                w_vars = [c for c in w_tab.columns if c != "date"]
                s_vars = [c for c in s_tab.columns if c not in ("depth", "n_valid")]
                if w_tab[w_vars].dropna().empty or s_tab[s_vars].dropna().empty:
                    rec["error"] = "no-data pixel"
                    continue
                if record_mode:
                    tav, amp = self._record_tav_amp(cell_id, w_full)
                else:
                    tav, amp = self._template_model.season_tav_amp(w_tab)
                years = tuple(sorted(int(v) for v in w_tab["date"].dt.year.unique()))
                treats.append({"rec": rec, "pdate": pdate_yr, "w": w_tab, "tav": tav,
                               "amp": amp, "years": years, "key": (years, tav, amp),
                               "fert": self._rate_schedule(r_idx)})
        except Exception as exc:  # noqa: BLE001
            for rec in records:
                rec["flag"], rec["error"] = 1, f"slice: {type(exc).__name__}: {exc}"
            return records

        # Group: a year's weather file must have one content in a run.
        runs = [{"t": [treats[i] for i in idx]}
                for idx in group_treatments([(t["key"], t["years"]) for t in treats])]
        with_rates = any(t["fert"] is not None for t in treats)

        retry: list[dict] = []
        cfg_job = self.config
        if getattr(self.config.GENERAL_INFO, "number_years", None) is None:
            cfg_job = self.config.model_copy(update={
                "GENERAL_INFO": self.config.GENERAL_INFO.model_copy(update={"number_years": 1})})
        for r, run in enumerate(runs):
            model = model_factory(cfg_job)
            model.setup_working_directory(f"px{pixel_idx}_batch{r:02d}")
            try:
                groups = {t["key"]: (t["w"], t["tav"], t["amp"]) for t in run["t"]}
                extra = {"ferts": [t["fert"] for t in run["t"]]} if with_rates else {}
                model.prepare_batch(list(groups.values()), s_tab,
                                    [t["pdate"] for t in run["t"]], lat=y, lon=x,
                                    elevation=0.0, **extra)
                model.run_simulation()
                outs = model.collect_batch_outputs()
                for k, t in enumerate(run["t"], start=1):
                    row = outs.get(k)
                    if not row:
                        retry.append(t)
                        continue
                    raw = row.get(self.yield_variable)
                    t["rec"]["value"] = float(raw) if raw not in (None, "", "-99") else np.nan
                    t["rec"]["flag"] = 0
            except Exception as exc:  # noqa: BLE001
                logger.warning("[cell %s] batch %d failed (%s: %s); running its %d "
                               "treatment(s) one by one", cell_id, r, type(exc).__name__,
                               exc, len(run["t"]))
                retry.extend(t for t in run["t"] if t["rec"]["flag"] != 0)
            finally:
                model.cleanup_working_directory()

        for t in retry:
            prep: dict[str, Any] = {"lat": y, "lon": x}
            if record_mode:
                prep["tav"], prep["amp"] = t["tav"], t["amp"]
            try:
                self._simulate(t["rec"], t["pdate"], t["w"], s_tab, prep,
                               fertilizer=t["fert"])
            except Exception as exc:  # noqa: BLE001
                t["rec"]["flag"], t["rec"]["error"] = 1, f"{type(exc).__name__}: {exc}"
        return records

    def _assemble_points(
        self,
        records: list[dict],
        cells: pd.DataFrame,
        planting_dates: list[date],
        sim_years: list[int],
        cell_rule: str,
        save: bool,
        n_valid: pd.Series | None = None,
        min_soil_pixels: int = 0,
        rates: list | None = None,
        diagnosis: dict | None = None,
        boundary: dict | None = None,
    ) -> SimulationResult:
        """Grid the records, add the weights and district numbers, write.

        With N rates the yield, flag and district variables get an ``n_rate``
        dimension (kg N/ha) and the rates are ranked like the windows. A window
        or rate without ok cells in some season is not ranked (-1 in the
        NetCDF, listed under ``district.unranked``) instead of failing.
        """
        from ag_cube_cm.spatial.district import (
            WEIGHTING,
            district_summary,
            quality_gate,
            rank_treatments,
        )

        rates = list(rates) if rates else [None]
        with_rates = rates != [None]
        df = pd.DataFrame(records)
        if "rate_idx" not in df:
            df["rate_idx"] = 0
        weights = cells.set_index("cell_id")["inside_fraction"].astype(float)
        ok_df = df[df["flag"] == 0]
        mean_yield = float(ok_df["value"].dropna().mean()) if not ok_df.empty else None
        if mean_yield is not None and np.isnan(mean_yield):
            mean_yield = None

        def _cube(sub: pd.DataFrame) -> xr.Dataset:
            return self.reporter.build_yield_cube(
                sub, planting_dates=planting_dates, years=sim_years,
                value_name=self.yield_variable, value_units=self.yield_units,
                value_long_name=self.yield_long_name,
            )

        if with_rates:
            # Same y/x axes for every rate: grid each rate on the full set of
            # cell coordinates, then stack.
            parts = []
            for r_idx in range(len(rates)):
                sub = df[df["rate_idx"] == r_idx]
                missing = df.drop_duplicates(["y", "x"])[["y", "x"]].merge(
                    sub[["y", "x"]].drop_duplicates(), how="left", indicator=True)
                missing = missing[missing["_merge"] == "left_only"]
                if len(missing):
                    pad = missing[["y", "x"]].assign(window_idx=0, year=sim_years[0],
                                                     value=np.nan, flag=2)
                    sub = pd.concat([sub, pad], ignore_index=True)
                parts.append(_cube(sub))
            cube = xr.concat(parts, dim="n_rate")
            cube = cube.assign_coords(n_rate=[float(r) for r in rates])
            cube["n_rate"].attrs.update({"long_name": "nitrogen rate", "units": "kg N/ha"})
            cube = cube.transpose("n_rate", "planting_window", "year", "y", "x")
        else:
            cube = _cube(df)

        frac = np.full((cube.sizes["y"], cube.sizes["x"]), np.nan, dtype=np.float32)
        yi = {v: i for i, v in enumerate(cube["y"].values)}
        xi = {v: i for i, v in enumerate(cube["x"].values)}
        cid = np.full(frac.shape, -1, dtype=np.int64)
        for row in cells.itertuples(index=False):
            i, j = yi.get(float(row.lat)), xi.get(float(row.lon))
            if i is not None and j is not None:
                frac[i, j] = row.inside_fraction
                cid[i, j] = row.cell_id
        cube["inside_fraction"] = (("y", "x"), frac, {
            "long_name": "fraction of the cell's area inside the boundary",
            "units": "1",
            "comment": "NaN = fill cell around the boundary, not part of the area"})
        if n_valid is not None and len(n_valid):
            nv = np.full(frac.shape, -1, dtype=np.int16)
            for row in cells.itertuples(index=False):
                i, j = yi.get(float(row.lat)), xi.get(float(row.lon))
                if i is not None and j is not None and row.cell_id in n_valid.index:
                    nv[i, j] = int(n_valid[row.cell_id])
            cube["soil_n_valid"] = (("y", "x"), nv, {
                "long_name": "valid 1 km soil pixels behind the cell (weakest layer "
                             "and variable; 36 = all)", "comment": "-1 = no cell"})
        cube["cell_id"] = (("y", "x"), cid, {
            "long_name": "cell id on the 0.05 deg reference grid (iy * n_lon + ix)",
            "comment": "-1 = no cell"})

        by = ("window_idx", "rate_idx", "year")
        summ = district_summary(df, weights, by=by)
        win_rank = rank_treatments(summ, "window_idx", "mean_weighted")
        rate_rank = rank_treatments(summ, "rate_idx", "mean_weighted") if with_rates else None

        nw, nr, ny = len(planting_dates), len(rates), len(sim_years)
        grids = {k: np.full((nr, nw, ny), np.nan) for k in
                 ("mean_weighted", "mean_unweighted", "coverage")}
        yri = {yr: i for i, yr in enumerate(sim_years)}
        for row in summ.itertuples(index=False):
            for k in grids:
                grids[k][int(row.rate_idx), int(row.window_idx), yri[int(row.year)]] = \
                    getattr(row, k)
        dims = ("n_rate", "planting_window", "year") if with_rates else \
            ("planting_window", "year")

        def _g(k: str) -> np.ndarray:
            return grids[k] if with_rates else grids[k][0]

        units = self.yield_units
        cube["district_mean_weighted"] = (dims, _g("mean_weighted"), {
            "long_name": f"district mean {self.yield_variable}, weighted by inside_fraction",
            "units": units})
        cube["district_mean_unweighted"] = (dims, _g("mean_unweighted"), {
            "long_name": f"district mean {self.yield_variable}, unweighted", "units": units})
        cube["district_coverage"] = (dims, _g("coverage"), {
            "long_name": "share of the district's weight in cells with flag 0", "units": "1"})

        def _rank_array(ranks: pd.DataFrame, col: str, n: int) -> np.ndarray:
            arr = np.full(n, -1, dtype=np.int32)
            for row in ranks.itertuples(index=False):
                if pd.notna(row.rank):
                    arr[int(getattr(row, col))] = int(row.rank)
            return arr

        rank_note = ("1 = highest mean over seasons of the weighted district mean; "
                     "-1 = not ranked (no ok cell in at least one season)")
        cube["window_rank_weighted"] = (("planting_window",),
                                        _rank_array(win_rank, "window_idx", nw), {
            "long_name": "sowing-window rank by weighted district mean over seasons"
                         + (" and N rates" if with_rates else ""),
            "comment": rank_note})
        if with_rates:
            cube["n_rate_rank_weighted"] = (("n_rate",),
                                            _rank_array(rate_rank, "rate_idx", nr), {
                "long_name": "N-rate rank by weighted district mean over seasons and "
                             "sowing windows", "comment": rank_note})
        cube.attrs.update({
            "ag_cube_cm_mode": "on_demand",
            "cell_rule": cell_rule,
            "weighting": WEIGHTING,
            "soil_min_valid_pixels": int(min_soil_pixels),
        })
        if boundary:
            # Pinned like the Zarr revisions: which polygon chose the cells.
            cube.attrs.update({
                "boundary_source": str(boundary.get("source", "")),
                "geoboundaries_release": str(boundary.get("release", "")),
                "geoboundaries_url": str(boundary.get("url", "")),
                "boundary_unit": f"{boundary.get('country_code', '')} "
                                 f"ADM{boundary.get('adm_level', '')} {boundary.get('feature', '')}",
            })

        out_path = self.config.SPATIAL_INFO.output_path if save else None
        if out_path:
            self.reporter.export_to_raster(cube, out_path, format="netcdf")
            csv = df.merge(weights.rename("inside_fraction"), left_on="cell_id",
                           right_index=True, how="left")
            nv_col = (n_valid if n_valid is not None and len(n_valid)
                      else pd.Series(dtype=float))
            csv["soil_n_valid"] = csv["cell_id"].map(nv_col).astype("Int64")
            csv["planting_date"] = [
                str(_window_date(planting_dates[w], planting_dates[0], yr))
                for w, yr in zip(csv["window_idx"], csv["year"], strict=True)]
            csv = csv.rename(columns={"window_idx": "planting_window", "value":
                                      self.yield_variable})
            cols = ["cell_id", "y", "x", "inside_fraction", "soil_n_valid",
                    "planting_window", "planting_date", "year", self.yield_variable,
                    "flag", "error"]
            if with_rates:
                csv["n_rate_kg_ha"] = [rates[int(i)] for i in csv["rate_idx"]]
                cols.insert(cols.index("year"), "n_rate_kg_ha")
            sort = ["planting_window"] + (["n_rate_kg_ha"] if with_rates else []) + \
                ["year", "cell_id"]
            csv[cols].sort_values(sort).to_csv(
                str(Path(out_path).with_suffix(".csv")), index=False)

        def _ranks(ranks: pd.DataFrame, col: str) -> dict:
            return {int(getattr(r, col)): int(r.rank) for r in ranks.itertuples(index=False)
                    if pd.notna(r.rank)}

        unranked = {"windows": {int(k): v for k, v in win_rank.attrs["unranked"].items()}}
        if with_rates:
            unranked["n_rates"] = {int(k): v for k, v in rate_rank.attrs["unranked"].items()}
        district = {
            "cell_rule": cell_rule,
            "soil_min_valid_pixels": int(min_soil_pixels),
            "n_cells_thin_soil": int((n_valid < min_soil_pixels).sum())
            if (n_valid is not None and min_soil_pixels > 0) else 0,
            "weighting": WEIGHTING,
            "n_cells": int(len(cells)),
            "n_rates_kg_ha": [float(r) for r in rates] if with_rates else None,
            "per_window_year": [
                {"planting_window": int(r.window_idx),
                 "planting_date": str(planting_dates[int(r.window_idx)]),
                 **({"n_rate_kg_ha": float(rates[int(r.rate_idx)])} if with_rates else {}),
                 "year": int(r.year),
                 "mean_weighted": _round_or_none(r.mean_weighted, 1),
                 "mean_unweighted": _round_or_none(r.mean_unweighted, 1),
                 "coverage": _round_or_none(r.coverage, 4),
                 "n_ok": int(r.n_ok)}
                for r in summ.itertuples(index=False)],
            "window_rank": _ranks(win_rank, "window_idx"),
            **({"n_rate_rank": _ranks(rate_rank, "rate_idx")} if with_rates else {}),
            "unranked": unranked,
            "seasons_left_out_of_ranking": win_rank.attrs["seasons_left_out"],
            "quality_gate": quality_gate(df, weights, getattr(self.config.CROP, "name", "")),
            "boundary": boundary,
        }
        if diagnosis is not None:
            district["zero_yield"] = diagnosis
        errors = [e for e in df.loc[df["flag"] == 1, "error"].tolist() if e]
        result = SimulationResult(
            cube=cube, output_path=out_path, yield_variable=self.yield_variable,
            yield_units=self.yield_units,
            pixels_ok=int((df["flag"] == 0).sum()),
            pixels_failed=int((df["flag"] == 1).sum()),
            pixels_skipped=int((df["flag"] == 2).sum()),
            n_planting_windows=len(planting_dates), years=list(sim_years),
            mean_yield=mean_yield, errors=errors, district=district,
        )
        if unranked["windows"] or unranked.get("n_rates"):
            logger.warning("Not ranked (no ok cell in some season): %s", unranked)
        logger.info(
            "Done: %d ok, %d failed, %d no-data; mean %s = %s (unweighted)",
            result.pixels_ok, result.pixels_failed, result.pixels_skipped,
            self.yield_variable, f"{mean_yield:.1f}" if mean_yield is not None else "n/a",
        )
        return result

    def assemble_from_records(self, records_csv: str | Path | None = None,
                              save: bool = True) -> SimulationResult:
        """Redo ranking, gridding and writing from a run's saved records.

        *records_csv* defaults to ``<output stem>_records.csv`` next to
        ``SPATIAL_INFO.output_path``; the ``.json`` beside it holds the
        planting dates, seasons, N rates and cells. No simulation is run and
        no weather is read, so the zero-yield diagnosis is left out.
        """
        import json

        path = Path(records_csv) if records_csv else records_path(
            self.config.SPATIAL_INFO.output_path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        df = pd.read_csv(path)
        df = df.rename(columns={"planting_window": "window_idx", "n_rate_idx": "rate_idx"})
        df["error"] = df["error"].fillna("")
        records = df[["pixel_idx", "window_idx", "rate_idx", "year", "cell_id", "y", "x",
                      "value", "flag", "error"]].to_dict("records")
        cells = pd.DataFrame(meta["cells"])
        n_valid = pd.Series({int(k): v for k, v in meta["soil_n_valid"].items()},
                            dtype=float)
        planting_dates = [date.fromisoformat(d) for d in meta["planting_dates"]]
        return self._assemble_points(
            records, cells, planting_dates, meta["years"], meta["cell_rule"], save,
            n_valid if len(n_valid) else None, meta["soil_min_valid_pixels"],
            rates=meta["n_rates"], boundary=meta.get("boundary"))

    # ------------------------------------------------------------------
    # Assembly
    # ------------------------------------------------------------------

    def _assemble(
        self,
        records: list[dict],
        planting_dates: list[date],
        sim_years: list[int],
        save: bool,
    ) -> SimulationResult:
        """Grid the flat records and optionally write them to disk."""
        df = pd.DataFrame(records)
        ok_df = df[df["flag"] == 0]
        mean_yield = (
            float(ok_df["value"].dropna().mean()) if not ok_df.empty else None
        )
        if mean_yield is not None and np.isnan(mean_yield):
            mean_yield = None

        cube = self.reporter.build_yield_cube(
            df,
            planting_dates=planting_dates,
            years=sim_years,
            value_name=self.yield_variable,
            value_units=self.yield_units,
            value_long_name=self.yield_long_name,
        )

        out_path = self.config.SPATIAL_INFO.output_path if save else None
        if out_path:
            self.reporter.export_to_raster(cube, out_path, format="netcdf")

        errors = [e for e in df.loc[df["flag"] == 1, "error"].tolist() if e]
        result = SimulationResult(
            cube=cube,
            output_path=out_path,
            yield_variable=self.yield_variable,
            yield_units=self.yield_units,
            pixels_ok=int((df["flag"] == 0).sum()),
            pixels_failed=int((df["flag"] == 1).sum()),
            pixels_skipped=int((df["flag"] == 2).sum()),
            n_planting_windows=len(planting_dates),
            years=list(sim_years),
            mean_yield=mean_yield,
            errors=errors,
        )
        logger.info(
            "Done: %d ok, %d failed, %d no-data; mean %s = %s %s",
            result.pixels_ok, result.pixels_failed, result.pixels_skipped,
            self.yield_variable,
            f"{mean_yield:.1f}" if mean_yield is not None else "n/a",
            self.yield_units,
        )
        return result


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _normalise_dims(ds: xr.Dataset) -> xr.Dataset:
    """Rename geographic dims to the ``y``/``x`` convention used internally."""
    rename: dict[str, str] = {}
    for src, dst in (("lat", "y"), ("latitude", "y"),
                     ("lon", "x"), ("longitude", "x")):
        if src in ds.dims and dst not in ds.dims:
            rename[src] = dst
    return ds.rename(rename) if rename else ds


def _season_calendar_years(pdate: date) -> range:
    """Calendar years of one season's weather: from the simulation start
    (sowing - 30 days, the X-file SDATE) to sowing + 250 days.

    Starting at the sowing year instead left a January sowing without the
    December before it: DSSAT found no weather for its start date and failed
    (rc=99) in every season.
    """
    start_yr = (pdate - timedelta(days=_SPINUP_DAYS)).year
    harvest_yr = (pdate + timedelta(days=_SEASON_SLICE_DAYS)).year
    return range(start_yr, harvest_yr + 1)


def _season_rows(w_full: pd.DataFrame, year: int, pdate: date) -> pd.DataFrame:
    """A cell's weather table cut to one season: the table form of _slice_season."""
    return w_full[w_full["date"].dt.year.isin(_season_calendar_years(pdate))]


def _round_or_none(v: float, nd: int) -> float | None:
    return None if v is None or np.isnan(v) else round(float(v), nd)


def _window_date(base_pd: date, first_pd: date, year: int) -> date:
    """Sowing date of a window in the season named *year*.

    Seasons are named by the year of the first window. A window that falls in
    the next calendar year (planting_date 1 Feb + 23 x 15 days = 12 Jan) stays
    in the next year: 12 Jan of *year* + 1. Shifting it to 12 Jan of *year*
    put it eleven months before the season it belongs to.
    """
    return _shift_year(base_pd, year + (base_pd.year - first_pd.year))


def season_years(planting_dates: list[date], first: pd.Timestamp,
                 last: pd.Timestamp) -> list[int]:
    """Seasons every window fits in (see SpatialCM._simulation_years_to).

    Falls back to every year in the record when none fits, as before.
    """
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    first_pd, last_pd = planting_dates[0], planting_dates[-1]
    all_years = list(range(int(first.year), int(last.year) + 1))
    sim_years = [
        yr for yr in all_years
        if pd.Timestamp(_window_date(first_pd, first_pd, yr)
                        - timedelta(days=_SPINUP_DAYS)) >= first.normalize()
        and pd.Timestamp(_window_date(last_pd, first_pd, yr)
                         + timedelta(days=_SEASON_SPAN_DAYS)) <= last
    ]
    if not sim_years:
        logger.warning(
            "No season fits entirely inside the weather record "
            "(%s..%s); simulating all years anyway.", first.date(), last.date(),
        )
        return all_years
    return sim_years


def schedule_for_rate(schedule: list, rate: float) -> list:
    """The fertilizer schedule of one N rate (kg N/ha).

    The configured schedule gives the timing and the split: each event gets
    ``rate x (its n_kg_ha / total n_kg_ha)``, or equal shares when the
    schedule's N is all zero. P (and K) stay as given. Rate 0 with no P or K
    is ``[]``, exactly a run without fertilizer.
    """
    sched = list(schedule or [])
    if not sched:
        raise ValueError("management.n_rates needs a fertilizer_schedule for the "
                         "timing and split of the N")
    total = sum(e.n_kg_ha for e in sched)
    out = [e.model_copy(update={"n_kg_ha": round(
        rate * ((e.n_kg_ha / total) if total > 0 else 1.0 / len(sched)), 3)})
        for e in sched]
    if rate == 0 and not any(e.p_kg_ha or getattr(e, "k_kg_ha", 0) for e in out):
        return []
    return out


def group_treatments(items: list[tuple[Any, tuple[int, ...]]],
                     max_size: int = _MAX_TREATMENTS) -> list[list[int]]:
    """Split one cell's treatments into DSSAT runs.

    *items* are ``(weather_key, calendar_years)`` per treatment. A run may
    hold treatments whose yearly weather files agree (same key for every
    shared year) and at most *max_size* of them. Returns the treatment
    indices of each run, in order.
    """
    runs: list[dict] = []
    for i, (key, years) in enumerate(items):
        for run in runs:
            if (len(run["t"]) < max_size
                    and all(run["years"].get(yy, key) == key for yy in years)):
                break
        else:
            run = {"t": [], "years": {}}
            runs.append(run)
        run["t"].append(i)
        run["years"].update({yy: key for yy in years})
    return [r["t"] for r in runs]


def batch_runs_per_cell(planting_dates: list[date], sim_years: list[int],
                        n_rates: int = 1) -> int:
    """DSSAT runs one cell needs with batching (before any rerun of a lost
    treatment). The weather key of a treatment is its calendar years: within
    a cell the TAV/AMP are the record's, or the slice's, which the years fix."""
    items = []
    for pd_base in planting_dates:
        for _ in range(n_rates):
            for yr in sim_years:
                yrs = tuple(_season_calendar_years(_window_date(pd_base, planting_dates[0], yr)))
                items.append((yrs, yrs))
    return len(group_treatments(items))


RECORD_COLUMNS = ["cell_id", "y", "x", "inside_fraction", "soil_n_valid", "pixel_idx",
                  "planting_window", "planting_date", "n_rate_idx", "n_rate_kg_ha", "year",
                  "value", "flag", "error"]


def records_path(output_path: str | Path) -> Path:
    """``yield_<suffix>_records.csv`` next to the yield NetCDF."""
    p = Path(output_path)
    return p.with_name(p.stem + "_records.csv")


def write_records(records: list[dict], cells: pd.DataFrame, planting_dates: list[date],
                  sim_years: list[int], rates: list, cell_rule: str,
                  n_valid: pd.Series | None, min_soil_pixels: int,
                  output_path: str | Path, boundary: dict | None = None) -> Path:
    """Write the raw per-job records and what assembly needs to redo its work.

    ``<stem>_records.csv``: one row per job. ``<stem>_records.json``: planting
    dates, seasons, N rates, the cell rule and the soil threshold.
    """
    import json

    path = records_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    if "rate_idx" not in df:
        df["rate_idx"] = 0
    w = cells.set_index("cell_id")["inside_fraction"].astype(float)
    df["inside_fraction"] = df["cell_id"].map(w)
    nv = n_valid if n_valid is not None and len(n_valid) else pd.Series(dtype=float)
    df["soil_n_valid"] = df["cell_id"].map(nv).astype("Int64")
    df["n_rate_kg_ha"] = [rates[int(i)] for i in df["rate_idx"]]
    df = df.rename(columns={"window_idx": "planting_window", "rate_idx": "n_rate_idx"})
    df["planting_date"] = df["planting_date"].astype(str)
    df[RECORD_COLUMNS].to_csv(path, index=False)
    meta = {
        "planting_dates": [str(d) for d in planting_dates],
        "years": [int(y) for y in sim_years],
        "n_rates": [None if r is None else float(r) for r in rates],
        "cell_rule": cell_rule,
        "soil_min_valid_pixels": int(min_soil_pixels),
        "cells": cells[["cell_id", "lat", "lon", "inside_fraction"]].to_dict("list"),
        "soil_n_valid": {int(k): int(v) for k, v in nv.items()},
        "boundary": boundary,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return path


def _shift_year(d: date, year: int) -> date:
    """Return *d* moved to *year*, clamping 29 Feb onto a non-leap year."""
    try:
        return d.replace(year=year)
    except ValueError:
        return d.replace(year=year, day=28)


def _slice_season(
    ds: xr.Dataset, time_dim: str, year: int, pdate: date
) -> xr.Dataset:
    """Restrict a pixel's weather to the season starting in *year*."""
    try:
        times = pd.DatetimeIndex([pd.Timestamp(t) for t in ds[time_dim].values])
        # isin on DatetimeIndex.year returns a plain ndarray; calling .values on
        # it raised, the except below swallowed it, and every job got the whole
        # series -- DSSAT then ran one season per remaining weather year.
        mask = np.asarray(times.year.isin(_season_calendar_years(pdate)))
        return ds.isel({time_dim: mask})
    except Exception:  # noqa: BLE001 — an unsliceable axis is not fatal
        return ds


def _has_data(ds: xr.Dataset) -> bool:
    """Return True when *ds* holds at least one non-NaN value."""
    try:
        df = ds.to_dataframe()
        if df.index.nlevels > 0:
            df = df.reset_index()
        return not df.dropna().empty
    except Exception:  # noqa: BLE001
        # 0-dimensional slice (single-point soil) — inspect the values directly.
        return any(
            not np.all(np.isnan(ds[v].values))
            for v in ds.data_vars
            if np.issubdtype(ds[v].dtype, np.floating)
        )


def _prepare_inputs(
    model: Any, w_slice: xr.Dataset | pd.DataFrame, s_slice: xr.Dataset | pd.DataFrame,
    **extra: float | None,
) -> None:
    """Call ``prepare_inputs``, passing only the keywords the model accepts.

    The ABC declares ``prepare_inputs(weather, soil)``; DSSAT extends it with
    ``elevation`` (the .WTH header), ``lat`` / ``lon`` (on_demand tables carry
    no coordinates) and ``tav`` / ``amp`` (``tav_amp_from: record``). Probing
    the signature keeps the orchestrator usable with models that implement
    only the base contract.
    """
    try:
        params = inspect.signature(model.prepare_inputs).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins/C functions
        params = {}
    kwargs = {k: v for k, v in extra.items() if k in params and v is not None}
    if "elevation" in params:
        kwargs["elevation"] = 0.0
    model.prepare_inputs(w_slice, s_slice, **kwargs)
