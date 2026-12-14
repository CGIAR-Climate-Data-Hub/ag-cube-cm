"""
ag_cube_cm.ingestion.boundaries
================================

Download administrative boundary polygons from the GeoBoundaries API and
return them as GeoDataFrames ready for use with :func:`get_roi_data`.

GeoBoundaries API:
    https://www.geoboundaries.org/api/current/gbOpen/{country_code}/ADM{level}/
"""

from __future__ import annotations

import io
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import geopandas as gpd
import requests

logger = logging.getLogger(__name__)

_GEOBOUNDARIES_BASE = "https://www.geoboundaries.org/api/current/gbOpen"

#: Pinned geoBoundaries release: the snapshot id in the release's download URLs
#: (gbOpen build of 6 Nov 2026). Like the Zarr store revisions, a pinned
#: release keeps a district's cells the same from one run to the next: the
#: "current" release changes without notice (Huila ADM1: 698 cells with the
#: Nov 2026 file cached earlier, 709 with this one). Change it deliberately:
#: here (and in the other package's copy), or per run with the environment
#: variable GEOBOUNDARIES_RELEASE (a snapshot id, or "current" = the live API).
GEOBOUNDARIES_RELEASE = "1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc"
_SNAPSHOT_URL = ("https://www.geoboundaries.org/data/snapshots/{release}/gbOpen/{iso}/"
                 "ADM{level}/geoBoundaries-{iso}-ADM{level}{suffix}.geojson")
_REQUEST_TIMEOUT = 60


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fetch_json(url: str) -> Any:
    resp = requests.get(url, timeout=_REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _detail() -> str:
    """``simplified`` (default) or ``full``, from ``AG_CUBE_CM_BOUNDARY_DETAIL``.

    The full file is the national survey's line work: Colombia ADM2 is 210 MB
    and took 52 s of a 59 s simulation stage on Palmira. The simplified one has
    the same features and names, and its edges sit well inside a 5 km climate
    cell. Same choice, and same default, as aggeodata's boundary module.
    """
    d = os.environ.get("AG_CUBE_CM_BOUNDARY_DETAIL", "simplified").strip().lower()
    return "full" if d == "full" else "simplified"


def _cache_dir() -> Path:
    root = os.environ.get("AG_CUBE_CM_CACHE") or (Path.home() / ".cache" / "ag-cube-cm")
    return Path(root) / "boundaries"


def boundary_release(override: str | None = None) -> str:
    """The geoBoundaries release in use: *override*, else ``GEOBOUNDARIES_RELEASE``
    from the environment, else the pinned :data:`GEOBOUNDARIES_RELEASE`.
    ``"current"`` means the live API's release, resolved to its snapshot id."""
    rel = (override or os.environ.get("GEOBOUNDARIES_RELEASE") or GEOBOUNDARIES_RELEASE).strip()
    return rel


def _resolve_release(rel: str, country_code: str, adm_level: int) -> str:
    """Snapshot id for *rel*; ``current`` asks the metadata endpoint."""
    if rel.lower() != "current":
        return rel
    meta = _fetch_json(f"{_GEOBOUNDARIES_BASE}/{country_code.upper()}/ADM{adm_level}/")
    url = meta.get("gjDownloadURL", "")
    marker = "/snapshots/"
    if marker not in url:
        raise ValueError(f"Cannot read the current geoBoundaries release from {url!r}")
    return url.split(marker, 1)[1].split("/", 1)[0]


def boundary_source(country_code: str, adm_level: int,
                    release: str | None = None) -> dict[str, str]:
    """Release id and download URL of one country's boundaries at one level."""
    rel = _resolve_release(boundary_release(release), country_code, adm_level)
    suffix = "_simplified" if _detail() == "simplified" else ""
    iso = country_code.upper()
    return {"release": rel, "detail": _detail(),
            "url": _SNAPSHOT_URL.format(release=rel, iso=iso, level=adm_level, suffix=suffix)}


@lru_cache(maxsize=32)
def _fetch_geojson_text(country_code: str, adm_level: int, release: str | None = None) -> str:
    """Return the raw GeoJSON for one country, level and release, downloading it once.

    The file is kept on disk under a name that carries the release
    (``COL_ADM1_simplified_1c423398df24.geojson``), so a different release is
    a different file and a cached file can never stand in for another release.
    """
    src = boundary_source(country_code, adm_level, release)
    cached = _cache_dir() / (f"{country_code.upper()}_ADM{adm_level}_{src['detail']}_"
                             f"{src['release'][:12]}.geojson")
    if cached.is_file():
        logger.info("GeoBoundaries: using cached %s", cached)
        return cached.read_text(encoding="utf-8")
    logger.info("GeoBoundaries: downloading %s", src["url"])
    resp = requests.get(src["url"], timeout=_REQUEST_TIMEOUT)
    if resp.status_code == 404:
        raise ValueError(
            f"geoBoundaries release {src['release'][:12]} has no {country_code.upper()} "
            f"ADM{adm_level} file ({src['url']}). Set GEOBOUNDARIES_RELEASE to another "
            "snapshot id, or 'current'.")
    resp.raise_for_status()
    text = resp.text
    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".part")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(cached)
    except OSError as exc:  # a read-only home is not fatal
        logger.warning("GeoBoundaries: could not cache %s: %s", cached, exc)
    return text


@lru_cache(maxsize=32)
def _fetch_names_cached(country_code: str, adm_level: int,
                        release: str | None = None) -> list[dict[str, Any]]:
    """Return only the feature properties (no geometry) for name lookups."""
    geojson_data = json.loads(_fetch_geojson_text(country_code, adm_level, release))
    return [f["properties"] for f in geojson_data.get("features", [])]


@lru_cache(maxsize=32)
def _fetch_geojson_cached(country_code: str, adm_level: int,
                          release: str | None = None) -> gpd.GeoDataFrame:
    """Load the admin boundary GeoDataFrame for one country and level.

    The ``@lru_cache`` keeps the parsed frame for the session; the file itself
    is cached on disk by :func:`_fetch_geojson_text`.
    """
    gdf = gpd.read_file(io.StringIO(_fetch_geojson_text(country_code, adm_level, release)))
    logger.info(
        "GeoBoundaries: loaded %d features  columns=%s",
        len(gdf), list(gdf.columns),
    )
    return gdf


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_admin_units(
    country_code: str,
    adm_level: int = 2,
    name_column: str | None = None,
    release: str | None = None,
) -> list[str]:
    """Return the names of all administrative units at a given level.

    Parameters
    ----------
    country_code : str
        ISO 3166-1 alpha-3 code (e.g. ``'MWI'``).
    adm_level : int
        Administrative level to query.  Typical values:
        1 = region/province, 2 = district/department, 3 = sub-district.
        Default: 2.
    name_column : str | None
        Column in the GeoDataFrame that holds unit names.  When ``None``,
        the function tries ``'shapeName'``, ``'ADM2_EN'``, ``'NAME_2'`` in
        that order.

    Returns
    -------
    list[str]
        Sorted list of unit names.
    """
    props = _fetch_names_cached(country_code, adm_level, release)
    if not props:
        return []
    col = name_column or _detect_name_column_from_props(props[0])
    return sorted({p[col] for p in props if p.get(col) is not None})


def get_admin_boundary(
    country_code: str,
    feature_name: str,
    adm_level: int = 2,
    name_column: str | None = None,
    release: str | None = None,
) -> gpd.GeoDataFrame:
    """Return the boundary polygon for a single administrative unit.

    Parameters
    ----------
    country_code : str
        ISO 3166-1 alpha-3 code (e.g. ``'MWI'``).
    feature_name : str
        Name of the unit to extract (case-insensitive prefix match).
        Must match exactly one feature after matching; raises ``ValueError``
        if zero or multiple features match.
    adm_level : int
        Administrative level.  Default: 2 (district/department/county).
    name_column : str | None
        Column to match against.  Auto-detected when ``None``.
    release : str | None
        geoBoundaries snapshot id; ``None`` = the pinned release (or the
        ``GEOBOUNDARIES_RELEASE`` environment variable). The release used is in
        ``result.attrs["geoboundaries_release"]``.

    Returns
    -------
    gpd.GeoDataFrame
        Single-row GeoDataFrame in EPSG:4326, ready to pass to
        :func:`~ag_cube_cm.spatial.raster_ops.get_roi_data`.

    Raises
    ------
    ValueError
        If no feature matches, or more than one feature matches and the
        match is ambiguous.
    """
    gdf = _fetch_geojson_cached(country_code, adm_level, release)
    col = name_column or _detect_name_column(gdf)

    # Case-insensitive exact match first
    mask_exact = gdf[col].str.lower() == feature_name.lower()
    matches = gdf[mask_exact]

    if len(matches) == 0:
        # Fall back to prefix match so "Zomba" matches "Zomba District"
        mask_prefix = gdf[col].str.lower().str.startswith(feature_name.lower())
        matches = gdf[mask_prefix]

    if len(matches) == 0:
        available = sorted(gdf[col].dropna().tolist())
        raise ValueError(
            f"No ADM{adm_level} unit matching '{feature_name}' found for "
            f"{country_code}.  Available units:\n  {available}"
        )

    if len(matches) > 1:
        names = matches[col].tolist()
        raise ValueError(
            f"'{feature_name}' matched {len(matches)} features for "
            f"{country_code} ADM{adm_level}: {names}.  "
            f"Provide a more specific name."
        )

    result = matches.copy()
    if result.crs is None or str(result.crs).upper() != "EPSG:4326":
        result = result.to_crs("EPSG:4326")

    logger.info(
        "Admin boundary: %s / %s  bbox=%s",
        country_code, feature_name,
        [round(v, 4) for v in result.total_bounds.tolist()],
    )
    result = result.reset_index(drop=True)
    src = boundary_source(country_code, adm_level, release)
    result.attrs["geoboundaries_release"] = src["release"]
    result.attrs["geoboundaries_url"] = src["url"]
    return result


def _detect_name_column_from_props(props: dict[str, Any]) -> str:
    """Detect the name column from a single feature's properties dict."""
    candidates = ["shapeName", "ADM2_EN", "ADM1_EN", "NAME_2", "NAME_1",
                  "name", "NAME", "admin2Name", "admin1Name"]
    for col in candidates:
        if col in props:
            return col
    # Last resort: first string-valued key
    for key, val in props.items():
        if isinstance(val, str):
            return key
    raise ValueError(
        f"Cannot detect a name column in feature properties. Keys: {list(props.keys())}"
    )


def _detect_name_column(gdf: gpd.GeoDataFrame) -> str:
    """Detect which column holds the unit name."""
    if len(gdf) > 0:
        try:
            return _detect_name_column_from_props(
                {c: gdf[c].iloc[0] for c in gdf.columns if c != "geometry"}
            )
        except ValueError:
            pass
    # Fallback: first non-geometry object column
    for col in gdf.columns:
        if col != "geometry" and gdf[col].dtype == object:
            return col
    raise ValueError(
        f"Cannot detect a name column in GeoDataFrame. "
        f"Columns: {list(gdf.columns)}"
    )
