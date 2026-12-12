"""Batch-mode event generation for a standalone LAPPD module.

This is the batch counterpart of the interactive ``viz-lappd`` viewer:
it builds the single-ANNIE-housing geometry, shoots light sources at it,
optionally runs the LAPPD digitizer, and writes the *same* standardized
HDF5 schema as the full-detector ``litepath batch`` command
(see ``docs/BATCH_OUTPUT.md``).

Both interactive source definitions are supported:

* ``cherenkov`` — a tracked muon; Cherenkov photons are generated along the
  muon trajectory (a chord of the housing box).
* ``spot`` — a directed diverging beam from a point (the viewer's spot gun),
  optionally aimed at an intercept point on the photocathode.

Sample modes: ``random`` / ``grid`` place the source in front of the module
and aim it at the photocathode; ``fixed`` reads explicit topologies;
``intercept`` builds each track from a photocathode target point, the
projected angles alpha (x-z) and beta (y-z) and a distance back along the
track (see ``litepath.sources.lappd_topology``).  The angles are fixed,
scanned on a grid, or drawn uniformly from a range.

Usage::

    python -m litepath batch-lappd --source cherenkov --sample-mode grid \\
        --lappd-response --output-dir results_lappd

    python -m litepath batch-lappd --source spot --n-photons 5000 \\
        --spread-deg 2 --intercept 0 -45 3.5 --lappd-response

    python -m litepath batch-lappd --sample-mode intercept --target 20 -30 \\
        --alpha-grid -40 40 9 --beta 10 --back-distance 500 --events-per-point 5
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from litepath.batch import BatchAccumulator, H5_OUTPUT_NAME, _load_muon_file, \
    _MUON_FILE_CACHE
from litepath.cherenkov import generate_cherenkov_photons, generate_spot_photons
from litepath.io_h5 import SOURCE_TRACK, SOURCE_SPOT
from litepath.hits import (
    N_HIT_COLS, N_EXPANDED_COLS, HI, HT, HDS, H_ARRIVAL, H_WAVELEN, H_BOUNCE, H_SOURCE,
    DET_SYS_LAPPD_ANNIE, SOURCE_CKV,
)
from litepath.optics import C_MM_NS, N_WATER_DEFAULT
from litepath.geometry.build import Geometry, build_single_lappd_geometry
from litepath.engine.trace import trace_rays
from litepath.sources.track import STANDALONE_MAX_TRACK_M, compute_track_length
from litepath.sources.lappd_topology import intercept_track, point_in_box


# Default upstream launch band when sampling muon vertices in front of the
# housing (housing-local frame, +Z = toward the photocathode).
_Z_MIN = 200.0
_Z_MAX = 800.0


@dataclass
class LAPPDBatchConfig:
    """Parameters for a standalone-LAPPD batch run."""

    n_events: int = 100
    sample_mode: str = "random"      # "random" | "grid" | "fixed" | "intercept"
    source: str = "cherenkov"        # "cherenkov" | "spot"

    # Source parameters
    photons_per_cm: int = 150
    wavelength_nm: float = 350.0
    n_photons_spot: int = 5000
    spread_deg: float = 2.0
    intercept: Optional[tuple[float, float, float]] = None
    muon_fixed: Optional[tuple] = None
    muon_file: Optional[Path] = None
    grid_steps: tuple[int, int] = (9, 5)   # (n_x, n_z) for "grid"
    max_track_length_m: float = STANDALONE_MAX_TRACK_M  # world boundary

    # sample_mode "intercept" (see litepath.sources.lappd_topology)
    target_xy: tuple[float, float] = (0.0, 0.0)   # mm, relative to the PC centre
    back_distance_mm: float = 500.0                # start -> target, along the track
    alpha_deg: float = 0.0                         # x-z projected angle (across strips)
    beta_deg: float = 0.0                          # y-z projected angle (along strips)
    alpha_grid: Optional[tuple[float, float, int]] = None   # (min, max, n)
    beta_grid: Optional[tuple[float, float, int]] = None
    alpha_spread_deg: float = 0.0                  # uniform in alpha ± spread
    beta_spread_deg: float = 0.0
    events_per_point: int = 1                      # repeats of each grid point

    # Response + optics
    lappd_response: bool = True
    max_bounces: int = 0
    water_absorption_mm: float = 0.0
    water_scattering_mm: float = 0.0

    # IO
    output_dir: Path = Path("results")
    record_events: bool = True
    seed: Optional[int] = None


def config_to_dict(config: LAPPDBatchConfig) -> dict:
    """JSON-friendly config dict for the output root-group attribute."""
    def _clean(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, tuple):
            return list(value)
        return value
    out = {k: _clean(v) for k, v in asdict(config).items()}
    if config.sample_mode != "intercept":   # settings that only apply there
        for key in _INTERCEPT_FIELDS:
            out.pop(key)
    return out


_INTERCEPT_FIELDS = ("target_xy", "back_distance_mm", "alpha_deg", "beta_deg",
                     "alpha_grid", "beta_grid", "alpha_spread_deg",
                     "beta_spread_deg", "events_per_point")


# ---------------------------------------------------------------------------
# Source sampling (housing-local frame)
# ---------------------------------------------------------------------------

def _housing_constants(geometry: Geometry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(centre, half, pc_centre)`` for the single housing in *geometry*."""
    hd = geometry.lappd_housing_data[0]
    centre = hd[0:3]
    half = hd[12:15]
    pc = geometry.annie_lappd_data[0, 0:3]
    return centre, half, pc


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        return (0.0, 0.0, -1.0)
    return tuple(float(x / norm) for x in v)


def _scatter_aim(aim: tuple[float, float, float], spread_deg: float,
                 rng: np.random.Generator) -> tuple[float, float, float]:
    """Perturb *aim* (unit) by a Rayleigh scatter of *spread_deg* degrees."""
    from litepath.cherenkov import generate_spot_photons
    _, dirs, _ = generate_spot_photons(
        (0.0, 0.0, 0.0, 0.0), aim, 1, spread_deg=spread_deg, rng=rng
    )
    return tuple(float(d) for d in dirs[0])


def _grid_values(grid: tuple[float, float, int]) -> np.ndarray:
    lo, hi, n = grid
    return np.linspace(float(lo), float(hi), int(n))


def intercept_grid_points(config: LAPPDBatchConfig) -> int:
    """Number of distinct (alpha, beta) grid points (1 when nothing is gridded)."""
    n = 1
    for grid in (config.alpha_grid, config.beta_grid):
        if grid is not None:
            n *= int(grid[2])
    return n


def intercept_angles(event_id: int, config: LAPPDBatchConfig,
                     rng: np.random.Generator) -> tuple[float, float]:
    """``(alpha, beta)`` in degrees for one ``intercept``-mode event.

    Grid order: alpha slowest, then beta, then the repeats of a point
    (``events_per_point``); the sequence wraps if there are more events.
    A non-gridded angle is fixed, or uniform in value ± spread.
    """
    k = max(int(config.events_per_point), 1)
    point = event_id // k
    nb = int(config.beta_grid[2]) if config.beta_grid is not None else 1

    if config.alpha_grid is not None:
        values = _grid_values(config.alpha_grid)
        alpha = float(values[(point // nb) % len(values)])
    elif config.alpha_spread_deg > 0:
        alpha = float(rng.uniform(config.alpha_deg - config.alpha_spread_deg,
                                  config.alpha_deg + config.alpha_spread_deg))
    else:
        alpha = float(config.alpha_deg)

    if config.beta_grid is not None:
        beta = float(_grid_values(config.beta_grid)[point % nb])
    elif config.beta_spread_deg > 0:
        beta = float(rng.uniform(config.beta_deg - config.beta_spread_deg,
                                 config.beta_deg + config.beta_spread_deg))
    else:
        beta = float(config.beta_deg)
    return alpha, beta


def _inside_housing_message(alpha: float, beta: float, config: LAPPDBatchConfig) -> str:
    return (f"intercept track (alpha={alpha:g}, beta={beta:g} deg, target "
            f"{tuple(config.target_xy)}) starts inside the housing; increase "
            f"--back-distance (now {config.back_distance_mm:g} mm)")


def check_intercept_config(config: LAPPDBatchConfig, geometry: Geometry) -> None:
    """Raise ``ValueError`` if the ``intercept``-mode settings are unusable.

    Checks the angle ranges and that every start point lies outside the
    housing: all grid / fixed points, and the corners and centre of a
    random spread (each event is checked again when it is generated).
    """
    if config.sample_mode != "intercept":
        return
    for name, grid, spread in (("alpha", config.alpha_grid, config.alpha_spread_deg),
                               ("beta", config.beta_grid, config.beta_spread_deg)):
        if grid is not None and spread > 0:
            raise ValueError(f"--{name}-grid and --{name}-spread cannot be combined")
        if grid is not None and int(grid[2]) < 1:
            raise ValueError(f"--{name}-grid needs at least 1 step")
        if spread < 0:
            raise ValueError(f"--{name}-spread must be >= 0")
    if config.events_per_point < 1:
        raise ValueError("--events-per-point must be >= 1")
    if not config.back_distance_mm > 0:
        raise ValueError("--back-distance must be > 0 mm")

    def candidates(value, grid, spread):
        if grid is not None:
            return list(_grid_values(grid))
        if spread > 0:
            return [value - spread, value, value + spread]
        return [value]

    centre, half, pc = _housing_constants(geometry)
    for alpha in candidates(config.alpha_deg, config.alpha_grid, config.alpha_spread_deg):
        for beta in candidates(config.beta_deg, config.beta_grid, config.beta_spread_deg):
            track = intercept_track(config.target_xy, alpha, beta,
                                    config.back_distance_mm, pc)
            if point_in_box(track["start"], centre, half):
                raise ValueError(_inside_housing_message(alpha, beta, config))


def sample_source_state(
    event_id: int,
    config: LAPPDBatchConfig,
    rng: np.random.Generator,
    geometry: Geometry,
) -> dict:
    """Sample one event's light-source state.

    Returns a dict with ``pos`` (x, y, z, t0) and ``dir`` (unit dx, dy, dz).
    ``pos`` is always a 4-tuple with t0 in seconds.
    """
    centre, half, pc = _housing_constants(geometry)

    if config.sample_mode == "fixed":
        if config.muon_file is not None:
            lines = _MUON_FILE_CACHE
            x, y, z, t0, dx, dy, dz = lines[event_id % len(lines)]
        elif config.muon_fixed is not None:
            x, y, z, t0, dx, dy, dz = config.muon_fixed
        else:
            raise ValueError("--sample-mode fixed requires --muon-fixed or --muon-file")
        return {
            "pos": (x, y, z, t0),
            "dir": _normalize((dx, dy, dz)),
            "pc_centre": tuple(float(v) for v in pc),
        }

    if config.sample_mode == "intercept":
        alpha, beta = intercept_angles(event_id, config, rng)
        track = intercept_track(config.target_xy, alpha, beta,
                                config.back_distance_mm, pc)
        if point_in_box(track["start"], centre, half):
            raise ValueError(_inside_housing_message(alpha, beta, config))
        return {
            "pos": (*track["start"], 0.0),
            "dir": track["dir"],
            "pc_centre": tuple(float(v) for v in pc),
            "intercept": track["intercept"],
        }

    # random / grid: place the source on a plane upstream of the PC and aim it
    # at the PC centre (or the --intercept target).
    aim_target = config.intercept if config.intercept is not None else pc

    if config.sample_mode == "grid":
        nx, nz = config.grid_steps
        xs = np.linspace(-0.7 * half[0], 0.7 * half[0], nx)
        zs = np.linspace(_Z_MIN, _Z_MAX, nz)
        x = float(xs[event_id % nx])
        z = float(zs[(event_id // nx) % nz])
        y = float(pc[1])
    elif config.sample_mode == "random":
        x = float(rng.uniform(-0.7 * half[0], 0.7 * half[0]))
        y = float(rng.uniform(pc[1] - 0.6 * half[1], pc[1] + 0.6 * half[1]))
        z = float(rng.uniform(_Z_MIN, _Z_MAX))
    else:
        raise ValueError(f"Unknown sample_mode: {config.sample_mode}")

    aim = _normalize(tuple(float(aim_target[i]) - v for i, v in enumerate((x, y, z))))
    dir_use = _scatter_aim(aim, config.spread_deg, rng)

    return {
        "pos": (x, y, z, 0.0),
        "dir": dir_use,
        "pc_centre": tuple(float(v) for v in pc),
    }


# ---------------------------------------------------------------------------
# Hit expansion (18-column convention, mirroring run_batch)
# ---------------------------------------------------------------------------

def _expand_hits(
    hits: np.ndarray,
    create_times: np.ndarray,
    sources: np.ndarray,
    wavelength_nm: float,
) -> np.ndarray:
    """Pad the (N, 14) kernel array to (N, 18) with arrival time / wavelength."""
    n = hits.shape[0]
    full = np.zeros((n, N_EXPANDED_COLS), dtype=np.float32)
    full[:, :N_HIT_COLS] = hits
    full[:, H_WAVELEN] = wavelength_nm
    full[:, H_SOURCE] = sources
    hit_mask = hits[:, HI] > 0.5
    if hit_mask.any():
        c_in_water = C_MM_NS / N_WATER_DEFAULT
        full[hit_mask, H_ARRIVAL] = (
            create_times[hit_mask] + hits[hit_mask, HT] / c_in_water
        )
    return full


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def check_supported_optics(config: LAPPDBatchConfig) -> None:
    """Raise ``ValueError`` if *config* asks for optics batch-lappd lacks.

    Surface reflections and water attenuation are not implemented for the
    standalone module; their settings must stay at 0.
    """
    requested = [name for name, value in (
        ("--max-bounces", config.max_bounces),
        ("--water-absorption-mm", config.water_absorption_mm),
        ("--water-scattering-mm", config.water_scattering_mm),
    ) if value != 0]
    if requested:
        raise ValueError(f"batch-lappd does not implement {', '.join(requested)} yet; "
                         "leave them at 0")


def run_lappd_batch(
    geometry: Geometry | None = None,
    config: LAPPDBatchConfig | None = None,
    optics_config: Optional[dict] = None,
) -> dict[str, Path]:
    """Run *config.n_events* events on a standalone LAPPD module.

    Parameters
    ----------
    geometry : Geometry or None
        Single-housing geometry.  Built at the origin with +Z normal when None.
    config : LAPPDBatchConfig
    optics_config : dict or None
        Per-material optical properties (only used with ``--max-bounces``).

    Returns
    -------
    dict[str, Path]
        Keys written to the output file (``photon_hits``, ``muon_truth``,
        ``lappd_readouts``).
    """
    if config is None:
        config = LAPPDBatchConfig()
    check_supported_optics(config)
    if geometry is None:
        geometry = build_single_lappd_geometry((0, 0, 0), (0, 0, 1))

    rng = np.random.default_rng(config.seed)
    accumulator = BatchAccumulator(
        output_dir=config.output_dir,
        detector_mode="lappd-standalone",
        config=config_to_dict(config),
    )

    check_intercept_config(config, geometry)
    if config.muon_file is not None:
        _load_muon_file(config.muon_file)

    t_start = time.time()
    for event_id in range(config.n_events):
        state = sample_source_state(event_id, config, rng, geometry)

        if config.source == "spot":
            origins, dirs, ctimes = generate_spot_photons(
                state["pos"], state["dir"], config.n_photons_spot,
                spread_deg=config.spread_deg, rng=rng,
            )
            track_length = 0.0
            n_ckv = len(origins)
            n_sci = 0
        else:
            track_length = compute_track_length(state["pos"], state["dir"], geometry,
                                                config.max_track_length_m)
            if track_length > 0.0:
                origins, dirs, ctimes = generate_cherenkov_photons(
                    state["pos"], state["dir"], config.photons_per_cm,
                    track_length=track_length, rng=rng,
                )
            else:  # starts behind the module
                origins = np.zeros((0, 3), dtype=np.float32)
                dirs = np.zeros((0, 3), dtype=np.float32)
                ctimes = np.zeros(0, dtype=np.float32)
            n_ckv = len(origins)
            n_sci = 0

        sources = np.full(len(origins), SOURCE_CKV, dtype=np.float32)
        hits = trace_rays(origins, dirs, geometry)
        full = _expand_hits(hits, ctimes, sources, config.wavelength_nm)

        lappd_responses = None
        if config.lappd_response:
            from litepath.lappd_response import process_hits
            lappd_responses = process_hits(
                full, rng_seed=rng.integers(0, 2**31),
            )

        if config.record_events:
            det_mask = np.abs(full[:, HDS] - DET_SYS_LAPPD_ANNIE) < 0.5
            n_det_ckv = int(det_mask.sum())
            n_det_sci = 0
            source_type = SOURCE_SPOT if config.source == "spot" else SOURCE_TRACK
            spread = config.spread_deg if config.source == "spot" else float("nan")
            muon_params = {
                "pos": state["pos"],
                "direc": state["dir"],
                "track_length": track_length,
                "n_generated": len(origins),
                "n_generated_ckv": n_ckv,
                "n_generated_sci": n_sci,
                "n_detected_ckv": n_det_ckv,
                "n_detected_sci": n_det_sci,
                "source_type": source_type,
                "spread_deg": spread,
                "intercept": state.get("intercept", config.intercept),
            }
            accumulator.append_event(
                event_id, full, None,
                lappd_responses=lappd_responses,
                muon_params=muon_params,
            )

        if (event_id + 1) % 10 == 0 or event_id + 1 == config.n_events:
            elapsed = time.time() - t_start
            print(f"  [{event_id + 1}/{config.n_events}] {elapsed:.1f}s elapsed")

    print(f"  Total: {time.time() - t_start:.1f}s for {config.n_events} events")

    if config.record_events:
        accumulator.close()
        paths: dict[str, Path] = {}
        h5_path = config.output_dir / H5_OUTPUT_NAME
        if accumulator._n_photon_rows > 0:
            paths["photon_hits"] = h5_path
            print(f"  Wrote {h5_path} ({accumulator._n_photon_rows} photon rows)")
        if accumulator._n_muon_rows > 0:
            paths["muon_truth"] = h5_path
            print(f"  Wrote {h5_path} ({accumulator._n_muon_rows} muon truth rows)")
        if accumulator._n_lappd_rows > 0:
            paths["lappd_readouts"] = h5_path
            print(f"  LAPPD readouts: {accumulator._n_lappd_rows} rows "
                  f"across {accumulator._n_lappd_events} events")
        if h5_path.exists() and len(geometry.detectors):
            from litepath.geometry.versions import standalone_provenance
            from litepath.io_h5 import write_detectors, write_metadata
            write_metadata(h5_path, {"detector_mode": "lappd-standalone",
                                     **standalone_provenance(geometry)})
            write_detectors(h5_path, geometry.detectors)
            paths["detectors"] = h5_path
        return paths

    return {}