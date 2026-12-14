"""batch-lappd --sample-mode intercept and the shared LAPPD track topology.

A track is set by a target on the photocathode plane (relative to its
centre), projected angles alpha = atan(dx/|dz|) and beta = atan(dy/|dz|),
and a distance back along the track.  The viz-lappd viewer uses the same
helper, so both must give the same track.
"""

import json
import math

import h5py
import numpy as np
import pytest
import taichi as ti

from litepath.cli import main as cli_main
from litepath.geometry.build import build_single_lappd_geometry
from litepath.lappd_batch import (
    LAPPDBatchConfig, check_intercept_config, intercept_angles, intercept_grid_points,
    run_lappd_batch, sample_source_state,
)
from litepath.sources.lappd_topology import (
    angles_from_direction, direction_from_angles, intercept_track,
)

ti.init(arch=ti.cpu, default_fp=ti.f32)


@pytest.fixture(scope="module")
def geometry():
    return build_single_lappd_geometry((0, 0, 0), (0, 0, 1))


@pytest.fixture(scope="module")
def pc(geometry):
    return geometry.annie_lappd_data[0, 0:3].astype(float)


# ---------------------------------------------------------------------------
# Angle convention
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("alpha, beta", [(0, 0), (30, -20), (-60, 45), (0, 80), (89, -89)])
def test_angles_round_trip(alpha, beta):
    d = direction_from_angles(alpha, beta)
    assert np.linalg.norm(d) == pytest.approx(1.0)
    assert d[2] < 0  # into the photocathode face
    a, b, theta = angles_from_direction(d)
    assert a == pytest.approx(alpha, abs=1e-9)
    assert b == pytest.approx(beta, abs=1e-9)
    tan_theta = math.hypot(math.tan(math.radians(alpha)), math.tan(math.radians(beta)))
    assert theta == pytest.approx(math.degrees(math.atan(tan_theta)), abs=1e-9)


def test_angles_are_projected_not_elevation():
    """beta is the y-z angle whatever alpha is (the viewer's old theta was not)."""
    dx, dy, dz = direction_from_angles(40, 30)
    assert math.degrees(math.atan2(dx, -dz)) == pytest.approx(40)
    assert math.degrees(math.atan2(dy, -dz)) == pytest.approx(30)


def test_angles_from_direction_array_and_backward():
    dirs = np.array([direction_from_angles(10, 20), (0.0, 0.0, 1.0)])
    a, b, theta = angles_from_direction(dirs)
    assert a[0] == pytest.approx(10) and b[0] == pytest.approx(20)
    assert np.isnan(a[1]) and np.isnan(b[1]) and np.isnan(theta[1])


@pytest.mark.parametrize("alpha, beta", [(90, 0), (0, -90), (120, 0)])
def test_angle_out_of_range_rejected(alpha, beta):
    with pytest.raises(ValueError):
        direction_from_angles(alpha, beta)


# ---------------------------------------------------------------------------
# Intercept geometry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("target, alpha, beta, back", [
    ((0, 0), 0, 0, 500), ((20, -30), 35, 10, 300), ((-60, 70), -50, 60, 1000),
])
def test_track_passes_through_target(pc, target, alpha, beta, back):
    t = intercept_track(target, alpha, beta, back, pc)
    start, d = np.array(t["start"]), np.array(t["dir"])
    expected = pc + np.array([target[0], target[1], 0.0])
    assert np.allclose(t["intercept"], expected)
    assert np.allclose(start + back * d, expected)  # distance along the track
    assert start[2] > pc[2]                          # in front of the photocathode


def test_nonpositive_back_distance_rejected(pc):
    with pytest.raises(ValueError):
        intercept_track((0, 0), 0, 0, 0.0, pc)


# ---------------------------------------------------------------------------
# Angle selection per event
# ---------------------------------------------------------------------------

def _angles(config, n):
    rng = np.random.default_rng(3)
    return [intercept_angles(i, config, rng) for i in range(n)]


def test_fixed_topology_repeats():
    config = LAPPDBatchConfig(sample_mode="intercept", alpha_deg=12, beta_deg=-7)
    assert set(_angles(config, 5)) == {(12.0, -7.0)}


def test_grid_order_and_repeats():
    config = LAPPDBatchConfig(sample_mode="intercept", alpha_grid=(-10, 10, 3),
                              beta_grid=(0, 20, 2), events_per_point=2)
    assert intercept_grid_points(config) == 6
    got = _angles(config, 12)
    expected = [(a, b) for a in (-10.0, 0.0, 10.0) for b in (0.0, 20.0) for _ in range(2)]
    assert got == expected
    assert _angles(config, 13)[12] == expected[0]  # wraps


def test_grid_one_angle_other_fixed():
    config = LAPPDBatchConfig(sample_mode="intercept", alpha_grid=(-40, 40, 5), beta_deg=10)
    assert intercept_grid_points(config) == 5
    got = _angles(config, 5)
    assert [a for a, _ in got] == [-40.0, -20.0, 0.0, 20.0, 40.0]
    assert {b for _, b in got} == {10.0}


def test_spread_within_range():
    config = LAPPDBatchConfig(sample_mode="intercept", alpha_deg=20, alpha_spread_deg=5,
                              beta_deg=-10, beta_spread_deg=2)
    got = np.array(_angles(config, 500))
    assert got[:, 0].min() >= 15 and got[:, 0].max() <= 25
    assert got[:, 1].min() >= -12 and got[:, 1].max() <= -8
    assert got[:, 0].std() > 2  # actually spread out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_grid_and_spread_conflict(geometry):
    config = LAPPDBatchConfig(sample_mode="intercept", alpha_grid=(0, 10, 3),
                              alpha_spread_deg=2)
    with pytest.raises(ValueError, match="cannot be combined"):
        check_intercept_config(config, geometry)


def test_start_inside_housing_rejected(geometry):
    config = LAPPDBatchConfig(sample_mode="intercept", back_distance_mm=10)
    with pytest.raises(ValueError, match="inside the housing"):
        check_intercept_config(config, geometry)


def test_grid_point_inside_housing_rejected(geometry):
    """Normal incidence is fine at 100 mm, but a grazing grid end is not."""
    ok = LAPPDBatchConfig(sample_mode="intercept", back_distance_mm=100)
    check_intercept_config(ok, geometry)
    steep = LAPPDBatchConfig(sample_mode="intercept", back_distance_mm=100,
                             alpha_grid=(0, 85, 2))
    with pytest.raises(ValueError, match="inside the housing"):
        check_intercept_config(steep, geometry)


def test_other_modes_unaffected(geometry):
    """Intercept settings are ignored outside intercept mode."""
    config = LAPPDBatchConfig(sample_mode="grid", back_distance_mm=1)
    check_intercept_config(config, geometry)
    state = sample_source_state(0, config, np.random.default_rng(0), geometry)
    assert "intercept" not in state


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def _truth(h5):
    with h5py.File(h5) as f:
        return f["muon_truth"][:]


def test_batch_fixed_topology_n_events(tmp_path, geometry, pc):
    config = LAPPDBatchConfig(sample_mode="intercept", n_events=4, target_xy=(20, -30),
                              alpha_deg=25, beta_deg=-15, back_distance_mm=400,
                              photons_per_cm=20, lappd_response=False,
                              output_dir=tmp_path, seed=5)
    run_lappd_batch(geometry, config)
    m = _truth(tmp_path / "output.h5")
    assert len(m) == 4
    pos = np.stack([m["pos_x"], m["pos_y"], m["pos_z"]], 1)
    d = np.stack([m["dir_x"], m["dir_y"], m["dir_z"]], 1)
    assert np.allclose(pos, pos[0]) and np.allclose(d, d[0])
    a, b, _ = angles_from_direction(d)
    assert np.allclose(a, 25, atol=1e-4) and np.allclose(b, -15, atol=1e-4)
    target = pc + np.array([20.0, -30.0, 0.0])
    icpt = np.stack([m["intercept_x"], m["intercept_y"], m["intercept_z"]], 1)
    assert np.allclose(icpt, target, atol=1e-3)
    assert np.allclose(pos + 400 * d, target, atol=1e-2)
    assert (m["n_detected"] > 0).all()
    with h5py.File(tmp_path / "output.h5") as f:
        saved = json.loads(f.attrs["config"])
    assert saved["sample_mode"] == "intercept"
    assert saved["target_xy"] == [20, -30] and saved["alpha_deg"] == 25


def test_cli_grid_event_count(tmp_path):
    cli_main(["batch-lappd", "--sample-mode", "intercept", "--alpha-grid", "-30", "30", "3",
              "--beta-grid", "0", "10", "2", "--events-per-point", "2",
              "--photons-per-cm", "5", "--seed", "1", "-o", str(tmp_path)])
    m = _truth(tmp_path / "output.h5")
    assert len(m) == 12
    a, b, _ = angles_from_direction(np.stack([m["dir_x"], m["dir_y"], m["dir_z"]], 1))
    assert np.allclose(np.unique(np.round(a, 4)), [-30, 0, 30])
    assert np.allclose(np.unique(np.round(b, 4)), [0, 10])


@pytest.mark.parametrize("argv, message", [
    (["--alpha", "10"], "need --sample-mode intercept"),
    (["--sample-mode", "intercept", "--intercept", "0", "0", "3.5"], "--target"),
    (["--sample-mode", "intercept", "--alpha-grid", "0", "10", "2.5"], "whole number"),
    (["--sample-mode", "intercept", "--back-distance", "5"], "inside the housing"),
])
def test_cli_rejects_bad_flags(tmp_path, capsys, argv, message):
    cli_main(["batch-lappd", *argv, "-o", str(tmp_path)])
    assert message in capsys.readouterr().out
    assert not (tmp_path / "output.h5").exists()


# ---------------------------------------------------------------------------
# Viewer uses the same definitions
# ---------------------------------------------------------------------------

def test_viewer_matches_batch(geometry):
    from litepath.viz_lappd_server import _build_housing_json, track_topology

    housing = _build_housing_json()
    view = track_topology("intercept", 30, -20, (0, 0, 500), (10, 5), 400, housing)
    config = LAPPDBatchConfig(sample_mode="intercept", target_xy=(10, 5),
                              alpha_deg=30, beta_deg=-20, back_distance_mm=400)
    state = sample_source_state(0, config, np.random.default_rng(0), geometry)
    assert np.allclose([view["x"], view["y"], view["z"]], state["pos"][:3], atol=1e-3)
    assert np.allclose([view["dir"][k] for k in "xyz"], state["dir"], atol=1e-6)
    assert np.allclose([view["intercept"][k] for k in "xyz"], state["intercept"], atol=1e-3)
    assert view["warning"] is None


@pytest.mark.parametrize("strip_coords", ["kernel", "rebuilt"])
def test_viewer_readout_strips_match_batch(geometry, strip_coords):
    """A beam at x = +40 mm lights the same strips in the viewer as in batch.

    The kernel (and so all batch output) has local_v = -x, putting strip 0
    at +x; x = +40 mm is perp position 55.75 mm, i.e. strip 8.  The viewer
    once rebuilt local_v as +x and mirrored the strips.
    """
    import litepath.viz_lappd_server as viz
    from litepath.lappd_response import process_hit_dicts

    viz._geometry = geometry
    housing = viz._build_housing_json()
    res = viz._trace_spot_on_lappd((40.0, -45.0, 300.0), (0.0, 0.0, -1.0), 400, 0.2,
                                   housing, np.random.default_rng(1))
    hits = res["hits"]
    assert all("local_v" in h for h in hits if h["type"] == "photocathode")
    if strip_coords == "rebuilt":   # fallback path: no kernel coordinates
        hits = [{k: v for k, v in h.items() if k not in ("local_u", "local_v")}
                for h in hits]
    side0 = next(iter(process_hit_dicts(hits).values()))["side0"]
    assert int(side0.max(axis=1).argmax()) in (7, 8, 9)
