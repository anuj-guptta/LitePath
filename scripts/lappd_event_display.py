#!/usr/bin/env python3
"""Click through standalone-LAPPD events from ``litepath batch-lappd`` output.

Panels (per event):

  Photocathode hits  – photon hits on the photocathode, coloured by arrival
                       time, in mm from the photocathode centre (the same
                       coordinates as ``--target``).  Strips run along y;
                       the shaded bands are the 28 strips.  The muon track's
                       shadow on the photocathode plane is drawn dashed, with
                       the point where it crosses the plane marked.
  Arrival times      – histogram of photon arrival times (ns)
  Truth              – event truth: alpha/beta/theta_inc, intercept, start,
                       photons generated / detected
  Side 0 / Side 1    – digitised waveforms, strip × time (needs a run with
                       --lappd-response).  Side 0 is the -y end of the
                       strips, side 1 the +y end.  Drawn like the viz-lappd
                       zoom panel: 8 ns around the peak time bin (summed over
                       strips and both ends, highlighted), blue→red→yellow
                       from 0 to the largest voltage on either end.
  Per strip          – peak amplitude per strip on each side, and photon
                       hits per strip

Coordinates: housing frame, relative to the photocathode centre.  The stored
hit columns are local_u = y (along strips) and local_v = -x (across strips).
Strips are labelled 1-28 as in viz-lappd; strip 1 (array index 0) is at +x.  alpha = atan(dx/|dz|) (x-z), beta = atan(dy/|dz|) (y-z),
as in ``batch-lappd --sample-mode intercept`` and ``viz-lappd``.

Controls: Prev/Next buttons or left/right arrow keys; type an event ID in the
box and press Enter to jump; Home/End for the first/last event.

Usage:
    python scripts/lappd_event_display.py results_icpt/
    python scripts/lappd_event_display.py results_icpt/output.h5 --event 5
    python scripts/lappd_event_display.py results_icpt/ --save pngs/   # no window
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from litepath.io_h5 import BatchReader
from litepath.lappd_response import (
    LAPPDGeometry, NUM_STRIPS, STRIP_LENGTH_MM, STRIP_SPACING_MM, STRIP_WIDTH_MM,
)
from litepath.sources.lappd_topology import angles_from_direction

TIME_BIN_NS = 0.1   # lappd_readouts time-bin width (see docs/BATCH_OUTPUT.md)
ZOOM_HALF_BINS = 40  # viz-lappd zoom: peak bin ± 40 bins (8 ns)


def _viz_heat_cmap():
    """viz-lappd's readout colour scale: blue (0) → red (½) → yellow (max)."""
    from matplotlib.colors import ListedColormap
    f = np.linspace(0.0, 1.0, 256)
    rgb = np.stack([np.minimum(1, 2 * f), np.clip(2 * f - 1, 0, 1),
                    np.maximum(0, 1 - 2 * f)], axis=1)
    return ListedColormap(rgb, name="viz_lappd_heat")
DET_SYS_PMT = 0


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class LAPPDFile:
    """One batch-lappd output file: geometry constants and per-event data."""

    def __init__(self, path: Path):
        self.path = path
        self.reader = BatchReader(path)
        summary = self.reader.summary()
        self.mode = summary.get("detector_mode")
        cfg = summary.get("config") or {}
        self.config = json.loads(cfg) if isinstance(cfg, str) else cfg
        self.event_ids = list(self.reader.event_ids())
        if not self.event_ids:
            raise SystemExit(f"No events in {path}")

        elements = self.reader.load_table("geometry_elements")
        lappds = elements[elements["system_code"] != DET_SYS_PMT] if len(elements) else elements
        if len(lappds):
            row = lappds.iloc[0]
            self.pc_centre = np.array([row["x"], row["y"], row["z"]], dtype=float)
            self.pc_half = float(row["size_mm"])
        else:   # older files: standalone module defaults
            self.pc_centre = np.array([0.0, -45.0, 3.5])
            self.pc_half = 95.75
        if len(lappds) > 1:
            print(f"Note: {len(lappds)} LAPPDs in the file; showing the first "
                  "(this display is for batch-lappd output)")

        # Strip centres in PC-relative x (strip 0 at +x; see module docstring)
        perp = LAPPDGeometry().strip_centers
        self.strip_x = -(np.asarray(perp, dtype=float) - self.pc_half)

    def event(self, event_id: int) -> dict:
        ev = self.reader.load_event(event_id)
        hits = ev.hits
        if len(hits):
            hits = hits[hits["detector_system"] != DET_SYS_PMT]
        t = ev.truth
        pos = np.array([t["pos_x"], t["pos_y"], t["pos_z"]], dtype=float)
        d = np.array([t["dir_x"], t["dir_y"], t["dir_z"]], dtype=float)
        alpha, beta, theta_inc = angles_from_direction(d)

        # Where the track crosses the photocathode plane (if it does)
        crossing = None
        if d[2] < 0 and pos[2] > self.pc_centre[2]:
            s = (self.pc_centre[2] - pos[2]) / d[2]
            crossing = pos + s * d
        intercept = t.get("intercept")
        if intercept is not None and np.all(np.isfinite(intercept)):
            intercept = np.asarray(intercept, dtype=float)
        else:
            intercept = None

        readout = None
        if ev.lappd_readouts:
            readout = next(iter(ev.lappd_readouts.values()))   # (28, 256, 2)

        return {
            "id": event_id, "truth": t, "pos": pos, "dir": d,
            "alpha": alpha, "beta": beta, "theta_inc": theta_inc,
            "crossing": crossing, "intercept": intercept,
            "x": -hits["local_v"].to_numpy(float) if len(hits) else np.zeros(0),
            "y": hits["local_u"].to_numpy(float) if len(hits) else np.zeros(0),
            "t": hits["arrival_time"].to_numpy(float) if len(hits) else np.zeros(0),
            "readout": readout,
        }


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

class LAPPDDisplay:
    def __init__(self, data: LAPPDFile, start_event: int | None = None):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.data = data
        self.index = 0
        if start_event is not None:
            if start_event not in data.event_ids:
                raise SystemExit(f"Event {start_event} not in file "
                                 f"(IDs {data.event_ids[0]}..{data.event_ids[-1]})")
            self.index = data.event_ids.index(start_event)

        self.fig = plt.figure(figsize=(16, 9.5))
        gs = self.fig.add_gridspec(2, 3, left=0.05, right=0.97, top=0.93, bottom=0.10,
                                   wspace=0.32, hspace=0.32,
                                   width_ratios=[1.15, 1, 1])
        self.ax_map = self.fig.add_subplot(gs[0, 0])
        self.ax_time = self.fig.add_subplot(gs[0, 1])
        self.ax_truth = self.fig.add_subplot(gs[0, 2])
        self.ax_s0 = self.fig.add_subplot(gs[1, 0])
        self.ax_s1 = self.fig.add_subplot(gs[1, 1])
        self.ax_strip = self.fig.add_subplot(gs[1, 2])
        self._colorbars = []

    # -- drawing -----------------------------------------------------------

    def draw(self):
        for cb in self._colorbars:
            cb.remove()
        self._colorbars = []
        for ax in (self.ax_map, self.ax_time, self.ax_truth,
                   self.ax_s0, self.ax_s1, self.ax_strip):
            ax.clear()

        ev = self.data.event(self.data.event_ids[self.index])
        self._draw_map(ev)
        self._draw_times(ev)
        self._draw_truth(ev)
        self._draw_readout(ev)
        self.fig.suptitle(
            f"{self.data.path}   —   event {ev['id']}   "
            f"({self.index + 1} of {len(self.data.event_ids)})", fontsize=12)
        self.fig.canvas.draw_idle()

    def _draw_map(self, ev):
        ax, d = self.ax_map, self.data
        h = d.pc_half
        half_w = STRIP_WIDTH_MM / 2
        for xc in d.strip_x:
            ax.axvspan(xc - half_w, xc + half_w, color="0.85", lw=0, zorder=0)
        ax.add_patch(self.plt.Rectangle((-h, -h), 2 * h, 2 * h, fill=False,
                                        ec="k", lw=1.2, zorder=1))
        ax.axhline(-STRIP_LENGTH_MM / 2, color="0.6", lw=0.6, ls=":")
        ax.axhline(STRIP_LENGTH_MM / 2, color="0.6", lw=0.6, ls=":")

        if len(ev["t"]):
            sc = ax.scatter(ev["x"], ev["y"], c=ev["t"], s=6, cmap="viridis",
                            zorder=3, linewidths=0)
            self._colorbars.append(self.fig.colorbar(sc, ax=ax, fraction=0.046,
                                                     pad=0.02, label="arrival time (ns)"))

        c = d.pc_centre
        if ev["crossing"] is not None:
            start = ev["pos"] - c
            cross = ev["crossing"] - c
            ax.plot([start[0], cross[0]], [start[1], cross[1]], ls="--", lw=1.4,
                    color="tab:red", zorder=4, label="track shadow on PC plane")
            ax.plot(*cross[:2], marker="x", color="tab:red", ms=11, mew=2.5,
                    zorder=5, label="track crosses PC plane")
        if ev["intercept"] is not None:
            tgt = ev["intercept"] - c
            ax.plot(*tgt[:2], marker="o", mfc="none", mec="tab:orange", ms=14,
                    mew=1.8, zorder=5, label="intercept (truth)")

        lim = 1.25 * h
        ax.set_xlim(-lim, lim)   # seen from the front (+z), as in viz-lappd
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("x from PC centre (mm)    (strip 28 at left, strip 1 at right)")
        ax.set_ylabel("y from PC centre (mm), along strips")
        ax.set_title(f"Photocathode hits: {len(ev['t'])}")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right", fontsize=7, framealpha=0.8)

    def _draw_times(self, ev):
        ax = self.ax_time
        if len(ev["t"]):
            t = ev["t"]
            lo, hi = np.floor(t.min() * 10) / 10, np.ceil(t.max() * 10) / 10
            bins = np.arange(lo, max(hi, lo + 0.1) + 0.05, 0.05)
            ax.hist(t, bins=bins, color="tab:blue", alpha=0.8)
            ax.axvline(np.median(t), color="k", lw=0.8, ls="--",
                       label=f"median {np.median(t):.2f} ns")
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "no hits", ha="center", va="center",
                    transform=ax.transAxes)
        ax.set_xlabel("arrival time (ns)")
        ax.set_ylabel("photons / 50 ps")
        ax.set_title("Arrival times")

    def _draw_truth(self, ev):
        ax, t, c = self.ax_truth, ev["truth"], self.data.pc_centre
        ax.axis("off")

        def fmt(v):
            return "—" if v is None or not np.isfinite(v) else f"{v:.1f}"

        source = {0: "muon (Cherenkov)", 1: "burst", 2: "spot beam"}.get(
            int(t.get("source_type", 0)), str(t.get("source_type")))
        rel_start = ev["pos"] - c
        lines = [
            f"source       {source}",
            f"sample mode  {self.data.config.get('sample_mode', '?')}",
            "",
            f"alpha (x-z)  {fmt(ev['alpha'])}°",
            f"beta  (y-z)  {fmt(ev['beta'])}°",
            f"theta_inc    {fmt(ev['theta_inc'])}°  (off normal)",
            "",
            "from PC centre (mm):",
            f"  start      ({rel_start[0]:.1f}, {rel_start[1]:.1f}, {rel_start[2]:.1f})",
        ]
        if ev["intercept"] is not None:
            r = ev["intercept"] - c
            lines.append(f"  intercept  ({r[0]:.1f}, {r[1]:.1f})")
        if ev["crossing"] is not None:
            r = ev["crossing"] - c
            lines.append(f"  crosses PC ({r[0]:.1f}, {r[1]:.1f})")
            lines.append(f"  distance   {np.linalg.norm(ev['crossing'] - ev['pos']):.1f}"
                         " (start → PC, along track)")
        lines += [
            "",
            f"light track  {t.get('light_track_length_mm', t.get('track_length_mm', np.nan)):.1f} mm",
            f"generated    {int(t.get('n_generated', 0))}",
            f"detected     {int(t.get('n_detected', 0))}",
        ]
        if ev["readout"] is None:
            lines += ["", "no LAPPD readout in this file", "(run with --lappd-response)"]
        ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace",
                fontsize=9.5, transform=ax.transAxes)
        ax.set_title("Truth", loc="left")

    def _draw_readout(self, ev):
        r = ev["readout"]
        if r is None:
            for ax in (self.ax_s0, self.ax_s1):
                ax.text(0.5, 0.5, "no lappd_readouts\n(run with --lappd-response)",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
            self._draw_strip_hits(ev, None)
            return

        # Same scale as the viz-lappd zoom panel
        vmax = max(float(r.max()), 1e-6)
        peak = int(r.sum(axis=(0, 2)).argmax())
        n_bins = r.shape[1]
        z0, z1 = max(0, peak - ZOOM_HALF_BINS), min(n_bins, peak + ZOOM_HALF_BINS)
        cmap = _viz_heat_cmap()
        extent = (z0 * TIME_BIN_NS, z1 * TIME_BIN_NS, NUM_STRIPS + 0.5, 0.5)
        for side, ax, label in ((0, self.ax_s0, "Side 0 / End 0 (−y end)"),
                                (1, self.ax_s1, "Side 1 / End 1 (+y end)")):
            im = ax.imshow(r[:, z0:z1, side], aspect="auto", extent=extent,
                           cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
            ax.axvspan(peak * TIME_BIN_NS, (peak + 1) * TIME_BIN_NS,
                       color="yellow", alpha=0.25, lw=0)
            ax.set_xlabel("time (ns)")
            ax.set_ylabel("strip")
            ax.set_yticks([1, 5, 9, 13, 17, 21, 25])
            ax.set_title(f"{label}   peak {peak * TIME_BIN_NS:.1f} ns", fontsize=10)
            self._colorbars.append(self.fig.colorbar(im, ax=ax, fraction=0.046,
                                                     pad=0.02, label="V"))
        self._draw_strip_hits(ev, r)

    def _draw_strip_hits(self, ev, r):
        ax = self.ax_strip
        strips = np.arange(1, NUM_STRIPS + 1)   # labelled 1-28 as in viz-lappd
        pitch = STRIP_WIDTH_MM + STRIP_SPACING_MM
        if len(ev["x"]):
            perp = -ev["x"] + self.data.pc_half   # back to readout coordinates
            idx = np.clip(np.floor(perp / pitch).astype(int), 0, NUM_STRIPS - 1)
            counts = np.bincount(idx, minlength=NUM_STRIPS)
            ax.bar(strips, counts, color="0.75", label="photon hits")
        ax.set_xlabel("strip")
        ax.set_ylabel("photon hits")
        ax.set_xlim(0.4, NUM_STRIPS + 0.6)
        if r is not None:
            ax2 = ax.twinx()
            self._twin = ax2
            ax2.plot(strips, r[:, :, 0].max(axis=1), "o-", ms=3, color="tab:purple",
                     label="peak, side 0")
            ax2.plot(strips, r[:, :, 1].max(axis=1), "s-", ms=3, color="tab:green",
                     label="peak, side 1")
            ax2.set_ylabel("peak amplitude (V)")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax2.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
        elif ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
        ax.set_title("Per strip")

    # -- navigation --------------------------------------------------------

    def go(self, index: int):
        index = max(0, min(index, len(self.data.event_ids) - 1))
        if index != self.index or not hasattr(self, "_shown"):
            self.index = index
            if hasattr(self, "_twin"):
                self._twin.remove()
                del self._twin
            self.draw()
            self._shown = True
            if hasattr(self, "box"):
                self.box.set_val(str(self.data.event_ids[self.index]))

    def show(self):
        from matplotlib.widgets import Button, TextBox

        def on_key(event):
            if event.key in ("right", "n"):
                self.go(self.index + 1)
            elif event.key in ("left", "p"):
                self.go(self.index - 1)
            elif event.key == "home":
                self.go(0)
            elif event.key == "end":
                self.go(len(self.data.event_ids) - 1)

        def on_submit(text):
            try:
                eid = int(text)
            except ValueError:
                return
            if eid in self.data.event_ids:
                self.go(self.data.event_ids.index(eid))

        self.fig.canvas.mpl_connect("key_press_event", on_key)
        self.btn_prev = Button(self.fig.add_axes([0.36, 0.02, 0.08, 0.035]), "◀ Prev")
        self.btn_next = Button(self.fig.add_axes([0.56, 0.02, 0.08, 0.035]), "Next ▶")
        self.box = TextBox(self.fig.add_axes([0.48, 0.02, 0.05, 0.035]), "event ",
                           initial=str(self.data.event_ids[self.index]))
        self.btn_prev.on_clicked(lambda _: self.go(self.index - 1))
        self.btn_next.on_clicked(lambda _: self.go(self.index + 1))
        self.box.on_submit(on_submit)
        self.go(self.index)
        self.plt.show()

    def save_all(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, eid in enumerate(self.data.event_ids):
            self.go(i)
            path = out_dir / f"lappd_event_{eid:05d}.png"
            self.fig.savefig(path, dpi=110)
        print(f"Wrote {len(self.data.event_ids)} PNGs to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Click through batch-lappd events (hit map, times, readout)")
    parser.add_argument("output", type=Path, help="output.h5, or the directory holding it")
    parser.add_argument("--event", type=int, default=None, help="Event ID to start at")
    parser.add_argument("--save", type=Path, default=None, metavar="DIR",
                        help="Write one PNG per event to DIR instead of opening a window")
    args = parser.parse_args()

    path = args.output / "output.h5" if args.output.is_dir() else args.output
    if not path.exists():
        raise SystemExit(f"Not found: {path}")

    if args.save is not None:
        import matplotlib
        matplotlib.use("Agg")

    data = LAPPDFile(path)
    if data.mode not in (None, "lappd-standalone"):
        print(f"Note: detector_mode is {data.mode!r}; this display is for "
              "batch-lappd output (use scripts/event_display.py for the full detector)")
    display = LAPPDDisplay(data, args.event)
    if args.save is not None:
        display.save_all(args.save)
    else:
        display.show()


if __name__ == "__main__":
    main()
