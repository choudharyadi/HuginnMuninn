#!/usr/bin/env python3
"""
extract_centerline_v2.py
=======================

Cleans an AutoDRIVE occupancy-grid map using its CLOSED-LOOP topology, extracts
the track centerline, and version-stores every output so nothing is overwritten.

Inputs (default: files next to this script; override on the command line):
    track_map.npy      2D float array:  >0 occupied(wall), <0 free(drivable), ==0 unknown
    track_map_meta.npz "origin" (world x,y of cell (0,0)) + "resolution" (m/cell)

Usage:
    python3 extract_centerline_v2.py
    python3 extract_centerline_v2.py path/to/track_map.npy path/to/track_map_meta.npz

Every run writes a NEW folder:
    maps/run_YYYYMMDD_HHMMSS/
        raw_map.png          raw binarized map (for comparison)
        cleaned_map.png      cleaned map (white=road, black=wall, gray=unknown)
        cleaned_map.npy      cleaned wall mask (uint8, 1=wall, 0=not wall)
        centerline.png       cleaned map + centerline overlay (world coords)
        comparison.png       side-by-side before/after
        reftrack.csv         x_m,y_m,w_tr_right_m,w_tr_left_m  (raceline-optim ready)

    maps/history.json        running log of every run (never overwritten)

Requires: numpy, scipy, scikit-image, matplotlib, pillow
"""

import sys
import json
import datetime
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from scipy.interpolate import splprep, splev
from skimage import morphology
from skimage.morphology import skeletonize
import matplotlib
matplotlib.use("Agg")  # no GUI window (macOS-safe, no cv2.imshow anywhere)
import matplotlib.pyplot as plt
from PIL import Image

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
MAP_PATH   = Path(sys.argv[1]) if len(sys.argv) > 1 else SCRIPT_DIR / "track_map.npy"
META_PATH  = Path(sys.argv[2]) if len(sys.argv) > 2 else SCRIPT_DIR / "track_map_meta.npz"

# Outputs live NEXT TO the input map (maps/ + maps/history.json), so each
# track/map keeps its own version history and re-runs never collide.
MAPS_DIR = MAP_PATH.resolve().parent / "maps"
HISTORY  = MAPS_DIR / "history.json"

# ---------------------------------------------------------------------------
# Tuning knobs
# ---------------------------------------------------------------------------
ROAD_CLOSE     = 2       # px: disk radius to close small gaps/holes in the road
HOLE_AREA      = 1500    # px^2: fill enclosed noise holes smaller than this
                          # (keep the big infield hole so the track stays a ring)
PRUNE_ITERS    = 12      # how many dead-end "spurs" to trim off the skeleton
CLOSED_DIST_PX = 8.0     # px: path ends closer than this => closed loop
SMOOTH_M       = 1.0     # spline smoothing [m^2]; larger = fewer wiggles
N_RESAMPLE     = 500     # number of evenly-spaced centerline points to output

CAR_WIDTH_M    = 0.30    # min corridor width the car can physically drive (m).
                          # Opening removes free space narrower than this so the
                          # centerline can never pass through an impassable gap.


# ===========================================================================
# 1. CLEANUP
# ===========================================================================

def white_neighbor_count(mask):
    """Number of 4-connected True neighbors for every pixel (0..4)."""
    k = np.array([[0, 1, 0],
                  [1, 0, 1],
                  [0, 1, 0]], dtype=np.uint8)
    return ndi.convolve(mask.astype(np.uint8), k, mode="constant", cval=0)


def count_components(mask):
    """Number of connected components (8-connectivity) in a boolean mask."""
    return int(ndi.label(mask)[1])


def count_holes(road):
    """Number of background regions fully enclosed by the road (8-connectivity)."""
    holes = ndi.binary_fill_holes(road) & ~road
    return int(ndi.label(holes)[1])


def clean_map(log_odds, res=0.03):
    """Return (wall, road, open_radius) from the raw log-odds grid.

    open_radius is the opening disk radius in cells derived from CAR_WIDTH_M.
    """
    # --- 1. Binarize -----------------------------------------------------
    occ  = log_odds > 0.0   # walls / obstacles
    free = log_odds < 0.0   # observed drivable space

    # --- 2. Wall rule: a real wall touches free space on exactly ONE side.
    # Count each black pixel's white(4-connected) neighbors and keep 1-2:
    #   0 white neighbors -> outside the track (noise in unknown)   -> DELETE
    #   3-4 white neighbors -> speck/island surrounded by road      -> DELETE
    #   1-2 white neighbors -> boundary between road and the rest   -> KEEP
    nbr  = white_neighbor_count(free)
    wall = occ & (nbr >= 1) & (nbr <= 2)

    # --- 3. Road = largest drivable component (drops stray islands) -------
    labels, n = ndi.label(free)
    if n == 0:
        return wall, np.zeros_like(free, dtype=bool), 0
    sizes = ndi.sum(free, labels, range(1, n + 1))
    road = labels == (1 + int(np.argmax(sizes)))

    # Close small gaps in the road, then fill small enclosed holes.
    # remove_small_holes() keeps the big infield hole => road stays a ring.
    road = morphology.binary_closing(road, morphology.disk(ROAD_CLOSE))
    road = morphology.remove_small_holes(road, area_threshold=HOLE_AREA)

    # --- 4b. ENFORCE DRIVABILITY -----------------------------------------
    # Opening with a disk sized to the car's width erodes away free space
    # narrower than CAR_WIDTH_M (thin slivers, pinch points), then dilates
    # the surviving corridor back to its original size. Anything the car
    # cannot fit through is therefore removed from the drivable region.
    open_radius = max(0, int(round(CAR_WIDTH_M / (2.0 * res))))
    if open_radius > 0:
        road = morphology.binary_opening(road, morphology.disk(open_radius))

        # Opening can split the corridor into pieces -> keep only the largest.
        labels, n = ndi.label(road)
        if n > 1:
            sizes = ndi.sum(road, labels, range(1, n + 1))
            road = labels == (1 + int(np.argmax(sizes)))

    # --- 4. Enforce "exactly one hole": keep only the LARGEST enclosed hole
    # (the infield) and fill any leftover noise holes.
    holes = ndi.binary_fill_holes(road) & ~road
    hlab, hn = ndi.label(holes)
    if hn > 1:
        hsizes  = ndi.sum(holes, hlab, range(1, hn + 1))
        biggest = 1 + int(np.argmax(hsizes))
        road = road | (holes & ~(hlab == biggest))

    # --- 5. Drop walls that no longer border the kept road (stray islands).
    wall = wall & (white_neighbor_count(road) >= 1)

    return wall, road, open_radius


# ===========================================================================
# 2. CENTERLINE: skeletonize -> prune -> order
# ===========================================================================

def _neighbor_count(mask):
    """8-connected neighbor count for every pixel of a boolean mask."""
    k = np.ones((3, 3), dtype=np.uint8)
    k[1, 1] = 0
    return ndi.convolve(mask.astype(np.uint8), k, mode="constant", cval=0)


def prune_spurs(skel, iters=PRUNE_ITERS):
    """Delete dead-end pixels up to `iters` times (safe for OPEN paths)."""
    out = skel.copy()
    for _ in range(iters):
        ends = out & (_neighbor_count(out) == 1)
        if not ends.any():
            break
        out[ends] = False
    return out


def prune_to_loop(skel, cap=300):
    """Delete dead-end pixels until NONE remain.

    For a closed ring this removes every spur and leaves the pure cycle(s).
    For an open path it removes everything, so the caller falls back to
    prune_spurs() when this returns an empty mask.
    """
    out = skel.copy()
    for _ in range(cap):
        ends = out & (_neighbor_count(out) == 1)
        if not ends.any():
            break
        out[ends] = False
    return out


def neighbors8(p):
    r, c = int(p[0]), int(p[1])
    return [(r + dr, c + dc)
            for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if not (dr == 0 and dc == 0)]


def order_skeleton(coords):
    """Order skeleton pixels into one continuous path.

    Walk along 8-connected neighbors (DFS), preferring to continue straight
    through junctions. If a gap or a second component appears, jump to the
    nearest remaining pixel.
    """
    coords = np.asarray(coords)
    if len(coords) == 0:
        return coords

    remaining = {tuple(p) for p in coords}

    # Start at an endpoint if one exists (open path), else anywhere (loop).
    start = tuple(coords[0])
    for p in remaining:
        if sum(1 for q in neighbors8(p) if q in remaining) == 1:
            start = p
            break

    ordered = [start]
    remaining.discard(start)
    cur, prev = start, None

    while remaining:
        cands = [q for q in neighbors8(cur) if q in remaining]
        if cands:
            if prev is None:
                nxt = cands[0]
            else:
                dr, dc = cur[0] - prev[0], cur[1] - prev[1]
                # maximize alignment with the last step => go straight
                nxt = max(cands, key=lambda q: dr * (q[0] - cur[0])
                                               + dc * (q[1] - cur[1]))
        else:
            nxt = min(remaining,
                      key=lambda q: (q[0] - cur[0]) ** 2 + (q[1] - cur[1]) ** 2)
        ordered.append(nxt)
        remaining.discard(nxt)
        prev, cur = cur, nxt

    return np.array(ordered)


# ===========================================================================
# 3. World coords + smoothing + resampling
# ===========================================================================

def smooth_resample(x, y, closed, n=N_RESAMPLE):
    """Fit a spline to (x, y) [m] and resample n points evenly by arc length."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4:
        return x, y

    tck, _ = splprep([x, y], s=SMOOTH_M, per=closed)
    u = np.linspace(0.0, 1.0, max(2000, 4 * n))
    xd, yd = splev(u, tck)

    s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(xd), np.diff(yd)))))
    s_tgt = np.linspace(0.0, s[-1], n, endpoint=not closed)
    return np.interp(s_tgt, s, xd), np.interp(s_tgt, s, yd)


# ===========================================================================
# 4. Rendering + versioned saving
# ===========================================================================

def render_raw(log_odds):
    """RGB view of the raw grid: black=occupied, white=free, gray=unknown."""
    rgb = np.full(log_odds.shape + (3,), 127, dtype=np.uint8)
    rgb[log_odds > 0] = 0
    rgb[log_odds < 0] = 255
    return rgb


def render_clean(road, wall):
    """RGB view of the cleaned map: white=road, black=wall, gray=unknown."""
    rgb = np.full(road.shape + (3,), 127, dtype=np.uint8)
    rgb[road] = 255
    rgb[wall & ~road] = 0
    return rgb


def append_history(entry):
    """Append one run's record to maps/history.json (creating it if needed)."""
    if HISTORY.exists():
        try:
            hist = json.loads(HISTORY.read_text())
        except Exception:
            hist = []
    else:
        hist = []
    if not isinstance(hist, list):
        hist = []
    hist.append(entry)
    HISTORY.write_text(json.dumps(hist, indent=2))


# ===========================================================================
# Main
# ===========================================================================

def main():
    log_odds = np.load(MAP_PATH)
    meta = np.load(META_PATH, allow_pickle=True)
    origin = np.asarray(meta["origin"], dtype=float)
    res = float(meta["resolution"])
    H, W = log_odds.shape

    raw_occ  = int((log_odds > 0).sum())
    raw_free = int((log_odds < 0).sum())
    raw_unk  = int((log_odds == 0).sum())

    print("=" * 72)
    print("extract_centerline_v2.py")
    print(f"input  : {MAP_PATH}  ({W}x{H} cells, res {res:.3f} m/cell)")
    print(f"meta   : origin = {np.round(origin, 3)} m")
    print(f"raw    : occupied {raw_occ}, free {raw_free}, unknown {raw_unk} px")

    # ---- cleanup ---------------------------------------------------------
    wall, road, open_radius = clean_map(log_odds, res)

    n_holes = count_holes(road)
    n_road  = count_components(road)
    n_wall  = count_components(wall)
    print(f"cleaned: road {int(road.sum())} px ({n_road} component), "
          f"wall {int(wall.sum())} px ({n_wall} component), holes {n_holes}")
    print(f"drivable: car width {CAR_WIDTH_M} m -> opening disk radius "
          f"{open_radius} cells")

    # ---- topology check (the ring validation) ---------------------------
    if n_holes == 1:
        print("topology: OK - road is a single closed ring (one infield hole)")
    elif n_holes == 0:
        print("topology: WARNING - no enclosed hole (track is open or leaked to border)")
    else:
        print(f"topology: WARNING - {n_holes} enclosed holes (expected 1); "
              f"kept only the largest")

    if road.sum() == 0:
        print("ERROR: no drivable region after cleanup - aborting.")
        return

    # ---- centerline ------------------------------------------------------
    skel = skeletonize(road)

    # Prefer the pure cycle: prune spurs to completion. If nothing survives
    # (an open track), fall back to a mild prune and treat it as an open path.
    loop = prune_to_loop(skel)
    if loop.sum() >= 3:
        skel = loop
    else:
        skel = prune_spurs(skel, PRUNE_ITERS)

    rows, cols = np.nonzero(skel)
    order = order_skeleton(np.column_stack((rows, cols)))
    if len(order) < 3:
        print("ERROR: centerline too short - aborting.")
        return

    closed = bool(np.hypot(*(order[0] - order[-1])) <= CLOSED_DIST_PX)
    print(f"skeleton: {len(order)} px, closed loop = {closed}")

    # Sanity-check the ordering: big jumps mean the skeleton has pinch points
    # (the road narrows to ~1 cell), so the path had to jump across branches.
    steps = np.hypot(np.diff(order[:, 0]), np.diff(order[:, 1]))
    n_jumps = int((steps > 3).sum())
    if n_jumps:
        print(f"warning : {n_jumps} large jumps while ordering the skeleton - "
              f"the road pinches somewhere (map data issue, not a script bug); "
              f"re-drive one clean lap for a clean centerline")

    xw = origin[0] + (order[:, 1] + 0.5) * res   # col -> world x
    yw = origin[1] + (order[:, 0] + 0.5) * res   # row -> world y
    xr, yr = smooth_resample(xw, yw, closed, N_RESAMPLE)
    length = float(np.sum(np.hypot(np.diff(xr), np.diff(yr))))

    # symmetric track half-width from the distance transform
    dist_px = ndi.distance_transform_edt(road)
    row_f = (yr - origin[1]) / res - 0.5
    col_f = (xr - origin[0]) / res - 0.5
    w_px = ndi.map_coordinates(dist_px, [row_f, col_f], order=1, mode="nearest")
    w_m = np.maximum(w_px * res, res)

    print(f"centerline: {len(xr)} pts, length {length:.2f} m, "
          f"half-width {w_m.min():.2f}..{w_m.max():.2f} m")
    if w_m.min() <= res:
        print("warning : min half-width is ~1 cell - the ring pinches shut "
              "somewhere, so the centerline is unreliable there")

    # ---- versioned output folder ----------------------------------------
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = MAPS_DIR / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_rgb   = render_raw(log_odds)
    clean_rgb = render_clean(road, wall)

    Image.fromarray(np.flipud(raw_rgb)).save(run_dir / "raw_map.png")
    Image.fromarray(np.flipud(clean_rgb)).save(run_dir / "cleaned_map.png")
    np.save(run_dir / "cleaned_map.npy", wall.astype(np.uint8))

    # reftrack.csv ("#"-prefixed header so np.loadtxt(comments='#') skips it)
    with open(run_dir / "reftrack.csv", "w") as f:
        f.write("# x_m,y_m,w_tr_right_m,w_tr_left_m\n")
        for row in np.column_stack((xr, yr, w_m, w_m)):
            f.write("%.4f,%.4f,%.4f,%.4f\n" % tuple(row))

    # centerline overlay (world coordinates)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(clean_rgb, origin="lower",
              extent=[origin[0], origin[0] + W * res,
                      origin[1], origin[1] + H * res])
    ax.plot(xr, yr, "-r", lw=1.4, label="centerline")
    ax.set_aspect("equal")
    ax.set_title("Cleaned map + centerline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "centerline.png", dpi=150)
    plt.close(fig)

    # before/after comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, img, t in zip(axes, [raw_rgb, clean_rgb], ["raw", "cleaned"]):
        ax.imshow(np.flipud(img))
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(run_dir / "comparison.png", dpi=150)
    plt.close(fig)

    # ---- history log -----------------------------------------------------
    entry = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "run_dir": run_dir.name,
        "inputs": {"map": str(MAP_PATH), "meta": str(META_PATH)},
        "files": {
            "raw_map":        str(run_dir / "raw_map.png"),
            "cleaned_map_png": str(run_dir / "cleaned_map.png"),
            "cleaned_map_npy": str(run_dir / "cleaned_map.npy"),
            "centerline_png":  str(run_dir / "centerline.png"),
            "comparison_png":  str(run_dir / "comparison.png"),
            "reftrack_csv":    str(run_dir / "reftrack.csv"),
        },
        "stats": {
            "size_cells": [int(H), int(W)],
            "resolution_m": res,
            "origin_m": origin.tolist(),
            "raw": {"occupied": raw_occ, "free": raw_free, "unknown": raw_unk},
            "cleaned": {
                "road_px": int(road.sum()),
                "wall_px": int(wall.sum()),
                "road_components": n_road,
                "holes": n_holes,
                "car_width_m": CAR_WIDTH_M,
                "opening_radius_cells": open_radius,
            },
            "centerline": {
                "closed": closed,
                "points": int(len(xr)),
                "length_m": round(length, 3),
                "half_width_min_m": round(float(w_m.min()), 3),
                "half_width_max_m": round(float(w_m.max()), 3),
                "ordering_jumps": n_jumps,
            },
        },
    }
    append_history(entry)

    print("saved  :")
    for f in sorted(run_dir.iterdir()):
        print(f"         {f.name}")
    print(f"history: {HISTORY}")


if __name__ == "__main__":
    main()
