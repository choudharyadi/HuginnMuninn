#!/usr/bin/env python3
"""
extract_centerline.py

Turns an AutoDRIVE occupancy-grid map (log-odds) into a track centerline.

Inputs  (run from the folder that contains these files):
    track_map.npy      2D float array:  >0 occupied,  <0 free,  ==0 unknown
    track_map_meta.npz contains "origin" (world x,y of cell (0,0)) and
                        "resolution" (meters per cell)

Outputs:
    track_cleaned.png     cleaned map image (white = drivable, black = wall, gray = unknown)
    track_cleaned.npy     cleaned wall mask (uint8, 1 = wall, 0 = not wall)
    track_centerline.png  cleaned map with the centerline drawn on top
    reftrack.csv          x_m,y_m,w_tr_right_m,w_tr_left_m  (ready for the raceline optimizer)

Run:
    python3 extract_centerline.py

Requires: numpy, scipy, scikit-image, matplotlib, pillow
"""

import numpy as np
import scipy.ndimage as ndi
from scipy.interpolate import splprep, splev
from skimage import morphology
from skimage.morphology import skeletonize
import matplotlib
matplotlib.use("Agg")  # no GUI window needed (macOS-safe)
import matplotlib.pyplot as plt
from PIL import Image

# ---------------------------------------------------------------------------
# Paths and tuning knobs (edit these if needed)
# ---------------------------------------------------------------------------
MAP_PATH  = "track_map.npy"
META_PATH = "track_map_meta.npz"

SPECKSIZE      = 50     # px: drop occupied blobs smaller than this (isolated noise)
WALL_CLOSE     = 2      # px: disk radius used to close small gaps in walls
ROAD_CLOSE     = 2      # px: disk radius used to close small gaps in the road
ROAD_HOLE_AREA = 400    # px: fill drivable holes smaller than this area
PRUNE_ITERS    = 8      # how many dead-end "spurs" to trim off the skeleton
CLOSED_DIST_PX = 8.0    # px: if path ends are closer than this, treat as a closed loop
SMOOTH_M       = 1.0    # spline smoothing (m^2); larger = smoother / fewer wiggles
N_RESAMPLE     = 500    # number of evenly-spaced centerline points to output

OUT_CLEAN_PNG  = "track_cleaned.png"
OUT_CLEAN_NPY  = "track_cleaned.npy"
OUT_CENTERLINE = "track_centerline.png"
OUT_REFTRACK   = "reftrack.csv"


# ---------------------------------------------------------------------------
# 1. CLEANUP
# ---------------------------------------------------------------------------
def clean_map(log_odds):
    """Return (occ_clean, road) boolean masks from the raw log-odds grid."""
    occ = log_odds > 0.0      # walls / obstacles
    free = log_odds < 0.0     # observed drivable space

    # (a) Remove isolated occupied specks: tiny blobs are sensor noise, not walls.
    occ = morphology.remove_small_objects(occ, min_size=SPECKSIZE)

    # (b) Close small gaps in walls (binary_closing fills holes; dilation thickens).
    occ = morphology.binary_closing(occ, morphology.disk(WALL_CLOSE))
    occ = morphology.binary_dilation(occ, morphology.disk(1))

    # (c) Clean the drivable region: close small gaps, then fill small holes so
    #     the road is solid (large holes such as the infield are left untouched).
    road = morphology.binary_closing(free, morphology.disk(ROAD_CLOSE))
    road = morphology.remove_small_holes(road, area_threshold=ROAD_HOLE_AREA)

    # (d) Never let the (now slightly thicker) walls be counted as road.
    road = road & ~occ

    # (e) Keep only the LARGEST connected drivable blob (the actual track) and
    #     drop small stray islands. This stops the centerline from jumping
    #     across the map to disconnected noise fragments.
    labels, n_labels = ndi.label(road)
    if n_labels > 1:
        sizes = ndi.sum(road, labels, range(1, n_labels + 1))
        road = labels == (1 + int(np.argmax(sizes)))

    return occ, road


# ---------------------------------------------------------------------------
# 2. CENTERLINE: skeletonize -> prune -> order
# ---------------------------------------------------------------------------
def _nbr_count(img):
    """Number of 8-connected neighbors for every pixel (as a same-size array)."""
    k = np.ones((3, 3), dtype=np.uint8)
    k[1, 1] = 0
    return ndi.convolve(img.astype(np.uint8), k, mode="constant", cval=0)


def prune_spurs(skel, iters=PRUNE_ITERS):
    """Repeatedly delete dead-end pixels to remove short branches (spurs)."""
    out = skel.copy()
    for _ in range(iters):
        ends = out & (_nbr_count(out) == 1)
        if not ends.any():
            break
        out[ends] = False
    return out


def _neighbors8(p):
    r, c = int(p[0]), int(p[1])
    return [(r + dr, c + dc)
            for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if not (dr == 0 and dc == 0)]


def order_skeleton(coords):
    """Order skeleton pixels into one continuous path.

    Walk along 8-connected neighbors (DFS). At a junction prefer the neighbor
    that continues the current direction; if there is a gap or a second
    component, fall back to the nearest remaining pixel.
    """
    coords = np.asarray(coords)
    if coords.shape[0] == 0:
        return coords

    remaining = {tuple(p) for p in coords}

    # Prefer to start at an endpoint (one neighbor) so we walk the whole path.
    start = tuple(coords[0])
    for p in remaining:
        if sum(1 for q in _neighbors8(p) if q in remaining) == 1:
            start = p
            break

    ordered = [start]
    remaining.discard(start)
    current = start
    prev = None

    while remaining:
        cands = [q for q in _neighbors8(current) if q in remaining]
        if cands:
            if prev is None:
                nxt = cands[0]
            else:
                dr = current[0] - prev[0]
                dc = current[1] - prev[1]
                # continue straight: maximize alignment with the last step
                nxt = max(cands, key=lambda q: dr * (q[0] - current[0])
                                                + dc * (q[1] - current[1]))
        else:
            # gap between segments: jump to the nearest unvisited pixel
            nxt = min(remaining, key=lambda q: (q[0] - current[0]) ** 2
                                              + (q[1] - current[1]) ** 2)
        ordered.append(nxt)
        remaining.discard(nxt)
        prev, current = current, nxt

    return np.array(ordered)


# ---------------------------------------------------------------------------
# 3. Coordinate conversion, smoothing, resampling
# ---------------------------------------------------------------------------
def pix_to_world(rows, cols, origin, res):
    """Pixel (row, col) -> world (x, y) using the cell CENTER."""
    x = origin[0] + (cols + 0.5) * res
    y = origin[1] + (rows + 0.5) * res
    return x, y


def smooth_resample(x, y, closed, n=N_RESAMPLE):
    """Fit a spline to (x, y) [m] and resample n points evenly by arc length."""
    if closed:
        x = np.append(x, x[0])
        y = np.append(y, y[0])

    if len(x) < 4:  # not enough points for a spline; return as-is
        return x, y

    tck, _ = splprep([x, y], s=SMOOTH_M, per=closed)

    # dense evaluation, then re-parameterize by arc length for even spacing
    u_dense = np.linspace(0.0, 1.0, 4000)
    xd, yd = splev(u_dense, tck)
    s = np.concatenate(([0.0], np.cumsum(np.sqrt(np.diff(xd) ** 2 + np.diff(yd) ** 2))))

    if closed:
        s_tgt = np.linspace(0.0, s[-1], n, endpoint=False)   # n pts around the loop
    else:
        s_tgt = np.linspace(0.0, s[-1], n, endpoint=True)    # include both ends

    xr = np.interp(s_tgt, s, xd)
    yr = np.interp(s_tgt, s, yd)
    return xr, yr


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    # Load
    log_odds = np.load(MAP_PATH)
    meta = np.load(META_PATH, allow_pickle=True)
    origin = np.asarray(meta["origin"], dtype=float)
    res = float(meta["resolution"])
    H, W = log_odds.shape

    occ_raw = log_odds > 0.0
    free_raw = log_odds < 0.0
    print(f"map: {W}x{H} cells, res {res:.3f} m/cell, origin {np.round(origin, 3)}")
    print(f"BEFORE cleanup: occupied {int(occ_raw.sum())} px, "
          f"free {int(free_raw.sum())} px, unknown {int((log_odds == 0).sum())} px")

    # 1. Cleanup
    occ, road = clean_map(log_odds)
    n_road = ndi.label(road)[1]
    print(f"AFTER  cleanup: walls {int(occ.sum())} px, drivable {int(road.sum())} px "
          f"({n_road} connected component{'s' if n_road != 1 else ''})")

    if road.sum() == 0:
        print("ERROR: no drivable region found after cleanup - aborting.")
        return

    # 2. Skeletonize + order
    skel = skeletonize(road)
    skel = prune_spurs(skel, PRUNE_ITERS)
    rows, cols = np.nonzero(skel)
    order = order_skeleton(np.column_stack((rows, cols)))

    if len(order) < 3:
        print("ERROR: centerline too short - aborting.")
        return

    closed = bool(np.hypot(*(order[0] - order[-1])) <= CLOSED_DIST_PX)
    print(f"centerline: {len(order)} px, loop = {'yes' if closed else 'no'}")

    # 3. World coords + smooth + resample
    x_world, y_world = pix_to_world(order[:, 0], order[:, 1], origin, res)
    xr, yr = smooth_resample(x_world, y_world, closed, N_RESAMPLE)

    # 4. Track half-width from the distance transform (symmetric left/right)
    dist_px = ndi.distance_transform_edt(road)          # distance to nearest non-road
    row_f = (yr - origin[1]) / res - 0.5                # world -> float pixel coords
    col_f = (xr - origin[0]) / res - 0.5
    w_px = ndi.map_coordinates(dist_px, [row_f, col_f], order=1, mode="nearest")
    w_m = np.maximum(w_px * res, 0.05)                  # clamp tiny widths

    length = float(np.sum(np.sqrt(np.diff(xr) ** 2 + np.diff(yr) ** 2)))
    print(f"raceline: {len(xr)} pts, length {length:.2f} m, "
          f"half-width {w_m.min():.2f}..{w_m.max():.2f} m")

    # 5. Save outputs
    # cleaned map image: white=road, black=wall, gray=unknown (flipped so +y is up)
    rgb = np.full((H, W, 3), 127, dtype=np.uint8)
    rgb[road] = 255
    rgb[occ] = 0
    Image.fromarray(np.flipud(rgb)).save(OUT_CLEAN_PNG)
    np.save(OUT_CLEAN_NPY, occ.astype(np.uint8))

    # reftrack.csv (the '# ' header keeps np.loadtxt(comments='#') happy)
    with open(OUT_REFTRACK, "w") as f:
        f.write("# x_m,y_m,w_tr_right_m,w_tr_left_m\n")
        for row in np.column_stack((xr, yr, w_m, w_m)):
            f.write("%.4f,%.4f,%.4f,%.4f\n" % tuple(row))

    # overlay visualization (world coordinates)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(rgb, origin="lower",
              extent=[origin[0], origin[0] + W * res, origin[1], origin[1] + H * res])
    ax.plot(xr, yr, "-r", linewidth=1.5, label="centerline")
    ax.set_aspect("equal")
    ax.set_title("Cleaned map + centerline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_CENTERLINE, dpi=150)
    plt.close(fig)

    print(f"saved: {OUT_CLEAN_PNG}, {OUT_CLEAN_NPY}, {OUT_CENTERLINE}, {OUT_REFTRACK}")


if __name__ == "__main__":
    main()
