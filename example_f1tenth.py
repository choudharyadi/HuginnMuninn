#!/usr/bin/env python

import socketio
import eventlet
from flask import Flask
import autodrive
import numpy as np
import math
import threading
import queue
from PIL import Image

# Initialize vehicle
f1tenth_1 = autodrive.F1TENTH()
f1tenth_1.id = 'V1'

# Initialize server
sio = socketio.Server()
app = Flask(__name__)

# --------------------------------------------------------------------------
# Follow-the-gap tuning knobs (UNCHANGED)
# --------------------------------------------------------------------------
DEG_PER_RAY   = 0.25      # degrees per LIDAR ray
CENTER_IDX    = 540       # ray index pointing straight ahead (0 deg)
MAX_RANGE     = 10.0      # meters to use when a ray returns "inf"
GAP_THRESHOLD = 0.6       # open space = rays farther than this (meters)
STEER_GAIN    = 1.2     # radians -> normalized steering (-1..1)
MAX_THROTTLE  = 0.65      # cruise speed (0..1)
MIN_THROTTLE  = 0.12      # speed when an obstacle is near ahead
SAFE_DIST     = 1.2       # slow down if nearest thing ahead is closer than this
FWD_FAN       = (500, 580)  # forward safety fan (~ -10..+10 deg)
GAP_WINDOW    = (180, 900)  # gap search window (~ -90..+90 deg, i.e. forward 180 deg)


def find_largest_gap(ranges):
    """
    Return (center_index, gap_width_rays) of the widest open region in the
    forward search window. If no gap exists, return the farthest point.
    """
    lo, hi = GAP_WINDOW
    sub = ranges[lo:hi + 1]                      # only look forward
    open_mask = sub > GAP_THRESHOLD              # True = "open space"

    # Find contiguous runs of True
    padded = np.concatenate(([False], open_mask, [False]))
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]              # gap starts
    ends = np.where(diff == -1)[0]               # gap ends

    if len(starts) == 0:
        # Everything is too close -> aim at the farthest point we can see
        rel = np.argmax(sub)
        return lo + rel, 0

    lengths = ends - starts                      # width of each gap (in rays)
    best = int(np.argmax(lengths))
    center_rel = (starts[best] + ends[best]) // 2
    center_idx = lo + center_rel                  # convert back to full-array index
    width = lengths[best]
    return center_idx, width


# --------------------------------------------------------------------------
# Mapping tuning knobs (these do NOT touch the driving logic)
# --------------------------------------------------------------------------
MAP_RESOLUTION = 0.03    # meters per grid cell (3 cm -> finer map)
MAP_RAY_STEP   = 1       # use EVERY LIDAR ray (all 1081)
MAP_FREE_STEP  = 0.05    # spacing of free-space samples along each ray (m)
FREE_MARK_MAX  = 6.0     # don't mark free space farther than this (m)
MIN_HIT_RANGE  = 0.10    # ignore hits closer than this (the car's own body)

# Log-odds tuning. With all rays + fine resolution each wall cell is hit by
# FEWER rays per scan, so a hit must count strongly. Free cells are seen over
# and over from different poses, so free evidence is kept smaller.
OCC_LOG_INC    = 3.0     # strong occupied evidence per hit
FREE_LOG_INC   = 0.6     # gentler free evidence per observation
LOG_ODDS_MAX   = 20.0    # saturation limit (crisper walls, less flicker)

# Scheduling
SAVE_EVERY     = 200     # periodic colored PNG for quick inspection
STATS_EVERY    = 100     # print map stats every N scans
MAP_PREFIX     = 'track_map'
MAP_QUEUE_SIZE = 4       # worker queue depth (drops scans when mapping is behind)

# Pose frame (verified from AutoDRIVE-Simulator source, GPS.cs + IMU.cs):
#   position[0] = FORWARD (Unity +Z)
#   position[1] = LEFT    (Unity -X)
#   position[2] = UP      (Unity +Y)
#   orientation_euler_angles = [roll, pitch, yaw] in RADIANS (IMU.cs multiplies
#   the Unity degrees by pi/180). euler[2] is ALREADY the map-frame heading
#   (0 = forward, counter-clockwise positive, i.e. +90 deg = left).
MAP_X_IDX        = 0
MAP_Y_IDX        = 1
YAW_IDX          = 2
YAW_SIGN         = 1.0   # flip to -1 ONLY if the map comes out mirrored
LIDAR_ANGLE_SIGN = 1.0   # flip to -1 ONLY if the map comes out mirrored

# Slow-then-fast mapping phase
MAP_LAPS            = 2   # laps at slow speed to build the map, then race
LOOP_ENTER_RADIUS   = 0.5 # m from start = "crossed the start line"
LOOP_EXIT_RADIUS    = 1.2 # m from start = "left the start area"
SLOW_THROTTLE_SCALE = 0.45
SLOW_THROTTLE_FLOOR = 0.08


def to_heading_rad(yaw):
    """Return the IMU yaw as radians.

    AutoDRIVE emits euler angles in RADIANS, but a few older builds/forks emit
    degrees. Radians live in [-2*pi, 2*pi] while degrees reach +/-360, so we
    convert only when the value is too big to possibly be radians.
    """
    yaw = float(yaw)
    if abs(yaw) > math.tau + 0.5:
        yaw = math.radians(yaw)
    return yaw


class OccupancyGrid:
    """A 2D occupancy grid that grows automatically as the car explores.

    log_odds[r, c] is a score, not a probability:
        > 0  -> occupied (wall / obstacle)
        < 0  -> free (open space)
        == 0 -> unknown (never seen)
    """

    def __init__(self, resolution=MAP_RESOLUTION, init_size=600):
        self.res = resolution
        self.log_odds = None       # (rows, cols) float32 scores
        self.trajectory = None     # (rows, cols) bool: cells the car has visited
        self.origin = None         # world (x, y) of cell (0, 0)
        self.init_size = init_size

    def _ensure(self, world_pts):
        """Grow the grid (if needed) so every point in world_pts fits inside."""
        if self.log_odds is None:
            cx = float(np.mean(world_pts[:, 0]))
            cy = float(np.mean(world_pts[:, 1]))
            half = self.init_size // 2
            self.log_odds = np.zeros((self.init_size, self.init_size), dtype=np.float32)
            self.trajectory = np.zeros((self.init_size, self.init_size), dtype=bool)
            self.origin = np.array([cx - half * self.res, cy - half * self.res])

        min_x = world_pts[:, 0].min() - self.res
        max_x = world_pts[:, 0].max() + self.res
        min_y = world_pts[:, 1].min() - self.res
        max_y = world_pts[:, 1].max() + self.res

        rows, cols = self.log_odds.shape
        cur_x0 = self.origin[0]
        cur_y0 = self.origin[1]
        cur_x1 = cur_x0 + cols * self.res
        cur_y1 = cur_y0 + rows * self.res

        pad_left   = max(0, int(np.ceil((cur_x0 - min_x) / self.res)))
        pad_right  = max(0, int(np.ceil((max_x - cur_x1) / self.res)))
        pad_bottom = max(0, int(np.ceil((cur_y0 - min_y) / self.res)))
        pad_top    = max(0, int(np.ceil((max_y - cur_y1) / self.res)))

        if pad_left or pad_right or pad_bottom or pad_top:
            new = np.zeros((rows + pad_bottom + pad_top,
                            cols + pad_left + pad_right), dtype=np.float32)
            new[pad_bottom:pad_bottom + rows, pad_left:pad_left + cols] = self.log_odds
            self.log_odds = new

            traj = np.zeros_like(new, dtype=bool)
            traj[pad_bottom:pad_bottom + rows, pad_left:pad_left + cols] = self.trajectory
            self.trajectory = traj

            self.origin = self.origin - np.array([pad_left, pad_bottom]) * self.res

    def to_cells(self, world_pts):
        """Convert world (x, y) points to integer [column, row] cell indices."""
        rel = (world_pts - self.origin) / self.res
        return np.floor(rel).astype(np.int64)  # columns are [ix, iy]

    def update(self, free_world, occ_world, pose_world):
        """Mark free + occupied cells from one scan, and record the car's cell."""
        pts = np.concatenate([free_world, occ_world, pose_world[None, :]], axis=0)
        self._ensure(pts)

        free_cells = self.to_cells(free_world)
        occ_cells = self.to_cells(occ_world)

        f = np.unique(free_cells, axis=0)
        o = np.unique(occ_cells, axis=0)

        # numpy indexes as [row, col] = [iy, ix].
        self.log_odds[f[:, 1], f[:, 0]] -= FREE_LOG_INC
        self.log_odds[o[:, 1], o[:, 0]] += OCC_LOG_INC
        np.clip(self.log_odds, -LOG_ODDS_MAX, LOG_ODDS_MAX, out=self.log_odds)

        ix, iy = self.to_cells(pose_world[None, :])[0]
        if 0 <= iy < self.trajectory.shape[0] and 0 <= ix < self.trajectory.shape[1]:
            self.trajectory[iy, ix] = True

    def render_rgb(self):
        """RGB preview: white free, black occupied, gray unknown, blue path."""
        img = np.full((*self.log_odds.shape, 3), 127, dtype=np.uint8)
        img[self.log_odds < 0] = (255, 255, 255)
        img[self.log_odds > 0] = (0, 0, 0)
        img[self.trajectory] = (60, 130, 255)
        return np.flipud(img)

    def save(self, prefix, scan_count):
        np.save(prefix + '.npy', self.log_odds)
        np.savez(prefix + '_meta.npz',
                 origin=self.origin, resolution=self.res, trajectory=self.trajectory)
        Image.fromarray(self.render_rgb()).save(prefix + '.png')
        print(f'[MAP] saved {prefix}.png / {prefix}.npy (scan {scan_count})')

    def print_stats(self, scan_count, mx, my, heading_deg):
        occ = int(np.count_nonzero(self.log_odds > 0))
        free = int(np.count_nonzero(self.log_odds < 0))
        rows, cols = self.log_odds.shape
        area_m2 = rows * cols * self.res ** 2
        explored = (occ + free) * self.res ** 2
        print(f'[MAP] scan {scan_count} | grid {cols}x{rows} cells '
              f'({area_m2:.0f} m^2) | occupied {occ} | free {free} | '
              f'explored {100 * explored / area_m2:.1f}% | '
              f'pose ({mx:.2f}, {my:.2f}) | heading {heading_deg:.0f} deg')


def remove_speckles(occ, min_neighbors=1):
    """Drop occupied cells with fewer than min_neighbors occupied 8-neighbors.

    This removes isolated single-cell noise while keeping 1-cell-thick walls
    (interior wall cells have 2 neighbors; endpoints have 1).
    """
    rows, cols = occ.shape
    padded = np.pad(occ, 1, constant_values=False)
    n = np.zeros((rows, cols), dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            n += padded[1 + dy:1 + dy + rows, 1 + dx:1 + dx + cols].astype(np.uint8)
    return occ & (n >= min_neighbors)


def export_clean_map(grid):
    """Binarize + clean the map and save it as a 0/1 grid (1 = occupied)."""
    occ = grid.log_odds > 0.0
    cleaned = remove_speckles(occ, min_neighbors=1)
    binary = cleaned.astype(np.uint8)          # 1 = occupied, 0 = free/unknown

    np.save(MAP_PREFIX + '_binary.npy', binary)
    # Black walls on white free space (PIL 'L' grayscale).
    img = ((1 - binary) * 255).astype(np.uint8)
    Image.fromarray(img).save(MAP_PREFIX + '_binary.png')
    print(f'[MAP] exported clean 0/1 map: {MAP_PREFIX}_binary.npy / _binary.png')


# Module-level mapping/phase state.
map_grid = OccupancyGrid()
map_state = {'scans': 0, 'logged_first': False, 'final_exported': False}
map_queue = queue.Queue(maxsize=MAP_QUEUE_SIZE)

# Phase (lap counter) state, updated in the control callback.
start_xy = None
lap_count = 0
left_start = False


def update_lap_counter(mx, my):
    """Count laps by watching the car leave and re-enter the start circle."""
    global start_xy, lap_count, left_start
    if start_xy is None:
        start_xy = (mx, my)
    dist = math.hypot(mx - start_xy[0], my - start_xy[1])
    if not left_start and dist > LOOP_EXIT_RADIUS:
        left_start = True
    elif left_start and dist < LOOP_ENTER_RADIUS:
        lap_count += 1
        left_start = False
        print(f'[PHASE] lap {lap_count} complete -> '
              f'{"RACE speed" if lap_count >= MAP_LAPS else "still mapping"}')
    return lap_count


def apply_phase_throttle(throttle, lap):
    """Scale the controller's throttle down during mapping laps, then race."""
    if lap < MAP_LAPS:
        t = throttle * SLOW_THROTTLE_SCALE
        return max(t, SLOW_THROTTLE_FLOOR)
    return throttle


def update_map(scan, mx, my, yaw):
    """Build the map from one scan. Runs in the worker thread."""
    map_state['scans'] += 1
    scan_count = map_state['scans']

    # True heading from the simulated IMU yaw. euler[2] is ALREADY in radians
    # and is the map-frame heading. (The old math.radians() here pinned the
    # heading near 0 and smeared every scan - this line is the whole fix.)
    heading = YAW_SIGN * to_heading_rad(yaw)

    n = len(scan)
    ray_idx = np.arange(0, n, MAP_RAY_STEP)
    r = scan[ray_idx]                              # raw distances (may be inf)
    finite = np.isfinite(r)
    r_safe = np.clip(np.where(finite, r, MAX_RANGE), 0.0, MAX_RANGE)

    # Body-frame ray angles, self-calibrating to the actual ray count:
    #   index (n-1)/2 = forward (0 deg), each step +0.25 deg toward +90 = LEFT.
    #   (AutoDRIVE LIDAR.cs: index 0 = far right, sweeps CCW to far left.)
    ray_ang = LIDAR_ANGLE_SIGN * np.deg2rad((ray_idx - (n - 1) / 2.0) * DEG_PER_RAY)
    bearing = heading + ray_ang                    # world angle of each ray

    # Occupied: real returns far enough to be walls, not the car's own body.
    good = finite & (r_safe >= MIN_HIT_RANGE)
    hit_x = mx + r_safe * np.cos(bearing)
    hit_y = my + r_safe * np.sin(bearing)
    occ_world = np.stack((hit_x[good], hit_y[good]), axis=1)

    # Free: sample along each ray from just beyond the car out to the hit.
    steps = np.arange(MIN_HIT_RANGE, FREE_MARK_MAX, MAP_FREE_STEP)
    d = steps[:, None]
    inside = d < r_safe[None, :]
    fx = mx + np.cos(bearing)[None, :] * d
    fy = my + np.sin(bearing)[None, :] * d
    free_world = np.stack((fx[inside], fy[inside]), axis=1)

    pose_world = np.array([mx, my])
    map_grid.update(free_world, occ_world, pose_world)

    if scan_count % SAVE_EVERY == 0:
        map_grid.save(MAP_PREFIX, scan_count)
    if scan_count % STATS_EVERY == 0:
        map_grid.print_stats(scan_count, mx, my, math.degrees(heading))


def mapping_worker():
    """Consume scans from the queue so the control loop never waits on mapping."""
    while True:
        mx, my, yaw, scan, lap = map_queue.get()
        try:
            update_map(scan, mx, my, yaw)
            if lap >= MAP_LAPS and not map_state['final_exported']:
                export_clean_map(map_grid)
                map_state['final_exported'] = True
        except Exception as exception_instance:
            print(f'[MAP] error (driving continues): {exception_instance}')
        finally:
            map_queue.task_done()


@sio.on('connect')
def connect(sid, environ):
    print('Connected to AutoDRIVE Simulator!')


@sio.on('Bridge')
def bridge(sid, data):
    if data:
        # 1. Parse telemetry (verbose=False keeps OpenCV off on macOS)
        f1tenth_1.parse_data(data, verbose=False)
        scan = np.asarray(f1tenth_1.lidar_range_array, dtype=float)

        # 2. Make distances safe to do math on (inf -> MAX_RANGE, then clip)
        safe = np.clip(np.where(np.isfinite(scan), scan, MAX_RANGE), 0.0, MAX_RANGE)

        # 3. Pick the widest opening to drive into
        target_idx, gap_width = find_largest_gap(safe)

        # 4. Steering: aim at the center of that gap
        angle_deg = (target_idx - CENTER_IDX) * DEG_PER_RAY
        angle_rad = np.deg2rad(angle_deg)
        steering = float(np.clip(STEER_GAIN * angle_rad, -1.0, 1.0))

        # 5. Throttle: slow down if something is close ahead, or the gap is narrow
        front_dist = float(np.min(safe[FWD_FAN[0]:FWD_FAN[1] + 1]))

        if front_dist < SAFE_DIST:
            throttle = MIN_THROTTLE
        else:
            # Narrow gap -> ease off; wide gap -> go fast
            width_scale = np.clip(gap_width / 120.0, 0.3, 1.0)
            throttle = MAX_THROTTLE * float(width_scale)

        # 6. Phase-aware throttle. The controller above is untouched; we only
        #    scale its final throttle during the slow mapping laps.
        mx = float(f1tenth_1.position[MAP_X_IDX])
        my = float(f1tenth_1.position[MAP_Y_IDX])
        yaw = float(f1tenth_1.orientation_euler_angles[YAW_IDX])
        lap = update_lap_counter(mx, my)
        throttle = apply_phase_throttle(throttle, lap)

        # 7. Send commands
        f1tenth_1.throttle_command = throttle
        f1tenth_1.steering_command = steering

        json_msg = f1tenth_1.generate_commands(verbose=False)
        try:
            sio.emit('Bridge', data=json_msg)
        except Exception as exception_instance:
            print(exception_instance)

        # 8. Hand the scan to the mapping worker (non-blocking). Driving timing
        #    is unaffected because we never map inside this callback.
        if not map_state['logged_first']:
            map_state['logged_first'] = True
            print(f'[MAP] first pose pos=({mx:.3f},{my:.3f}) | '
                  f'raw euler={np.round(f1tenth_1.orientation_euler_angles, 3)} | '
                  f'euler[2]={yaw:.3f} rad -> heading {math.degrees(to_heading_rad(yaw)):.1f} deg')
        try:
            map_queue.put_nowait((mx, my, yaw, scan.copy(), lap))
        except queue.Full:
            pass  # worker is behind; drop this scan rather than delay control


if __name__ == '__main__':
    threading.Thread(target=mapping_worker, daemon=True).start()
    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)
