#!/usr/bin/env python

import socketio
import eventlet
from flask import Flask
import autodrive
import numpy as np
import math
import time
import threading
import queue
import collections
from PIL import Image

# Live visualization (OpenCV). Guarded import: if OpenCV is missing, the
# script still runs - only the live window is disabled.
try:
    import cv2
except ImportError:
    cv2 = None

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
GAP_STEER_GAIN = 1.2     # radians -> normalized steering (-1..1)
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
# Set True ONLY if your AutoDRIVE fork emits euler angles in DEGREES. The
# current build emits radians (IMU.cs multiplies Unity degrees by pi/180);
# the old auto-detect by magnitude broke the moment the accumulating yaw
# passed 2*pi (see to_heading_rad).
YAW_IS_DEGREES   = False

# Last raw yaw seen by to_heading_rad, used to unwrap continuously so it
# works whether the sim emits wrapped yaw in [0, 2*pi) or an accumulating
# angle. Initialized lazily on the first call.
_yaw_prev = {'raw': None}

# --------------------------------------------------------------------------
# Raceline-following (pure pursuit) tuning knobs
# --------------------------------------------------------------------------
# Switch driving mode: True = follow the optimized raceline,
#                      False = use the original follow-the-gap controller.
USE_RACELINE = True

RACELINE_PATH = 'my_track copy 6.raceline'   # CSV columns: x_m, y_m, vx_mps, psi_rad

# Speed-scaled lookahead: LOOKAHEAD_BASE at standstill, growing by
# LOOKAHEAD_GAIN * |v| with speed. A longer lookahead at speed is what stops
# the aiming point from jumping around between path points -- that jump was
# a big source of the steering oscillation -- and it lets the car carry more
# speed through corners instead of sawing at the wheel.
LOOKAHEAD_BASE = 0.4    # meters ahead of the nearest point at low speed
LOOKAHEAD_GAIN = 0.35   # extra meters of lookahead per m/s of speed
                          # (raised from 0.15 so the aim point moves farther
                          #  ahead at speed, cutting less, oscillating less)
STEER_GAIN     = 3.0   # pure-pursuit steering gain (higher = turn harder)
V_MAX          = 3.5  # car's TRUE top speed (m/s) at full throttle. The
                       # raceline's fastest section is 4.92, so a 4.92 target
                       # must command FULL throttle. (It was 12 - which capped
                       # throttle at 41% and is why the speed never caught up.)
RACELINE_MAX_DIST = 6.0  # fall back to gap if nearest line point is farther
STATUS_INTERVAL   = 0.5  # seconds between [PURSUIT] status prints

# Speed control: feedforward + PI feedback. The old open-loop throttle
# (target / V_MAX) can never actually reach the target, because the throttle-\
# >speed relationship is nonlinear and unknown (drag, friction, response lag)
# so the car always settles BELOW target. The integral term removes that
# steady-state error; the feedforward term keeps the response quick.
SPEED_KP = 0.80   # throttle per m/s of speed error (feedback strength)
SPEED_KI = 0.10   # integral gain: slowly eats away the remaining error
SPEED_FF = 1.0    # feedforward weight (1.0 = keep the target/V_MAX term)
# Corner preview: look this far ahead of the current target point (meters)
# for the slowest upcoming speed. Feeds that minimum into the speed
# controller EARLY, so the car brakes before the corner instead of reacting
# to a speed error that builds only after it's already in the turn.
LOOKAHEAD_V_DIST = 1.0  # meters to look ahead for the speed preview
_speed_pid = {'i': 0.0}

# Steering (heading) control - closes the loop on the bearing error to the
# lookahead point, like the speed PI closes the speed loop. The old
# proportional law (STEER_GAIN * sin(err)) had only P: no damping (that's the
# wiggle you saw). Tuned offline with tune_pids.py (straight step response +
# circle), which validated KP=2.0 / KD=0.3 / KI=0.0 on BOTH tracks.
USE_STEER_PID = True       # True = PID on bearing error (recommended);
                           #   False = the old proportional law
                           #   (STEER_GAIN * sin(err)). Tune either via
                           #   tune_pids.py (straight + circle).
STEER_KP = 2.5            # steering per radian of bearing error
STEER_KI = 0.0            # KEEP AT 0.0 for pure pursuit. Counterintuitively,
                          #   the integral HURTS corner tracking: it drives the
                          #   bearing error to zero, which makes the car point
                          #   straight at the lookahead target and follow a
                          #   chord ~Ld^2/(2R) inside the curve (tune_pids.py's
                          #   circle test measured 0.15 m offset with KI>0 vs
                          #   0.02 m with KI=0). P+D tracks the line tighter.
STEER_KD = 0.6           # damps oscillation (steering per rad/s of bearing-
                          #   error change; ~0 on curves, so it does not
                          #   fight the cornering)
STEER_I_CLAMP = 0.5       # anti-windup on the integral accumulator
STEER_I_GATE = 0.35       # only integrate while |err| is under this (rad).
STEER_I_RESET = 0.05      # reset the integral only on sign changes BIGGER than
                          #   this (rad). Keeps the startup anti-windup, but lets
                          #   the trim survive tiny steady-state dither around 0.
                          #   During the big startup misalignment the integral
                          #   would wind up, then overshoot when the car
                          #   reaches the line -- that is the start wiggle.
STEER_RATE_LIMIT = 5.0    # max steering change per second (units/s). The
                          #   hard stop on startup "flapping": the command
                          #   physically cannot slam +/-1 tick-to-tick.
_steer_pid = {'i': 0.0, 'prev_err': None, 'prev_t': None, 'd': 0.0,
              'prev_heading': None, 'err_sign': 0.0, 'prev_cmd': 0.0}
# prev_heading is kept only for the init guard; D now uses prev_err.

# NOTE: YAW_SIGN (defined just above) is SHARED. It flips the sign of the
# car's heading, so one flag fixes BOTH the map and the pursuit steering if
# the yaw turns out to be mirrored.

# --------------------------------------------------------------------------
# Live visualization (OpenCV, drawn on the MAIN thread - macOS-safe)
# --------------------------------------------------------------------------
VIZ_ENABLED    = True       # show the live control window (set False to disable)
VIZ_FPS        = 15         # redraw rate (Hz); raise for smoother, costs CPU
VIZ_VIEW       = 5.0        # half of the visible window, in meters (zoom; a
                            # 0.1 m tracking error is ~14 px at this zoom)
VIZ_PX         = 720        # window size in pixels (square)
VIZ_SHOW_LIDAR = True       # draw LIDAR hit rays from the car
VIZ_MAX_RANGE  = 8.0        # don't draw LIDAR rays longer than this (m)
VIZ_TRAIL_PTS  = 300        # how many recent car positions to draw as a trail
VIZ_WINDOW     = 'AutoDRIVE - Live Control'

# Slow-then-fast mapping phase
MAP_LAPS            = 0    # slow mapping laps BEFORE racing. 0 = race at
                            # full speed immediately (you already have the
                            # map). Set to 2-3 if you want to re-build it.
LOOP_ENTER_RADIUS   = 0.5 # m from start = "crossed the start line"
LOOP_EXIT_RADIUS    = 1.2 # m from start = "left the start area"
SLOW_THROTTLE_SCALE = 0.55
SLOW_THROTTLE_FLOOR = 0.08


def to_heading_rad(yaw):
    """Return the IMU yaw as radians in (-pi, pi].

    Robust to BOTH conventions the simulator can emit:
      * wrapped yaw in [0, 2*pi)   (Unity eulerAngles * pi/180)
      * a continuously-accumulating angle (some forks never wrap it)
    Each call, the raw value is "unwrapped" next to the previous reading by
    adding/subtracting 2*pi so the sequence stays continuous, then wrapped to
    (-pi, pi]. The old magnitude heuristic (|yaw| > 2*pi + 0.5 means degrees)
    broke the moment the accumulating yaw passed 2*pi after one lap - the
    heading snapped to ~0.1 rad, steering slammed, and the car drove off the
    line. tune_pids.py's circle test caught exactly that.
    """
    yaw = float(yaw)
    if YAW_IS_DEGREES:
        yaw = math.radians(yaw)
    prev = _yaw_prev['raw']
    if prev is not None:
        # bring yaw next to prev (same angle modulo 2*pi)
        while yaw - prev > math.pi:
            yaw -= 2.0 * math.pi
        while yaw - prev < -math.pi:
            yaw += 2.0 * math.pi
    _yaw_prev['raw'] = yaw          # keep the continuous value for unwrapping
    return wrap_angle(yaw)          # but hand the controller (-pi, pi]


# --------------------------------------------------------------------------
# Raceline loading (runs ONCE at startup, before any Bridge callback)
# --------------------------------------------------------------------------
def load_raceline(path):
    """Load the raceline CSV (no header) into (xs, ys, target_speeds)."""
    data = np.loadtxt(path, delimiter=',', ndmin=2)
    return data[:, 0], data[:, 1], data[:, 2]

REVERSE_RACELINE = True   # flip to False if it ever goes the wrong way again

RACELINE_X, RACELINE_Y, RACELINE_V = load_raceline(RACELINE_PATH)
if REVERSE_RACELINE:
    RACELINE_X = RACELINE_X[::-1]
    RACELINE_Y = RACELINE_Y[::-1]
    RACELINE_V = RACELINE_V[::-1]
RACELINE_N = len(RACELINE_X)
print(f'[RACELINE] loaded {RACELINE_N} points (reversed={REVERSE_RACELINE})')
print(f'[RACELINE] loaded {RACELINE_N} points from {RACELINE_PATH}')

# Speed range of the raceline (used to color it slow = blue -> fast = red).
_RACELINE_VMIN = float(RACELINE_V.min())
_RACELINE_VMAX = float(RACELINE_V.max())


def nearest_raceline_point(x, y):
    """Index + distance (m) of the raceline point closest to the car."""
    d2 = (RACELINE_X - x) ** 2 + (RACELINE_Y - y) ** 2
    i = int(np.argmin(d2))
    return i, float(np.sqrt(d2[i]))


def raceline_lookahead_index(start_i):
    """Walk forward from start_i, wrapping around the closed loop with modulo,
    until LOOKAHEAD meters have been traveled; return that point's index."""
    traveled = 0.0
    j = start_i
    for _ in range(RACELINE_N):                # at most one full lap
        nxt = (j + 1) % RACELINE_N             # wrap around the closed loop
        traveled += math.hypot(RACELINE_X[nxt] - RACELINE_X[j],
                               RACELINE_Y[nxt] - RACELINE_Y[j])
        j = nxt
        if traveled >= LOOKAHEAD:
            break
    return j


def follow_gap_control(safe):
    """The ORIGINAL follow-the-gap controller, moved here unchanged so it stays
    available as the default mode and the safety fallback."""
    target_idx, gap_width = find_largest_gap(safe)

    angle_deg = (target_idx - CENTER_IDX) * DEG_PER_RAY
    angle_rad = np.deg2rad(angle_deg)
    steering = float(np.clip(GAP_STEER_GAIN * angle_rad, -1.0, 1.0))

    front_dist = float(np.min(safe[FWD_FAN[0]:FWD_FAN[1] + 1]))

    if front_dist < SAFE_DIST:
        throttle = MIN_THROTTLE
    else:
        width_scale = np.clip(gap_width / 120.0, 0.3, 1.0)
        throttle = MAX_THROTTLE * float(width_scale)

    return steering, throttle


def speed_to_throttle(v_target, v_act):
    """Throttle [-1..1] that drives the car toward v_target.

    throttle = feedforward + P*err + I*err, clipped to [-1, 1]. Positive
    accelerates; negative brakes (AutoDRIVE VESC profile). The integral term
    (with clamped anti-windup) is what makes the car actually REACH the
    target speed instead of asymptoting below it, and braking lets it slow
    down actively rather than coasting into corners.
    """
    err = v_target - v_act
    # Anti-windup: clamp the accumulator so a long stretch below target
    # doesn't leave the integral stuck high when the target drops again.
    _speed_pid['i'] = np.clip(_speed_pid['i'] + SPEED_KI * err, -0.4, 0.4)
    ff = SPEED_FF * v_target / V_MAX
    # Negative output = brake (AutoDRIVE's VESC profile accepts [-1, 1]
    # throttle, negative meaning braking/reverse). Clipped to [-1, 1] so
    # the controller can actively decelerate when it arrives at a corner
    # above the target speed.
    return float(np.clip(ff + SPEED_KP * err + _speed_pid['i'], -1.0, 1.0))


def wrap_angle(a):
    """Wrap any angle to the range (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def steer_pid(angle_to_target, heading):
    """Steering (-1..1) from a PID on the bearing error to the lookahead point.

    err > 0 means the target is left of the heading -> positive steering turns
    left (matches the old sin() law). Three things stop the startup
    oscillation:

    * D acts on the CHANGE IN BEARING ERROR, low-passed. On a curved path the
      error is roughly CONSTANT once settled, so D ~ 0 there and it never
      fights the cornering. (D on the heading itself would see the car's
      constant cornering rotation as something to damp and subtract a steady
      bias on every curve - the circle test in tune_pids.py caught exactly
      that.) The low-pass also smears the small jumps the aim point makes
      when it hops between path points.
    * The integral only accumulates while |err| is small (STEER_I_GATE) and
      resets to zero whenever the error changes sign. That stops it winding up
      during the initial big misalignment and then overshooting when the car
      reaches the line.
    * The output is rate-limited (STEER_RATE_LIMIT per second), so the wheel
      cannot slam +/-1 back and forth tick-to-tick at start.
    """
    err = wrap_angle(angle_to_target - heading)
    now = time.time()
    dt = now - _steer_pid['prev_t'] if _steer_pid['prev_t'] else 0.05
    _steer_pid['prev_t'] = now

    if _steer_pid['prev_heading'] is None:
        _steer_pid['prev_heading'] = heading
        _steer_pid['prev_err'] = err
        _steer_pid['err_sign'] = math.copysign(1.0, err) if err else 1.0
        return 0.0

    # D: damp how fast the bearing ERROR is changing (low-passed). Positive
    # error growth means the car is drifting off -> add damping. Near zero in
    # steady state on any constant-curvature section, so it does not bias
    # cornering (see the docstring).
    deriv = wrap_angle(err - _steer_pid['prev_err']) / max(dt, 1e-3)
    _steer_pid['d'] = 0.6 * _steer_pid['d'] + 0.4 * deriv
    _steer_pid['prev_err'] = err
    _steer_pid['prev_heading'] = heading

    # I: only while the error is small, and reset on SIGNIFICANT sign changes
    # (anti-windup for the startup transient). The reset deliberately does NOT
    # fire on tiny steady-state dither: once the integral has trimmed the error
    # to ~0 on a curve, the error crosses zero tick-to-tick - resetting there
    # would wipe the trim and the car would sit offset all the way around
    # (tune_pids.py's circle test caught that: cte never dropped below ~7 cm
    # no matter the KI).
    if err * _steer_pid['err_sign'] < 0.0 and abs(err) > STEER_I_RESET:
        _steer_pid['i'] = 0.0
    if err != 0.0:
        _steer_pid['err_sign'] = math.copysign(1.0, err)
    if abs(err) < STEER_I_GATE:
        _steer_pid['i'] = np.clip(_steer_pid['i'] + STEER_KI * err * dt,
                                  -STEER_I_CLAMP, STEER_I_CLAMP)

    cmd = STEER_KP * err + _steer_pid['i'] + STEER_KD * _steer_pid['d']

    # Rate limit: the command can only move STEER_RATE_LIMIT units per second.
    max_delta = STEER_RATE_LIMIT * dt
    prev = _steer_pid['prev_cmd']
    cmd = float(np.clip(cmd, prev - max_delta, prev + max_delta))
    _steer_pid['prev_cmd'] = cmd
    return float(np.clip(cmd, -1.0, 1.0))


def pursuit_control(x, y, yaw, v_act):
    """Pure pursuit: steer toward a point LOOKAHEAD meters down the raceline
    and set the throttle from that point's target speed."""
    # Speed-scaled lookahead: longer at speed so the aim point does not jump
    # between path points (that jump was a main source of the oscillation at
    # speed). The global is read by raceline_lookahead_index().
    global LOOKAHEAD
    LOOKAHEAD = LOOKAHEAD_BASE + LOOKAHEAD_GAIN * abs(v_act)
    nearest_i, _ = nearest_raceline_point(x, y)
    target_i = raceline_lookahead_index(nearest_i)

    tx, ty = RACELINE_X[target_i], RACELINE_Y[target_i]

    # World-frame bearing from the car to the lookahead target.
    angle_to_target = math.atan2(ty - y, tx - x)

    # Car heading (radians), with the shared sign-correction flag applied.
    heading = YAW_SIGN * to_heading_rad(yaw)

    # Steering: PID on the bearing error (default) or the original
    # proportional law (flip USE_STEER_PID to False to compare).
    if USE_STEER_PID:
        steering = steer_pid(angle_to_target, heading)
    else:
        steering = float(np.clip(STEER_GAIN * math.sin(angle_to_target - heading),
                                 -1.0, 1.0))

    # Speed control: feedforward + PI on the speed error, with corner
    # preview so the car starts braking BEFORE it enters a slow section.
    # Walk LOOKAHEAD_V_DIST meters ahead of the target index and take the
    # minimum speed in that window as the effective target when it is lower
    # than the current point's speed (early slowdown). When the window is
    # faster, use the current point's speed (don't speed up early).
    v_tgt = RACELINE_V[target_i]
    preview_i = target_i
    preview_dist = 0.0
    for _ in range(RACELINE_N):
        nxt = (preview_i + 1) % RACELINE_N
        preview_dist += math.hypot(RACELINE_X[nxt] - RACELINE_X[preview_i],
                                   RACELINE_Y[nxt] - RACELINE_Y[preview_i])
        preview_i = nxt
        v_tgt = min(v_tgt, RACELINE_V[preview_i])
        if preview_dist >= LOOKAHEAD_V_DIST:
            break
    throttle = speed_to_throttle(v_tgt, v_act)

    return steering, throttle, target_i


# Rate-limited status printing (one line per STATUS_INTERVAL seconds, not every
# scan, so the terminal isn't spammed).
_pursuit_state = {'last_print': 0.0, 'was_fallback': False}

_avoid_state = {'avoiding': False}   # True when driving with follow-the-gap

# ---------------------------------------------------------------------------
# Actual-speed estimator
# ---------------------------------------------------------------------------
# AutoDRIVE does not expose a linear velocity, so we estimate speed by
# finite-differencing the (drift-free) IPS position each tick, then low-pass
# filtering it. SPEED_ALPHA = 1.0 -> raw difference (noisy); lower = smoother
# but laggier.
# Compromise: 1.0 = raw delta (noisy but instant), 0.0 = frozen.
# 0.6 cuts most noise while responding fast enough that the speed PID
# does not lag the car's actual speed by more than 1–2 ticks at 50 Hz.
SPEED_ALPHA = 0.8
_speed_est = {'t': None, 'v': 0.0, 'px': 0.0, 'py': 0.0}


def estimate_speed(mx, my):
    """Estimated forward speed (m/s) from the position delta per tick."""
    now = time.time()
    prev_t = _speed_est['t']
    _speed_est['t'] = now
    if prev_t is None:
        _speed_est['px'], _speed_est['py'] = mx, my
        return _speed_est['v']
    dt = now - prev_t
    if dt <= 0.0 or dt > 0.5:          # ignore stalls / gaps between ticks
        _speed_est['px'], _speed_est['py'] = mx, my
        return _speed_est['v']
    v_new = math.hypot(mx - _speed_est['px'], my - _speed_est['py']) / dt
    _speed_est['v'] = SPEED_ALPHA * v_new + (1.0 - SPEED_ALPHA) * _speed_est['v']
    _speed_est['px'], _speed_est['py'] = mx, my
    return _speed_est['v']


# Live-visualization shared state: bridge() publishes a snapshot every tick,
# the visualization thread reads the LATEST one (stale frames are dropped).
_viz_lock = threading.Lock()
_viz_state = {}

# Driven-path trail: the last VIZ_TRAIL_PTS car positions, drawn so you can
# SEE the disparity between where the car went and where the raceline is.
_viz_trail = collections.deque(maxlen=VIZ_TRAIL_PTS)


def viz_publish(mx, my, yaw, steering, throttle, nearest_i, target_i, avoiding,
                scan, cte, v_act, v_err, lap):
    """Called from bridge() - one dict assignment under a lock, so it can
    never delay the driving loop. Also appends the car position to the
    driven-path trail."""
    global _viz_state
    _viz_trail.append((mx, my))
    snapshot = dict(mx=mx, my=my, yaw=yaw, steering=steering, throttle=throttle,
                    nearest_i=nearest_i, target_i=target_i, avoiding=avoiding,
                    scan=scan, cte=cte, v_act=v_act, v_err=v_err,
                    trail=list(_viz_trail), lap=lap)
    with _viz_lock:
        _viz_state = snapshot


def print_pursuit_status(nearest_i, target_i, steering, throttle, cte, v_act, v_err):
    now = time.time()
    if now - _pursuit_state['last_print'] >= STATUS_INTERVAL:
        _pursuit_state['last_print'] = now
        print(f'[PURSUIT] nearest={nearest_i} target={target_i} '
              f'cte={cte:.3f} m | v_act={v_act:.2f} v_tgt={RACELINE_V[target_i]:.2f} '
              f'v_err={v_err:+.2f} m/s | steer={steering:+.2f} throttle={throttle:.2f}')


def print_fallback_warning(nearest_d):
    if not _pursuit_state['was_fallback']:
        _pursuit_state['was_fallback'] = True
        print(f'[PURSUIT] lost the raceline (nearest {nearest_d:.2f} m > '
              f'{RACELINE_MAX_DIST} m) -> follow-the-gap')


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
    """Scale the controller's throttle down during mapping laps, then race.

    During mapping (lap < MAP_LAPS): throttle is scaled and floored positive
    so the car never brakes — steady slow driving for map building.
    During racing (lap >= MAP_LAPS): throttle passes through AS-IS, including
    negative values for braking — the car can actively slow into corners.
    """
    if lap < MAP_LAPS:
        t = throttle * SLOW_THROTTLE_SCALE
        return max(t, SLOW_THROTTLE_FLOOR)   # mapping: never brake, keep slow-and-steady
    return throttle  # racing: let negative (brake) values through unchanged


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

        # 3. Current pose: ground-truth position (x = forward, y = left) and
        #    yaw (radians) from the simulated IMU.
        mx = float(f1tenth_1.position[MAP_X_IDX])
        my = float(f1tenth_1.position[MAP_Y_IDX])
        yaw = float(f1tenth_1.orientation_euler_angles[YAW_IDX])

        # 3b. Actual speed (estimated; AutoDRIVE exposes no linear velocity)
        #     and the two errors shown on the HUD / status line:
        #       cte   = cross-track position error (distance to the line)
        #       v_err = target speed - actual speed
        v_act = estimate_speed(mx, my)
        cte = None
        v_err = None

        # 4. Start from the follow-the-gap controller (this is also the safety
        #    fallback target if the car wanders off the raceline).
        steering, throttle = follow_gap_control(safe)

        # 5. Pure pursuit override. Only active when USE_RACELINE is True AND
        #    the nearest raceline point is within RACELINE_MAX_DIST meters. If
        #    the car is too far from the line, keep the gap controller so it
        #    can steer back instead of driving off into space.
        # 5b. Track which mode is active (for the HUD + fallback logging).
        nearest_i = None
        target_i = None
        _avoid_state['avoiding'] = False
        if USE_RACELINE:
            nearest_i, nearest_d = nearest_raceline_point(mx, my)
            cte = nearest_d
            if nearest_d <= RACELINE_MAX_DIST:
                if _pursuit_state['was_fallback']:
                    _pursuit_state['was_fallback'] = False
                    print('[PURSUIT] reacquired the raceline')
                steering, throttle, target_i = pursuit_control(mx, my, yaw, v_act)
                v_err = RACELINE_V[target_i] - v_act
                print_pursuit_status(nearest_i, target_i, steering, throttle,
                                     cte, v_act, v_err)
            else:
                _avoid_state['avoiding'] = True
                print_fallback_warning(nearest_d)
        else:
            _avoid_state['avoiding'] = True

        # 6. Phase-aware throttle. The controllers above are untouched; we only
        #    scale the final throttle during the slow mapping laps. Set
        #    MAP_LAPS = 0 to race at full speed from the very start.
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

        # 9. Publish the latest state for the live visualization (if enabled).
        #    One dict assignment under a lock - it can never delay driving.
        if VIZ_ENABLED:
            viz_publish(mx, my, yaw, steering, throttle, nearest_i, target_i,
                        _avoid_state['avoiding'], scan.copy(), cte, v_act, v_err,
                        lap)


# --------------------------------------------------------------------------
# Live visualization (rendering + window loop)
# --------------------------------------------------------------------------
# Pre-built speed->color lookup table (BGR, slow = blue -> fast = red).
_VIZ_CMAP = None
if cv2 is not None:
    _VIZ_CMAP = cv2.applyColorMap(
        np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0, :]


def _speed_bgr(v):
    """BGR color for a raceline speed: slow = blue, fast = red."""
    vmin, vmax = _RACELINE_VMIN, _RACELINE_VMAX
    idx = int(np.clip((v - vmin) / (vmax - vmin + 1e-9) * 255.0, 0, 255))
    return tuple(int(c) for c in _VIZ_CMAP[idx])


def render_frame(st):
    """Draw one VIZ_PX x VIZ_PX frame from the latest snapshot."""
    img = np.full((VIZ_PX, VIZ_PX, 3), 15, dtype=np.uint8)   # dark background
    mx, my = st['mx'], st['my']

    def to_px(wx, wy):
        """World (m) -> pixel. x = right on screen, y = up (left axis flips)."""
        sx = int(VIZ_PX // 2 + (wx - mx) / VIZ_VIEW * (VIZ_PX // 2))
        sy = int(VIZ_PX // 2 - (wy - my) / VIZ_VIEW * (VIZ_PX // 2))
        return sx, sy

    cx, cy = to_px(mx, my)

    # --- 1. Raceline colored by target speed (redrawn each frame because the
    #        view is car-centered) ------------------------------------------
    sx = (VIZ_PX // 2 + (RACELINE_X - mx) / VIZ_VIEW * (VIZ_PX // 2)).astype(int)
    sy = (VIZ_PX // 2 - (RACELINE_Y - my) / VIZ_VIEW * (VIZ_PX // 2)).astype(int)
    for i in range(RACELINE_N):
        j = (i + 1) % RACELINE_N
        col = _speed_bgr(0.5 * (RACELINE_V[i] + RACELINE_V[j]))
        cv2.line(img, (int(sx[i]), int(sy[i])), (int(sx[j]), int(sy[j])), col, 2)

    # --- 2. LIDAR rays: what the car currently "sees" -----------------------
    if VIZ_SHOW_LIDAR and st['scan'] is not None:
        scan = st['scan']
        n = len(scan)
        ray_idx = np.arange(n)
        finite = np.isfinite(scan)
        r = np.clip(np.where(finite, scan, VIZ_MAX_RANGE), 0.0, VIZ_MAX_RANGE)
        ray_ang = LIDAR_ANGLE_SIGN * np.deg2rad((ray_idx - (n - 1) / 2.0) * DEG_PER_RAY)
        bearing = YAW_SIGN * to_heading_rad(st['yaw']) + ray_ang
        good = finite & (r >= MIN_HIT_RANGE) & (r <= VIZ_MAX_RANGE)
        for hx, hy in zip(mx + r[good] * np.cos(bearing[good]),
                          my + r[good] * np.sin(bearing[good])):
            px, py = to_px(hx, hy)
            cv2.line(img, (cx, cy), (px, py), (0, 170, 0), 1)

    # --- 2b. Driven-path trail: where the car HAS been. Drawn AFTER the LIDAR
    #         rays so it stays visible. Overlaid on the raceline, the gap
    #         between the magenta trail and the colored line IS the tracking
    #         disparity you're looking for. -----------------------------------
    if st.get('trail'):
        pts = np.array([to_px(wx, wy) for wx, wy in st['trail']], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, (255, 0, 255), 2)

    # --- 3. Car marker + heading arrow -------------------------------------
    cv2.circle(img, (cx, cy), 8, (0, 0, 255), -1)
    heading = YAW_SIGN * to_heading_rad(st['yaw'])
    ax, ay = to_px(mx + 1.2 * math.cos(heading), my + 1.2 * math.sin(heading))
    cv2.arrowedLine(img, (cx, cy), (ax, ay), (255, 255, 255), 2, tipLength=0.35)

    # --- 4. Nearest point (green) + lookahead target (orange) + aim line ----
    if st['nearest_i'] is not None:
        px, py = to_px(RACELINE_X[st['nearest_i']], RACELINE_Y[st['nearest_i']])
        cv2.circle(img, (px, py), 6, (0, 255, 0), -1)
    if st['target_i'] is not None:
        px, py = to_px(RACELINE_X[st['target_i']], RACELINE_Y[st['target_i']])
        cv2.line(img, (cx, cy), (px, py), (0, 165, 255), 2)
        cv2.circle(img, (px, py), 7, (0, 165, 255), -1)

    # --- 5. HUD: mode, steering, throttle, target speed, nearest index ------
    v_txt = (f'V_TARGET {RACELINE_V[st["target_i"]]:.2f} m/s'
             if st['target_i'] is not None else 'V_TARGET --')
    n_txt = (f'NEAREST {st["nearest_i"]}' if st['nearest_i'] is not None
             else 'NEAREST --')
    # Position error (cross-track) and speed error (target - actual).
    cte_txt = (f'POS_ERR {st["cte"]:.3f} m' if st.get('cte') is not None
               else 'POS_ERR --')
    vact_txt = f'V_ACT {st["v_act"]:.2f} m/s' if 'v_act' in st else 'V_ACT --'
    verr_txt = (f'V_ERR {st["v_err"]:+.2f} m/s' if st.get('v_err') is not None
                else 'V_ERR --')
    mode_txt = 'MODE: AVOID (gap)' if st['avoiding'] else 'MODE: PURSUIT'
    # During the slow mapping laps the throttle is capped on purpose, which
    # makes V_ERR high BY DESIGN - show it so it's not mistaken for a bug.
    if not st['avoiding'] and st.get('lap') is not None and st['lap'] < MAP_LAPS:
        mode_txt += f'  SLOW LAP {st["lap"]}/{MAP_LAPS}'
    hud_lines = [mode_txt,
                 f'STEER {st["steering"]:+.2f}   THROTTLE {st["throttle"]:.2f}',
                 cte_txt,
                 vact_txt + '   ' + verr_txt,
                 v_txt, n_txt]
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (360, 8 + 26 * len(hud_lines)), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    for k, line in enumerate(hud_lines):
        cv2.putText(img, line, (16, 30 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # --- 6. Speed colorbar (bottom-left) ------------------------------------
    if _VIZ_CMAP is not None:
        grad = np.repeat(_VIZ_CMAP[None, :, :], 14, axis=0)
        img[VIZ_PX - 44:VIZ_PX - 30, 10:266] = grad
        cv2.putText(img, f'{_RACELINE_VMIN:.1f}', (10, VIZ_PX - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f'{_RACELINE_VMAX:.1f} m/s (slow -> fast)',
                    (150, VIZ_PX - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)

    return img


def viz_mainloop():
    """Own the MAIN thread and show the live window (macOS requires any GUI on
    the main thread - that is the whole reason this exists). The wsgi server
    runs in a background thread, so this loop never blocks driving. It only
    reads the LATEST snapshot, so stale frames are dropped automatically."""
    if cv2 is None or not hasattr(cv2, 'imshow'):
        print('[VIZ] OpenCV GUI unavailable -> live window disabled')
        return
    try:
        cv2.namedWindow(VIZ_WINDOW, cv2.WINDOW_AUTOSIZE)
    except cv2.error as exc:
        print(f'[VIZ] could not open a window -> live window disabled ({exc})')
        return
    print(f'[VIZ] live window "{VIZ_WINDOW}" '
          '(Esc/q or close the window to hide it; the car keeps driving)')
    wait_ms = max(1, int(1000.0 / VIZ_FPS))
    shown = False
    while True:
        with _viz_lock:
            st = _viz_state
        if st:
            try:
                frame = render_frame(st)
                if shown and cv2.getWindowProperty(
                        VIZ_WINDOW, cv2.WND_PROP_VISIBLE) < 0:
                    break                       # user closed the window
                cv2.imshow(VIZ_WINDOW, frame)
                shown = True
            except cv2.error:
                break                           # window closed / display gone
            except Exception as exc:
                print('[VIZ] render error (ignored):', exc)
        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (27, ord('q'), ord('Q')):
            break
    print('[VIZ] window closed -> car keeps driving without the window')


def run_server():
    """Serve the AutoDRIVE socket.io bridge. Runs in a background thread when
    the visualization is enabled (so the GUI can own the main thread), or in
    the main thread when it is disabled."""
    wsgi_app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), wsgi_app)


if __name__ == '__main__':
    threading.Thread(target=mapping_worker, daemon=True).start()
    if VIZ_ENABLED:
        # macOS: any GUI window must live on the MAIN thread, so the socket
        # server moves to a background thread and the visualization owns the
        # main thread. Closing the window only stops the viz - the car keeps
        # driving, and the main thread idles to keep the process alive.
        threading.Thread(target=run_server, daemon=True).start()
        viz_mainloop()
        print('[VIZ] visualization stopped; the car keeps driving (Ctrl-C to exit)')
        while True:
            time.sleep(3600)
    else:
        run_server()
