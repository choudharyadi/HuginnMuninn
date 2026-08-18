#!/usr/bin/env python

import socketio
import eventlet
from flask import Flask
import autodrive
import numpy as np

# Initialize vehicle
f1tenth_1 = autodrive.F1TENTH()
f1tenth_1.id = 'V1'

# Initialize server
sio = socketio.Server()
app = Flask(__name__)

# --------------------------------------------------------------------------
# Follow-the-gap tuning knobs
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

        # 6. Send commands
        f1tenth_1.throttle_command = throttle
        f1tenth_1.steering_command = steering

        json_msg = f1tenth_1.generate_commands(verbose=False)
        try:
            sio.emit('Bridge', data=json_msg)
        except Exception as exception_instance:
            print(exception_instance)


if __name__ == '__main__':
    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)
