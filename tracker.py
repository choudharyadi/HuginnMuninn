#!/usr/bin/env python
"""
tracker.py — Minimal AutoDRIVE F1TENTH raceline tracker.

Pure pursuit steering + speed PI with braking + corner preview.
No mapping, no visualization, no phase logic — just drive the line.
"""

import socketio
import eventlet
import eventlet.wsgi
from flask import Flask
import autodrive
import numpy as np
import math
import time

# ── Car ───────────────────────────────────────────────────────────────────
f1tenth_1 = autodrive.F1TENTH()
f1tenth_1.id = 'V1'

# ── Server ────────────────────────────────────────────────────────────────
sio = socketio.Server()
app = Flask(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# TUNING KNOBS — change these, nothing else
# ═══════════════════════════════════════════════════════════════════════════

RACELINE_PATH  = 'my_track copy 6.raceline'   # CSV: x_m, y_m, vx_mps, psi_rad
REVERSE        = True                          # flip direction
YAW_SIGN       = 1.0                           # +1 or -1 if steering mirrors

LA_BASE   = 0.3      # lookahead at standstill (m)
LA_GAIN   = 0.45     # + m of lookahead per m/s of speed
LA_V_DIST = 3.0                # now measured from the car

V_MAX     = 4.92     # top speed at full throttle (m/s)
SPD_KP    = 0.30     # speed P gain
SPD_KI    = 0.12     # speed I gain (trim the steady-state error)
SPD_FF    = 1.0      # feedforward weight

STEER_KP  = 1.8      # steering per rad of bearing error (pure pursuit)
L = 0.33
          # F1TENTH wheelbase (m)

# ═══════════════════════════════════════════════════════════════════════════

# ── Yaw unwrap (handles both [0,2π) and accumulating yaw) ─────────────────
_yaw_prev = None

def heading_rad(raw):
    global _yaw_prev
    if _yaw_prev is not None:
        while raw - _yaw_prev > math.pi:
            raw -= 2 * math.pi
        while raw - _yaw_prev < -math.pi:
            raw += 2 * math.pi
    _yaw_prev = raw
    return (raw + math.pi) % (2 * math.pi) - math.pi

# ── Load raceline ─────────────────────────────────────────────────────────
data = np.loadtxt(RACELINE_PATH, delimiter=',', ndmin=2)

RX, RY, RV = data[:, 0], data[:, 1], data[:, 2]
if REVERSE:
    RX, RY, RV = RX[::-1], RY[::-1], RV[::-1]
RV = np.clip(RV, 4.0, V_MAX)   # 1.0 = slowest you'll ever ask for
RN = len(RX)
seg = np.hypot(np.diff(RX, append=RX[0]), np.diff(RY, append=RY[0]))
THEO = float(np.sum(seg / np.maximum(RV, 0.2)))   # seconds, lower bound
print(f'[TRACKER] theoretical best lap ≈ {THEO:.2f}s')
print(f'[TRACKER] {RN} points, speed range {RV.min():.2f}–{RV.max():.2f} m/s')

# ── Helpers ───────────────────────────────────────────────────────────────
def nearest(x, y):
    d2 = (RX - x)**2 + (RY - y)**2
    i = int(np.argmin(d2))
    return i, float(np.sqrt(d2[i]))

def lookahead_idx(start_i, dist):
    traveled = 0.0
    j = start_i
    for _ in range(RN):
        nxt = (j + 1) % RN
        traveled += math.hypot(RX[nxt] - RX[j], RY[nxt] - RY[j])
        j = nxt
        if traveled >= dist:
            break
    return j

# ── Speed PI (with braking) ───────────────────────────────────────────────
_spd_i = 0.0

def speed_to_throttle(v_tgt, v_act):
    global _spd_i
    err = v_tgt - v_act
    _spd_i = np.clip(_spd_i + SPD_KI * err, -0.4, 0.4)
    ff = SPD_FF * v_tgt / V_MAX
    return float(np.clip(ff + SPD_KP * err + _spd_i, -1.0, 1.0))

# ── Speed estimator (position delta, low-passed) ──────────────────────────
ALPHA = 0.15
_se = {'t': None, 'v': 0.0, 'px': 0.0, 'py': 0.0}

def estimate_speed(x, y):
    now = time.time()
    if _se['t'] is None:
        _se['t'], _se['px'], _se['py'] = now, x, y
        return 0.0
    dt = now - _se['t']
    _se['t'] = now
    if dt <= 0.0 or dt > 0.5:
        _se['px'], _se['py'] = x, y
        return _se['v']
    v = math.hypot(x - _se['px'], y - _se['py']) / dt
    _se['v'] = ALPHA * v + (1 - ALPHA) * _se['v']
    _se['px'], _se['py'] = x, y
    return _se['v']

# ── Corner preview: walk ahead, return the slowest speed in that window ───
def preview_speed(start_i, v_raw):
    v = v_raw
    pi = start_i
    d = 0.0
    for _ in range(RN):
        nxt = (pi + 1) % RN
        d += math.hypot(RX[nxt] - RX[pi], RY[nxt] - RY[pi])
        pi = nxt
        v = min(v, RV[pi])
        if d >= LA_V_DIST:
            break
    return v

# ── Status print (once per second) ────────────────────────────────────────
_last_print = 0.0

def status(tick, ni, ti, steer, thr, v_act, v_tgt):
    global _last_print
    now = time.time()
    if now - _last_print >= 1.0:
        _last_print = now
        print(f'[t={tick:5d}] ni={ni:3d} ti={ti:3d}  '
              f'steer={steer:+.2f}  thr={thr:+.2f}  '
              f'v={v_act:.2f}  v_tgt={v_tgt:.2f}  err={v_tgt-v_act:+.2f}')

# ═══════════════════════════════════════════════════════════════════════════
# CONTROLLER — you write the body of this function
# ═══════════════════════════════════════════════════════════════════════════

_tick = 0

def my_controller(x, y, yaw):
    """
    Called every Bridge tick (~50 Hz).
    Returns (steering, throttle):  steering in [-1, 1],  throttle in [-1, 1].
    Negative throttle = brake.
    """
    global _tick
    _tick += 1

    # ── Pure pursuit ──────────────────────────────────────────────────
    heading = YAW_SIGN * heading_rad(yaw)
    v_act   = estimate_speed(x, y)

    lookahead = LA_BASE + LA_GAIN * abs(v_act)
    ni, _     = nearest(x, y)
    ti        = lookahead_idx(ni, lookahead)

    tx, ty = RX[ti], RY[ti]
    bearing = math.atan2(ty - y, tx - x)          # world angle to target
    err     = math.atan2(math.sin(bearing - heading),
                         math.cos(bearing - heading))   # wrapped
    steering = float(np.clip( STEER_KP * math.atan(2.0 * L * math.sin(err) / max(lookahead, 0.3)),-1.0, 1.0))
    # ── Speed with corner preview ─────────────────────────────────────
    v_tgt = preview_speed(ni, RV[ni])   # was preview_speed(ti, RV[ti])
    throttle = speed_to_throttle(v_tgt, v_act)

    # ── Print once per second ─────────────────────────────────────────
    status(_tick, ni, ti, steering, throttle, v_act, v_tgt)

    return steering, throttle

# ═══════════════════════════════════════════════════════════════════════════
# Bridge — DO NOT EDIT (telemetry in → commands out)
# ═══════════════════════════════════════════════════════════════════════════

@sio.on('connect')
def connect(sid, environ):
    print('Connected to AutoDRIVE Simulator!')

@sio.on('Bridge')
def bridge(sid, data):
    if not data:
        return
    f1tenth_1.parse_data(data, verbose=False)

    x   = float(f1tenth_1.position[0])
    y   = float(f1tenth_1.position[1])
    yaw = float(f1tenth_1.orientation_euler_angles[2])

    steering, throttle = my_controller(x, y, yaw)

    f1tenth_1.steering_command = steering
    f1tenth_1.throttle_command = throttle
    try:
        sio.emit('Bridge', data=f1tenth_1.generate_commands(verbose=False))
    except Exception as e:
        print(e)

# ═══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    wsgi = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), wsgi)