#!/usr/bin/env python
"""tune_pids.py - tune the steering & speed PIDs on clean synthetic tracks.

The real track is twisty, so a bad gain just looks "a bit wobbly" and you
cannot tell which PID caused it. This harness drives a simulated car on a
STRAIGHT LINE (step response: push the car off the line, watch it recover)
and a CIRCLE (cornering + speed) using the EXACT same controller code from
example_f1tenth.py (steer_pid / speed_to_throttle / pursuit_control). So the
gains you tune here transfer directly to the simulator.

Usage (run from the autodrive_py folder, in the autodrive_env):
  ./autodrive_env/bin/python tune_pids.py                 # straight-line tests
  ./autodrive_env/bin/python tune_pids.py circle          # circle speed test
  ./autodrive_env/bin/python tune_pids.py --kp 1.5 --kd 0.2 --ki 0.1
  ./autodrive_env/bin/python tune_pids.py circle --kp-speed 0.3 --ki-speed 0.15
  ./autodrive_env/bin/python tune_pids.py --pid --kd 0.3    # force the PID on
  ./autodrive_env/bin/python tune_pids.py --no-pid          # force proportional

Read the printed metrics:
  STRAIGHT (offset test)
    settle_time   = seconds until |CTE| < 0.05 m and stays there (want <= 2.5)
    overshoot     = meters PAST the line before stabilizing (want <= 0.10)
    rms_cte       = mean |CTE| after settling (want <= 0.03 m)
    steer_flips   = steering sign changes after settling (0-4 fine; >6 means
                    oscillating -> lower STEER_KP, raise STEER_KD, or raise
                    LOOKAHEAD_GAIN)
  STRAIGHT (heading test)
    max_cte       = biggest lateral error when starting aimed 0.2 rad off
                    (want <= 0.15 m; if it blows up, the D term is too weak)
  CIRCLE
    v_err_mean    = mean |target - actual| (want <= 0.3 m/s)
    steer_std     = spread of steering (a circle needs CONSTANT steer; high
                    std means the steering PID is fighting itself)
    cte_mean      = mean lateral error (want <= 0.05 m)

Counterintuitive result the circle test exposes: STEER_KI > 0 makes cte_mean
WORSE on curves (~0.15 m), not better. Pure pursuit with an integral drives
its bearing error to zero, so the car aims straight at the lookahead point
and follows a chord that sits ~Ld^2/(2R) inside the circle. Keep KI = 0 and
let P+D track the line (it measures ~0.02 m on the same circle).
"""

import argparse
import math

import numpy as np
import matplotlib
matplotlib.use('Agg')                       # save PNGs, never open windows
import matplotlib.pyplot as plt

import example_f1tenth as ctrl              # the REAL controller. Safe to
                                            # import: the socket server only
                                            # starts under __main__.

# ---------------------------------------------------------------------------
# 1. Car plant model - a rough 1:10 AutoDRIVE car (values from f110.ini)
# ---------------------------------------------------------------------------
WHEELBASE = 0.55    # m
DELTA_MAX = 0.43    # rad - steering commands are normalized to this
ACCEL_MAX = 3.0     # m/s^2 at full throttle (lower if the sim car is weaker)
DRAG_COEF = 0.55    # 1/s - v_dot = throttle*ACCEL_MAX - DRAG_COEF*v
V_TOP     = 4.92    # m/s top speed (same as V_MAX in the controller)
DT        = 0.02    # 50 Hz control tick, like the simulator bridge

# ---------------------------------------------------------------------------
# 2. Synthetic racelines
# ---------------------------------------------------------------------------
def make_straight(length=60.0, v=3.0, spacing=0.05):
    """Open straight line along +x at y=0, constant target speed. The test
    only runs ~15 s (~45 m) so the car never reaches the end and the closed-
    loop modulo wrap in the controller never triggers."""
    n = int(length / spacing)
    xs = np.arange(n) * spacing
    ys = np.zeros(n)
    vs = np.full(n, v)
    return xs, ys, vs

def make_circle(radius=4.0, v=2.5, spacing=0.05):
    """Closed circle, CCW. A circle is the perfect speed test: it needs a
    CONSTANT steering angle, so any wiggling in the steering signal is the
    steering PID misbehaving, not the track."""
    n = int(2 * math.pi * radius / spacing)
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    xs = radius * np.cos(th)
    ys = radius * np.sin(th)
    vs = np.full(n, v)
    return xs, ys, vs

# ---------------------------------------------------------------------------
# 3. Simulator (bicycle model) running the REAL controller
# ---------------------------------------------------------------------------
def run_sim(track, x0, y0, h0, v0, seconds, label):
    """Drive the simulated car with the real pursuit_control for `seconds`.
    Returns time / cte / steering / throttle / speed logs."""
    xs, ys, vs = track
    ctrl.RACELINE_X = xs                    # point the controller at our track
    ctrl.RACELINE_Y = ys
    ctrl.RACELINE_V = vs
    ctrl.RACELINE_N = len(xs)

    # Reset the controller's accumulated state (integral, filters, timers).
    ctrl._steer_pid.update(i=0.0, prev_err=None, prev_t=None, d=0.0,
                           prev_heading=None, err_sign=0.0, prev_cmd=0.0)
    ctrl._speed_pid['i'] = 0.0
    ctrl._yaw_prev['raw'] = None    # reset the yaw unwrapper too

    # The controller measures dt with time.time(); in this offline sim the
    # wall clock advances almost nothing between the 750 ticks, so we patch
    # it with a fake clock that advances DT per tick. Without this the rate
    # limit and integral would effectively freeze (they scale with dt).
    fake_t = [1000.0]
    _orig_time = ctrl.time.time
    ctrl.time.time = lambda: fake_t[0]

    n = int(seconds / DT)
    x, y, h, v = x0, y0, h0, v0
    t_l, cte_l, steer_l, thr_l, v_l, x_l, y_l = ([] for _ in range(7))
    for k in range(n):
        fake_t[0] += DT
        steer, throttle, _ = ctrl.pursuit_control(x, y, h, v)
        _, cte = ctrl.nearest_raceline_point(x, y)      # real nearest-point fn
        # plant: throttle accelerates, drag slows, bicycle kinematics turn
        v = min(max(v + (throttle * ACCEL_MAX - DRAG_COEF * v) * DT, 0.0), V_TOP)
        h += (v / WHEELBASE) * math.tan(steer * DELTA_MAX) * DT
        x += v * math.cos(h) * DT
        y += v * math.sin(h) * DT
        t_l.append(k * DT); cte_l.append(cte); steer_l.append(steer)
        thr_l.append(throttle); v_l.append(v); x_l.append(x); y_l.append(y)
    ctrl.time.time = _orig_time            # restore the real clock
    return dict(t=np.array(t_l), cte=np.array(cte_l), steer=np.array(steer_l),
                thr=np.array(thr_l), v=np.array(v_l), x=np.array(x_l),
                y=np.array(y_l))

def metrics_straight(res, settle_band=0.05, hold_s=1.0):
    """Settle time, overshoot, post-settle RMS CTE, steering sign flips."""
    cte = res['cte']
    hold_n = int(hold_s / DT)
    settled = None
    for k in range(len(cte) - hold_n):
        if np.all(np.abs(cte[k:k + hold_n]) < settle_band):
            settled = k
            break
    if settled is None:
        return None
    # overshoot: biggest |CTE| after the car first CROSSES the line
    crossings = np.where(np.diff(np.sign(cte)) != 0)[0]
    first_x = crossings[0] if len(crossings) else settled
    overshoot = float(np.max(np.abs(cte[first_x:settled]))) if settled > first_x else 0.0
    rms_cte = float(np.sqrt(np.mean(cte[settled:] ** 2)))
    late = res['steer'][int(len(res['steer']) * 0.6):]
    # Only count sign changes where BOTH neighbors are real commands (above
    # FLIP_MIN). The discrete controller dithers at ~1e-5 around zero once
    # settled (sign flips every tick) but the car is dead-center - counting
    # those as oscillation made every gain set look like a failure.
    FLIP_MIN = 0.02
    mag = np.abs(late)
    flips = int(np.sum((np.diff(np.sign(late)) != 0)
                       & (mag[1:] > FLIP_MIN) & (mag[:-1] > FLIP_MIN)))
    return dict(settle_s=settled * DT, overshoot_m=overshoot,
                rms_cte_m=rms_cte, flips=flips)

def metrics_circle(res, warmup_frac=0.4):
    """Mean |speed error|, steering spread, mean CTE - over the warmed-up tail."""
    k0 = int(len(res['t']) * warmup_frac)
    return dict(v_err=np.mean(np.abs(ctrl.RACELINE_V[0] - res['v'][k0:])),
                steer_std=float(np.std(res['steer'][k0:])),
                cte_mean=float(np.mean(np.abs(res['cte'][k0:]))))

def plot(res, track, title, path):
    """2x2 figure: path, CTE, speed, steering."""
    xs, ys, vs = track
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    ax[0, 0].plot(xs, ys, '-', color='0.6', lw=2, label='raceline')
    ax[0, 0].plot(res['x'], res['y'], color='magenta', lw=1.5, label='driven')
    ax[0, 0].set_title('Path'); ax[0, 0].axis('equal'); ax[0, 0].legend()
    ax[0, 1].plot(res['t'], res['cte'])
    ax[0, 1].axhline(0.05, color='r', ls=':', lw=1)
    ax[0, 1].axhline(-0.05, color='r', ls=':', lw=1)
    ax[0, 1].set_title('Cross-track error (m)'); ax[0, 1].set_xlabel('t (s)')
    ax[1, 0].plot(res['t'], res['v'])
    ax[1, 0].axhline(vs[0], color='g', ls=':', lw=1, label=f'target {vs[0]:.1f}')
    ax[1, 0].set_title('Speed (m/s)'); ax[1, 0].legend()
    ax[1, 1].plot(res['t'], res['steer'])
    ax[1, 1].set_title('Steering command'); ax[1, 1].set_xlabel('t (s)')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f'  saved {path}')

# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Offline PID tuning harness')
    ap.add_argument('track', nargs='?', default='straight',
                    choices=['straight', 'circle'])
    ap.add_argument('--kp', type=float, default=None, help='STEER_KP')
    ap.add_argument('--ki', type=float, default=None, help='STEER_KI')
    ap.add_argument('--kd', type=float, default=None, help='STEER_KD')
    ap.add_argument('--steer-gain', type=float, default=None,
                    help='STEER_GAIN (only used when the PID is off)')
    ap.add_argument('--lookahead-base', type=float, default=None)
    ap.add_argument('--lookahead-gain', type=float, default=None)
    ap.add_argument('--kp-speed', type=float, default=None, help='SPEED_KP')
    ap.add_argument('--ki-speed', type=float, default=None, help='SPEED_KI')
    law = ap.add_mutually_exclusive_group()
    law.add_argument('--pid', action='store_true',
                     help='force the steering PID on for this run')
    law.add_argument('--no-pid', action='store_false', dest='pid',
                     help='force the proportional law for this run')
    ap.set_defaults(pid=None)
    args = ap.parse_args()

    overrides = {'STEER_KP': args.kp, 'STEER_KI': args.ki, 'STEER_KD': args.kd,
                 'STEER_GAIN': args.steer_gain,
                 'LOOKAHEAD_BASE': args.lookahead_base,
                 'LOOKAHEAD_GAIN': args.lookahead_gain,
                 'SPEED_KP': args.kp_speed, 'SPEED_KI': args.ki_speed}
    for name, val in overrides.items():
        if val is not None:
            setattr(ctrl, name, val)
    if args.pid is not None:
        ctrl.USE_STEER_PID = args.pid

    print('=' * 66)
    if ctrl.USE_STEER_PID:
        print('Steering law: PID on bearing error'
              f'  KP={ctrl.STEER_KP}  KI={ctrl.STEER_KI}  KD={ctrl.STEER_KD}')
    else:
        print('Steering law: proportional  '
              f'STEER_GAIN={ctrl.STEER_GAIN} * sin(err)')
    print(f'  LOOKAHEAD_BASE={ctrl.LOOKAHEAD_BASE}  '
          f'LOOKAHEAD_GAIN={ctrl.LOOKAHEAD_GAIN}')
    print(f'  SPEED_KP={ctrl.SPEED_KP}  SPEED_KI={ctrl.SPEED_KI}')
    print('=' * 66)

    if args.track == 'straight':
        track = make_straight()
        # (a) lateral step: start 0.4 m off the line, aimed parallel to it
        res_a = run_sim(track, 0.0, 0.4, 0.0, 0.0, 15.0, 'offset test')
        ma = metrics_straight(res_a)
        plot(res_a, track, 'Straight - lateral offset step (0.4 m)', 'tune_straight_offset.png')
        print('\n[STRAIGHT - offset step]  start 0.4 m off the line')
        print(f'  settle_time = {ma["settle_s"]:5.2f} s   (want <= 2.5)')
        print(f'  overshoot   = {ma["overshoot_m"]:5.3f} m   (want <= 0.10)')
        print(f'  rms_cte     = {ma["rms_cte_m"]:5.3f} m   (want <= 0.03)')
        print(f'  steer_flips = {ma["flips"]:3d}   (0-4 good, >6 oscillating)')
        # (b) heading step: start ON the line, aimed 0.2 rad off
        res_b = run_sim(track, 0.0, 0.0, 0.2, 0.0, 15.0, 'heading test')
        mb = metrics_straight(res_b)
        plot(res_b, track, 'Straight - heading step (0.2 rad)', 'tune_straight_heading.png')
        print('\n[STRAIGHT - heading step]  start aimed 0.2 rad off')
        if mb is None:
            print('  never settled within 15 s - KP is too weak, raise it')
            mb = dict(settle_s=99.0, overshoot_m=99.0, rms_cte_m=99.0, flips=99)
        else:
            print(f'  settle_time = {mb["settle_s"]:5.2f} s   (want <= 2.5)')
            print(f'  max_cte     = {float(np.max(np.abs(res_b["cte"]))):5.3f} m'
                  '   (want <= 0.15)')
            print(f'  steer_flips = {mb["flips"]:3d}   (0-4 good, >6 oscillating)')
        ok = (ma['settle_s'] <= 2.5 and ma['overshoot_m'] <= 0.10
              and ma['rms_cte_m'] <= 0.03 and ma['flips'] <= 6
              and mb['settle_s'] <= 2.5
              and float(np.max(np.abs(res_b['cte']))) <= 0.15)
        print('\nVERDICT:', 'PASS - gains look good for the simulator'
              if ok else 'FAIL - see the metrics above and adjust')
    else:
        track = make_circle()
        res = run_sim(track, 4.0, 0.0, math.pi / 2.0, 0.0, 20.0, 'circle')
        mc = metrics_circle(res)
        plot(res, track, 'Circle r=4 m - constant steering expected',
             'tune_circle.png')
        print('\n[CIRCLE r=4 m, target 2.5 m/s]')
        print(f'  v_err_mean  = {mc["v_err"]:5.3f} m/s   (want <= 0.30)')
        print(f'  steer_std   = {mc["steer_std"]:5.3f}   (want <= 0.06; '
              'high = steering PID fighting)')
        print(f'  cte_mean    = {mc["cte_mean"]:5.3f} m   (want <= 0.05)')
        ok = mc['v_err'] <= 0.30 and mc['steer_std'] <= 0.06 and mc['cte_mean'] <= 0.05
        print('\nVERDICT:', 'PASS - gains look good for the simulator'
              if ok else 'FAIL - see the metrics above and adjust')

if __name__ == '__main__':
    main()
