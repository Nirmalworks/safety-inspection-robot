"""Path traces for the dashboard map: where the robot went according to three estimates, to show drift.

  wheel : wheel odometry only (/odom_raw twist, integrated here: dead reckoning, drifts)
  ekf   : EKF (/odom: wheel velocities + IMU yaw rate, robot_localization; smoother, still drifts)
  amcl  : map pose (TF map -> base_footprint: EKF corrected by AMCL matching the lidar to the saved map)

All three start at the same point: when the trace starts (or is reset), the wheel and EKF poses are
anchored to the current map pose, and from then on they are NOT corrected. The distance between the
wheel / EKF trace and the AMCL trace is the drift that AMCL removes. Plain Python (no ROS), so it can be
tested on a laptop.
"""
import math
import threading
import time


def compose(a, b):
    """pose a (x, y, yaw) then pose b expressed in a's frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


class Traces:
    STEP = 0.04          # m between stored points
    MAX = 4000           # points per trace

    def __init__(self):
        self.lock = threading.Lock()
        self.wheel_pose, self.wheel_t = (0.0, 0.0, 0.0), None
        self.ekf_pose = None
        self.reset()

    def reset(self):
        with getattr(self, 'lock', threading.Lock()):
            self.anchor = None                       # (map0, inv(ekf0), inv(wheel0))
            self.pts = {'amcl': [], 'ekf': [], 'wheel': []}
            self.hist = []                           # [t, ekf drift, wheel drift]
            self.dist, self.t0, self.last_hist = 0.0, time.time(), 0.0

    def on_wheel(self, stamp, vx, vy, wz):
        """Integrate the wheel twist (robot frame) = wheel-only dead reckoning."""
        with self.lock:
            if self.wheel_t is not None:
                dt = min(max(stamp - self.wheel_t, 0.0), 0.5)
                x, y, th = self.wheel_pose
                th_mid = th + 0.5 * wz * dt
                self.wheel_pose = (x + (vx * math.cos(th_mid) - vy * math.sin(th_mid)) * dt,
                                   y + (vx * math.sin(th_mid) + vy * math.cos(th_mid)) * dt, th + wz * dt)
            self.wheel_t = stamp

    def on_ekf(self, x, y, yaw):
        with self.lock:
            self.ekf_pose = (x, y, yaw)

    def tick(self, map_pose):
        """Call a few times per second with the map pose (or None)."""
        if map_pose is None or self.ekf_pose is None:
            return
        with self.lock:
            if self.anchor is None:                  # wheel trace only if /odom_raw is publishing
                self.anchor = (tuple(map_pose), inverse(self.ekf_pose),
                               inverse(self.wheel_pose) if self.wheel_t is not None else None)
            m0, ie, iw = self.anchor
            est = {'amcl': tuple(map_pose), 'ekf': compose(m0, compose(ie, self.ekf_pose))}
            if iw is not None:
                est['wheel'] = compose(m0, compose(iw, self.wheel_pose))
            for k, p in est.items():
                tr = self.pts[k]
                if not tr or math.hypot(p[0] - tr[-1][0], p[1] - tr[-1][1]) >= self.STEP:
                    if k == 'amcl' and tr:
                        self.dist += math.hypot(p[0] - tr[-1][0], p[1] - tr[-1][1])
                    tr.append([round(p[0], 3), round(p[1], 3)])
                    if len(tr) > self.MAX:
                        del tr[::2]
            self.cur = est
            t = time.time() - self.t0
            if t - self.last_hist >= 1.0:
                self.last_hist = t
                a = est['amcl']
                w = est.get('wheel')
                self.hist.append([round(t, 1), round(math.hypot(est['ekf'][0] - a[0], est['ekf'][1] - a[1]), 3),
                                  round(math.hypot(w[0] - a[0], w[1] - a[1]), 3) if w else None])
                if len(self.hist) > 1800:
                    del self.hist[:600]

    def snapshot(self):
        with self.lock:
            if self.anchor is None:
                return None
            a, e, w = self.cur['amcl'], self.cur['ekf'], self.cur.get('wheel')
            return {'amcl': list(self.pts['amcl']), 'ekf': list(self.pts['ekf']), 'wheel': list(self.pts['wheel']),
                    'drift': {'ekf_m': round(math.hypot(e[0] - a[0], e[1] - a[1]), 3),
                              'wheel_m': round(math.hypot(w[0] - a[0], w[1] - a[1]), 3) if w else None,
                              'ekf_yaw_deg': round(math.degrees(math.remainder(e[2] - a[2], 2 * math.pi)), 1),
                              'wheel_yaw_deg': round(math.degrees(math.remainder(w[2] - a[2], 2 * math.pi)), 1) if w else None,
                              'travelled_m': round(self.dist, 2)},
                    'hist': list(self.hist[-600:])}
