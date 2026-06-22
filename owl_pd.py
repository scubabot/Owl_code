#!/usr/bin/env python3
"""
owl_pd.py

WORLD position PD-controller → PX4 BODY cmd_vel

What it does:
- Reads WORLD position from OptiTrack (PoseStamped)
- Computes position error to desired (x,y,z) in WORLD
- PD-controller in WORLD: v_world = Kp*e + Kd*de/dt (with optional slow-radius scaling on BOTH terms)
- Converts WORLD (ENU) velocity -> PX4 local (NED)
- Rotates NED -> BODY using PX4 odometry quaternion (VehicleOdometry)
- (Optional) slew/accel limit on BODY command (per-axis)
- Clips ONLY the BODY commanded velocity (per-axis, and optional magnitude clip)
- Publishes /owl/cmd_vel (BODY frame)
- Logs:
    * world velocities (raw PD output) ✅ NOT CLIPPED
    * rotated body raw velocity        ✅ NOT CLIPPED
    * final published body velocity    ✅ CLIPPED (and optionally slewed)
    * measured body velocity from PX4 odom

=====================================================================
HOW TO RUN IN TERMINAL (OWL):

python3 owl_pd.py \
  --pose-topic /vvhub_body_wrt_fixed/pose \
  --x 0.19 --y -0.14 --z -0.26 \
  --kp-x 0.6 --kp-y 0.6 --kp-z 0.6 \
  --kd-x 0.0 --kd-y 0.0 --kd-z 0.0 \
  --v-clip-body 0.3 \
  --clip-body-mag \
  --pos-tol 0.05 --slow-radius 0.20 \
  --a-clip 0.8 \
  --warmup 1.0 --hz 50 \
  --logfile /home/root/pd_owl.csv

NOTE:
- Change ONLY --pose-topic if OptiTrack rigid body name changes
- PX4 topics are already fixed for OWL:
    /owl/fmu/...
=====================================================================
"""

#!/usr/bin/env python3

import csv
import time
import math
import argparse

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from geometry_msgs.msg import PoseStamped, Twist
from px4_msgs.msg import VehicleOdometry


def qos_reliable(depth=10):
    q = QoSProfile(depth=depth)
    q.history = HistoryPolicy.KEEP_LAST
    q.reliability = ReliabilityPolicy.RELIABLE
    q.durability = DurabilityPolicy.VOLATILE
    return q


def qos_best_effort(depth=10):
    q = QoSProfile(depth=depth)
    q.history = HistoryPolicy.KEEP_LAST
    q.reliability = ReliabilityPolicy.BEST_EFFORT
    q.durability = DurabilityPolicy.VOLATILE
    return q


def quat_to_R_body_to_world(w, x, y, z):
    R = [[0.0] * 3 for _ in range(3)]

    R[0][0] = 1 - 2 * (y * y + z * z)
    R[0][1] = 2 * (x * y - z * w)
    R[0][2] = 2 * (x * z + y * w)

    R[1][0] = 2 * (x * y + z * w)
    R[1][1] = 1 - 2 * (x * x + z * z)
    R[1][2] = 2 * (y * z - x * w)

    R[2][0] = 2 * (x * z - y * w)
    R[2][1] = 2 * (y * z + x * w)
    R[2][2] = 1 - 2 * (x * x + y * y)

    return R


def Rt_times_v(R, v):
    return [
        R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2],
        R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
        R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2],
    ]


def rigid_to_drone_body(vx, vy, vz):
    return vx, vy, vz


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def slew_limit(v_prev, v_target, dv_max):
    dv = v_target - v_prev
    dv = clamp(dv, -dv_max, dv_max)
    return v_prev + dv


def clip_body_per_axis(vx, vy, vz, vclip):
    return (
        clamp(vx, -vclip, vclip),
        clamp(vy, -vclip, vclip),
        clamp(vz, -vclip, vclip),
    )


def clip_body_magnitude(vx, vy, vz, vclip):
    mag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if mag <= 1e-9 or mag <= vclip:
        return vx, vy, vz
    s = vclip / mag
    return vx * s, vy * s, vz * s


class WorldToBodyCmd(Node):
    def __init__(self, args):
        super().__init__("opti_world_to_px4_body_cmd")

        self.x_des = args.x
        self.y_des = args.y
        self.z_des = args.z

        self.kp_x = args.kp_x
        self.kp_y = args.kp_y
        self.kp_z = args.kp_z

        self.kd_x = args.kd_x
        self.kd_y = args.kd_y
        self.kd_z = args.kd_z

        self.v_clip_body = args.v_clip_body
        self.clip_body_mag = args.clip_body_mag

        self.pos_tol = args.pos_tol
        self.slow_radius = args.slow_radius if args.slow_radius is not None else (4.0 * self.pos_tol)

        self.a_clip = args.a_clip

        self.warmup_s = args.warmup
        self.hz = args.hz
        self.dt = 1.0 / self.hz

        self.pub = self.create_publisher(Twist, args.cmd_vel_topic, qos_reliable())

        # Important: vvhub pose is usually BEST_EFFORT
        self.create_subscription(PoseStamped, args.pose_topic, self.pose_cb, qos_best_effort())
        self.create_subscription(VehicleOdometry, args.odom_topic, self.odom_cb, qos_best_effort())

        self.x_w = self.y_w = self.z_w = 0.0
        self.q_w, self.q_x, self.q_y, self.q_z = 1.0, 0.0, 0.0, 0.0

        self.have_pose = False
        self.have_odom = False

        self.vN_m = self.vE_m = self.vD_m = 0.0

        self.latched = False
        self.hold = False
        self.t_start = time.time()

        self.vx_b_last = 0.0
        self.vy_b_last = 0.0
        self.vz_b_last = 0.0

        self.ex_last = 0.0
        self.ey_last = 0.0
        self.ez_last = 0.0

        self.f = open(args.logfile, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow([
            "t","phase","x","y","z","x_des","y_des","z_des",
            "ex","ey","ez","e_norm_xy","e_norm_xyz",
            "dex","dey","dez",
            "q_w","q_x","q_y","q_z",
            "vx_w_actual","vy_w_actual","vz_w_actual",
            "vx_rigid","vy_rigid","vz_rigid",
            "vx_body","vy_body","vz_body",
            "vx_body_raw","vy_body_raw","vz_body_raw",
            "vx_body_m","vy_body_m","vz_body_m",
        ])
        self.f.flush()

        self.timer = self.create_timer(self.dt, self.loop)

    def pose_cb(self, msg):
        p = msg.pose.position
        self.x_w, self.y_w, self.z_w = p.x, p.y, p.z

        q = msg.pose.orientation
        n = math.sqrt(q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z)

        if n > 1e-9:
            self.q_w = q.w / n
            self.q_x = q.x / n
            self.q_y = q.y / n
            self.q_z = q.z / n

        self.have_pose = True

    def odom_cb(self, msg):
        self.vN_m, self.vE_m, self.vD_m = msg.velocity
        self.have_odom = True

    def publish_cmd(self, vx, vy, vz):
        msg = Twist()
        msg.linear.x = vx
        msg.linear.y = vy
        msg.linear.z = vz
        self.pub.publish(msg)

    def loop(self):
        t = time.time() - self.t_start

        if not self.have_pose or not self.have_odom:
            self.get_logger().info(
                f"WAITING pose={self.have_pose} odom={self.have_odom}",
                throttle_duration_sec=1.0
            )
            self.publish_cmd(0.0, 0.0, 0.0)
            return

        if (not self.latched) and (t >= self.warmup_s):
            self.latched = True
            self.ex_last = self.x_des - self.x_w
            self.ey_last = self.y_des - self.y_w
            self.ez_last = self.z_des - self.z_w

        ex = self.x_des - self.x_w
        ey = self.y_des - self.y_w
        ez = self.z_des - self.z_w

        e_norm_xy = math.sqrt(ex*ex + ey*ey)
        e_norm_xyz = math.sqrt(ex*ex + ey*ey + ez*ez)

        R_opti = quat_to_R_body_to_world(self.q_w, self.q_x, self.q_y, self.q_z)

        vx_bm, vy_bm, vz_bm = Rt_times_v(R_opti, [self.vN_m, self.vE_m, self.vD_m])

        if not self.latched:
            self.publish_cmd(0.0, 0.0, 0.0)
            return

        if self.hold:
            self.publish_cmd(0.0, 0.0, 0.0)
            return

        if e_norm_xyz <= self.pos_tol:
            self.hold = True
            self.publish_cmd(0.0, 0.0, 0.0)
            return

        scale = clamp(e_norm_xyz / self.slow_radius, 0.0, 1.0) if self.slow_radius > 1e-6 else 1.0

        dex = (ex - self.ex_last) / self.dt
        dey = (ey - self.ey_last) / self.dt
        dez = (ez - self.ez_last) / self.dt

        self.ex_last, self.ey_last, self.ez_last = ex, ey, ez

        vx_w = (self.kp_x * ex + self.kd_x * dex) * scale
        vy_w = (self.kp_y * ey + self.kd_y * dey) * scale
        vz_w = (self.kp_z * ez + self.kd_z * dez) * scale

        # WORLD -> RIGID BODY using OptiTrack quaternion
        vx_r, vy_r, vz_r = Rt_times_v(R_opti, [vx_w, vy_w, vz_w])

        # RIGID BODY -> DRONE BODY using fixed mapping
        vx_b_raw, vy_b_raw, vz_b_raw = rigid_to_drone_body(vx_r, vy_r, vz_r)

        if self.a_clip > 0.0:
            dv_max = self.a_clip * self.dt
            vx_b = slew_limit(self.vx_b_last, vx_b_raw, dv_max)
            vy_b = slew_limit(self.vy_b_last, vy_b_raw, dv_max)
            vz_b = slew_limit(self.vz_b_last, vz_b_raw, dv_max)
        else:
            vx_b, vy_b, vz_b = vx_b_raw, vy_b_raw, vz_b_raw

        vx_b, vy_b, vz_b = clip_body_per_axis(vx_b, vy_b, vz_b, self.v_clip_body)

        if self.clip_body_mag:
            vx_b, vy_b, vz_b = clip_body_magnitude(vx_b, vy_b, vz_b, self.v_clip_body)

        self.w.writerow([
            f"{t:.3f}", "track",
            f"{self.x_w:.3f}", f"{self.y_w:.3f}", f"{self.z_w:.3f}",
            f"{self.x_des:.3f}", f"{self.y_des:.3f}", f"{self.z_des:.3f}",
            f"{ex:.3f}", f"{ey:.3f}", f"{ez:.3f}",
            f"{e_norm_xy:.3f}", f"{e_norm_xyz:.3f}",
            f"{dex:.3f}", f"{dey:.3f}", f"{dez:.3f}",
            f"{self.q_w:.6f}", f"{self.q_x:.6f}", f"{self.q_y:.6f}", f"{self.q_z:.6f}",
            f"{vx_w:.3f}", f"{vy_w:.3f}", f"{vz_w:.3f}",
            f"{vx_r:.3f}", f"{vy_r:.3f}", f"{vz_r:.3f}",
            f"{vx_b:.3f}", f"{vy_b:.3f}", f"{vz_b:.3f}",
            f"{vx_b_raw:.3f}", f"{vy_b_raw:.3f}", f"{vz_b_raw:.3f}",
            f"{vx_bm:.3f}", f"{vy_bm:.3f}", f"{vz_bm:.3f}",
        ])
        self.f.flush()

        self.vx_b_last, self.vy_b_last, self.vz_b_last = vx_b, vy_b, vz_b
        self.publish_cmd(vx_b, vy_b, vz_b)


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--pose-topic", default="/vvhub_body_wrt_fixed/pose")
    p.add_argument("--odom-topic", default="/owl/fmu/out/vehicle_odometry")
    p.add_argument("--cmd-vel-topic", default="/owl/cmd_vel")

    p.add_argument("--x", type=float, required=True)
    p.add_argument("--y", type=float, required=True)
    p.add_argument("--z", type=float, required=True)

    p.add_argument("--kp-x", type=float, default=0.6)
    p.add_argument("--kp-y", type=float, default=0.6)
    p.add_argument("--kp-z", type=float, default=0.6)

    p.add_argument("--kd-x", type=float, default=0.0)
    p.add_argument("--kd-y", type=float, default=0.0)
    p.add_argument("--kd-z", type=float, default=0.0)

    p.add_argument("--v-clip-body", dest="v_clip_body", type=float, default=0.3)
    p.add_argument("--clip-body-mag", action="store_true")

    p.add_argument("--pos-tol", type=float, default=0.05)
    p.add_argument("--slow-radius", type=float, default=None)

    p.add_argument("--a-clip", type=float, default=0.0)

    p.add_argument("--warmup", type=float, default=1.0)
    p.add_argument("--hz", type=float, default=50.0)
    p.add_argument("--logfile", default="/home/root/pd_owl.csv")

    args = p.parse_args()

    rclpy.init()
    node = WorldToBodyCmd(args)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_cmd(0.0, 0.0, 0.0)
        node.f.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()