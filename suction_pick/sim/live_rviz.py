"""Live 3D view of the continuous pick in simulation: `python run_qr.py --sim` (or `--sim --execute`).

While the loop runs on the digital twin (sim/twin.py), a background thread publishes to RViz2, 20 times a second:
  * the real FR10 model (robot/fr10/fr10.urdf) at the twin robot's CURRENT joint angles
  * the bin board and its virtual walls (the same bin the planner uses)
  * every parcel in the bin (its own colour), the one in the gripper (follows the cups), and the numbered boxes
  * the suction cups (green = suction ON) and a text line: phase, parcels left, delivered
Uses the same topics / RViz config as `python run.py sim` (sim/rviz.py).
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

import numpy as np


def ensure_ros() -> None:
    """Call FIRST (before any thread starts): re-runs this command inside the ROS 2 environment if needed.
    The simulation needs no network: ROS 2 talks only on this computer, with Fast DDS (the CycloneDDS config of the
    robot setup binds to the wired port eno1, which fails while that cable is unplugged). RViz2 inherits this."""
    os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    from suction_pick.sim.rviz import _ensure_ros
    _ensure_ros()


class LiveRviz:
    def __init__(self, robot, scene, bin_height: float, hz: float = 20.0, open_rviz: bool = True):
        self.robot, self.scene, self.bin_height, self.hz, self.open_rviz = robot, scene, bin_height, hz, open_rviz
        self.phase = "starting"
        self._stop = threading.Event()
        self._thread = None
        self._rviz = None

    def set_phase(self, label: str) -> None:
        self.phase = str(label)

    def start(self) -> "LiveRviz":
        self._thread = threading.Thread(target=self._run, name="live-rviz", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self._rviz is not None and self._rviz.poll() is None:
            self._rviz.terminate()

    # ------------------------------------------------------------------------------------------------
    def _launch_rviz(self):
        from suction_pick.settings.paths import RVIZ_LOG
        from suction_pick.sim.rviz import write_rviz_config
        # OpenCV's bundled Qt sets Qt paths in this process; RViz must not inherit them
        env = {k: v for k, v in os.environ.items() if not k.startswith(("QT_", "QTWEBENGINE"))}
        RVIZ_LOG.parent.mkdir(parents=True, exist_ok=True)
        c = np.asarray(self.scene.bin["corners_base"], float).mean(axis=0) / 1000.0
        focus = (c[0] / 2, c[1] / 2, 0.35)
        dist = max(2.0, 1.6 * float(np.hypot(c[0], c[1])) + 0.8)
        yaw = float(np.arctan2(c[1], c[0])) + np.pi / 2
        self._rviz = subprocess.Popen(["rviz2", "-d", str(write_rviz_config(focus, dist, yaw))],
                                      stdout=open(RVIZ_LOG, "w"), stderr=subprocess.STDOUT, env=env)
        print("[SIM] RViz2 started: the robot, the bin and the parcels move live with the simulation")

    def _run(self):
        try:
            import rclpy
            from geometry_msgs.msg import TransformStamped
            from rclpy.node import Node
            from rclpy.qos import DurabilityPolicy, QoSProfile
            from std_msgs.msg import String
            from tf2_ros import TransformBroadcaster
            from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
            from visualization_msgs.msg import Marker, MarkerArray
            from suction_pick.sim.rviz import MarkerFactory, joint_tf, robot_description, static_markers
        except ImportError as exc:
            print(f"[SIM] no 3D view (ROS 2 not available: {exc}). The simulation itself still runs.")
            return
        try:
            if not rclpy.ok():
                rclpy.init()
            node = Node("suction_sim_live")
        except Exception as exc:                               # noqa: BLE001
            print(f"[SIM] no 3D view: {exc}")
            return
        pub_m = node.create_publisher(MarkerArray, "/suction_sim/markers", 10)
        pub_d = node.create_publisher(String, "/robot_description",
                                      QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        pub_d.publish(String(data=robot_description()))
        tf_static = StaticTransformBroadcaster(node)
        t = TransformStamped()
        t.header.stamp = node.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "world", "base_link"
        t.transform.rotation.w = 1.0
        tf_static.sendTransform(t)
        tf_arm = TransformBroadcaster(node)
        mf = MarkerFactory(lambda: node.get_clock().now().to_msg())

        class _Args:
            bin_height = self.bin_height
        statics = static_markers(mf, {"bin": self.scene.bin}, _Args)
        clear = MarkerArray()
        m = Marker()
        m.action = Marker.DELETEALL
        clear.markers.append(m)
        pub_m.publish(clear)
        if self.open_rviz:
            self._launch_rviz()
        prev_ids = set()
        try:
            while not self._stop.is_set() and rclpy.ok():
                q = list(self.robot.robot_state_pkg.jt_cur_pos)
                tf_arm.sendTransform(joint_tf(q, node.get_clock().now().to_msg()))
                arr = MarkerArray()
                dynamic, ids = self._dynamic(mf, Marker)
                for pid in prev_ids - ids:                     # parcels that were delivered: remove them
                    gone = mf.make("parcels", pid, Marker.CUBE, (0, 0, 0))
                    gone.action = Marker.DELETE
                    arr.markers.append(gone)
                prev_ids = ids
                arr.markers += statics + dynamic
                pub_m.publish(arr)
                rclpy.spin_once(node, timeout_sec=0)
                time.sleep(1.0 / self.hz)
        except Exception as exc:                               # noqa: BLE001 - the view must never stop the loop
            print(f"[SIM] 3D view stopped: {exc}")
        finally:
            try:
                node.destroy_node()
                rclpy.try_shutdown()
            except Exception:                                  # noqa: BLE001
                pass

    def _dynamic(self, mf, Marker):
        from scipy.spatial.transform import Rotation
        from suction_pick.sim.twin import SUCTION_TOOL
        out, ids = [], set()
        T_tcp = self.robot.tcp_T(SUCTION_TOOL)
        held = self.scene.is_held()
        objs = self.scene.render_objects(T_tcp)
        for k, (p, T) in enumerate(objs):
            in_hand = held and k == len(objs) - 1
            qx, qy, qz, qw = Rotation.from_matrix(T[:3, :3]).as_quat()
            b, g, r = [v / 255.0 for v in p.bgr[:3]]
            pid = int(p.id) if p.id else 1000 + k
            ids.add(pid)
            out.append(mf.make("parcels", pid, Marker.CUBE, T[:3, 3], (qx, qy, qz, qw), p.size, (r, g, b, 1.0)))
            if in_hand:
                out.append(mf.make("parcels", 9000, Marker.CUBE, T[:3, 3], (qx, qy, qz, qw), p.size + 6,
                                   (0.1, 1.0, 0.2, 0.25)))
                ids.add(9000)
        # suction cups (green while the suction holds a parcel)
        R = T_tcp[:3, :3]
        tcp = T_tcp[:3, 3]
        col = (0.1, 0.9, 0.2, 1.0) if held else (0.15, 0.15, 0.15, 1.0)
        z = R[:, 2]
        quat = Rotation.from_matrix(R).as_quat()
        for i, sgn in enumerate((-1, 1)):
            out.append(mf.make("cups", i, Marker.CYLINDER, tcp + R @ [sgn * 35.0, 0, -5.0], quat, (30, 30, 10), col))
        out.append(mf.make("cups", 5, Marker.CYLINDER, tcp - z * 60.0, quat, (90, 90, 100), (0.6, 0.6, 0.65, 0.9)))
        txt = (f"{self.phase}\nsuction {'ON - holding a parcel' if held else 'off'}   "
               f"in bin: {self.scene.parcels_in_bin()}   delivered: {self.scene.delivered()}")
        out.append(mf.make("text", 0, Marker.TEXT_VIEW_FACING, (0, 0, 1300), scale_mm=(1, 1, 45),
                           color=(1, 1, 1, 1), text=txt))
        return out, ids
