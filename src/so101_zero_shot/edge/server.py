"""Edge server: runs on the computer the arm and wrist camera are plugged into (scripts/edge_server.py).

It owns the real SO101Arm and the camera and answers calls from the laptop (edge/client.py). Whole
motions (move_to, set_gripper) run here, so the 50 Hz control loop and the sag correction never wait on
the network. Camera frames are forwarded as the JPEG bytes the camera sends (no decode / re-encode), with
their timestamps on this computer's clock, the same clock that stamps the joint readings.

Every connection gets its own thread, so a stop sent while a move is running is handled at once. The
laptop sends a heartbeat several times a second; if it goes quiet while the arm is connected (laptop
crashed, Wi-Fi dropped), the arm is stopped and holds where it is, and further motion is refused until the
laptop calls clear_stop.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from ..hardware.camera import CameraError, WristCamera
from ..hardware.feetech import MotorCalibration
from ..hardware.so101 import MotionStopped, SO101Arm, save_calibration
from .protocol import ProtocolError, jsonable, recv_msg, send_msg

logger = logging.getLogger(__name__)

HEARTBEAT_TIMEOUT_S = 2.0
JPEG_FALLBACK_QUALITY = 90
_BUS_METHODS = {"read", "write", "sync_read", "sync_write", "enable_torque", "disable_torque"}
_ARM_MOTION = {"move_to", "set_gripper"}


class RawWristCamera(WristCamera):
    """WristCamera that keeps each frame as the camera's own MJPEG bytes instead of decoding it."""

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise CameraError(f"could not open camera {self.device!r}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # V4L2 + MJPG: read() returns the compressed bytes
        ok, frame = cap.read()
        img = None if not ok or frame is None else to_bgr(frame)
        if img is None:
            cap.release()
            raise CameraError(f"camera {self.device!r} opened but returned no frame")
        if img.shape[:2] != (self.height, self.width):
            cap.release()
            raise CameraError(f"camera {self.device!r} gave {img.shape[1]}x{img.shape[0]}, "
                              f"requested {self.width}x{self.height}")
        if not self._apply_exposure(cap, self._exposure):
            cap.release()
            raise CameraError(f"camera {self.device!r} rejected exposure={self._exposure}")
        return cap


def to_bgr(frame: np.ndarray) -> np.ndarray | None:
    """A frame from RawWristCamera (JPEG bytes, or already BGR if the backend decoded anyway) as BGR."""
    if frame.ndim == 3:
        return frame
    return cv2.imdecode(frame.reshape(-1), cv2.IMREAD_COLOR)


def to_jpeg(frame: np.ndarray) -> bytes:
    if frame.ndim == 3:  # the backend ignored CONVERT_RGB=0: encode it ourselves
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_FALLBACK_QUALITY])
        if not ok:
            raise CameraError("could not encode the frame")
        return buf.tobytes()
    return frame.tobytes()


class EdgeServer:
    def __init__(self, arm_port: str, camera: WristCamera, state_dir: Path,
                 heartbeat_timeout_s: float = HEARTBEAT_TIMEOUT_S):
        self.arm_port, self.camera = arm_port, camera
        self.state_dir = Path(state_dir)
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.arm: SO101Arm | None = None
        self._arm_lock = threading.Lock()  # connect/disconnect only; SO101Arm locks the bus itself
        self._camera_on = False
        self._camera_lock = threading.Lock()
        self._last_beat: float | None = None
        self.link_lost = False
        self._running = False
        self.session = uuid.uuid4().hex  # new on every start: tells the laptop its clock sync is stale

    # ------------------------------------------------------------------ serving
    def serve(self, host: str, port: int) -> None:
        self._running = True
        threading.Thread(target=self._watchdog, name="edge-watchdog", daemon=True).start()
        srv = socket.create_server((host, port), reuse_port=False)
        logger.info("edge server listening on %s:%d", host, port)
        try:
            while self._running:
                conn, addr = srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                threading.Thread(target=self._handle, args=(conn, addr), daemon=True,
                                 name=f"edge-{addr[0]}:{addr[1]}").start()
        finally:
            srv.close()

    def shutdown(self) -> None:
        """Stop serving: the arm stops and holds (torque stays on, as when a local script exits)."""
        self._running = False
        if self.arm is not None:
            self.arm.request_stop()
            try:
                self.arm.hold()
                self.arm.disconnect(disable_torque=False)
            except Exception as e:  # noqa: BLE001 - best effort on the way out
                logger.warning("arm shutdown: %s", e)
        if self._camera_on:
            self.camera.disconnect()

    def _handle(self, conn: socket.socket, addr) -> None:
        logger.info("client %s:%d connected", *addr)
        with conn:
            while True:
                try:
                    req, _ = recv_msg(conn)
                except (ProtocolError, OSError, ValueError) as e:
                    logger.info("client %s:%d gone (%s)", addr[0], addr[1], e)
                    return
                method, kw = str(req.get("m", "")), dict(req.get("kw") or {})
                blob = None
                try:
                    result, blob = self.dispatch(method, kw)
                    reply = {"ok": True, "result": result}
                except Exception as e:  # noqa: BLE001 - every failure goes back to the caller
                    if not isinstance(e, (MotionStopped, CameraError, ValueError)):
                        logger.warning("%s failed: %s: %s", method, type(e).__name__, e)
                    reply, blob = {"ok": False, "error": type(e).__name__, "msg": str(e)}, None
                try:
                    send_msg(conn, reply, blob)
                except OSError as e:
                    logger.info("client %s:%d gone while replying (%s)", addr[0], addr[1], e)
                    return

    def _watchdog(self) -> None:
        while self._running:
            time.sleep(0.1)
            beat, arm = self._last_beat, self.arm
            if arm is None or beat is None or self.link_lost:
                continue
            if time.monotonic() - beat > self.heartbeat_timeout_s:
                self.link_lost = True
                arm.request_stop()
                logger.warning("no heartbeat from the laptop for %.1f s: arm stopped, holding", self.heartbeat_timeout_s)

    # ------------------------------------------------------------------ calls
    def dispatch(self, method: str, kw: dict) -> tuple[object, bytes | None]:
        if method == "ping":
            self._last_beat = time.monotonic()
            return {"t": time.monotonic(), "link_lost": self.link_lost, "session": self.session}, None
        group, _, name = method.partition(".")
        if group == "camera":
            return self._camera_call(name, kw)
        if group == "arm" and name == "connect":
            return self._arm_connect(**kw), None
        arm = self.arm
        if arm is None:
            raise RuntimeError("arm not connected on the edge server")
        if group == "bus":
            if name not in _BUS_METHODS:
                raise ValueError(f"unknown bus call {name!r}")
            return jsonable(getattr(arm.bus, name)(**kw)), None
        if group != "arm":
            raise ValueError(f"unknown call {method!r}")
        if name in _ARM_MOTION and self.link_lost:
            raise MotionStopped("the edge server lost the laptop's heartbeat and stopped the arm; call clear_stop")
        if name == "disconnect":
            with self._arm_lock:
                self.arm = None
                arm.disconnect(disable_torque=bool(kw.get("disable_torque", True)))
            return None, None
        if name == "read_joints_stamped":
            t0 = time.monotonic()
            q = arm.read_joints()
            return {"t": (t0 + time.monotonic()) / 2, "q": jsonable(q)}, None
        if name == "move_to":
            kw["joints_deg"] = np.asarray(kw["joints_deg"], dtype=float)
            return jsonable(arm.move_to(**kw)), None
        if name == "clear_stop":
            self.link_lost = False
            arm.clear_stop()
            return None, None
        if name == "read_state":
            pos, load = arm.read_state(**kw)
            return [jsonable(pos), jsonable(load)], None
        if name in {"read_joints", "read_gripper", "last_command", "set_gripper", "hold", "request_stop",
                    "emergency_torque_off"}:
            return jsonable(getattr(arm, name)(**kw)), None
        if name == "status":
            return {"estopped": arm.estopped, "stop": arm.stop_event.is_set(), "link_lost": self.link_lost}, None
        raise ValueError(f"unknown arm call {name!r}")

    def _arm_connect(self, calibration: dict, joint_limits_deg: dict, max_speed_deg_s: float, control_hz: float,
                     joint_offsets_deg: dict, gripper_inverted: bool, enable_torque: bool = True) -> None:
        """(Re)connect with the laptop's calibration and settings, so the laptop stays the one source of truth."""
        with self._arm_lock:
            if self.arm is not None:
                try:
                    self.arm.disconnect(disable_torque=False)  # a new client takes over; connect() re-checks torque
                except Exception as e:  # noqa: BLE001
                    logger.warning("closing the previous arm connection: %s", e)
                self.arm = None
            self.state_dir.mkdir(parents=True, exist_ok=True)
            cal_path = self.state_dir / "so101_calibration.json"
            save_calibration(cal_path, {m: MotorCalibration(**c) for m, c in calibration.items()})
            arm = SO101Arm(self.arm_port, cal_path, {m: tuple(v) for m, v in joint_limits_deg.items()} or None,
                           float(max_speed_deg_s), float(control_hz), joint_offsets_deg=joint_offsets_deg,
                           gripper_inverted=bool(gripper_inverted))
            arm.connect(enable_torque=bool(enable_torque))
            self.link_lost = False
            self._last_beat = time.monotonic()
            self.arm = arm
            logger.info("arm connected (torque %s)", "on" if enable_torque else "off")

    def _camera_call(self, name: str, kw: dict) -> tuple[object, bytes | None]:
        if name == "connect":
            with self._camera_lock:
                if not self._camera_on:
                    self.camera.connect(warmup_s=float(kw.get("warmup_s", 1.0)))
                    self._camera_on = True
            return None, None
        if name == "disconnect":
            with self._camera_lock:
                if self._camera_on:
                    self.camera.disconnect()
                    self._camera_on = False
            return None, None
        if not self._camera_on:
            raise CameraError("camera not connected on the edge server")
        if name == "set_exposure":
            self.camera.set_exposure(kw.get("value"))
            return None, None
        if name == "read":
            frame, stamp = self.camera.read(newer_than=kw.get("newer_than"), timeout_s=float(kw.get("wait_s", 1.0)))
            return {"t": stamp, "reconnects": self.camera.reconnects}, to_jpeg(frame)
        raise ValueError(f"unknown camera call {name!r}")
