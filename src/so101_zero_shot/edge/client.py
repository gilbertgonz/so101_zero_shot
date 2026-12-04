"""Laptop side of the edge link: RemoteArm and RemoteCamera stand in for SO101Arm and WristCamera when the
hardware is plugged into the edge computer (config/robot.yaml `edge.host`; the server is edge/server.py).

- Each calling thread gets its own TCP connection, so a stop or emergency torque-off from the UI thread is
  never stuck behind a move running in another thread (the server also handles connections in parallel).
- A heartbeat thread pings the server a few times a second; the server stops the arm if the pings stop.
- Timestamps (camera frames, stamped joint reads) come from the edge computer's clock and are converted to
  this computer's time.monotonic() with an offset from the fastest recent ping. Frames and joints share
  that offset, so their relative timing (what MotionFrames needs) is exact even if the offset is a few ms off.
"""

from __future__ import annotations

import collections
import logging
import socket
import threading
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from ..hardware.camera import CameraError
from ..hardware.feetech import FeetechError
from ..hardware.so101 import CalibrationError, MotionStopped, SO101Arm, joint_limits_from_calibration, load_calibration
from .protocol import DEFAULT_PORT, ProtocolError, recv_msg, send_msg

logger = logging.getLogger(__name__)

HEARTBEAT_PERIOD_S = 0.25
CALL_TIMEOUT_S = 10.0
MOTION_TIMEOUT_S = 120.0
CONNECT_TIMEOUT_S = 5.0
REOPEN_AFTER_S = 3.0  # camera: no frames this long, ask the server to open it again
_CLOCK_SAMPLES = 40


class EdgeLinkError(FeetechError):
    """The edge server could not be reached or did not answer (callers treat it like a bus fault)."""


_ERRORS: dict[str, type[Exception]] = {
    "MotionStopped": MotionStopped, "FeetechError": FeetechError, "CameraError": CameraError,
    "CalibrationError": CalibrationError, "ValueError": ValueError,
}


class EdgeLink:
    """Calls to the edge server, one connection per thread, plus the heartbeat and clock offset."""

    def __init__(self, host: str, port: int = DEFAULT_PORT):
        self.host, self.port = host, port
        self._local = threading.local()
        self._socks: list[socket.socket] = []
        self._socks_lock = threading.Lock()
        self._clock: collections.deque[tuple[float, float]] = collections.deque(maxlen=_CLOCK_SAMPLES)  # (rtt, offset)
        self._clock_lock = threading.Lock()
        self._beat_stop = threading.Event()
        self._beat: threading.Thread | None = None
        self._users = 0
        self._users_lock = threading.Lock()
        self.session: str | None = None  # the server's id; changes when it restarts (Pi rebooted)

    # ------------------------------------------------------------------ connections
    def _sock(self) -> socket.socket:
        s = getattr(self._local, "sock", None)
        if s is None:
            try:
                s = socket.create_connection((self.host, self.port), timeout=CONNECT_TIMEOUT_S)
            except OSError as e:
                raise EdgeLinkError(f"cannot reach the edge server at {self.host}:{self.port} ({e})") from e
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._local.sock = s
            with self._socks_lock:
                self._socks.append(s)
        return s

    def _drop(self) -> None:
        s = getattr(self._local, "sock", None)
        self._local.sock = None
        if s is not None:
            with self._socks_lock:
                if s in self._socks:
                    self._socks.remove(s)
            try:
                s.close()
            except OSError:
                pass

    def call(self, method: str, timeout_s: float = CALL_TIMEOUT_S, **kw) -> tuple[object, bytes | None]:
        """Run `method` on the server and return (result, blob). Server-side errors are re-raised here as
        the same type (MotionStopped, FeetechError, CameraError, ValueError, ...); a broken or silent link
        raises EdgeLinkError (and the next call reconnects)."""
        s = self._sock()
        try:
            s.settimeout(timeout_s)
            send_msg(s, {"m": method, "kw": kw})
            reply, blob = recv_msg(s)
        except (OSError, ProtocolError, ValueError) as e:
            self._drop()
            raise EdgeLinkError(f"edge call {method} failed: {type(e).__name__}: {e}") from e
        if reply.get("ok"):
            return reply.get("result"), blob
        err, msg = str(reply.get("error")), str(reply.get("msg"))
        raise _ERRORS.get(err, RuntimeError)(msg if err in _ERRORS else f"{err} on the edge server: {msg}")

    # ------------------------------------------------------------------ clock + heartbeat
    def ping(self) -> dict:
        t0 = time.monotonic()
        res, _ = self.call("ping", timeout_s=2.0)
        t1 = time.monotonic()
        with self._clock_lock:
            if res.get("session") != self.session:
                if self.session is not None:
                    logger.warning("the edge server restarted; re-syncing the clock")
                self.session = res.get("session")
                self._clock.clear()  # its clock restarted too: old offsets are wrong
            self._clock.append((t1 - t0, (t0 + t1) / 2 - float(res["t"])))
        return res

    def to_local(self, edge_t: float) -> float:
        with self._clock_lock:
            if not self._clock:
                raise EdgeLinkError("no clock sync with the edge server yet")
            return edge_t + min(self._clock)[1]

    def to_edge(self, local_t: float) -> float:
        with self._clock_lock:
            if not self._clock:
                raise EdgeLinkError("no clock sync with the edge server yet")
            return local_t - min(self._clock)[1]

    def acquire(self) -> None:
        """Start the heartbeat (first user) after an initial clock sync."""
        with self._users_lock:
            self._users += 1
            if self._beat is not None:
                return
            for _ in range(10):
                self.ping()
            self._beat_stop.clear()
            self._beat = threading.Thread(target=self._heartbeat, name="edge-heartbeat", daemon=True)
            self._beat.start()

    def release(self) -> None:
        with self._users_lock:
            self._users = max(0, self._users - 1)
            if self._users or self._beat is None:
                return
            self._beat_stop.set()
            self._beat.join(timeout=2.0)
            self._beat = None
        with self._socks_lock:
            socks, self._socks = list(self._socks), []
        for s in socks:
            try:
                s.close()
            except OSError:
                pass
        self._local = threading.local()

    def _heartbeat(self) -> None:
        warned = False
        while not self._beat_stop.wait(HEARTBEAT_PERIOD_S):
            try:
                res = self.ping()
                if res.get("link_lost") and not warned:
                    logger.warning("the edge server lost our heartbeat and stopped the arm")
                warned = bool(res.get("link_lost"))
            except EdgeLinkError as e:
                logger.warning("edge heartbeat failed: %s", e)


_LINKS: dict[tuple[str, int], EdgeLink] = {}
_LINKS_LOCK = threading.Lock()


def edge_link(host: str, port: int = DEFAULT_PORT) -> EdgeLink:
    """The shared link to one server (arm and camera use the same heartbeat and clock offset)."""
    with _LINKS_LOCK:
        return _LINKS.setdefault((host, port), EdgeLink(host, port))


class RemoteBus:
    """The FeetechBus calls a few scripts make directly (enable torque, read a register), over the link."""

    def __init__(self, link: EdgeLink):
        self.link = link

    def _call(self, name: str, **kw):
        return self.link.call(f"bus.{name}", **kw)[0]

    def read(self, register: str, motor: str, num_retry: int = 2) -> int:
        return int(self._call("read", register=register, motor=motor, num_retry=num_retry))

    def write(self, register: str, motor: str, value: int, num_retry: int = 2) -> None:
        self._call("write", register=register, motor=motor, value=int(value), num_retry=num_retry)

    def sync_read(self, register: str, motors=None, num_retry: int = 2) -> dict[str, int]:
        res = self._call("sync_read", register=register, motors=None if motors is None else list(motors),
                         num_retry=num_retry)
        return {m: int(v) for m, v in res.items()}

    def sync_write(self, register: str, values: dict[str, int], num_retry: int = 1) -> None:
        self._call("sync_write", register=register, values={m: int(v) for m, v in values.items()}, num_retry=num_retry)

    def enable_torque(self, motors=None, num_retry: int = 2) -> None:
        self._call("enable_torque", motors=None if motors is None else list(motors), num_retry=num_retry)

    def disable_torque(self, motors=None, num_retry: int = 2) -> None:
        self._call("disable_torque", motors=None if motors is None else list(motors), num_retry=num_retry)


class RemoteArm(SO101Arm):
    """SO101Arm whose motions and reads run on the edge server. Unit conversions, soft limits and the
    calibration stay here (sent to the server on connect), so both sides agree on every angle."""

    def __init__(self, link: EdgeLink, calibration_path: Path, joint_limits_deg=None, max_speed_deg_s: float = 60.0,
                 control_hz: float = 50.0, joint_offsets_deg=None, gripper_inverted: bool = False):
        super().__init__("edge", calibration_path, joint_limits_deg, max_speed_deg_s, control_hz,
                         joint_offsets_deg=joint_offsets_deg, gripper_inverted=gripper_inverted)
        self.link = link
        self.bus = RemoteBus(link)
        self._acquired = False

    def _call(self, name: str, timeout_s: float = CALL_TIMEOUT_S, **kw):
        return self.link.call(f"arm.{name}", timeout_s=timeout_s, **kw)[0]

    def connect(self, enable_torque: bool = True) -> None:
        self.calibration = load_calibration(self.calibration_path)
        self.joint_limits = {**joint_limits_from_calibration(self.calibration, self.joint_offsets),
                             **self._limit_overrides}
        self.link.acquire()
        self._acquired = True
        try:
            self._call("connect", timeout_s=30.0, calibration={m: asdict(c) for m, c in self.calibration.items()},
                       joint_limits_deg=self._limit_overrides, max_speed_deg_s=self.max_speed_deg_s,
                       control_hz=self.control_hz, joint_offsets_deg=self.joint_offsets,
                       gripper_inverted=self.gripper_inverted, enable_torque=enable_torque)
        except Exception:
            self._release()
            raise
        self.stop_event.clear()
        self.estopped = False

    def disconnect(self, disable_torque: bool = True) -> None:
        try:
            self._call("disconnect", timeout_s=15.0, disable_torque=disable_torque)
        finally:
            self._release()

    def _release(self) -> None:
        if self._acquired:
            self._acquired = False
            self.link.release()

    def read_joints(self) -> np.ndarray:
        return np.asarray(self._call("read_joints"), dtype=float)

    def read_joints_stamped(self) -> tuple[float, np.ndarray]:
        res = self._call("read_joints_stamped")
        return self.link.to_local(float(res["t"])), np.asarray(res["q"], dtype=float)

    def read_gripper(self) -> float:
        return float(self._call("read_gripper"))

    def read_state(self, num_retry: int = 0) -> tuple[np.ndarray, np.ndarray]:
        pos, load = self._call("read_state", num_retry=num_retry)
        return np.asarray(pos, dtype=float), np.asarray(load, dtype=float)

    def last_command(self) -> np.ndarray:
        return np.array([np.nan if v is None else v for v in self._call("last_command")], dtype=float)

    def request_stop(self) -> None:
        self.stop_event.set()
        self._call("request_stop")

    def clear_stop(self) -> None:
        self._call("clear_stop")
        self.stop_event.clear()
        self.estopped = False

    def emergency_torque_off(self) -> None:
        self.estopped = True
        self.stop_event.set()
        self._call("emergency_torque_off")

    def hold(self) -> None:
        self._call("hold")

    def move_to(self, joints_deg: np.ndarray, gripper: float | None = None, speed_deg_s: float | None = None,
                settle_tol_deg: float = 0.7, settle_timeout_s: float = 2.0, compensate: bool = True,
                max_correction_deg: float = 10.0, correction_iters: int = 6) -> np.ndarray:
        target = np.asarray(joints_deg, dtype=float)
        self.check_limits(target)  # fail fast, before the network
        if self.stop_event.is_set():
            raise MotionStopped("motion stopped on request")
        err = self._call("move_to", timeout_s=MOTION_TIMEOUT_S, joints_deg=target.tolist(), gripper=gripper,
                         speed_deg_s=speed_deg_s, settle_tol_deg=settle_tol_deg, settle_timeout_s=settle_timeout_s,
                         compensate=compensate, max_correction_deg=max_correction_deg,
                         correction_iters=correction_iters)
        return np.asarray(err, dtype=float)

    def set_gripper(self, pct: float, duration_s: float = 0.6) -> float:
        if self.stop_event.is_set():
            raise MotionStopped("motion stopped on request")
        return float(self._call("set_gripper", timeout_s=MOTION_TIMEOUT_S, pct=float(pct), duration_s=float(duration_s)))


class RemoteCamera:
    """WristCamera stand-in: a background thread keeps fetching the newest frame from the edge server
    (JPEG bytes, decoded only when read), so read() returns at once like the local camera does."""

    def __init__(self, link: EdgeLink):
        self.link = link
        self.reconnects = 0
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._stamp = 0.0  # local clock
        self._decoded: tuple[float, np.ndarray] | None = None
        self._running = False
        self._thread: threading.Thread | None = None

    def connect(self, warmup_s: float = 1.0) -> None:
        self.link.acquire()
        try:
            self.link.call("camera.connect", timeout_s=30.0 + warmup_s, warmup_s=warmup_s)
        except Exception:
            self.link.release()
            raise
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="edge-camera", daemon=True)
        self._thread.start()
        if not self.wait_until_streaming(10.0):
            self.disconnect()
            raise CameraError("connected, but no frames arrived from the edge server")

    def _loop(self) -> None:
        last_edge_t, failing_since = None, None
        while self._running:
            try:
                res, jpeg = self.link.call("camera.read", timeout_s=5.0, newer_than=last_edge_t, wait_s=1.0)
            except (CameraError, EdgeLinkError) as e:
                logger.debug("edge frame fetch failed: %s", e)
                failing_since = failing_since or time.monotonic()
                if time.monotonic() - failing_since > REOPEN_AFTER_S:
                    # No frames for a while: the server may have restarted (camera closed, clock reset).
                    # Opening the camera again is a no-op if it is already open on the server.
                    try:
                        self.link.call("camera.connect", timeout_s=30.0, warmup_s=1.0)
                        logger.info("edge camera re-opened")
                    except Exception as e2:  # noqa: BLE001 - try again later
                        logger.debug("edge camera re-open failed: %s", e2)
                    last_edge_t, failing_since = None, None
                time.sleep(0.05)
                continue
            except Exception as e:  # noqa: BLE001 - keep the stream alive whatever happens
                logger.warning("edge frame fetch failed: %s: %s", type(e).__name__, e)
                time.sleep(0.2)
                continue
            if jpeg is None:
                continue
            failing_since = None
            last_edge_t = float(res["t"])
            try:
                stamp = self.link.to_local(last_edge_t)
            except EdgeLinkError:
                continue
            with self._lock:
                self._jpeg, self._stamp = jpeg, stamp
                self.reconnects = int(res.get("reconnects", 0))

    def set_exposure(self, value: float | None) -> None:
        self.link.call("camera.set_exposure", value=value)

    def read(self, newer_than: float | None = None, timeout_s: float = 8.0) -> tuple[np.ndarray, float]:
        """(BGR frame, timestamp on this computer's time.monotonic()), like WristCamera.read."""
        if not self._running:
            raise CameraError("camera not connected")
        deadline = time.monotonic() + timeout_s
        while True:
            with self._lock:
                jpeg, stamp, decoded = self._jpeg, self._stamp, self._decoded
            if jpeg is not None and (newer_than is None or stamp > newer_than):
                if decoded is not None and decoded[0] == stamp:
                    return decoded[1].copy(), stamp
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise CameraError("could not decode a frame from the edge server")
                with self._lock:
                    self._decoded = (stamp, img)
                return img.copy(), stamp
            if time.monotonic() > deadline:
                raise CameraError(f"no new frame from the edge server within {timeout_s}s")
            time.sleep(0.005)

    def wait_until_streaming(self, timeout_s: float) -> bool:
        try:
            self.read(newer_than=time.monotonic(), timeout_s=timeout_s)
            return True
        except CameraError:
            return False

    def read_fresh(self, settle_s: float = 0.15) -> np.ndarray:
        t = time.monotonic() + settle_s
        time.sleep(settle_s)
        return self.read(newer_than=t)[0]

    def disconnect(self) -> None:
        was_running, self._running = self._running, False
        if self._thread is not None:
            self._thread.join(timeout=6.0)
            self._thread = None
        if not was_running:
            return
        try:
            self.link.call("camera.disconnect", timeout_s=10.0)
        except Exception as e:  # noqa: BLE001 - the server may already be gone
            logger.warning("edge camera disconnect: %s", e)
        finally:
            self.link.release()

    def __enter__(self) -> RemoteCamera:
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()
