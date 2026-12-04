"""Run on the edge computer (the Raspberry Pi the arm and wrist camera are plugged into).

Serves the arm and camera to the laptop, which uses them when config/robot.yaml has `edge.host` set.
Device paths, resolution and port come from this computer's copy of config/robot.yaml; the calibration
and arm settings are sent by the laptop on each connect. Ctrl-C stops the arm (it holds) and exits.

usage: edge_server.py [--host 0.0.0.0] [--port 7101]
"""

import argparse
import logging
import signal
import sys
from pathlib import Path

from so101_zero_shot.config import RobotConfig
from so101_zero_shot.edge.server import EdgeServer, RawWristCamera

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--host", default="0.0.0.0", help="address to listen on (default: every interface)")
ap.add_argument("--port", type=int, default=None, help="default: edge.port in config/robot.yaml")
ap.add_argument("--state-dir", type=Path, default=Path.home() / ".cache" / "so101_edge")
ap.add_argument("-v", "--verbose", action="store_true")
args = ap.parse_args()
logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

cfg = RobotConfig.load()
camera = RawWristCamera(cfg.camera_device, cfg.camera_width, cfg.camera_height, cfg.camera_fps)
server = EdgeServer(cfg.port, camera, args.state_dir)


def _stop(signum, _frame):
    logging.info("signal %d: stopping the arm and exiting", signum)
    server.shutdown()
    sys.exit(0)


signal.signal(signal.SIGINT, _stop)
signal.signal(signal.SIGTERM, _stop)
server.serve(args.host, args.port or cfg.edge_port)
