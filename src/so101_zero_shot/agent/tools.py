"""The agent's tools: perception and skills behind a JSON function-calling interface.

Each tool call is one step in the UI plan; tools made of several motions (pick_up) show their parts as
sub-steps ("t3.descend", ...). Expected failures (not found, unreachable, missed, declined) come back to
the model as a failed result with the reason, so it can try something else; Stop / E-stop and crashes
propagate to the session, which ends the run and returns the arm to rest.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..grasping.runner import STEPS_CLICK, GraspRunner
from ..perception.locate import PerceptionError
from ..perception.scene import Scene, SceneObject
from ..skills import Session, SkillFailed, Skills, add_step

logger = logging.getLogger(__name__)

SUBSTEP_LABELS = {**dict(STEPS_CLICK), "look": "Take a photo and find objects", "move": "Move the gripper"}
# Centre first (most accurate; it sets the numbers), then left and right (-pan turns toward +y = left).
LOOK_AROUND = (("centre", 0.0), ("left", -30.0), ("right", 30.0))
# Look-around views tilt the wrist this much further down than the scan pose: at the scan pose the gripper
# jaw hides the table closest to the robot (x below about 20 cm), where the closest object usually is.
LOOK_TILT_DEG = 12.0
MAX_LOOK_AROUNDS = 2  # the model's own three-view looks; more finds nothing new in a still scene
MAX_WAYPOINTS = 12
PATH_SHORT_M = 0.015  # ending further than this from the last point = blocked on the way
HAND_NEAR_M = 0.12  # a gripper path this close to a seen hand asks the person first
PLACE_EDGE_M = 0.02  # place_at(on=...) keeps the held object's centre this far inside the base's edge
RESTING_RISE_M = 0.01  # something on top of a base sticks up at least this far above it (else it is part of it, e.g. a lid)
GRASP_TRIES = 2  # pick_up tries this often before reporting a miss


def _fn(name: str, description: str, props: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props or {}, "required": required or []}}}


ID = {"type": "string", "description": 'object number from the scene list, e.g. "3", or a hand, e.g. "H1"'}
TOOL_SPECS = [
    _fn("look_around", "Scan the table from three camera angles (left, centre, right) and refresh the numbered "
        "scene list. Use it when something you need is not in the list or things may have moved. what: a thing "
        "the list is missing, to also search for by name (e.g. \"bowl\").",
        {"what": {"type": "string"}}),
    _fn("look_at", "Move the camera close to one object or hand and measure it again (more accurate position, "
        "size and name).", {"id": ID}, ["id"]),
    _fn("find_hands", "Look for human hands in front of the robot (from the scan pose). Only for requests that involve a person's hand (e.g. a high five, handing something to someone); other looks do not search for hands until this is called."),
    _fn("pick_up", "Grasp an object from above and lift it; the robot keeps holding it. One object at a time.",
        {"id": ID}, ["id"]),
    _fn("place_at", "Put the held object down: on top of another object (on = its number), or at a point (x_cm, "
        "y_cm in the base frame) on the table or on whatever stands there. Says what it was set down on.",
        {"x_cm": {"type": "number"}, "y_cm": {"type": "number"}, "on": ID}),
    _fn("move_gripper", "Move the gripper's fingertips through a list of points, in straight lines from one point to "
        "the next (it first travels high to the first point). Points are [x, y, z] in cm in the base frame, z = "
        "height above the table. Optionally open or close the gripper at the end; opening while holding an "
        "object lets go of it. Use it for any motion the other tools do not cover.",
        {"waypoints": {"type": "array", "description": "e.g. [[20, 0, 10], [25, 0, 10]]",
                       "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
         "gripper": {"type": "string", "enum": ["open", "close"]}}, ["waypoints"]),
    _fn("go_home", "Move the arm back to its home pose, above the table with the camera looking at it."),
    _fn("finish", "End the task: say whether it was done and give a short message for the person.",
        {"success": {"type": "boolean"}, "message": {"type": "string"}}, ["success", "message"]),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOL_SPECS]


@dataclass
class ToolResult:
    ok: bool
    text: str  # what the model reads
    image: Path | None = None  # a new marked camera view to show the model
    done: bool = False  # finish was called
    detail: dict = field(default_factory=dict)  # shown in the UI step


class _Prefixed:
    """Reporter view for one tool call: sub-step ids get a "<tool step>." prefix and appear on first use."""

    def __init__(self, rep, prefix: str):
        self.rep, self.prefix = rep, prefix
        self._added: set[str] = set()
        self.open: set[str] = set()  # sub-steps started and not finished (closed as failed if the tool fails)

    def _id(self, step_id):
        sid = f"{self.prefix}.{step_id}"
        if sid not in self._added:
            self._added.add(sid)
            add_step(self.rep, sid, "    " + SUBSTEP_LABELS.get(step_id, step_id))
        return sid

    def add_step(self, step_id, label):
        add_step(self.rep, step_id, label)

    def step(self, step_id, status, message="", detail=None, images=None):
        sid = self._id(step_id)
        (self.open.add if status == "active" else self.open.discard)(sid)
        self.rep.step(sid, status, message, detail, images)

    def __getattr__(self, name):  # log, confirm, choose, pick, event
        return getattr(self.rep, name)


class Toolbox:
    def __init__(self, runner: GraspRunner, scene: Scene, session: Session, skills: Skills,
                 approve_hand: bool = True, approve_grasp: bool = True):
        self.runner, self.scene, self.s, self.sk = runner, scene, session, skills
        self.approve_hand, self.approve_grasp = approve_hand, approve_grasp
        self.picked_id: str | None = None  # scene id of the held object
        # Hands are only searched for once the model asks (find_hands): an extra VLM pass on every look that
        # most tasks do not need. After that, every look keeps them up to date (people move).
        self.track_hands = False
        self._views = 0
        self.look_arounds = 0

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict, step_id: str) -> ToolResult:
        fn = getattr(self, f"t_{name}", None)
        if name not in TOOL_NAMES or fn is None:
            return ToolResult(False, f"unknown tool {name!r}; tools: {', '.join(TOOL_NAMES)}")
        return self._run(fn, args, step_id, name)

    def _run(self, fn, args: dict, step_id: str, name: str = "") -> ToolResult:
        rep = self.s.rep
        sub = self.s.rep = _Prefixed(rep, step_id)
        try:
            try:
                inspect.signature(fn).bind(**(args or {}))
            except TypeError as e:  # the model's arguments do not fit the tool (a TypeError inside is a bug)
                return ToolResult(False, f"bad arguments for {name or fn.__name__}: {e}")
            return fn(**(args or {}))
        except (KeyError, SkillFailed, PerceptionError) as e:
            for sid in sub.open:  # the part that was running when it failed
                rep.step(sid, "failed", str(e).strip('"')[:200])
            return ToolResult(False, str(e).strip('"'))
        finally:
            self.s.rep = rep
            self.s.current = step_id
            self.s.home_via_scan = True  # the arm may be anywhere: go home through the scan pose

    def _obj(self, ref) -> SceneObject:
        return self.scene.get(ref)

    def _scene_text(self) -> str:
        return "Scene now:\n" + self.scene.describe() + self._holding_text()

    def _holding_text(self) -> str:
        """What the gripper holds and how far it hangs below the fingertips (move_gripper moves the
        fingertips, so a held object's bottom is this much lower)."""
        h = self.sk.held
        if h is None or self.picked_id is None:
            return ""
        return f"\nHolding {self.picked_id}: its bottom hangs about {h.hang_m * 100:.0f} cm below the fingertips."

    # ------------------------------------------------------------------ perception
    def _look(self, q_cmd: np.ndarray | None, tag: str, hands: bool | None = None, also: str | None = None):
        self._views += 1
        self.s.begin("look", q_cmd)
        img, q, views = self.sk.look(q_cmd, f"{tag}{self._views}")
        self.sk.save_photo(img, f"{tag}{self._views}")
        hands = self.track_hands if hands is None else hands
        view = self.scene.observe(img, q, self.sk.gripper_pct, hands=hands, views=views, also=also)
        path = self.s.out / f"{tag}{self._views}_marks.jpg"
        cv2.imwrite(str(path), view.marked_bgr)
        self.s.log.setdefault("views", []).append({"tag": f"{tag}{self._views}", "joints_deg": q,
                                                   "detected": view.detections, "failures": view.failures,
                                                   "seen": [o.name for o in view.objects]})
        self.s.rep.step("look", "done", f"{len(view.objects)} found",
                        {"seen": [o.name for o in view.objects], "detected": view.detections,
                         "not_measured": view.failures}, [path])
        return view, path

    def t_look_around(self, what=None) -> ToolResult:
        if self.look_arounds >= MAX_LOOK_AROUNDS:
            return ToolResult(False, f"Already looked around {self.look_arounds} times; another look will not find "
                                     "anything new. Whatever is still not in the scene list is not on the table: "
                                     "call finish with success false and say so.")
        self.look_arounds += 1
        return self._look_around(also=str(what).strip() or None if what else None)

    def check_scene(self, step_id: str) -> ToolResult:
        """Check the gripper, then look at the table from the centre view only (before planning, after an
        action, before accepting finish): the scene list is updated from what is seen now, and what that view
        should have seen but did not is dropped. About a third of a look around; not counted against the
        model's look_around budget."""
        dropped = self.check_grip()
        res = self._run(self._look_around, {"sides": LOOK_AROUND[:1]}, step_id, "check_scene")
        if dropped:
            res.text = dropped + "\n" + res.text
        self.s.log.setdefault("checks", []).append({"step": step_id, "text": res.text})
        return res

    def _look_around(self, sides=LOOK_AROUND, also: str | None = None) -> ToolResult:
        held = self.scene.held_object()
        since = self.scene.views
        panels, seen, views = [], [], []
        for side, pan in sides:
            view, _ = self._look(self.sk.scan + np.array([pan, 0, 0, LOOK_TILT_DEG, 0]), "look", also=also)
            panels.append((side, cv2.resize(view.marked_bgr, (640, 480))))
            seen += [o.name for o in view.objects if o.name not in seen]
            views.append(view)
        if held is not None:
            held.held = True
        gone = self.scene.prune_unseen(since, views)
        order = [p for name in ("left", "centre", "right") for p in panels if p[0] == name]
        mosaic = np.hstack([img for _, img in order])
        for i, (t, _) in enumerate(order):
            cv2.putText(mosaic, t, (i * 640 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        path = self.s.out / f"look_around{self._views}.jpg"
        cv2.imwrite(str(path), mosaic)
        text = (f"Looked {', '.join(t for t, _ in order).replace(', right', ' and right')}; "
                f"saw {', '.join(seen) or 'nothing'}.")
        if gone:
            text += f" No longer seen where they were (moved, dropped or knocked away): {', '.join(gone)}."
        return ToolResult(True, text + "\n" + self._scene_text(), path, detail={"seen": seen, "gone": gone})

    def t_look_at(self, id) -> ToolResult:
        o = self._obj(id)
        q = self.sk.plan_relook(o.est, self.sk.arm.read_joints())
        view, path = self._look(q, "lookat")
        found = o.name in [v.name for v in view.objects]
        text = (f"Looked closely at {o.name}." if found else
                f"Looked where {o.name} was but did not see it there; it may have moved.") + "\n" + self._scene_text()
        return ToolResult(found, text, path)

    def t_find_hands(self) -> ToolResult:
        self.track_hands = True
        view, path = self._look(self.sk.scan, "hands", hands=True)
        hands = [o for o in view.objects if o.kind == "hand"]
        text = (f"Found {len(hands)} hand(s): " + "; ".join(h.describe() for h in hands)) if hands else "No hands seen."
        return ToolResult(bool(hands), text + "\n" + self._scene_text(), path)

    # ------------------------------------------------------------------ manipulation
    def t_pick_up(self, id) -> ToolResult:
        o = self._obj(id)
        if o.kind == "hand":
            return ToolResult(False, "that is a person's hand, not an object")
        if self.sk.held is not None:
            return ToolResult(False, f"already holding {self.picked_id}; put it down first")
        if o.reachable is False:
            return ToolResult(False, f"{o.name} is out of reach")
        for _ in range(GRASP_TRIES):  # a miss may nudge the object: the next try looks again from close
            held = self.runner.grasp_steps(self.s, self.sk, o.est, o.label, self.sk.arm.read_joints(), keep=True,
                                           approve=self.approve_grasp, place_back=False)
            if held:
                break
        if not held:
            return ToolResult(False, f"missed {o.name}: the gripper closed on nothing.")
        self.picked_id = o.name
        self.scene.set_held(o.name, True)
        return ToolResult(True, f"Holding {o.name} ({o.label}); its bottom hangs about "
                                f"{self.sk.held.hang_m * 100:.0f} cm below the fingertips.")

    def _held_obj(self) -> SceneObject | None:
        try:
            return self.scene.get(self.picked_id) if self.picked_id else None
        except KeyError:
            return None

    def check_grip(self) -> str:
        """Is the object the robot thinks it holds still in the gripper? Read from the gripper itself (finger
        opening and squeeze force), not from memory: an object can slip out while the arm moves. If it is
        gone, the robot stops treating it as held, forgets where it was (it is listed again once seen) and
        returns a note for the model; "" when nothing changed."""
        if self.sk.held is None or self.picked_id is None:
            return ""
        if self.sk.grip().squeezing:
            return ""
        h = self._held_obj()
        what = f"{self.picked_id} ({h.label})" if h is not None else self.picked_id
        logger.warning("gripper empty: %s slipped out", what)
        self.sk.held = None
        self._after_release(None)
        return (f"The gripper is empty: {what} slipped out of it (the fingers closed on nothing). It probably fell "
                "onto the table near where the gripper was; it is out of the scene list until it is seen again.")

    def _after_release(self, where_m: np.ndarray | None, on: str | None = None) -> None:
        if self.picked_id is not None:
            try:
                if where_m is not None:
                    self.scene.moved(self.picked_id, where_m, on)
                else:
                    self.scene.forget(self.picked_id)
            except KeyError:
                pass
        self.scene.set_held(None, False)
        self.picked_id = None

    def t_place_at(self, x_cm=None, y_cm=None, on=None) -> ToolResult:
        dropped = self.check_grip()
        if dropped:
            return ToolResult(False, dropped)
        if self.sk.held is None:
            return ToolResult(False, "not holding anything")
        h = self._held_obj()
        held_r = 0.5 * max(h.length_m, h.width_m, 0.03) if h is not None else 0.025
        if on not in (None, "", "none", "table"):
            base = self._obj(on)
            if base.kind == "hand":
                return ToolResult(False, "that is a person's hand; objects can only be set down on objects")
            if base.held or base.name == self.picked_id:
                return ToolResult(False, f"on is the object to set the held one down on, but {base.name} is the "
                                         "held object itself. To set it on the table, give x_cm and y_cm instead.")
            base = self._remeasure(base)
            asked = None if x_cm is None or y_cm is None else np.array([float(x_cm), float(y_cm)]) / 100.0
            held_w = 0.5 * max(min(h.length_m, h.width_m), 0.02) if h is not None else 0.015
            xy, why = self._spot_on(base, asked, held_r, held_w)
            if xy is None:
                return ToolResult(False, f"cannot set it down on {base.name} ({base.label}): {why}. Use another "
                                         "object, clear it, or move it closer first.")
        elif x_cm is None or y_cm is None:
            return ToolResult(False, "give on (the number of the object to set it down on) or both x_cm and y_cm")
        else:
            xy = np.array([float(x_cm), float(y_cm)]) / 100.0
        on_base = on not in (None, "", "none", "table")
        if on_base:
            on_z, under = float(base.top_z_m), f"{base.name} ({base.label})"
        else:
            on_z, under = self._surface_under(xy, held_r)
        self.s.begin("place")
        where = self.sk.place_at(xy, on_z)
        x_cm, y_cm = xy * 100
        at = f"x={float(x_cm):.0f} y={float(y_cm):.0f} cm"
        on = f", on top of {under} ({on_z * 100:.0f} cm up)" if under else ", on the table (nothing under it)"
        self.s.rep.step("place", "done", f"at ({float(x_cm):.0f}, {float(y_cm):.0f}) cm{on}")
        name = self.picked_id
        self._after_release(where, base.name if on_base else None)
        return ToolResult(True, f"Put {name} down at {at}{on}.")

    def _remeasure(self, o: SceneObject) -> SceneObject:
        """Look at o from close before setting something on it (its top and centre from afar can be off, e.g.
        when the gripper hid part of it); o unchanged if it cannot be looked at or is not seen."""
        try:
            q = self.sk.plan_relook(o.est, self.sk.arm.read_joints())
        except SkillFailed:
            return o
        self._look(q, "placelook", hands=False)
        try:
            return self.scene.get(o.name)
        except KeyError:
            return o

    def _spot_on(self, base: SceneObject, asked: np.ndarray | None, held_r: float,
                 held_w: float) -> tuple[np.ndarray | None, str]:
        """A reachable, free point on top of `base` to set the held object down (`held_w`: its narrow half-width):
        the asked point if it is on base, else its centre, else points further out, the robot's side first;
        never on something already resting on base. Returns (point, "") or (None, why not)."""
        r = 0.5 * max(base.length_m, base.width_m, 0.02)
        c = base.center_m[:2]
        usable = max(r - PLACE_EDGE_M, 0.4 * r)  # a small base still gets spots a little off its centre
        cands = [asked] if asked is not None and np.linalg.norm(asked - c) <= usable else []
        toward = -c / max(float(np.linalg.norm(c)), 1e-6)  # toward the robot's base
        for f in (0.0, 0.35, 0.7, 1.0):
            for a in (0, 45, -45, 90, -90, 135, -135, 180) if f else (0,):
                ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))
                cands.append(c + f * usable * np.array([ca * toward[0] - sa * toward[1], sa * toward[0] + ca * toward[1]]))
        under = self.scene._below(base)  # what base stands on cannot be on top of it
        resting = [o for o in self.scene.objects.values()
                   if o.name not in (base.name, self.picked_id) and o.name not in under and not o.held
                   and o.kind != "hand"
                   and np.linalg.norm(o.center_m[:2] - c) < r  # its middle is over base and it is not under it
                   and o.top_z_m > base.top_z_m + RESTING_RISE_M]
        # Each resting object's measured outline, moved to where it is now (it may have been placed there).
        outlines = [o.est.points_base[:, :2] - o.est.center_base[:2] + o.center_m[:2] if len(o.est.points_base)
                    else o.center_m[None, :2] for o in resting]
        blocked, free = set(), 0
        for xy in cands:
            near = [o for o, pts in zip(resting, outlines) if np.linalg.norm(pts - xy, axis=1).min() < held_w + 0.01]
            if near:
                blocked.update(f"{o.name} ({o.label})" for o in near)
                continue
            free += 1
            if self.sk.can_place(xy, base.top_z_m):
                return xy, ""
        if not free:
            return None, f"{', '.join(sorted(blocked))} already covers it"
        return None, (f"the arm cannot hold the object straight enough above it at {base.top_z_m * 100:.0f} cm up"
                      + (f" (and {', '.join(sorted(blocked))} covers part of it)" if blocked else ""))

    def _surface_under(self, xy: np.ndarray, held_r: float) -> tuple[float, str]:
        """Height (m) of what the held object would come down on at xy, and what that is ("" = the table):
        the highest listed object under its middle, or else anything the 3D map saw sticking up there (things
        the detector did not list). place_at sets the object down on it instead of pushing into it."""
        top, what, ignore = 0.0, "", []
        for o in self.scene.objects.values():
            r = 0.5 * max(o.length_m, o.width_m, 0.02)
            if o.name == self.picked_id or o.held or o.kind == "hand":
                ignore.append((o.center_m[:2], r + 0.01))  # where the held one stood, for the map below
                continue
            if np.linalg.norm(o.center_m[:2] - xy) < r + 0.5 * held_r and o.top_z_m > top:
                top, what = float(o.top_z_m), f"{o.name} ({o.label})"
        scene_map = self.sk.scene_map
        if not what and scene_map is not None and scene_map.views:
            clear, high = scene_map.spot_clear(np.asarray(xy, float), held_r, ignore)
            if clear is False:
                top, what = high, "something the camera saw there"
        return top, what

    def _check_hands(self, pts: list[np.ndarray]) -> None:
        """Ask the person before a path passes close to one of their hands."""
        for hand in self.scene.hands.values():
            d = min(float(np.linalg.norm(p - hand.center_m)) for p in pts)
            if d < HAND_NEAR_M and self.approve_hand and not self.s.rep.confirm(
                    "hand", f"Move the gripper to within {d * 100:.0f} cm of the hand {hand.name}?",
                    [self.scene_image()] if self.scene_image() else None):
                raise SkillFailed("the person declined the move toward their hand")

    def scene_image(self) -> Path | None:
        imgs = sorted(self.s.out.glob("*_marks.jpg"), key=lambda p: p.stat().st_mtime)
        return imgs[-1] if imgs else None

    def t_move_gripper(self, waypoints, gripper=None) -> ToolResult:
        if isinstance(waypoints, dict) or (isinstance(waypoints, list) and waypoints
                                           and isinstance(waypoints[0], (int, float))):
            waypoints = [waypoints]  # a single point
        if not isinstance(waypoints, list) or not waypoints:
            return ToolResult(False, "waypoints must be a list of [x, y, z] points in cm, e.g. [[20, 0, 10]]")
        if len(waypoints) > MAX_WAYPOINTS:
            return ToolResult(False, f"at most {MAX_WAYPOINTS} waypoints per call")
        pts = []
        for i, w in enumerate(waypoints, 1):
            if isinstance(w, dict):
                w = [w.get(k, w.get(f"{k}_cm")) for k in "xyz"]
            try:
                p = np.array([float(v) for v in w]) / 100.0
            except (TypeError, ValueError):
                return ToolResult(False, f"waypoint {i} must be three numbers [x, y, z] in cm")
            if p.shape != (3,):
                return ToolResult(False, f"waypoint {i} must be three numbers [x, y, z] in cm")
            pts.append(p)
        gripper = None if gripper in (None, "", "none") else str(gripper).lower()
        self._check_hands(pts)
        held = self.picked_id
        self.s.begin("move")
        self.sk.move_path(pts, gripper)
        self.s.rep.step("move", "done", f"{len(pts)} points" + (f", gripper {gripper}" if gripper else ""))
        tip = self.sk.tip()
        text = f"Moved the gripper through {len(pts)} point(s); it is now at " + \
               "[{:.0f}, {:.0f}, {:.0f}] cm".format(*(tip * 100)) + "."
        if held is not None and self.sk.held is not None:
            text += f" The bottom of {held} is at about z={(tip[2] - self.sk.held.hang_m) * 100:.0f} cm."
        short = float(np.linalg.norm(tip - pts[-1]))
        if short > PATH_SHORT_M:
            text += (f" It stopped {short * 100:.0f} cm short of the last point: something was in the way "
                     "(it pressed against it).")
        if gripper == "open" and held is not None:
            self._after_release(None)
            text += f" Opened the gripper and let go of {held}; look around to see where it landed."
        elif held is not None and self.sk.held is not None and (dropped := self.check_grip()):
            text += " " + dropped
        elif gripper == "close" and held is not None:
            text += f" Still holding {held} (checked: the gripper is squeezing it); opening it lets go."
        elif gripper:
            text += f" Gripper {'opened' if gripper == 'open' else 'closed'}."
        return ToolResult(True, text)

    def t_go_home(self) -> ToolResult:
        self.s.begin("home", self.sk.scan)
        self.sk.go_home()
        self.s.rep.step("home", "done")
        return ToolResult(True, "At the home pose (above the table, looking at it).")

    def t_finish(self, success, message="") -> ToolResult:
        ok = success if isinstance(success, bool) else str(success).lower() in ("true", "yes", "1")
        return ToolResult(ok, str(message), done=True)
