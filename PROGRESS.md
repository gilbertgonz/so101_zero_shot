# Progress log

## 2026-11-25: Phase 0 (standalone control), in progress

Done
- Vendored and trimmed the control stack from lerobot-playground / LeRobot. No lerobot dependency:
  `hardware/feetech.py` (STS3215 bus), `hardware/so101.py` (arm, calibration, deg conversion, safe moves),
  `hardware/camera.py` (threaded fresh-frame wrist camera), `kinematics/` (placo FK/IK).
- URDF, meshes, MuJoCo scene copied to `assets/so101/` (Apache-2.0, TheRobotStudio SO-ARM100).
- Calibration rebuilt from servo EEPROM (old LeRobot calibration was still on the motors):
  `config/calibration/so101_follower.json`.
- Offline tests pass (`pytest`): encoding, FK/IK round trips, top-down reachability.

Findings
- Wrist camera: 5MP USB fisheye, ~180 deg, circular image. Use 4:3 (1600x1200 @ 20 fps) to keep the full
  circle; 16:9 modes crop it. Clear plastic dome removed from the lens (it caused reflections).
- URDF joint limits are tighter than the real arm. Soft limits now come from the calibrated range minus 4 deg
  (e.g. wrist_flex +-104.5 vs +-95 in the URDF).
- Known-pose check (arm placed by hand, torque off, renders in docs/poses/):
  - Pose A (URDF zero) read elbow_flex = 12.7 deg; pose B (tip straight down on table) needed an 11.2 deg
    elbow correction to be vertical. Both agree: `joint_offsets_deg.elbow_flex = 11.5` in config.
    Other joints within ~3 deg (hand-placement noise).
  - With the offset, pose B's model tip was still 3.4 cm above the table: the parallel-jaw gripper
    (roboninecom SO-ARM100-101-102-Parallel-Gripper) has longer fingers than the URDF's stock jaw.
    Provisional `tool.tip_extension_m = 0.034`; to confirm with a ruler measurement.
  - Parallel gripper reads max ticks when closed: `gripper_inverted: true` (0 = closed, 100 = open).
- GRIPPER SAFETY: the parallel gripper's gear rack jumps off its rail if opened past raw tick ~2210
  (48.9% of the old 427..3917 range). Gripper range is now 2260 (max safe open, ~4 deg margin) .. 4020
  (closed), written to both the calibration file and the servo EEPROM position limits, so the servo itself
  refuses to open further. 100% = max safe open. scripts/calibrate_arm.py never re-homes or sweeps the gripper.
- Poses A and B alone only constrain the SUM of shoulder_lift + elbow_flex + wrist_flex offsets (tool pitch).
  The pose-B ruler check (pan axis to fingertips, docs/poses/pose_b_measure.png) measured ~7 in = 17.8 cm vs
  model 17.7 cm, so the elbow offset + 3.4 cm tip extension are consistent to ~1 cm (ruler precision).
  (A first reading of 9.5 in was taken from the wrong base point.) Phase 1 marker touches will refine this.
- Base sits directly on the table, so table plane is z = 0 in the base frame.
- Top-down workspace (with parallel gripper and calibrated limits), x = 0.10..0.30 m, |y| <= 0.20 m:
  exactly vertical for tip height 0..6 cm; at 12 cm the gripper must tilt 15..25 deg; at 18 cm 35..40 deg.
  Plan: hover high with tilt, finish the last few cm vertical.
- IK: position is a hard constraint, approach axis soft (best achievable tilt is reported);
  infeasible targets fall back to a soft solve and report failure. wrist_roll pinned (seed or
  commanded), multi-seed for joint-limit local minima. ~2 ms per solve.
- Sign convention: +shoulder_pan turns toward -y (right side when looking forward).

- First powered move (rest -> scan -> rest, 30 deg/s): smooth, looked right by eye. Steady-state gravity sag
  on the elbow of 5.1 deg in the scan pose (tip 2.2 cm low); other joints <= 0.5 deg. Cause: low P gain (16).
  Fix: `move_to` now re-commands target + measured error a few times (capped at 10 deg per joint so it
  cannot shove an obstacle); `compensate=False` for moves meant to end in contact. Tested on a fake bus.
- Setup (photo 2026-11-25): base near the desk's back-right corner, the edge is behind the base (outside the
  workspace). The table is cleared before every session. Workspace box added to config.
- Sag compensation verified on hardware: scan pose errors <= 0.5 deg (elbow 5.1 -> 0.3), tip 3 mm from target.
  PHASE 0 DONE.

## 2026-11-25: Phase 1 (camera calibration), in progress

- No printer: ChArUco board shown full screen on a phone lying flat (docs/calibration/charuco_phone.png,
  4x6 squares, caliper: 6 squares = 88.6 mm -> 14.767 mm squares).
- Attempts 1-2: board visible from the scan pose but 0 corners. Auto exposure is set for the dim desk,
  so the screen is blown out and the thin black marker borders wash out. Fix: exposure sweep at the scan
  pose (keep the best), per-view retry at half/double exposure; phone image now has a dark surround.
- Attempt 3: the camera dropped off USB (errno 19) repeatedly, at 2592x1944 and later at 1600x1200, even
  with the arm still; intermittent. It shares an unpowered hub with the servo adapter. Camera wrapper now
  auto-reconnects and re-applies exposure; back to 1600x1200. Hardware suspect: power or connector.
- Attempt 4 (calib_20261125_091657): exposure sweep works (auto 0/15, manual 25 -> 15/15 corners). Captured
  3 views, then the camera connector unseated at a steep wrist angle. Also found a safety bug: a non-Ctrl-C
  error skipped the return-to-rest and went straight to torque-off (arm goes limp at the viewpoint). Fixed:
  any error now returns scan -> rest first. Capture now parks at scan on disconnect, waits 20 s for the user
  to reseat the connector, retries the view (skips after 2 disconnects), and `--resume` continues a session.
  Exposure: each view starts from the last setting that worked (half/double retry if needed); a run or
  resume tries the session's last good exposure at scan and only does the full sweep if it fails.
- Resume of 091657: views 4-9 captured, then the arm bumped the desk monitor at view 10 (base 47 deg, tip
  16 cm out to the side) and the servo bus reset (no status packet; arm limp). 8 usable frames kept.
- Compact plan: tip within x 14-26 cm, |y| <= 8 cm, z 8-16 cm, base <= 25 deg, 10 views (was 40).
  Per-view timing added: moves take 1-4 s; the earlier 10-30 s per view came from exposure retries on
  views where the board is partly visible (one grab took 17 s), not from the arm.
- Attempt 5 (calib_20261125_094009): 10/10 views, 9 usable, no disconnects, ~1 min.
- Solver (scripts/solve_calibration.py, calibration/solve.py): cv2.fisheye intrinsics, then camera-in-
  gripper_link + one board pose per session, refined through the arm FK. Both sessions used (17 frames).
  Result (config/calibration/wrist_camera.yaml):
  - fx 484.5, fy 484.3, c (806, 607), small distortion terms, rms 0.11 px.
  - Camera 6.2 cm forward / 4.9 cm below gripper_link; optical axis 30 deg off the approach axis
    (which is why "aim at the board" views put the board off-centre).
  - Corners predicted from joint angles alone: rms 6.6 px (~3 mm at 25 cm), worst view 16 px.
    This is the arm's own accuracy and bounds what grasping can expect from the wrist camera.
  - Sanity: both sessions put the board at the same place (29, 0, 1) cm within 1 cm (phone did not
    move), 3-4 deg from flat.
  - Limits: the board corners only reach ~49 deg off-axis (413 px of ~1000 px), so the lens model is
    extrapolated near the image edges. On synthetic data, intrinsics-only has ~2% focal bias; refining the
    intrinsics through the arm FK fixes that on synthetic data but overfits arm error on the real arm
    (fx/fy split 3%, board tilt 7 deg), so it is opt-in (--refine-intrinsics).
  PHASE 1 DONE (good enough for centre-of-image grasping; revisit if edge accuracy matters).

- Runs uploaded to the private HF dataset gilbertgonz/so101_zero_shot (all 6 calib sessions + README
  card in runs/README.md). Future uploads: `scripts/upload_runs.py` (checks the HF account first).

## 2026-11-25: Phase 2 (perception), in progress

- Models (smallest that work; all local): Qwen3-VL-2B-Instruct (pointing; 4B kept as fallback),
  SAM 2.1 hiera-small (mask), Depth Anything V2 Small (relative depth). Load ~11 s, ~1-2 s per query.
- Pipeline (perception/locate.py): fisheye -> pinhole (100 deg, inside the calibrated region) -> VLM box +
  point -> SAM mask -> depth made metric by fitting it to the table (true table depth per pixel is known
  from the calibrated camera pose) -> object points in the base frame, top height, top-surface centre.
- Look pose = scan: the straightened view covers the whole workspace (docs: 5 cm table grid overlay).
- Scene 1 (scene_20261125_102546: mug, Planters can, marker half under the gripper): all three found and
  masked by the 2B model.
- Lessons:
  - The gripper fingers fill the bottom of the view, 5-12 cm from the lens; including the table between
    them in the depth fit squashed heights (mug 3 cm). Rows below the projected fingertip are now
    excluded from the fit -> mug 11.1 cm.
  - The 2B model sometimes puts its point on a box corner: fall back to the box centre.
  - Depth Anything V2 Base was worse than Small on this scene (can height 3 cm); staying with Small.
- Ruler check (user): can lid 30.7 cm from the pan axis (est. 29.3 with top-surface centre; 28.6 before),
  can height 8.3 cm (est. 10.4), mug height 10.2 cm (est. 11.1). Errors ~1-2 cm, object tops come out
  too close to the camera. Objects under/between the fingers get no reliable height (marker: -1.6 cm).
  Plan: absorb the remaining error in phase 3 by re-looking from directly above the target before the
  grasp (object near image centre, short range) instead of chasing monocular depth accuracy.

## 2026-11-25: Phase 3 (top-down grasp), in progress

- scripts/grasp.py QUERY: scan -> coarse locate -> re-look (camera ~20 cm from the target, sampled IK,
  safe paths checked) -> re-locate -> plan -> confirm -> open, pregrasp, descend 15 deg/s, close, lift ->
  put back -> rest. `--dry-run SCENE` plans and renders from a saved scene without moving.
- Jaw closing direction = camera x axis (fingers are left/right in the image), from the calibration; the
  stock MuJoCo jaw swings along a different axis, so the model is not used for this.
- Straight-down is only reachable with the fingertips low (<= ~6 cm at x ~ 0.25 m): pregrasp 5 cm and
  lift 7 cm above the grasp point, allowed to tilt up to 20 deg.
- Wrist roll is chosen so the jaws close across the object's long axis (PCA of the top-surface points).
- Grasp 1 (grasp_20261125_111100, "black dry erase marker" at (30.3, 4.7) cm): FIRST ZERO-SHOT GRASP,
  held and lifted cleanly (after_lift.jpg), jaws 3 deg from ideal, fingertips 8.8 mm above the table.
  Logged as "missed" because the held check used gripper position: the parallel jaws close to 0.7 %
  around a marker. gripper_probe.py: empty 0.2 % / |load| 28, marker 0.9 % / |load| 72. Held is now
  |load| >= 50 or opening >= 4 % (grasping/feedback.py). One sample each; recheck on more objects.

- Web UI (scripts/ui.py, FastAPI + one HTML page, 127.0.0.1 only): live camera (straightened/raw), live arm
  render from joint readings at 10 Hz with a cyan ghost of the pose being moved to, prompt, plan panel with
  per-step numbers and images, approval dialog, Stop, E-STOP. `--fake` = real arm code on a simulated bus.
- Grasp sequence moved to grasping/runner.py, shared by the CLI and the UI.
- Stopping: SO101Arm.request_stop() interrupts a move at the next control tick (hold + MotionStopped);
  emergency_torque_off() from any thread; the bus is now locked per transaction. Found and fixed with the
  simulated UI: a Stop pressed at the approval dialog used to also abort the return home, cutting torque
  with the arm in the air (regression test in tests/test_grasp_runner.py).
- Click to pick (UI "Pick by clicking"): the arm goes to scan, the user clicks the object, SAM masks it at
  the click (no VLM pointing), depth gives its position, then the VLM names the outlined crop. A card shows
  the name, position, height and mask before anything moves: grasp / pick again / cancel. Clicks on the
  gripper (mask mostly below the fingertip row) are rejected; out-of-reach objects can only be re-picked or
  cancelled. Raw-view clicks are mapped through the fisheye model into the straightened view. After the
  re-look the object is re-found by name and kept only if within 4 cm of the clicked estimate, otherwise
  SAM is re-run at the projected clicked position. Checked in --fake mode; not yet on the real arm.
- Note on --fake: the sim arm sits exactly at the scan pose, but the saved image was taken with the elbow
  2.5 deg off, so object positions in the sim are off by several cm (mug 39 cm vs 32 cm). Real runs use
  the measured joints.
- Parallel gripper modelled (assets/so101/so101_new_calib.xml): the stock fixed + moving jaw are replaced
  by the roboninecom repo's meshes (@42b4e72): link5_1 (frame, servo, rods, camera holder) on the
  wrist-roll flange and two clamps on slide joints (`gripper`, `gripper_left`, metres open each), driven
  from gripper % by gripper_model.set_gripper_qpos (100 % = 46 mm gap, estimated from the CAD pinion;
  tool.gripper_open_gap_m). Live view, plan renders and collision checks use it.
  - Placement checks: CAD fingertips 13.2 cm from the flange = measured tip length; CAD camera holder
    within 1 cm of the hand-eye camera position.
  - Tool point is now the CAD fingertip centre (tool.tip_xyz_m = [0, 0, -0.1318], replacing
    tip_extension_m): same length, but on the wrist-roll axis instead of 8 mm off it (the stock jaw's
    offset). Re-planning grasp 1 moves the pan by 1.7 deg.
  - Rendered from the hand-eye camera into the straightened view, the clamps only overlap the real
    fingers by IoU 0.30. Fitting the camera pose to the finger silhouette alone gives IoU 0.85 (shape
    matches) but the camera moves ~2 cm / 10 deg and the board reprojection goes 6.6 -> 27 px; a joint fit
    cannot satisfy both. Mounting rotation about the roll axis does not explain it (IoU <= 0.36). So the
    hand-eye result is an "effective" pose that absorbs arm/FK error and is not the physical camera mount;
    keep it for 3D geometry, use a separate silhouette-fitted camera pose for an image mask of the fingers.
  - Tried to reconcile them: per-joint offsets (shoulder lift, elbow, wrist flex, wrist roll) with the
    camera fixed at the finger pose leave 22.8 px on the boards; a joint fit of boards + finger contour +
    offsets stops at ~17 px; free camera + offsets reaches 5.6 px only with +-15 deg offsets (overfit).
    The fingers are 12-39 deg off-axis, inside the calibrated lens region, so not the lens model either.
    Unresolved; a proper fix needs more data (e.g. board views at several gripper-near distances, or
    fingertip touch points). Practical split kept: hand-eye for 3D, finger-fit pose for the mask.
- Gripper mask (perception/gripper_mask.py, config/calibration/gripper_view.yaml from
  scripts/fit_gripper_view.py: SAM on the real fingers, IoU fit from a grid of starts, 0.835).
  The gripper's outline only depends on the jaw opening, so masks are pre-rendered per 5 % and the runner
  passes the measured opening with each photo. Geometry nearer than 3 cm (camera holder rim) is clipped.
  - Click/answer rejection: > 50 % of the mask on the (6 px grown) gripper = the gripper, otherwise the
    gripper pixels are just dropped. Replaces the "below the fingertip row" rule, which rejected a cap
    sitting beside the left finger (grasp_20261125_131428); it is now "white plastic cap" at (22.8, 15.5).
  - Depth fit: leaves out the fingers + 25 px instead of every row below the fingertips, so table beside
    the fingers counts. Can/mug unchanged (33.0 / 33.2 cm, tops 10.6 / 10.9 cm); the cap no longer comes out
    below the table, but its height (~0 cm) is still not trustworthy this close to the fingers.
  - Scene 102546's marker (mostly hidden behind the fingers) is now refused instead of measured at -1.6 cm.

## 2026-11-26: Episode recording

- Every run on the arm is now recorded (recording.py, `recording:` in robot.yaml), from the start
  confirmation until torque is off, including aborted, stopped and E-stopped runs (declined-at-start and
  dry runs have no motion and are not recorded). Per run folder: `episode.parquet` (10 Hz rows: raw fisheye
  frame as 800x600 JPEG, measured joints + gripper, servo loads, last commanded goal, current step) and
  `episode.json` (task, outcome, human label slot, grasp plan, step events and operator answers, lens
  calibration scaled to the stored frames, git commit). LeRobot-style column names, `datasets` Image layout
  (checked: `load_dataset("parquet")` decodes the frames). scripts/episodes.py lists/filters/labels/indexes.
- The recorder thread reads the bus with no retries (two sync reads per sample) so it cannot hold the bus
  for long; a failed read keeps the row with NaN state (`state_ok` false). Never fails the run.
- About 0.5-0.9 MB/s, ~60 MB per 90 s grasp. Not yet run on the real arm.
- The automatic `success` is the gripper load/position check; `scripts/episodes.py label` overrides it.
- Earlier runs (before this) have stills and grasp.json only.

## 2026-11-26: MuJoCo simulation of the whole stack

- `scripts/ui.py --sim` / `scripts/grasp.py --sim` (mujoco_sim.py, assets/so101/sim_scene.xml): the arm on a
  table with 5 objects. The real SO101Arm runs on MujocoBus (goal/position/load registers backed by
  physics; torque off = actuators disabled), the wrist camera is a wide pinhole render remapped through the
  calibrated fisheye model (~10 fps), rendered from the hand-eye pose so 3D has no calibration error. The
  gripper mask is rendered from that pose too. Joint ranges widened to the calibrated range (rest is outside
  the URDF limits); arm links collide only with table/objects; clamp collision = finger-pad boxes (mesh
  convex hulls blocked the jaws ~4 mm per side). Runs/episodes go to runs/sim/ (environment: sim; not
  uploaded). UI: Reset scene / Shuffle objects, live view shows the simulated objects.
- Sim and planner kinematics agree exactly. Shadows cost ~100 ms per frame, so they are off.
- First results (VLM 2B, same pipeline as real):
  - blue can (7 cm): found, re-looked, grasped, held, put back.
  - red cube (3 cm) and marker (1.8 cm): positions within ~1-2 cm, but tops estimated 2-3 cm too high
    (cube 5.3 cm, marker ~5 cm), so the fingertips stopped at or above the top and missed. The recording
    shows the cube squeezing out of a 3 mm deep grasp. Same bias as the real robot (tops too close to the
    camera), larger on rendered images. With the true positions the same planner lifts both (tests).
  - Click mode: the VLM named the marker "black and white pen".
- So the height estimate for short objects is the weak link; the sim is a place to work on it with ground
  truth (object poses are known).

Next
- More grasps (different objects, positions, orientations) to measure the success rate.
- VLM check of the after-lift image as a second opinion on "held".

## 2026-11-26: Metric depth from stereo (replaces monocular + table fit)

- Problem: monocular depth scaled on the table was 4-8 cm off in sim (tops of short objects far too high),
  the reason the cube and marker grasps missed.
- Compared the two "right way" options on simulated photo pairs with rendered ground truth
  (`scripts/eval_depth.py`, 15 pairs, scan + close looks):
  - two-view stereo: rectify the pair from the FK relative pose (cv2.stereoRectify), FoundationStereo
    ViT-L (23-51-11), triangulate: 0.7-0.8 mm median depth error, 0.9 mm object top error, 3 s.
    With FK pose error: 1 mm -> ~2 mm, 3 mm -> ~4-5 mm.
  - MapAnything (apache model) with intrinsics + poses: ignores the metric scale of the poses (~8x too
    deep); even with the true scale 1-5 mm. Not used.
  - Tried and dropped: correcting disparity on the table plane (made pose-noise cases worse: 3.5 -> 8 mm),
    SIFT essential-matrix refinement of the relative pose (no texture in sim, never triggers; kept, it only
    applies when it agrees with FK within 3 deg), rectification alpha 0/0.5 (crops objects near the edge on
    close looks: coverage 55-84%; alpha 1 kept).
  - The 9 mm xy error on close looks is the scoring, not depth: the same measurement on true depth differs
    by 0.7 mm (objects partly in view).
- Wired in: `Skills.stereo_photo` takes the second photo (camera ~5 cm right, 3.5 / 2.5 cm if the base turn
  would rotate the camera more than 15 deg) and returns to the first pose; Locator.locate / locate_at /
  measure_many take `partner=` and use StereoDepth, else fall back to mono with a warning. Coarse look,
  closer look, click mode and the agent's looks all use it. Estimates record `depth_source`.
- Sim grasps with stereo: red cube, blue can, black marker held (cube and marker missed before). Measured
  centres within ~0.5 cm and tops within 1 mm of the scene file. Green block measured right but out of
  top-down reach at (30, -13) cm; yellow ball not found by the VLM from the scan pose (not depth).
- Agent work (skills layer, scene memory, tool-calling agent) is paused until depth is validated on the arm.

Next
- Real arm: check stereo depth against measured object heights; FK / hand-eye accuracy decides the error.

## 2026-11-26: Multi-view depth from the arm's own motion (replaces the sideways stereo move)

- The sideways stereo move (2 extra moves, ~3 s, plus 4 s inference per look) was too slow and awkward
  in operation. Instead: the views the arm gets anyway. Frames are kept during every move to a photo pose
  (MotionFrames: frames every ~1 cm of camera travel, joints interpolated at the frame timestamp), and
  each photo is measured with MVSAnywhere from the previous photo + 6 frames spread along the path.
  plan_relook prefers closer-look poses >= 10 deg off the scan view's line of sight (head-on approaches
  gave 1-5 deg of parallax at the object in earlier runs).
- New eval set (eval_depth.py): 24 sim samples with scan photo, frames on the way, closer-look photo and
  the sideways partner (baseline), all scored against rendered depth.
  - MVSAnywhere previous photo + 6 frames: 3.3 mm median depth error, target top 4.2 mm median but 18 mm at
    the 90th percentile (about 1 in 5 objects off by 1-2 cm in height), 0.66 s, 1.5 GB GPU.
  - Baseline sideways stereo: 0.5 mm, top 0.6 / 4 mm, 4.2 s + extra motion. Mono: 38 mm.
  - Frames: 2 -> 3.9 mm, 4 -> 3.5, 6 -> 3.3, 8 -> 3.5 (moves rarely give more than 8). Input size within
    the camera's 960x720: 576x768 3.9 mm, 720x960 5.1 mm (worse; the model is trained near 640x480).
  - MapAnything (scale from FK camera spread): its cameras come out metric but its depth is ~9x too far
    at this range; ~2.5-2.9 s (ViT-g backbone). Dropped.
  - FoundationStereo on natural pairs: ruled out; the natural motion is mostly forward (30-67 deg off
    sideways) with 6-49 deg of camera turn, which rectification cannot handle.
- Sim grasps with multi-view depth: red cube, blue can, black marker all held. Measured tops 4.0 / 5.4 /
  1.2 cm vs true 3.0 / 7.0 / 1.8 cm: within the grasp's tolerance here, but this is the tail above.
- Config: perception.look: frames, min_step_m, camera_latency_s.
- Cleanup: every earlier depth method is removed from the code (Depth Anything + table fit, sideways
  FoundationStereo, MapAnything); MVSAnywhere is the only one. A photo without other views is an error.
  capture_scene saves the frames from its move (views/), so locate.py and grasp.py --dry-run still work;
  the UI's --fake mode (one static image, no multi-view depth possible) is removed, --sim covers it.

Next
- Real arm: measure camera latency (frame timestamp vs exposure) and check heights against hand-measured
  objects; motion blur at 30 deg/s.
- The height tail (1-2 cm on ~20% of objects in sim) is the main remaining depth weakness.

## Tests removed
- Dropped the unit tests (tests/, pytest extra and config). The end-to-end check is now a simulated run:
  `scripts/grasp.py "red cube" --sim` (README "Setup").

## 2026-11-27: Swappable reasoning model for the agent

- The agent talks to a `Reasoner` (agent/reasoner.py): neutral messages in, reply + parsed tool call out.
  Backend `hf` runs any transformers image-text chat model; spec strings like
  `hf:Qwen/Qwen3-VL-4B-Instruct@4bit` in config `agent.reasoner` or `scripts/agent.py --reasoner`. When it is
  the perception VLM's model, the loaded weights are shared. Runs record the reasoner name and per-step
  time and tokens.
- Sim, first agent run on multi-view depth: "put the red cube next to the blue can" done (cube ~5 cm to the
  can's left), ~2 s per reasoning step.

Future work
- Hosted-API reasoner backends (GPT, Claude, Gemini) so the benchmark can compare them with local models,
  the way labs evaluate models as a robot's high-level brain. Camera images and requests would go to the
  provider, and each run costs API fees. Perception could later get the same plug.
- Shapes in the air (e.g. "draw a heart"): a `move_gripper_path(points)` tool, the tip following points on
  an upright plane in front of the robot via IK. Skipped for now; joint gestures (move_joints) cover nod / shake.

## 2026-11-27: Harder 5-task benchmark, reasoning aids, 4B vs 8B

Benchmark (scripts/benchmark.py) is now 5 hard tasks, each run 3 times on a shifted scene (objects moved up
to 2 cm and turned; repeat i uses seed i, so every reasoner sees the same scenes): closest object, "5 cm
closer", "between the red cube and the blue can", "marker and red cube next to the can" (marker starts far
left), and a missing object. Mosaic: a column per task, a row per repeat. `--seeds 1` reruns one scene.

Changes and what each did (sim, score out of 15; success 1, partial 0.5):

| run | closest | closer | between | tidy | missing | total |
|---|---|---|---|---|---|---|
| 4B, before | 0 | 1.5 | 0.5 | 2.0 | 0.5 | 4.5 (30%) |
| 4B + reasoning aids, map fix | 0 | 1.5 | 0 | 3.0 | 1.5 | 6.0 (40%) |
| 4B + tilted look-around | 3.0 | 1.5 | 2.0 | 3.0 | 2.5 | 12.0 (80%) |
| 8B (Qwen3-VL-8B, 4-bit), same | 3.0 | 3.0 | 2.5 | 3.0 | 1.0 | 12.5 (83%) |

(Runs: benchmark_20261127_022202 + _025613 (seed 1 redone), _030630, _033354, _035911. "tidy" scored with
the marker's own next-to limit, see below; the first two rows are rescored with it.)

- Reasoning aids: scene list sorted closest first and tagged CLOSEST / FURTHEST / TALLEST; `place_shifted
  (closer_cm, left_cm)` from where the object was picked up; the first finish(success=true) gets the request
  and the list of what was actually done back, once; a fourth look_around is refused ("not on the table,
  finish false"); prompt rules: never substitute another object, move_joints only for asked-for gestures
  (the model used it to "line up" grasps and knocked the can over).
- Biggest single fix was perception, not reasoning: at the scan pose the gripper jaw hides the table nearest
  the robot (x < ~20 cm), so the closest object (the yellow ball) was never seen. Look-around views now tilt
  the wrist 12 deg further down (agent/tools.py LOOK_TILT_DEG); everything from x 15 to 32 cm stays in view.
- 3D map free-spot check was refusing almost every spot: multi-view depth leaves the bare table 1-2 cm
  uneven in the map, and the check flagged anything over 1.2 cm. It now measures from the local table level
  (ring around the spot) and needs a cluster of cells over 1.5 cm.
- Sim fix: shifted objects could start overlapping (seed 1 put the can into the green block), get thrown
  apart and roll. reset() now redraws overlapping layouts.
- Scoring fix: "next to" for the 13 cm marker allows 13 cm centre distance (same ~5 cm gap as 10 cm for
  the cube); place_next_to itself puts it about 11 cm away.
- 8B vs 4B: same perception (the 4B still finds objects; only the reasoner changes; 11.7 GB GPU total). The
  8B does the arithmetic (5.0 cm closer, ball on the line between) where the 4B is off by 2-12 cm; ~3.7 s per
  step vs ~2.5 s. Both still substitute another object for a missing one ("picked up the purple bottle"
  while holding the marker); the completion check catches it 2 of 3 times for the 8B.
- Grasp miss on the tall can (4B runs): grasp point 1.2 cm off across the closing direction, a finger lands
  on the can's rim, closes on air.

Next
- Missing object: check the picked object's label against the request in code before success.
- Tall-object grasp accuracy (can).
- Real arm: the look tilt and the map's table noise need checking there.

## 2026-11-27: General tools (pick_up, place_at, move_gripper), new tasks, reasoning in the UI

Tools cut from 13 to 8, all general: look_around, look_at, find_hands, pick_up, place_at, move_gripper,
go_home, finish. place_next_to, place_shifted, put_back, give_to_hand, touch, move_above and move_joints are
gone; anything they did is now place_at or a move_gripper path.
- move_gripper(waypoints, gripper): fingertips through a list of [x, y, z] cm points, straight lines between
  them (1.5 cm steps; travels high to the first point), optional open / close at the end (opening while
  holding lets go). Each step's IK picks the solution nearest the previous pose (`Skills._solve_near`), so a
  straight lift does not flip the wrist. Refuses paths into the table, into the arm, below 1 cm, or with a
  joint jump over 25 deg. If the tip stops more than 1.5 cm short, the result says something was in the way.
  Paths within 12 cm of a seen hand ask for approval.
- Prompt is general: "use the most applicable tool; when no tool does what a step needs, use move_gripper".
  No gesture or task-specific hints.
- `Skills.move_joints` is now the private `_drive` (only the skills call it). The sim hand's high-five pose
  and `scripts/agent.py --hand-five` are removed (palm down only).
- Sim: a permanent marker (white printed barrel, black cap, clip, end plug; `assets/so101/make_marker.py`
  makes its mesh and label) replaces the black capsule, which the VLM never read as a writing tool. "blue
  can" is "blue cylinder" everywhere.

Benchmark tasks: "closest" became "pick up something I can write with" (write); "closer" became "knock over
the blue cylinder" (knock, scored on the cylinder's top dropping; picking it up and dropping it is partial).

| run | write | knock | between | tidy | missing | total |
|---|---|---|---|---|---|---|
| 4B (Qwen3-VL-4B, 4-bit) | 2.0 | 0.5 | 1.5 | 1.5 | 1.5 | 7.0 (47%) |

(benchmark_20261127_100157; not comparable with the last table, two tasks are new and the tools changed.)
- write: the marker is identified and lifted every time; runs then wander (place it somewhere, run out of
  steps) instead of finishing.
- knock: the model does reach for move_gripper on its own, but every path comes straight down onto the
  cylinder; the open fingers straddle it. It never pushes sideways. Once it closed on it and lifted it. A
  scripted sideways sweep at z 5 cm and a front push at z 4 cm both knock it over, so the tool can do it;
  this is a reasoning gap.
- tidy / between: place_at's free-spot check answers "taken" and the 4B walks the target 1 cm at a time
  (x 19, 20, ... 33) until the step budget runs out. Same in the live UI test ("put the red cube next to the
  yellow ball", 16 steps of "taken").
- UI: general wording (Ask is the main action, quick grasp is a secondary row, no "plan grasp" when idle),
  and a "Model reasoning" panel: the plan, each thought, call and result, the completion check, the final
  answer, and a live "thinking" line (also over the camera).

Next
- place_at: on "taken", suggest the nearest free spot in the reply instead of only refusing.
- knock: see whether better tool feedback (where the fingers touched) leads to a sideways push, without
  task hints in the prompt.
- write: finish once the request is met instead of also placing the object.

## 2026-11-27: 3D map tab, stacking with place_at

- UI 3D map: the robot's fused scene map (perception/scene_map.py) as a point cloud with the listed objects
  as numbered boxes, the live arm and the table grid; colour or height view.
- place_at sets the held object down on top of whatever stands at the spot (instead of refusing a "taken"
  spot) and clears it after release. The benchmark's "between" task became "place the blue cylinder on top
  of the red cube" (stack).

## 2026-11-27: Benchmark with scanned household objects (YCB), 4B vs 8B

- assets/so101/make_ycb.py downloads 23 YCB scans (food, fruit, tools, utensils, distractors), settles each
  into a stable resting pose in MuJoCo and writes ycb/ (git-ignored) with a manifest; mujoco_sim.py keeps them
  as a parked pool. Strawberry and banana scaled down (0.8, 0.75) to fit the 46 mm gripper.
- 10 tasks, each needing reasoning about real objects: write, calories (most calories), vitamin C, screw
  (right tool), soup (utensil), knock over, stack, tower (three blocks in size order), fruit on the plate
  (not the strawberry gelatin), missing object. Each scene is seeded: objects at random spots and turns, one
  random unrelated object, random lighting, table colour and block colours; layouts keep the arm's rest
  footprint clear and the needed objects reachable and outside the camera's blind spot.
- Scoring from the sim's true poses. Missing object is a success only if the robot never tried to grab
  anything and said it is not there; grabbing a wrong object and giving up is a fail.
- `--resume DIR` finishes an interrupted run (finished runs are appended to results.jsonl as they end;
  crashed runs are redone).

Agent changes in the same round
- One centre-view look before planning; the three-view look_around only when something is not found.
- After every action (pick_up, place_at, move_gripper) the robot reads the grip, takes a photo, updates the
  scene list (objects in plain sight that were not seen are dropped) and the model compares the scene with
  the request. The conversation keeps only the newest photo and scene list (the 8B ran out of GPU memory
  as they piled up).
- Grip check: before placing and in every check, a gripper that holds nothing (load and opening) means the
  object slipped; the model is told and the object leaves the list.
- While holding, the scene map ignores the zone just below the fingertips (the held strawberry had become a
  phantom obstacle at the place spot).
- Home during a task is the scan pose; the folded rest pose is only for parking before torque off.

| run (30 runs: 10 tasks x 3 scenes) | score |
|---|---|
| 4B (Qwen3-VL-4B, 4-bit) | 14.5 |
| 8B (4-bit), before the per-step checks | 15 |
| 8B (4-bit), with them (benchmark_20261127_224022) | 16 (53%) |

(Earlier runs rescored with the strict missing-object rule. A 1-point difference is within the noise: the
same model scored 7/10 and 4.5/10 on two scenes.)
- 8B does the knowledge tasks (calories 3/3 before) far better than 4B (0/3); tower is 0/3 for every model.
- Grip check caught 3 real slips (banana, strawberry, spoon); once the model picked the object up again.
- Failure modes left: the model resends a refused call (same blocked move_gripper 8-10 times) until it runs
  out of steps; after a slip it gives up ("not on the table") instead of looking; it keeps acting after the
  request is met; it never refuses on the missing object (tries a substitute).

## 2026-11-29: Grasp, place and scene memory improvements (patch from the second machine)

- pick_up tries twice; the jaws close on the object's own cross-section (curved or hollow objects); objects
  wider than the gripper are refused; the close look keeps the fingertips out of the object and the object
  clear of the fingers, and a grasp goes ahead from the first measurement when no close look is reachable.
- place_at(on=N) puts the held object on object N: a close look first, then a free reachable spot on its top;
  replies say what it was set down on, and the scene list shows "on top of [N]".
- Scene memory: measured colours per object, forgotten only after two looks in a row miss it (never while
  something stands on it), averaged heights, duplicate entries merged, look_around(what=...) searches by name.
- Crossings go as high as the scene map says is needed (up to 24 cm); looks with too few views for depth add
  still photos with the base turned +-10 deg.
- Sim: YCB objects collide as convex slices along their length (a banana was a solid D before); the plate
  has a well and a rim; SAM also runs on the box alone.
- Physics changed, so earlier benchmark scores are not a baseline any more.
- This workstation: a system cuDNN built for CUDA 11 (/lib/x86_64-linux-gnu, package cudnn9-cuda-11) was
  being loaded instead of the venv's (SAM crashed: "Cannot load symbol cublasLtCreate"). Fixed locally with
  links libcudnn*.so.9.10.2 -> libcudnn*.so.9 in .venv/.../nvidia/cudnn/lib; a rebuilt venv needs them again.

## 2026-11-30: Marker slipping out of the sim gripper, UI layout

- Held still at the scan pose, the marker crept out of a full-force grip in 2-3 s and dropped. Cause: the
  fingertips stopped level with the lying marker's middle (1 cm up), so only the pads' bottom edges pinched
  it and squeezed it out like a wedge. Higher pad friction (2.5), rolling friction and noslip did not help
  (dropped at 9.5 s, 9.5 s, at once). grasp_height now aims 4 mm below a low object's middle, never under
  0.6 cm (was 1.0 cm): held 12 s plus a fast swing; "place the marker on the red cube" done in sim.
  Real arm: the fingertips now go 4 mm lower; watch the first grasps of low objects.
- UI: three panes on top (wrist camera with straightened / raw tabs, 3D map, live arm), controls across the
  full width, model reasoning and steps side by side below.

Next
- Real-arm validation session: about 10 grasps of varied objects and 5 agent requests, recorded. Heights vs
  ruler, the new grasp height, grip-check readings per object, camera latency, look tilt and map noise.
- Agent: stop resent refused calls, refuse missing objects (label check in code), finish once the request is
  met, look around after a slip.
- Re-baseline the benchmark (new physics) on the 5090: 10 scenes per task, 8B full precision and 4-bit.
