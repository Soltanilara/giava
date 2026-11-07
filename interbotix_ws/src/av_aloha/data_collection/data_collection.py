import argparse
import os
import json

import sys
import time
import threading

## JAX_PLATFORMS has to be in the environment before anything imports jax,
## and jaxlie (below) does.  GIAVA_JAX_PLATFORM=gpu|cpu|cuda picks the
## backend; the default tries CUDA and falls back to CPU.  See jax_platform.py.
from jax_platform import apply as _jax_apply
_jax_apply()
from pathlib import Path

import numpy as np

from paths import ROS_DEVEL_SITE

for ros_path in (
    Path("/opt/ros/noetic/lib/python3/dist-packages"),
    ROS_DEVEL_SITE,
):
    if ros_path.is_dir():
        ros_path_str = str(ros_path)
        if ros_path_str not in sys.path:
            sys.path.append(ros_path_str)

try:
    import jaxlie
except ImportError:
    jaxlie = None
try:
    import rospy
except ImportError:
    rospy = None

from headset_link import make_headset

from arm_config import ARM_CONFIG, POSES, URDF_PATH
try:
    from study_ik import CoupledStudyIK
except ImportError:
    CoupledStudyIK = None
from oak_preview import OakPreview, resolve_mode as _resolve_preview
from waist_travel import WaistTravel
from camera_manager import (
    adjust_eye_view,
    SYNC_FRAMES,
    select_synchronized_frames,
    CameraConfig,
    CAMERA_SERIALS,
    CAMERA_INTRINSICS,
    save_camera_intrinsics,
    setup_cameras,
    get_active_cameras,
    join_camera_workers,
)
from robot_control import (
    apply_profile_limits,
    create_and_configure_robots,
    build_robot_model,
    quiet_solver_logs,
    get_pose,
    move_to_named_pose,
    move_to_named_poses,
    resolve_middle_waist_shift,
    reset_arms,
    compute_fk_and_ee,
    sync_robot_state,
    command_state_is_stale
)
from servo_health import (
    FaultRecorder,
    OverloadEstimator,
    StallGate,
    ServoWatchdog,
)
from servo_health import check_profile as servo_check_profile
from servo_health import check_shadows as servo_check_shadows
from servo_health import decode as servo_decode
from servo_health import read_hardware_errors as servo_read_errors
from servo_health import recover as servo_recover
from servo_health import report as servo_report
from gripper import (GRIPPER_MODE, GRIPPER_CLOSED, GRIPPER_OPEN,
                          command_gripper, update_gripper,
                          update_gripper_from_trigger)
from dataset import (
    BackgroundEpisodeSaver,
    quiet_libav,
    create_dataset,
    remove_run_if_empty,
    resolve_resume_run,
    build_frame,
)
from data_col_config import (
    anchor_arm_state,
    session_yaw_remap,
    TASKS,
    ARM_MODES,
    ArmTeleopState,
    TeleopConfig,
    TeleopSessionState,
    RobotCommandState,
    CommandKinematicsState,
    LinkGuard,
    compute_camera_arm_target,
    compute_gripper_arm_target,
    start_teleop_session,
    stop_teleop_session,
    clamp_joint_step,
    ControllerJumpGate,
    MAX_ENGAGE_S,
)
from log import (
    SessionStats,
    reset_episode_log,
    log_episode_info,
    write_episode_robustness,
    write_session_config,
)
from transform_utils import pose2mat, quat2mat  # noqa: F401

latest_frames = {
    name: {"color": None, "depth": None} for name in CAMERA_SERIALS
}
latest_timestamps = {
    name: {"color": None, "depth": None} for name in CAMERA_SERIALS
}
frame_lock = threading.Lock()
camera_shutdown = threading.Event()
latest_key = None

def keyboard_listener():
    global latest_key
    while True:
        latest_key = input().strip()

def select_mode():
    mode_names = list(ARM_MODES.keys())

    print("\nAVAILABLE MODES\n")

    for mode, arm_names in enumerate(mode_names):
        print(f"{mode}: {arm_names}")

    while True:
        try:
            idx = int(input("\nSelect mode: "))
            return mode_names[idx]
        except:
            print("Invalid selection")

def now():
    return time.monotonic()

def mark_episode_discarded(dataset_root, episode_idx):
    discard_file = dataset_root / "discarded_episodes.txt"
    with open(discard_file, "a") as f:
        f.write(f"{episode_idx}\n")

def parse_pose_spec(spec, arm_names):
    """'forward' -> every arm to forward; 'right=forward,middle=far_scene' ->
    per arm.  Every active arm must be named in the per-arm form."""
    spec = str(spec).strip().lower()
    if "=" not in spec:
        return {a: spec for a in arm_names}
    out = {}
    for part in spec.split(","):
        arm, _, pose = part.partition("=")
        out[arm.strip()] = pose.strip()
    missing = [a for a in arm_names if a not in out]
    extra = [a for a in out if a not in arm_names]
    if missing or extra:
        raise SystemExit(f"pose spec {spec!r}: missing arms {missing}, "
                         f"unknown arms {extra}; active arms are {arm_names}")
    return out


def park_arms(robots, arm_names, spec):
    """All active arms to the pose(s) named by `spec`, one simultaneous ramp
    (robot_control.move_arms_together), so a per-arm spec is as smooth as a
    shared pose name."""
    from robot_control import get_pose, move_arms_together
    poses = parse_pose_spec(spec, arm_names)
    targets = {a: get_pose(a, poses[a]) for a in arm_names}
    return move_arms_together({a: robots[a] for a in arm_names}, targets)


def _unblock_cameras(pipelines):
    """Wake any camera worker blocked in a driver call, so it can see the
    shutdown flag.  Safe to call twice; every step is best-effort."""
    for name, p in (pipelines or {}).items():
        if isinstance(p, (tuple, list)) and p:
            for q in p[1:]:                      # oak output queues
                try:
                    q.close()
                except Exception:
                    pass
            stop = getattr(p[0], "stop", None)   # dai.Pipeline.stop()
            if callable(stop):
                try:
                    stop()
                except Exception as exc:
                    print(f"[camera] {name}.stop(): {exc}")


_CAMERAS_DOWN = {"done": False}


def shutdown_cameras(pipelines):
    """Stop the camera workers, THEN their devices -- in that order.

    Split out of safe_shutdown and registered with atexit so it also runs on
    Ctrl-C and on a traceback, not only on the 'q' path.  Skipping it is what
    produced `terminate called without an active exception` and a core dump on
    every abnormal exit: the interpreter tore down while a worker was still
    inside a cv2 / librealsense / depthai call.  The recorded data was already
    safe (episode_saver.close runs first, also via atexit), but the cameras
    were left wedged for the next run.  Idempotent -- the 'q' path calls this
    directly and the atexit hook then does nothing.
    """
    if _CAMERAS_DOWN["done"]:
        return
    _CAMERAS_DOWN["done"] = True

    try:
        camera_shutdown.set()
        ## Wake the camera workers before joining: oak_worker blocks in
        ## MessageQueue.get(), so close the queues and stop the pipeline first
        ## (the order depthai wants).
        _unblock_cameras(pipelines)
        stragglers = join_camera_workers(timeout=2.0)
        if stragglers:
            ## Not fatal and not fixable here: a worker stuck on a dead camera
            ## only unblocks when its pipeline stops below.  Say so instead of
            ## looking hung.
            print(f"[camera] still running after 2 s: {', '.join(stragglers)} "
                  f"-- stopping their devices now (they will exit with it).")
    except Exception as exc:
        print(f"[camera] worker shutdown: {exc}")

    try:
        for name, p in (pipelines or {}).items():
            for method in ("stop", "close"):
                fn = getattr(p, method, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception as exc:
                        print(f"[camera] {name}.{method}(): {exc}")
            ## setup_cameras returns {"oak": (device, q_left, q_right),
            ## "realsense": {name: pipeline}}; neither has .stop(), so unpack
            ## both shapes explicitly or nothing gets shut down.
            if isinstance(p, dict):
                for cam_name, pipe in p.items():
                    try:
                        pipe.stop()
                    except Exception as exc:
                        print(f"[camera] {cam_name}.stop(): {exc}")
            elif isinstance(p, (tuple, list)) and p:
                ## dai.Pipeline has no close(); stop() already ran in
                ## _unblock_cameras, so this only waits.  Without it the OAK
                ## died in the destructor with a crash log.
                _wait = getattr(p[0], "wait", None)
                if callable(_wait):
                    try:
                        _wait()
                    except Exception as exc:
                        print(f"[camera] oak wait(): {exc}")
    except Exception as exc:
        print(f"[camera] device shutdown: {exc}")


def safe_shutdown(robots, pipelines, dataset, episode_saver,
                  collecting_episode, dataset_root, episode_idx,
                  quit_pose=None, hold=False, preview=None):
    """Minimal safe shutdown helper to avoid undefined-symbol crashes.

    hold=True ('qh') leaves the arms exactly where they are, torque on, so the
    next launch -- same --start-pose, or none -- starts from here instead of
    ramping down to rest and back up.  Only for a short gap between sessions:
    the servos hold the arm's weight the whole time."""
    try:
        ## Wait for the writer to go idle FIRST: while it drains an episode,
        ## has_pending_frames() would see that episode and queue it a second
        ## time.
        if episode_saver is not None:
            episode_saver.wait_until_idle(announce=True)
        ## Save whatever was in progress rather than lose it.
        ## has_pending_frames(), not collecting_episode, so a half-recorded
        ## episode is written however the session ended.  Verdict unknown here.
        if dataset is not None and (collecting_episode
                                    or dataset.has_pending_frames()):
            episode_saver.save_episode_async("unknown")
            collecting_episode = False
    except Exception:
        pass

    try:
        ## close() -> dataset.finalize(), which flushes the buffered episode
        ## metadata and writes the parquet footers.  WITHOUT IT THE DATASET ON
        ## DISK CANNOT BE LOADED BACK -- quit with 'q', never Ctrl-C.
        if episode_saver is not None:
            episode_saver.close()
    except Exception:
        pass

    try:
        ## Honour --quit-pose here rather than reset_arms' default.  'rest'
        ## sets the arms on their stops so the servos don't hold the arm's
        ## weight all night, which is what cooks the shoulder.
        if hold:
            print("[quit] holding position (torque on) -- arms did NOT park")
        elif quit_pose:
            reset_arms(robots, quit_pose)
        else:
            reset_arms(robots)
    except Exception:
        pass

    ## Close the preview BEFORE parking: a live window of arms being stowed
    ## reads as a running session.  Idempotent; atexit covers every other exit.
    try:
        if preview is not None:
            preview.close()
    except Exception:
        pass

    ## ORDER MATTERS: stop the workers, wait, then tear the devices down.
    ## Stopping a pipeline under a worker still in
    ## wait_for_frames()/queue.get() core-dumps and wedges the cameras.
    shutdown_cameras(pipelines)

    return episode_idx, True

def _parse_args(argv=None):
    """Every command-line option, in one place.

    argparse rejects an unknown flag by name before any hardware is touched,
    and nothing flag-shaped can reach the positional episode index.  Options
    that used to be read from the environment keep that as their default, so
    a shell variable still works and a flag still wins."""
    ap = argparse.ArgumentParser(
        prog="data_collection.py",
        description="Headset teleoperation of GIAVA with episode recording.")
    ap.add_argument("episode_index", nargs="?", type=int, default=0,
                    help="starting hint only: create_dataset() opens a fresh "
                         "run and 'r' replaces this with its own counter")
    ap.add_argument("--mode", default="all", choices=sorted(ARM_MODES),
                    help="which arms are live (default %(default)s)")
    ap.add_argument("--task", default=TASKS[7],
                    help="task name recorded in the dataset "
                         "(default %(default)s)")
    ap.add_argument("--target", default=None,
                    help="shape-sorter piece to start on; see shape_sorter.py")
    ap.add_argument("--episodes", default=None, metavar="N",
                    help="soft per-target goal; the save message counts "
                         "toward it and reminds you at N")
    ap.add_argument("--resume", default=None, metavar="TIMESTAMP|latest",
                    help="append episodes to an existing run instead of "
                         "opening a new one")
    ap.add_argument("--no-cycle", action="store_true",
                    help="keep --target fixed across saves instead of "
                         "stepping the round-robin")
    ap.add_argument("--start-pose", default="forward",
                    help="named pose the arms park at on start and on 'i' "
                         "(default %(default)s)")
    ap.add_argument("--quit-pose", default="rest",
                    help="named pose the arms end at (default %(default)s)")
    ap.add_argument("--inactive-pose", default="rest",
                    help="where the arms this mode does NOT drive are assumed "
                         "to be parked (default %(default)s)")
    ap.add_argument("--scene-cams",
                    default=os.environ.get("GIAVA_SCENE_CAMS", "none"),
                    metavar="none|top|low|top,low",
                    help="scene cameras to record (default none)")
    ap.add_argument("--preview", nargs="?", const="left",
                    default=os.environ.get("GIAVA_OAK_PREVIEW", "off"),
                    metavar="left|right|both",
                    help="OAK stereo on the screen; a bare --preview means "
                         "left.  Put the episode index BEFORE it or write "
                         "--preview=left.  See oak_preview.py")
    ap.add_argument("--fovea", default=os.environ.get("GIAVA_FOVEATION", "1"),
                    metavar="on|off", help="foveated headset stream (default on)")
    ap.add_argument("--coarse-scale",
                    default=os.environ.get("GIAVA_COARSE_SCALE"), metavar="F",
                    help="fovea atlas coarse scale in [0.05, 1.0] (default 0.35)")
    ap.add_argument("--fovea-scale",
                    default=os.environ.get("GIAVA_FOVEA_SCALE"), metavar="F",
                    help="fovea atlas fovea scale in [0.05, 1.0] (default 0.5)")
    ap.add_argument("--policy", default=None, metavar="CKPT",
                    help="human-gated DAgger: the policy drives every arm the "
                         "operator is not gripping; see policy_driver.py")
    ap.add_argument("--policy-n-action-steps", default=None, metavar="N",
                    help="override the checkpoint's n_action_steps")
    ap.add_argument("--replicate", default=None, metavar="SNAPDIR",
                    help="reproduce a rollout's scene positions before each "
                         "episode; see scene_snapshots.py")
    ap.add_argument("--replicate-episodes", default=None, metavar="0,2,7",
                    help="which of SNAPDIR's episodes to replicate")
    ap.add_argument("--place-grid", action="store_true",
                    help="overlay place_grid.py's lattice on top_scene "
                         "between episodes")
    return ap.parse_args(argv)


def main():
    if rospy is None:
        raise ImportError("rospy is required for data collection.")

    ## First, before the ROS node, the cameras or the servos: a bad flag
    ## should fail here, in the shell, not after something is energised.
    args = _parse_args()
    preview_mode = _resolve_preview(args.preview)

    ## Both cosmetic, both must run before the first encode / first URDF parse
    ## (see their docstrings).  GIAVA_QUIET_LIBAV=0 / GIAVA_QUIET_SOLVER=0
    ## restore the chatter.
    quiet_libav()
    quiet_solver_logs()

    rospy.init_node("data_collection")

    global latest_key
    collecting_episode = False
    ## True once teleop has been enabled during the CURRENT episode; see
    ## the record gate in the loop.  Reset with every r / s / d.
    episode_armed = False
    cfg = TeleopConfig()

    stats = SessionStats()

    import shape_sorter as _ss
    task_name = str(args.task).strip()
    if task_name not in TASKS.values():
        raise SystemExit(
            f"--task must be one of {sorted(TASKS.values())}, got '{task_name}'")
    _target = args.target
    ## --episodes N: a soft per-target goal.  Nothing stops at N; the save
    ## message just says "12/30 cube" and, at N, reminds you to switch target
    ## or quit.  Counts are per target and per session (saved, any verdict).
    _goal = args.episodes
    ## --resume: append to an existing run so a session can span restarts and
    ## days without splitting the dataset; numbering continues.
    _resume = args.resume
    ## --no-cycle: keep --target fixed across saves instead of stepping the
    ## round-robin.  For DAgger on one piece, or any single-piece session.
    _no_cycle = args.no_cycle
    ## --policy: human-gated DAgger.  The policy drives every arm the operator
    ## is not gripping; gripping reverts that arm to teleop.  Recorded as an
    ## ordinary episode.  Inert without the flag.
    _policy_ckpt = args.policy
    _policy_steps = args.policy_n_action_steps
    ## --replicate DIR [--replicate-episodes]: ghost the live scene cameras
    ## over a rollout's episode-N snapshot so the object goes back where the
    ## policy failed.  Each start scene is saved to <run>/snapshots/ anyway.
    _replicate = args.replicate
    _replicate_eps = args.replicate_episodes
    ## --place-grid: overlay place_grid.py's lattice on top_scene between
    ## episodes (here, not in place_grid.py, because the RealSense refuses a
    ## second owner).  Same window model as --replicate.
    _place_grid = args.place_grid
    task_ctx = {"task": task_name, "target": None, "saved": {},
                "goal": int(_goal) if _goal else None,
                "perms": [], "round": 0, "slot": 0, "cycle": not _no_cycle}
    if task_name == _ss.TASK_NAME:
        ## The piece order is driven by the code: cycle every permutation so
        ## each piece takes every slot once per cycle, or distractor count
        ## correlates with the target and the policy learns that.
        import itertools
        task_ctx["perms"] = [list(x) for x in
                             itertools.permutations(_ss.CLASS_NAMES)]
        if _target is not None:
            if _target not in _ss.CLASSES:
                raise SystemExit(f"--target must be one of {_ss.CLASS_NAMES}, "
                                 f"got '{_target}'")
            ## Start the cycle on the piece asked for, keeping the balance.
            _k = next(i for i, pm in enumerate(task_ctx["perms"])
                      if pm[0] == _target)
            task_ctx["perms"] = (task_ctx["perms"][_k:] + task_ctx["perms"][:_k])
        _first = task_ctx["perms"][0][0]
        task_ctx["target"] = _first
        task_ctx["task"] = _ss.task_string(_first)
    elif _target is not None:
        raise SystemExit(f"--target only applies to --task {_ss.TASK_NAME}")
    print(f"\nSelected task: {task_name}"
          + (f"   target={task_ctx['target']}   task string: "
             f"'{task_ctx['task']}'" if task_ctx["target"] else "")
          + (f"   goal={task_ctx['goal']}/target" if task_ctx["goal"] else ""))
    if task_ctx["perms"] and not task_ctx["cycle"]:
        print(f"  --no-cycle: target stays '{task_ctx['target']}' for the "
              f"whole session")
    elif task_ctx["perms"]:
        print(f"  round order cycles through {len(task_ctx['perms'])} "
              f"permutations, then repeats:")
        for _i, _pm in enumerate(task_ctx["perms"]):
            print(f"    round {_i + 1}: " + " -> ".join(_pm))

    mode = args.mode

    ## --start-pose / --quit-pose: where the arms park at start (and on 'i')
    ## and at the end.  Recorded, since the start pose shapes the training
    ## distribution.  Validated before the servos are live.
    _pose_names = sorted(set.intersection(
        *(set(POSES[a]) for a in ARM_MODES[mode])))
    start_pose = str(args.start_pose).strip().lower()
    quit_pose = str(args.quit_pose).strip().lower()
    ## Where the arms this mode does NOT drive are assumed to be parked; see
    ## the q vector built below.  Validated against every inactive arm.
    inactive_pose = str(args.inactive_pose).strip().lower()
    for _a in ("left", "right", "middle"):
        if _a not in ARM_MODES[mode] and inactive_pose not in POSES[_a]:
            raise SystemExit(
                f"--inactive-pose={inactive_pose!r} is not a pose {_a} has. "
                f"Available for {_a}: {sorted(POSES[_a])}")

    if quit_pose not in _pose_names:
        raise SystemExit(
            f"--quit-pose={quit_pose!r} is not a pose every arm in --mode "
            f"{mode} has. Available for {ARM_MODES[mode]}: {_pose_names}")
    ## --start-pose takes a shared name OR a per-arm spec
    ## (right=forward,middle=far_scene), so the camera arm can start where it
    ## sees the scene while the manipulator starts at forward.
    for _a, _p in parse_pose_spec(start_pose, ARM_MODES[mode]).items():
        if _p not in POSES[_a]:
            raise SystemExit(
                f"--start-pose: {_a} has no pose {_p!r}. Available for {_a}: "
                f"{sorted(POSES[_a])}")

    _scene_sel = str(args.scene_cams).strip().lower()
    os.environ["GIAVA_SCENE_CAMS"] = _scene_sel   # so the run's config snapshot records it
    _scene_cams = {c.strip() for c in _scene_sel.split(",") if c.strip()}
    _scene_cams.discard("none")
    _unknown = _scene_cams - {"top", "low"}
    if _unknown:
        raise SystemExit(
            f"GIAVA_SCENE_CAMS={_scene_sel!r} names unknown camera(s): "
            f"{sorted(_unknown)}. Valid entries are 'top', 'low', or 'none'.")

    camera_config = CameraConfig(
        top_active="top" in _scene_cams,
        low_active="low" in _scene_cams,
    )
    ## Say it every session: which cameras a dataset contains is not
    ## recoverable from the frames, and a changed default gets noticed a week
    ## later at training time.
    if _scene_cams:
        print(f"[cameras] scene cameras: {', '.join(sorted(_scene_cams))}")
    else:
        print("[cameras] scene cameras OFF (wrist + OAK only). "
              "GIAVA_SCENE_CAMS=top,low to record them -- needed for "
              "env-state / object-centric builds and 3-camera ACT.")

    # background keyboard thread to get user input
    threading.Thread(target=keyboard_listener, daemon=True).start()

    # Startup profile: one line per phase, so 'startup is slow' has a number.
    # Hardware phases can't be cached; the IK compile is (jax_platform.apply).
    _startup_t0 = now()
    _phase_t = [_startup_t0]
    def _phase(label):
        t = now()
        print(f"[startup] {label:<32s} +{t - _phase_t[0]:5.1f}s   (t={t - _startup_t0:5.1f}s)")
        _phase_t[0] = t

    ## Headset stream defaults, measured here (gvlink video.py); setdefault so
    ## an env var wins.  Rate delay 150 ms matters most: the stock 40 ms is one
    ## frame at 25 fps, so jitter alone collapsed the stream to 800 kbps.
    for _k, _v in (("GIAVA_X264_PRESET", "veryfast"),
                   ("GIAVA_X264_THREADS", "4"),
                   ("GIAVA_X264_VBV_MS", "400"),
                   ("GIAVA_HEADSET_FPS", "25"),
                   ("GIAVA_HEADSET_BITRATE_KBPS", "25000"),
                   ("GIAVA_RATE_DELAY_MS", "150")):
        os.environ.setdefault(_k, _v)

    ## Foveation: --coarse-scale = blurred full field (lower = blurrier, 0.35),
    ## --fovea-scale = sharp patch at the gaze (0.5), --fovea off = flat image.
    ## Checked here (AtlasLayout raises in a thread), written to env.
    _hs_kwargs = {}
    _fov_sel = str(args.fovea).strip().lower()
    if _fov_sel in ("0", "off", "no", "false"):
        _hs_kwargs["foveation"] = False
        os.environ["GIAVA_FOVEATION"] = "0"
    elif _fov_sel not in ("1", "on", "yes", "true"):
        raise SystemExit(f"--fovea must be on|off, got '{_fov_sel}'")
    for _flag, _kw, _env, _dflt in (
            ("coarse-scale", "coarse_scale", "GIAVA_COARSE_SCALE", 0.35),
            ("fovea-scale", "fovea_scale", "GIAVA_FOVEA_SCALE", 0.5)):
        _raw = getattr(args, _flag.replace("-", "_"))
        if _raw is None:
            continue
        try:
            _val = float(_raw)
        except ValueError:
            raise SystemExit(f"--{_flag} must be a number, got '{_raw}'")
        if not 0.05 <= _val <= 1.0:
            raise SystemExit(
                f"--{_flag} must be in [0.05, 1.0], got {_val} "
                f"(default {_dflt})")
        _hs_kwargs[_kw] = _val
        os.environ[_env] = repr(_val)
    if _hs_kwargs:
        print(f"[headset] foveation: "
              + ", ".join(f"{k}={v}" for k, v in sorted(_hs_kwargs.items())))
        ## A viewer that requests its own atlas overrides these scales
        ## (GvLinkHeadset._layout_for); --fovea off still wins, since
        ## want_fovea ANDs both ends.
        print("[headset] (a viewer that requests its own atlas overrides the "
              "scales; --fovea off always wins)")

    headset = make_headset(**_hs_kwargs)
    headset.run_in_thread()

    # camera pipelines
    # determine active cameras (use camera manager helper if present; fallback to configured serials)
    active_cameras = get_active_cameras(mode, camera_config)

    print(f"active cam: {active_cameras}")

    # initialize latest frame/timestamp containers now that active_cameras is known
    latest_frames = {cam: None for cam in active_cameras}
    latest_timestamps = {cam: None for cam in active_cameras}

    # setup cameras (headset passed so the OAK worker streams the stereo
    # feed to the VR display while also filling latest_frames for the dataset)
    _phase("headset transport")
    pipelines = setup_cameras(
        active_cameras,
        camera_shutdown,
        frame_lock,
        latest_frames,
        latest_timestamps,
        headset=headset,
    )

    ## Register the moment the devices exist so Ctrl-C and tracebacks tear the
    ## cameras down like 'q'.  atexit is LIFO and episode_saver.close registers
    ## later, so the dataset finalizes first.
    import atexit
    atexit.register(shutdown_cameras, pipelines)

    ## OAK preview window, built even when off so the loop can publish
    ## unconditionally.  It reads the same latest_frames the episode writer
    ## does, so it streams whether or not an episode is recording.
    preview = OakPreview(preview_mode, active_cameras)
    atexit.register(preview.close)

    arm_names = ARM_MODES[mode]

    episode_stats = reset_episode_log(active_cameras, arm_names)
    ## Servo health, same stack as teleop.  A limp servo keeps accepting
    ## commands, so an episode against a fallen arm looks valid on disk.  All
    ## three read the already-subscribed joint_states; free per tick.
    watchdog = ServoWatchdog(arm_names)
    overload = OverloadEstimator(arm_names)
    stallgate = StallGate(arm_names)
    ## Driver-space travel limit for the camera arm's waist.  Inert unless
    ## configured or learning -- see waist_travel.py for why the physical stop
    ## is invisible to the URDF, the driver and the solver alike.
    waist_travel = WaistTravel("middle")
    if "middle" in arm_names:
        print(waist_travel.describe())
    faultlog = FaultRecorder(arm_names, seconds=20.0,
                             rate_hz=1.0 / cfg.control_dt)
    _overload_last_print = {arm: -10 ** 9 for arm in arm_names}
    _faulted = {arm: False for arm in arm_names}
    _pending_reboot = {}

    tick_counter = 0
    _gate_last_print = [-10**9]
    ## DAgger bookkeeping: where each arm's joints sit in the policy's action
    ## vector, and a throttle for the "holding" message.
    from policy_driver import arm_slices as _arm_slices
    _dagger_slices = _arm_slices(arm_names)
    _dagger_last_print = [-10**9]
    _dagger_prev_human = [frozenset()]
    _dagger_frames = {"policy": 0, "human": 0}
    ## 'p' toggles this.  The policy drives ONLY while it is True (and an
    ## episode is recording); 'r' alone leaves the arm parked, so the operator
    ## decides when autonomy starts, not the recorder.
    dagger_play = False
    _dagger_last_grip = {}
    _table_gate_last_print = [-10**9]
    _waist_last_print = [-10**9]
    _frozen_prev = {"left": None, "right": None}
    _frozen_ticks = {"left": 0, "right": 0}
    ## Rejects controller/head poses that moved faster than a hand can.  See
    ## ControllerJumpGate in data_col_config.py for what the zeros/frozen
    ## guards miss.
    jump_gate = ControllerJumpGate()
    ## Gate counters are session-cumulative; the per-episode robustness record
    ## wants per-episode numbers, so snapshot the counters when an episode
    ## starts and diff at save time.
    gate_baseline = ({}, {})
    if not jump_gate.enabled:
        print("[tracking] controller jump gate DISABLED "
              "(GIAVA_CTRL_JUMP_GATE=0)")

    _phase("cameras")
    robots = create_and_configure_robots(arm_names)
    ## Ask the motors which profile they run and make the clamp agree.
    ## Read-only; with GIAVA_PROFILE_MODE unset it reports and changes nothing,
    ## so an existing recording session is unaffected.
    apply_profile_limits(robots, cfg, arm_names)

    # Middle-waist driver frame = physical motor re-clock.  Resolved and
    # reported in ONE place so this and teleop.py cannot drift apart; see
    # robot_control.resolve_middle_waist_shift.
    waist_shift = 0.0
    if "middle" in arm_names:
        waist_shift = resolve_middle_waist_shift(robots["middle"])

    _phase("arms + servo profiles")
    robot, arm_data = build_robot_model(mode)

    # Coupled three-arm IK (ik_study winner: smoothing 0.05 + centering 0.5 +
    # sphere self-collision, margin 20 mm / weight 100; pose 50/10).  One
    # solve per tick for all arms — replaces per-arm solve_single_arm_ik.
    if CoupledStudyIK is None:
        raise ImportError("study_ik.CoupledStudyIK unavailable — check ik/study/.")

    _phase("pyroki/urdf robot model")
    coupled_ik = CoupledStudyIK(
        robot,
        URDF_PATH,
        ee_links={a: ARM_CONFIG[a]["ee_link"] for a in ("left", "right", "middle")},
        # Smoothing is scaled against the *actual* control period, so changing
        # the loop rate keeps the study's physical velocity budget.
        control_dt=cfg.control_dt,
        waist_driver_shift=waist_shift,
    )
    print("Compiling coupled IK solver (a few seconds)...")
    _t0 = now()
    coupled_ik.warmup(np.asarray(robot.joint_var_cls(0).default_factory(), dtype=np.float32))
    print(f"Coupled IK ready in {now() - _t0:.1f} s")
    _phase("IK build + compile (jax cache)")

    ## Tube-MPC reference filter, opt-in (GIAVA_TUBE_MPC=1): one filter per arm
    ## on the driver's limit arrays.  Off = today's path exactly.  Everything
    ## it does lands in the config snapshot and robustness.jsonl.
    tube_filters = None
    if os.environ.get("GIAVA_TUBE_MPC", "0") == "1":
        from tube_mpc_hook import build_arm_filter
        ## Default left,right: the middle waist's driver frame is shifted from
        ## the URDF's (driver_to_urdf), so a URDF-limit box is wrong for it
        ## until the hook learns the shift.  GIAVA_TUBE_ARMS adds middle.
        _tube_arms = [a.strip() for a in os.environ.get(
            "GIAVA_TUBE_ARMS", "left,right").split(",") if a.strip()]
        tube_filters = {}
        for _a in arm_names:
            if _a not in _tube_arms:
                print(f"[tube_mpc] {_a}: bypassed (GIAVA_TUBE_ARMS={','.join(_tube_arms)})")
                continue
            _gi = robots[_a].arm.group_info
            tube_filters[_a] = build_arm_filter(
                _a, _gi.joint_lower_limits, _gi.joint_upper_limits,
                cfg.driver_limit_margin)
            _f = tube_filters[_a]
            print(f"[tube_mpc] {_a}: {_f.n} joints, state={_f.state_source}, "
                  f"lookahead={_f.lookahead}, dt={_f.cfg.dt}, horizon={_f.cfg.horizon}")
            if abs(_f.cfg.dt - cfg.control_dt) > 1e-6:
                print(f"[tube_mpc] !! config dt {_f.cfg.dt} != control_dt "
                      f"{cfg.control_dt}: the filter's model is wrong for this "
                      f"loop rate. Fix dt in the yaml or GIAVA_CONTROL_HZ.")

    ## Touch recording for calibration/touch_calibrate.py
    ## (GIAVA_TOUCH_RECORD=1): GIAVA_TOUCH_BUTTON (default B) appends both
    ## arms' measured joints and flange poses.  Grippers closed, tips touching.
    _touch = None
    if os.environ.get("GIAVA_TOUCH_RECORD", "0") == "1":

        _touch_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "calibration", "data", "robot")
        os.makedirs(_touch_dir, exist_ok=True)
        _touch = {
            "button": os.environ.get("GIAVA_TOUCH_BUTTON", "b").strip().lower(),
            "path": os.path.join(_touch_dir, f"touch_{time.strftime('%Y%m%d_%H%M%S')}.json"),
            "touches": [], "prev": False, "last": -1e9,
        }
        print(f"[touch] recording on button '{_touch['button'].upper()}' -> {_touch['path']}")
        print("[touch] close BOTH grippers, bring the closed tips together, press the button.")

    ## Hard inter-arm gate on the FINAL clamped command, right before
    ## set_joint_positions: the solver's collision term is soft and runs before
    ## the clamps; this proves separation after them.
    from capsule_gate import build_gate as _build_capsule_gate
    from yourdfpy import URDF as _URDF_for_gate
    capsule_gate = _build_capsule_gate(robot, _URDF_for_gate.load(URDF_PATH))

    ## Hard table-floor gate, same call site and reasoning against the table
    ## plane (table_gate.py).  Hardware-validated 2026-09-09, margin never
    ## swept.
    from table_gate import build_gate as _build_table_gate
    table_gate = _build_table_gate(robot, _URDF_for_gate.load(URDF_PATH))

    ## All arms on ONE ramp: `move_to_named_pose` in a loop is serial
    ## (blocking=True sleeps the caller) and each of its waypoints was its own
    ## accelerate-and-stop.  See robot_control.move_arms_together.
    _phase("gates + tube-mpc + headset link")
    park_arms(robots, arm_names, start_pose)
    _phase("park to start pose")

    ## Where the arms are parked right now.  Tracks 'i' so each episode records
    ## the pose it actually started from, not one session-level value.
    current_start_pose = start_pose

    ## Inactive arms are NOT at URDF zero: left-arm zero points through the
    ## right arm's workspace and blocked legal --mode right_av motion.  Assume
    ## --inactive-pose (default 'rest'); pass the real pose if it differs.
    q = np.zeros(robot.joints.num_actuated_joints, dtype=float)

    ## arm_data only holds the arms this mode drives, so inactive arms' joint
    ## indices must come from the full robot model (an `a in arm_data` test
    ## skipped them all).
    _inactive = [a for a in ("left", "right", "middle") if a not in arm_names]
    for arm_name in _inactive:
        n = ARM_CONFIG[arm_name]["num_joints"]
        _idx = [robot.joints.actuated_names.index(j)
                for j in ARM_CONFIG[arm_name]["joint_names"]]
        q[_idx] = np.asarray(get_pose(arm_name, inactive_pose), dtype=float)[:n]
    if _inactive:
        print(f"[gate] inactive arm(s) {_inactive} assumed at "
              f"'{inactive_pose}' for collision checking "
              f"(--inactive-pose to change). THEY ARE NOT SENSED -- if one is "
              f"parked elsewhere, the gate is checking the wrong geometry.")

    for arm_name in arm_names:
        n = ARM_CONFIG[arm_name]["num_joints"]
        q[arm_data[arm_name]["joint_indices"]] = np.asarray(
            robots[arm_name].dxl.joint_states.position[:n],
            dtype=float,
        )

    fk, ee = compute_fk_and_ee(robot, coupled_ik.driver_to_urdf(q), arm_data)


    cmd_kin = CommandKinematicsState(q_cmd=q.copy(),
        T_cmd={
            arm: ee[arm].copy() for arm in arm_names
        },
    )

    # print(type(cmd_kin.T_cmd["left"]))
    # print(np.shape(cmd_kin.T_cmd["left"]))
    # print(cmd_kin.T_cmd["left"])


    cmd_state = RobotCommandState(
        last_arm_cmd_time={arm: 0.0 for arm in arm_names},
        last_cmds={
            arm: q[arm_data[arm]["joint_indices"]].copy()
            for arm in arm_names
        },
    )

    teleop_state = TeleopSessionState()

    full_joint_velocity_limits = np.ones(robot.joints.num_actuated_joints) * cfg.full_joint_velocity_limits_value

    ## A starting hint only: create_dataset() always opens a FRESH run folder,
    ## so the dataset's own episode counter starts at 0 regardless, and 'r'
    ## below replaces this with that authoritative index.
    episode_idx = args.episode_index
    gripper_actions = {arm: 0.1 for arm in ARM_MODES[mode]}
    
    _resume_run = (resolve_resume_run(task_name, _resume.strip())
                   if _resume else None)
    ## The checkpoint records which dataset it trained on; that dataset's
    ## meta.json carries the waist branch the policy expects.
    _policy_ds_root = None
    if _policy_ckpt:
        ## lerobot writes train_config.json INSIDE pretrained_model/ (that is
        ## what train_real.py --resume points --config_path at).
        try:
            _tc = json.loads((Path(_policy_ckpt) / "train_config.json").read_text())
            from paths import checkpoint_dataset_root
            _policy_ds_root = str(checkpoint_dataset_root(_tc["dataset"]["root"]))
        except Exception as _exc:
            print(f"[dagger] could not find the policy's training dataset "
                  f"({_exc}); waist canonicalization will be SKIPPED")

    dataset, dataset_root = create_dataset(task_name, mode, active_cameras,
                                           cfg.control_dt,
                                           resume_run=_resume_run)
    ## Appending to a single-task run: reuse its task string so the dataset
    ## stays one task (the flower run carries the stale name
    ## 'active_vision_data_collection').  Never overrides an explicit --target.
    if _resume_run is not None and task_ctx["target"] is None:
        try:
            import pandas as _pd
            _t = _pd.read_parquet(Path(dataset_root) / "meta" / "tasks.parquet").reset_index()
            _names = [str(x) for x in _t["task"]]
            if len(_names) == 1 and _names[0] != task_ctx["task"]:
                print(f"[resume] frames will carry the run's existing task "
                      f"string {_names[0]!r} (was going to write {task_ctx['task']!r})")
                task_ctx["task"] = _names[0]
        except Exception as _exc:
            print(f"[resume] could not read tasks.parquet ({_exc}); "
                  f"writing {task_ctx['task']!r}")

    # Camera intrinsics travel with the dataset: they are specific to device
    # and resolution, and a recording without them cannot be undistorted later.
    # Written once at session start.
    try:
        intr_path = save_camera_intrinsics(dataset_root / "camera_intrinsics.json")
        print(f"[calib] camera intrinsics -> {intr_path} "
              f"({len(CAMERA_INTRINSICS)} camera(s))")
    except Exception as exc:
        print(f"[calib] could not save camera intrinsics: {exc}")

    ## The resolved config travels with the dataset too: control rate, scales,
    ## clamps and every GIAVA_* override shaped this data and none is
    ## recoverable from the frames.
    _extra = {"gripper_mode": GRIPPER_MODE,
              "start_pose": start_pose,
              "quit_pose": quit_pose,
              ## The session DEFAULT.  Per-episode start poses are in
              ## meta/robustness.jsonl, because the 'i' keys can change it
              ## between episodes.
              "available_poses": _pose_names}
    if tube_filters is not None:
        from tube_mpc_hook import stats_summary as _tube_summary
        _extra["tube_mpc"] = {_a: _tube_summary(_f) for _a, _f in tube_filters.items()}
    _cfg_path = write_session_config(dataset_root, cfg, extra=_extra)
    if _cfg_path:
        print(f"[log] resolved teleop config -> {_cfg_path} "
              f"(gripper mode: {GRIPPER_MODE})")

    ## Thin adapter over lerobot's own streaming encoder (dataset.py): frames
    ## reach the per-camera encoder threads as they are recorded, so saving an
    ## episode does not block the control loop.
    episode_saver = BackgroundEpisodeSaver(dataset)

    ## finalize() is what makes episodes loadable (parquet footers).  It used
    ## to run only on 'q', so any other exit lost the run; registered here so
    ## every exit finalizes.  close() is idempotent.
    import atexit
    ## Registered BEFORE close so it runs AFTER it (atexit is LIFO): a run
    ## that ends with zero saved episodes is deleted once finalize has
    ## flushed everything.  Never for --resume, which appends to a real run.
    if _resume_run is None:
        atexit.register(remove_run_if_empty, dataset_root)
    atexit.register(episode_saver.close)

    # print(f"Dataset: {dataset}")
    # print(f"Dataset root: {dataset_root}")

    ## Turns a gap in the headset uplink into a release rather than a resume.
    ## That matters far more over Tailscale than on a LAN -- see LinkGuard in
    ## data_col_config.py.
    link_guard = LinkGuard()

    next_tick = now()

    _phase("dataset + config snapshot")
    print(f"[startup] total {now() - _startup_t0:.1f}s to READY")
    ## --- shape_sorter piece helpers ------------------------------------
    _PIECE_KEYS = {pc[0] + "r": pc for pc in _ss.CLASS_NAMES} if task_ctx["perms"] else {}

    def _resolve_piece(tok):
        """'triangle', 'tri' or 't' -> 'triangle'; None if ambiguous/unknown."""
        tok = (tok or "").strip().lower()
        if tok in _ss.CLASSES:
            return tok
        hits = [pc for pc in _ss.CLASS_NAMES if pc.startswith(tok)] if tok else []
        return hits[0] if len(hits) == 1 else None

    def _announce_target():
        n = len(task_ctx["perms"][0])
        counts = "  ".join(f"{pc}:{task_ctx['saved'].get(pc, 0)}"
                           for pc in _ss.CLASS_NAMES)
        print(f"\n>>> NEXT: {task_ctx['target'].upper()}   "
              f"(round {task_ctx['round'] + 1}, piece {task_ctx['slot'] + 1}/{n})"
              f"   press r   [{counts}]")

    def _advance_order():
        """Step to the next piece of the round; call for a SAVED episode only
        (a discard should repeat the same piece, not skip it)."""
        if not task_ctx["perms"] or not task_ctx.get("cycle", True):
            return
        n = len(task_ctx["perms"][0])
        task_ctx["slot"] += 1
        if task_ctx["slot"] >= n:
            task_ctx["slot"] = 0
            task_ctx["round"] += 1
            print("\n" + "=" * 62)
            print("  ROUND COMPLETE -- reset the scene:")
            print("    retrieve the pieces from the box")
            print("    place all of them on NEW grid cells")
            print("=" * 62)
        pm = task_ctx["perms"][task_ctx["round"] % len(task_ctx["perms"])]
        task_ctx["target"] = pm[task_ctx["slot"]]
        task_ctx["task"] = _ss.task_string(task_ctx["target"])
        _announce_target()

    ## Built here: after the cameras and arms are up, before the loop.
    policy_driver = None
    _pd_extractor = None
    if _policy_ckpt:
        from policy_driver import PolicyDriver
        _pd_task = task_ctx["task"] if task_ctx["target"] else None
        policy_driver = PolicyDriver(
            _policy_ckpt, mode, arm_names, device="cuda",
            dataset_root=_policy_ds_root, task_string=_pd_task,
            n_action_steps=(int(_policy_steps) if _policy_steps else None))
        _missing = [c for c in policy_driver.cameras if c not in active_cameras]
        if _missing:
            raise SystemExit(
                f"--policy needs camera(s) {_missing}, which --mode {mode} "
                f"does not open. Collect in the mode the policy was trained in.")
        print(f"[dagger] policy loaded: {policy_driver.describe()}")

        ## Env-state for DAgger: an --env-state checkpoint needs
        ## environment_state computed exactly as rollout_policy.py does, or you
        ## correct a policy you never evaluated.
        _pd_env_scene = None
        if policy_driver.env_key is not None:
            _pd_env_scene = "shape_sorter" if task_ctx["target"] else "flower"
            _pd_want = int(np.prod(
                policy_driver.cfg.input_features[policy_driver.env_key].shape))
            from rollout_policy import make_extractor as _make_extractor
            _pd_extractor = _make_extractor(
                _pd_env_scene, task_ctx["target"], _pd_want)
            if _pd_want != _pd_extractor.FEATURE_DIM:
                raise SystemExit(
                    f"--policy takes a {_pd_want}-d {policy_driver.env_key} "
                    f"but the {_pd_env_scene} extractor emits "
                    f"{_pd_extractor.FEATURE_DIM}.  Wrong scene for this "
                    f"checkpoint.")
            if "top_scene" not in active_cameras:
                raise SystemExit(
                    "--policy needs env-state, which is computed from "
                    "top_scene -- and this session did not open that "
                    "camera.  top_scene is gated by camera_config."
                    "top_active, not by --mode.")
            print(f"[dagger] env-state: feeding {policy_driver.env_key} "
                  f"({_pd_want}-d, scene={_pd_env_scene}"
                  + (f", target={task_ctx['target']}"
                     if task_ctx["target"] else "") + ")")

        def _pd_env_vec(frames):
            """The env-state vector for this tick, or (None, why).  Prefers
            the tick's own top_scene frame so the features describe the same
            instant as the image tokens."""
            if _pd_extractor is None:
                return None, None
            img = frames.get("top_scene")
            if img is None:
                with frame_lock:
                    img = latest_frames.get("top_scene")
                    img = img.copy() if img is not None else None
            if img is None:
                return None, "no top_scene frame for env-state"
            if getattr(_pd_extractor, "NEEDS_TWO_CAMERAS", False):
                ## wrist_features: gripper-centric vector needs the wrist
                ## frame as well (see rollout_policy.env_vector).
                wimg = frames.get("right_wrist")
                if wimg is None:
                    with frame_lock:
                        wimg = latest_frames.get("right_wrist")
                        wimg = wimg.copy() if wimg is not None else None
                if wimg is None:
                    return None, "no right_wrist frame for env-state"
                return _pd_extractor(wimg, img), None
            return _pd_extractor(img), None
        ## One throwaway inference now, so the first REAL tick does not pay
        ## the ~180 ms CUDA warmup (measured: policy_ms max 179 ms on the
        ## first tick, 0.8 ms mean after).  Waits briefly for the cameras.
        _t_wait = now()
        while (now() - _t_wait) < 3.0:
            with frame_lock:
                _wf = {c: latest_frames.get(c) for c in policy_driver.cameras}
            if all(v is not None for v in _wf.values()):
                break
            time.sleep(0.05)
        if all(v is not None for v in _wf.values()):
            _ws = np.concatenate([
                np.concatenate([np.asarray(robots[a].dxl.joint_states.position[
                    :ARM_CONFIG[a]["num_joints"] + 1], dtype=np.float32)])
                if ARM_CONFIG[a]["has_gripper"] else
                np.asarray(robots[a].dxl.joint_states.position[
                    :ARM_CONFIG[a]["num_joints"]], dtype=np.float32)
                for a in arm_names])
            _t0w = now()
            _wv, _ = _pd_env_vec({c: v.copy() for c, v in _wf.items()})
            policy_driver.act(_ws, {c: v.copy() for c, v in _wf.items()},
                              env_vec=_wv)
            policy_driver.reset()
            print(f"[dagger] warmed up ({(now() - _t0w) * 1e3:.0f} ms, excluded)")
        else:
            print("[dagger] cameras not up yet -- first policy tick will be slow")
        print("[dagger] press p to PLAY (policy drives); hold A/X to take an "
              "arm over, release to hand it back; p again to PAUSE.")

    ## Scene replication state (--replicate).  `cams` are the fixed scene
    ## cameras (the wrist camera moves).  `i` indexes `eps` and advances only
    ## on a SAVED episode; `rep <n>` / `rep next` / `rep list` move it by hand.
    from scene_snapshots import (save_snapshot, load_snapshot,
                                 alignment_view, list_episodes)
    _pg = {"on": _place_grid, "tick": 0, "window": False, "warned": False}
    _rep = {"dir": None, "eps": [], "i": 0, "cams": [], "tick": 0,
            "cache": (None, {}), "window": False}
    _rep["cams"] = [c for c in active_cameras if not c.endswith("_wrist")]
    _own_snap_dir = Path(dataset_root) / "snapshots"
    if _replicate:
        _rep["dir"] = Path(_replicate)
        if not _rep["dir"].exists():
            raise SystemExit(f"--replicate: {_rep['dir']} does not exist")
        _all = list_episodes(_rep["dir"])
        if _replicate_eps:
            _rep["eps"] = [int(x) for x in str(_replicate_eps).replace(" ", ",").split(",") if x]
            _bad = [e for e in _rep["eps"] if e not in _all]
            if _bad:
                raise SystemExit(f"--replicate-episodes: {_bad} have no snapshot in "
                                 f"{_rep['dir']} (available: {_all})")
        else:
            _rep["eps"] = _all
        if not _rep["eps"]:
            raise SystemExit(f"--replicate: no ep*_<camera>.png in {_rep['dir']}")
        if not _rep["cams"]:
            raise SystemExit("--replicate needs a scene camera open: add "
                             "--scene-cams top,low")
        print(f"[replicate] {len(_rep['eps'])} reference position(s) from "
              f"{_rep['dir']}: {_rep['eps']}")
        print(f"[replicate] ghost window shows {_rep['cams']} vs reference; "
              f"starts at ep{_rep['eps'][0]:02d}.  rep <n> / rep next / rep list")
    print(f"[snapshot] each episode's starting scene -> {_own_snap_dir}")

    def _rep_current():
        """(reference dir, reference episode) or (None, None)."""
        if _rep["dir"] is None or not _rep["eps"]:
            return None, None
        return _rep["dir"], _rep["eps"][min(_rep["i"], len(_rep["eps"]) - 1)]

    def _rep_close_window():
        if _rep["window"]:
            try:
                import cv2
                cv2.destroyWindow("setup")
                cv2.pollKey()
            except Exception:
                pass
            _rep["window"] = False

    print("READY!")
    print("  keys: r record   ss/sf save success/failure   d discard   "
          f"i re-park ({start_pose})   sync re-read arms   q quit ({quit_pose})"
          f"   qh quit holding position"
          + ("   cr/tr/fr set piece + record   target <piece> switch   "
             "next skip a piece" if task_ctx["target"] else ""))
    if task_ctx["perms"]:
        print("  ss/sf take an optional piece to RELABEL the episode being "
              "saved, e.g. 'ss triangle' or 'ss t'")
    print(f"  park at:  {'  '.join('i' + a for a in _pose_names)}")
    print("  servo: e health report   profile   shadow   clear release a hold"
          "   reboot -> reboot! clear a latched fault")

    ## Dead-man timer state (GIAVA_MAX_ENGAGE_S); inert when it is 0.
    _teleop_since = now()
    _engage_latched = False

    while not rospy.is_shutdown():
        loop_start = now()

        key = latest_key
        latest_key = None

        ## Re-park with 'i': alone -> --start-pose; 'i<pose>' if every active
        ## arm has it.  A key so the start pose can vary between episodes
        ## (recorded in robustness.jsonl).  No other key starts with 'i'.
        if key and key[0] == "i":
            ## Guard FIRST: a mistyped 'i' mid-episode used to stop teleop
            ## before noticing the episode, leaving a half-recorded
            ## demonstration.  Now it changes nothing during an episode.
            if collecting_episode:
                print("\nIn the middle of collecting episode. Press ss / sf to "
                      "save and stop before re-parking.")
                continue

            _sel = key[1:].strip().lower()
            if not _sel:
                _target = start_pose
            elif _sel in _pose_names:
                _target = _sel
            else:
                print(f"\n[pose] no pose named '{_sel}' on every active arm. "
                      f"Spell the name out in full: "
                      f"{', '.join('i' + a for a in _pose_names)}")
                continue

            stop_teleop_session(teleop_state)

            ## One ramp for every arm, not a loop -- see
            ## robot_control.move_arms_together.
            park_arms(robots, arm_names, _target)
            current_start_pose = _target

            # Allow the latest ROS joint-state message to arrive after the final motion.
            rospy.sleep(0.05)

            sync_robot_state(robots=robots, robot=robot, arm_data=arm_data,
                             arm_names=arm_names, cmd_kin=cmd_kin, cmd_state=cmd_state,
                             to_urdf=coupled_ik.driver_to_urdf)

            print(f"\nREADY  (parked at '{_target}')")
            continue

        ## The piece shortcuts only exist for shape_sorter; in a session
        ## without --task every handler silently ignored them, which looked
        ## like a bug.  Name the missing flag.
        if key in ("cr", "tr", "fr", "next") and not task_ctx["perms"]:
            print(f"\n'{key}' needs --task {_ss.TASK_NAME}; this session is "
                  f"'{task_name}'. Restart with:\n"
                  f"    python data_collection.py --mode {mode} "
                  f"--task {_ss.TASK_NAME} --target cube --episodes 50")
            continue

        ## Piece shortcuts (shape_sorter): 'cr'/'tr'/'fr' set the target AND
        ## start recording, because the target must be right before 'r' and the
        ## two-step is easy to forget when the order changes every round.
        if key and task_ctx["target"] and key in _PIECE_KEYS:
            _piece = _PIECE_KEYS[key]
            if collecting_episode:
                print(f"\nAlready recording. Press ss / sf to save (add a "
                      f"piece name to relabel) or d to discard.")
                continue
            task_ctx["target"] = _piece
            task_ctx["task"] = _ss.task_string(_piece)
            key = "r"          # fall through to the record handler below

        ## 'p': play/pause the policy (DAgger).  Play arms the recording and
        ## drops any queued chunk so the first motion plans from the scene as
        ## it is now; pause leaves every arm holding.
        if key == "p" and policy_driver is not None:
            if not collecting_episode:
                print("\nPress r first -- the policy only drives inside an episode.")
                continue
            dagger_play = not dagger_play
            if dagger_play:
                policy_driver.reset()
                if _pd_extractor is not None:
                    _pd_extractor.reset()
                if not episode_armed:
                    episode_armed = True
                print("\n[dagger] >>> PLAY: POLICY driving.  Hold A (right) / X "
                      "(left) to take over; release to hand back; p to pause.")
            else:
                print("\n[dagger] || PAUSE: arms holding.  p to resume, ss/sf "
                      "to save, d to discard.")
            continue

        ## 'rep <n>' / 'rep next' / 'rep list': move the scene-replication
        ## cursor by hand (a position to redo, or one to skip).
        if key and key.split()[0] == "rep":
            if _rep["dir"] is None:
                print("\nNo --replicate directory for this session.")
                continue
            _arg = key.split()[1] if len(key.split()) > 1 else "list"
            if _arg == "list":
                print("\n[replicate] " + "  ".join(
                    f"{'>' if k == _rep['i'] else ' '}ep{e:02d}"
                    for k, e in enumerate(_rep["eps"])))
            elif _arg == "next":
                _rep["i"] = min(_rep["i"] + 1, len(_rep["eps"]) - 1)
                print(f"\n[replicate] now ep{_rep['eps'][_rep['i']]:02d}")
            else:
                try:
                    _e = int(_arg)
                except ValueError:
                    print(f"\n[replicate] rep <n>|next|list, got {_arg!r}")
                    continue
                if _e in _rep["eps"]:
                    _rep["i"] = _rep["eps"].index(_e)
                elif _e in list_episodes(_rep["dir"]):
                    _rep["eps"].insert(_rep["i"], _e)
                    print(f"[replicate] ep{_e:02d} was not in the list; inserted")
                else:
                    print(f"\n[replicate] no snapshot for ep{_e:02d} in {_rep['dir']}")
                    continue
                print(f"\n[replicate] now ep{_rep['eps'][_rep['i']]:02d}")
            continue

        ## 'next': step the round order on WITHOUT recording -- a piece is
        ## out of reach, already in the box, or the round got out of step.
        if key == "next" and task_ctx["perms"]:
            if collecting_episode:
                print("\nFinish or discard the current episode first.")
                continue
            if policy_driver is not None:
                _tot = _dagger_frames["policy"] + _dagger_frames["human"]
                if _tot:
                    print(f"  [dagger] {_dagger_frames['human']}/{_tot} frames "
                          f"({_dagger_frames['human'] / _tot:.0%}) were YOUR "
                          f"correction; the rest the policy drove")
            _advance_order()
            continue

        ## 'sync': re-seed the IK / command state from the MEASURED joints
        ## without moving anything -- after the arms were driven from another
        ## terminal (move_arms.py) or nudged by hand between episodes.
        if key == "sync":
            if collecting_episode:
                print("\nFinish or discard the current episode first.")
                continue
            stop_teleop_session(teleop_state)
            rospy.sleep(0.05)
            sync_robot_state(robots=robots, robot=robot, arm_data=arm_data,
                             arm_names=arm_names, cmd_kin=cmd_kin, cmd_state=cmd_state,
                             to_urdf=coupled_ik.driver_to_urdf)
            print("\nREADY  (synced to measured joint state, arms not moved)")
            continue

        ## 'target <piece>' switches which piece the NEXT episodes are about
        ## (shape_sorter only).  Refused mid-episode: the task string is
        ## attached to every frame, so it must not change under a recording.
        if key and key.split()[:1] == ["target"]:
            if task_ctx["target"] is None:
                print(f"\n'target' only applies to --task {_ss.TASK_NAME}.")
                continue
            if collecting_episode:
                print("\nFinish or discard the current episode first "
                      "(ss / sf / d), then switch target.")
                continue
            _parts = key.split()
            if len(_parts) != 2 or _parts[1] not in _ss.CLASSES:
                print(f"\nUsage: target <{'|'.join(_ss.CLASS_NAMES)}>"
                      f"   (now: {task_ctx['target']})")
                continue
            task_ctx["target"] = _parts[1]
            task_ctx["task"] = _ss.task_string(_parts[1])
            print(f"\nTARGET -> {_parts[1]}   task string: '{task_ctx['task']}'")
            continue

        ## 'ss' saves as SUCCESS, 'sf' as FAILURE; both kept, labelled in
        ## episode_outcomes.jsonl.  'd' discards.  No prompt: a modal question
        ## mid-session is one more thing to get wrong.
        _save_parts = key.split() if key else []
        if _save_parts and _save_parts[0] in ("s", "ss", "sf"):
            if _save_parts[0] == "s":
                print("\nAmbiguous -- ss = save as success, sf = save as "
                      "failure, d = discard.")
                continue
            if not collecting_episode:
                print("\nNo active episode to save.")
                continue
            outcome = "success" if _save_parts[0] == "ss" else "failure"

            ## Last chance to fix the label: 'ss triangle' (or 'ss t') saves
            ## under that target whatever was set while recording.  A
            ## mislabelled episode teaches the wrong object.
            _task_override = None
            if len(_save_parts) > 1:
                _fix = _resolve_piece(_save_parts[1])
                if _fix is None:
                    print(f"\nUnknown piece {_save_parts[1]!r} -- one of "
                          f"{_ss.CLASS_NAMES}. Episode NOT saved.")
                    continue
                if _fix != task_ctx["target"]:
                    _task_override = _ss.task_string(_fix)
                    print(f"\nRELABEL: this episode -> {_fix} "
                          f"(was {task_ctx['target']})")
                    task_ctx["target"] = _fix
                    task_ctx["task"] = _task_override
            stop_teleop_session(teleop_state)
            collecting_episode = False
            episode_armed = False
            ## save_episode_async() hands buffer and encoder to the writer
            ## thread and installs fresh ones, so 'r' can follow at once.  It
            ## raises on an empty buffer; that must not kill the session.
            try:
                saved_idx = episode_saver.save_episode_async(
                    outcome, task_override=_task_override)
            except Exception as exc:
                print(f"\nNOTHING TO SAVE ({exc}) -- episode dropped.")
                episode_stats = reset_episode_log(active_cameras, arm_names)
                continue
            episode_idx = saved_idx
            log_episode_info(episode_idx, episode_stats)
            ## Tracking quality belongs with the episode: one recorded through
            ## a dozen controller discontinuities is different data, and this
            ## is the only place that is visible.
            _tsum = jump_gate.summary()
            if _tsum:
                print(_tsum)
            ## Per-episode gate deltas (counters are session-cumulative).
            _gate_deltas = {
                "discontinuities": {
                    k: v - gate_baseline[0].get(k, 0)
                    for k, v in jump_gate.events.items()
                    if v - gate_baseline[0].get(k, 0) > 0},
                "ticks_held": {
                    k: v - gate_baseline[1].get(k, 0)
                    for k, v in jump_gate.holds.items()
                    if v - gate_baseline[1].get(k, 0) > 0},
            }
            if tube_filters is not None:
                from tube_mpc_hook import stats_summary as _tube_summary
                _gate_deltas["tube_mpc"] = {
                    _a: _tube_summary(_f) for _a, _f in tube_filters.items()}
                for _a, _f in tube_filters.items():
                    ## per-episode: the hook's lists are session-cumulative
                    _f.stats.solve_ms.clear()
                    _f.stats.intervention_rad.clear()
            write_episode_robustness(dataset_root, saved_idx, outcome,
                                     episode_stats, gate_deltas=_gate_deltas,
                                     extra={"start_pose": current_start_pose,
                                            "snapshot_dir": str(_own_snap_dir),
                                            "replicate_of": (
                                                f"{_rep_current()[0]}/ep{_rep_current()[1]:02d}"
                                                if _rep_current()[0] is not None else None)})
            ## The DATASET decides the next index, not a local counter: a
            ## discard reuses the index and a counter would not, after which
            ## every logged number names the wrong episode.
            episode_idx = episode_saver.next_episode_index
            _tgt = task_ctx["target"] or task_name
            task_ctx["saved"][_tgt] = task_ctx["saved"].get(_tgt, 0) + 1
            _n = task_ctx["saved"][_tgt]
            _progress = (f"  [{_n}/{task_ctx['goal']} {_tgt}]" if task_ctx["goal"]
                         else f"  [{_n} {_tgt} this session]")
            print(f"\nepisode_{saved_idx:04d} HANDED TO WRITER ({outcome}) -- "
                  f"ready for episode_{episode_idx:04d}, press r{_progress}")
            if policy_driver is not None:
                _tot = _dagger_frames["policy"] + _dagger_frames["human"]
                if _tot:
                    print(f"  [dagger] {_dagger_frames['human']}/{_tot} frames "
                          f"({_dagger_frames['human'] / _tot:.0%}) were YOUR "
                          f"correction; the rest the policy drove")
            _advance_order()
            if _rep["dir"] is not None:
                if _rep["i"] + 1 < len(_rep["eps"]):
                    _rep["i"] += 1
                    print(f"  [replicate] next: set the scene to "
                          f"ep{_rep['eps'][_rep['i']]:02d} "
                          f"({_rep['i'] + 1}/{len(_rep['eps'])})")
                else:
                    print(f"  [replicate] all {len(_rep['eps'])} reference "
                          f"positions done; staying on ep{_rep['eps'][-1]:02d} "
                          f"(rep <n> to revisit)")
            if task_ctx["goal"] and _n >= task_ctx["goal"]:
                print(f"  goal reached for {_tgt}: "
                      + (f"`target <piece>` to switch, or " if task_ctx["target"] else "")
                      + "q to finish (arms park at "
                      f"'{quit_pose}')   session so far: {task_ctx['saved']}")
            continue

        if key == "d":
            if not collecting_episode:
                print("\nNo active episode to discard.")
            else:
                print("\nDiscarding the current episode.")
                stop_teleop_session(teleop_state)
                collecting_episode = False
                episode_armed = False
                ## Cancels the in-flight streaming encode and drops the
                ## buffer.  Episodes already saved are untouched.
                episode_saver.discard_current_episode()
                ## Do NOT advance the index: clear_episode_buffer() reuses it.
                ## KEEP the return value; dropping it left episode_stats None
                ## and killed the session on the next tick.
                episode_stats = reset_episode_log(active_cameras, arm_names)
                print(f"\nEPISODE DISCARDED (episode_{episode_idx:04d} will be "
                      "reused)")
            continue

        if key == "r":
            if collecting_episode:
                print("\nAlready recording episode. Press ss / sf to save or "
                      "d to discard.")
            else:
                ## begin_episode() installs a private buffer and encoder so
                ## recording overlaps the writer finishing the last one.
                ## Blocks only GIAVA_MAX_PENDING_SAVES episodes behind.
                episode_idx = episode_saver.begin_episode()
                ## The scene the operator committed to IS the episode's
                ## start; snapshot it now so this position can be replicated
                ## later (by an evaluation or another correction pass).
                _rep_close_window()
                if _rep["cams"]:
                    with frame_lock:
                        _snap = {c: (latest_frames.get(c).copy()
                                     if latest_frames.get(c) is not None else None)
                                 for c in _rep["cams"]}
                    try:
                        save_snapshot(_own_snap_dir, episode_idx, _snap)
                    except Exception as _exc:
                        print(f"    [snapshot] not saved: {_exc}")
                _rd, _re = _rep_current()
                if _rd is not None:
                    print(f"    [replicate] this episode reproduces {_rd.name}/ep{_re:02d}")
                ## A queued action chunk describes the PREVIOUS episode's
                ## scene; carrying it across a boundary would drive the arm
                ## from a stale observation for up to a full chunk.
                if policy_driver is not None:
                    policy_driver.reset()
                    if _pd_extractor is not None:
                        _pd_extractor.reset()
                    _dagger_frames["policy"] = _dagger_frames["human"] = 0
                    _dagger_prev_human[0] = frozenset()
                    dagger_play = False
                    print("    [dagger] recording; press p when you want the "
                          "policy to start")
                collecting_episode = True
                episode_armed = False

                episode_stats = reset_episode_log(active_cameras, arm_names)
                gate_baseline = (dict(jump_gate.events), dict(jump_gate.holds))

                ## Announce the dataset's index (what --episode-idx replays)
                ## with the TARGET: it is stamped on every frame from here, so
                ## a forgotten `target <piece>` mislabels the episode.
                _tgt_note = (f"   TARGET: {task_ctx['target']}"
                             if task_ctx["target"] else "")
                print(f"\nCOLLECTING: episode_{episode_idx:04d}{_tgt_note}")

        ## Ask whether anything is still being written.  Cheap, always
        ## available, and the answer is the one fact the operator cannot get
        ## any other way once saving stopped blocking the loop.
        if key in ("?", "status"):
            print("\n" + episode_saver.status_line())
            continue

        # Live stereo-comfort tuning (headset view only): , . convergence, - =
        # zoom.  Values print on each press; paste the final ones into
        # camera_manager.py EYE_VIEW.
        if key == ",":
            adjust_eye_view(dinward=+0.005)
            continue
        if key == ".":
            adjust_eye_view(dinward=-0.005)
            continue
        if key == "-":
            adjust_eye_view(dscale=-0.025)
            continue
        if key == "=":
            adjust_eye_view(dscale=+0.025)
            continue

        if key == "e":
            for arm in arm_names:
                servo_report(robots[arm], arm)
            continue

        if key == "profile":
            for arm in arm_names:
                servo_check_profile(robots[arm], arm)
            continue

        if key == "shadow":
            for arm in arm_names:
                servo_check_shadows(robots[arm], arm)
            continue

        if key == "clear":
            ## Releases the WATCHDOG's hold only; writes nothing to any motor.
            watchdog.clear()
            overload.energy.clear()
            for _a in arm_names:
                _faulted[_a] = False
            sync_robot_state(robots=robots, robot=robot, arm_data=arm_data,
                             arm_names=arm_names, cmd_kin=cmd_kin,
                             cmd_state=cmd_state,
                             to_urdf=coupled_ik.driver_to_urdf)
            print("\n[servo health] fault flags cleared, state resynced.")
            continue

        if key == "sync":
            ## Adopt the encoders as truth on demand, for an arm moved outside
            ## this loop (move_arms.py, hand-guiding).  Same call the re-enable
            ## path makes; unlike 'clear' it leaves servo fault flags alone.
            if collecting_episode:
                print("\n[sync] finish or discard the episode first (ss / "
                      "sf / d) -- resyncing mid-episode would record a "
                      "position jump as demonstration data.")
                continue
            sync_robot_state(robots=robots, robot=robot, arm_data=arm_data,
                             arm_names=arm_names, cmd_kin=cmd_kin,
                             cmd_state=cmd_state,
                             to_urdf=coupled_ik.driver_to_urdf)
            print("\n[sync] state resynced from measured joints.")
            continue

        if key == "reboot":
            ## STEP 1 of 2 -- diagnose only, nothing is written.  A reboot
            ## takes the faulted motors' torque OFF for ~0.5 s; a motor
            ## CANNOT hold position while it reboots, so the arm sags.
            if collecting_episode:
                print("\n[servo health] finish or discard the episode first "
                      "(ss / sf / d) -- rebooting mid-episode would record a "
                      "torque-off sag as demonstration data.")
                continue
            _pending_reboot = {}
            for arm in arm_names:
                _errs = servo_read_errors(robots[arm], arm)
                _bad = sorted(n for n, v in _errs.items() if v)
                if _bad:
                    _pending_reboot[arm] = {n: _errs[n] for n in _bad}
            if not _pending_reboot:
                print("\n[servo health] no latched faults on any arm -- "
                      "nothing to reboot.")
                continue
            print("\n[servo health] THESE MOTORS WILL LOSE TORQUE for ~0.5 s:")
            for arm, _bad in _pending_reboot.items():
                for name, _bits in _bad.items():
                    _mate = ""
                    for _sh in ("shoulder_shadow", "elbow_shadow"):
                        _ms = _sh.replace("_shadow", "")
                        if name in (_sh, _ms):
                            _mate = f"  (+ its pair: {_sh if name == _ms else _ms})"
                    print(f"    {arm:<8s} {name:<18s} "
                          f"{servo_decode(_bits)}{_mate}")
            print("  HOLD THE ARM NOW if any of these carries its weight.\n"
                  "  Type  reboot!  to proceed, anything else to cancel.")
            continue

        if key == "reboot!":
            if not _pending_reboot:
                print("\n[servo health] run  reboot  first: it names the "
                      "motors that will go limp so you can hold the arm.")
                continue
            _pending_reboot = {}
            stop_teleop_session(teleop_state)
            for arm in arm_names:
                if servo_recover(robots[arm], arm, cfg.moving_time,
                                 cfg.accel_time):
                    _faulted[arm] = False
                    watchdog.clear(arm)
                    overload.energy.pop(arm, None)
            rospy.sleep(0.1)
            sync_robot_state(robots=robots, robot=robot, arm_data=arm_data,
                             arm_names=arm_names, cmd_kin=cmd_kin,
                             cmd_state=cmd_state,
                             to_urdf=coupled_ik.driver_to_urdf)
            print("\nREADY  (state resynced; press 'i' to re-park)")
            continue

        if key in ("q", "qh"):
            print("\nEXITING" + ("  (qh: arms hold position)" if key == "qh" else ""))

            episode_idx, did_shutdown = safe_shutdown(
                robots, pipelines, dataset, episode_saver, collecting_episode,
                dataset_root, episode_idx, quit_pose=quit_pose,
                hold=(key == "qh"), preview=preview)

            if did_shutdown:
                break

        # Teleoperating
        tick_counter += 1

        ## ---- servo health, every tick, off joint_states ---------------- ##
        for _arm in arm_names:
            try:
                _js = robots[_arm].dxl.joint_states
                _n = ARM_CONFIG[_arm]["num_joints"]
                _meas = np.asarray(_js.position[:_n], dtype=float)
                _eff = np.asarray(_js.effort[:_n], dtype=float)
            except Exception:
                continue
            if watchdog.dead_bus.get(_arm):
                continue          # readings are the failed-read sentinel
            _cmd = np.asarray(cmd_state.last_cmds.get(_arm, _meas), dtype=float)
            faultlog.push(_arm, now(), _cmd, _meas, _eff)
            _e = overload.update(_arm, _eff, cfg.control_dt)
            if _e > 0.35 and (tick_counter - _overload_last_print[_arm]) > 250:
                _overload_last_print[_arm] = tick_counter
                print(f"[overload] {overload.describe(_arm)}")
            ## Stall gate: the I^2-t model tracks the thermal latch; this
            ## catches the mechanical jam that keeps killing the right arm,
            ## which that model under-reads until too late.
            _was_held = stallgate.held.get(_arm, False)
            _now_held = stallgate.update(_arm, _cmd, _meas, _eff, cfg.control_dt)
            if _now_held and not _was_held:
                print(f"\n[stall] {stallgate.describe(_arm, _cmd, _meas, _eff)}")
                ## A waist stall is the one stall that carries information
                ## worth keeping: it locates the mechanical stop, which
                ## nothing else in the stack knows about.
                _wt = waist_travel.note_stall(
                    _arm, stallgate.culprit.get(_arm, -1), _cmd, _meas)
                if _wt:
                    print(f"  {_wt}")
                if collecting_episode:
                    print(f"  *** '{_arm}' stopped following. Everything "
                          f"recorded from here is commanded motion against a "
                          f"jammed arm -- press 'd' to DISCARD.")
            elif _was_held and not _now_held:
                print(f"[stall] {_arm} released -- the command is back where "
                      f"the arm is.")

        for _arm in watchdog.update(robots, cmd_state, now()):
            _faulted[_arm] = True
            print(f"\n[servo health] {watchdog.describe(_arm)}")
            ## An episode against a limp or absent arm is worse than none: it
            ## looks valid and teaches the wrong mapping.  Say so the moment it
            ## happens, while the operator can still discard.
            if collecting_episode:
                print(f"  *** THIS EPISODE IS COMPROMISED. '{_arm}' stopped "
                      f"following partway through, so everything recorded "
                      f"since is commanded motion against an arm that was "
                      f"not doing it. Press 'd' to DISCARD.")
            if watchdog.dead_bus[_arm]:
                print(f"  Holding '{_arm}'.  Check 12 V power, the U2D2/USB "
                      f"cable, and `ls -l /dev/ttyDXL*`, then power-cycle "
                      f"that arm and restart. A software reboot cannot reach "
                      f"a motor that is not on the bus.")
                continue
            _p = faultlog.dump(_arm, reason="watchdog trip",
                               extra={"overload": overload.worst(_arm)[0],
                                      "in_episode": float(collecting_episode)})
            if _p is not None:
                print(f"  wrote the 20 s BEFORE the fault to {_p}")
                print(FaultRecorder.summarise(_p))
            _errs, _bad = servo_report(robots[_arm], _arm)
            if not _bad:
                print(f"  No latched fault: the registers are clean, so this "
                      f"is a MECHANICAL block or a bad command reference, not "
                      f"a dead servo. Type 'clear' to release the hold.")
        if tick_counter % 50 == 0:
            for _arm, _held in watchdog.hot_arms(now()):
                print(f"[servo health] {_arm} has been drawing "
                      f"{watchdog.effort_warn_ma:.0f}+ mA for {_held:.0f} s -- "
                      f"it is working toward an overload latch. Ease off, or "
                      f"check what it is pushing against.")
        ## ---------------------------------------------------------------- ##

        ## Ghost window between episodes: live scene cameras blended 50/50 with
        ## the reference episode until the object lines up.  ~10 Hz, not while
        ## recording.
        if _pg["on"] and not collecting_episode:
            _pg["tick"] += 1
            if _pg["tick"] % 5 == 0:
                with frame_lock:
                    _ts = latest_frames.get("top_scene")
                    _ts = _ts.copy() if _ts is not None else None
                if _ts is None:
                    if _pg["tick"] % 250 == 0:
                        print("[place-grid] no top_scene frame yet")
                else:
                    try:
                        import cv2
                        import place_grid as _pgm
                        import scene_features as _sfm
                        _img = _pgm.draw(cv2.cvtColor(_ts, cv2.COLOR_RGB2BGR),
                                         _pgm.lattice(), _sfm.detect_object(_ts),
                                         8.0)
                        if not _pg["window"]:
                            cv2.namedWindow("placement", cv2.WINDOW_NORMAL)
                            cv2.resizeWindow("placement", _img.shape[1], _img.shape[0])
                            _pg["window"] = True
                            print("[place-grid] window open -- place on a green "
                                  "cell, never a purple one, then press r")
                        cv2.imshow("placement", _img)
                        cv2.waitKey(1)
                    except Exception as _exc:
                        if not _pg["warned"]:
                            _pg["warned"] = True
                            print(f"[place-grid] preview failed: {_exc!r} -- "
                                  f"the session still records")
        if _rep["dir"] is not None and not collecting_episode:
            _rep["tick"] += 1
            if _rep["tick"] % 5 == 0:
                _rd, _re = _rep_current()
                if _rep["cache"][0] != _re:
                    _rep["cache"] = (_re, load_snapshot(_rd, _re, _rep["cams"]))
                with frame_lock:
                    _live = {c: (latest_frames.get(c).copy()
                                 if latest_frames.get(c) is not None else None)
                             for c in _rep["cams"]}
                try:
                    import cv2
                    _img = alignment_view(
                        _live, _rep["cache"][1], _rep["cams"],
                        banner=f"replicate {_rd.name}/ep{_re:02d}   "
                               f"({_rep['i'] + 1}/{len(_rep['eps'])})   "
                               f"r when aligned   rep <n> to change")
                    if _img is None:
                        if _rep["tick"] % 250 == 0:
                            print(f"[replicate] no frames yet from {_rep['cams']}")
                    else:
                        if not _rep["window"]:
                            ## namedWindow first, as oak_preview does: on this
                            ## Qt build a bare imshow can come up unmapped.
                            cv2.namedWindow("setup", cv2.WINDOW_NORMAL)
                            cv2.resizeWindow("setup", _img.shape[1], _img.shape[0])
                            _rep["window"] = True
                            print(f"[replicate] ghost window open -- align to "
                                  f"ep{_re:02d}, then press r")
                        cv2.imshow("setup", _img)
                        cv2.waitKey(1)
                except Exception as _exc:
                    ## Loud the FIRST time.  A silent preview that is merely
                    ## broken looks exactly like one that is switched off.
                    if not _rep.get("warned"):
                        _rep["warned"] = True
                        print(f"[replicate] preview failed: {_exc!r} -- the "
                              f"session still records, you just have no ghost")

        t_headset_start = now()
        headset_data = headset.receive_data()
        episode_stats.headset.append(now() - t_headset_start)

        if headset_data is None:
            ## Holding the arms is right; leaving the session anchored to a
            ## pre-gap reference is not.  LinkGuard remembers when this started.
            link_guard.missed(now())
            continue

        link_guard.recovered(now(), teleop_state)

        # The app world is z-up with an arbitrary per-session yaw (probed
        # 2026-08); frames go through the session-yaw calibration built at
        # anchor time (data_col_config.session_yaw_remap).
        head_mat = pose2mat(headset_data.h_pos, headset_data.h_quat)
        # RAW controller streams, never composed through the head pose: the app
        # reports hands in the world frame, and composing them made the gripper
        # arms chase head motion (2026-08).
        controller_poses = {
            "right": pose2mat(headset_data.r_pos, headset_data.r_quat),
            "left": pose2mat(headset_data.l_pos, headset_data.l_quat),
            "middle": head_mat,
        }

        for _side, _p in (("left", headset_data.l_pos), ("right", headset_data.r_pos)):
            _pv = np.asarray(_p, dtype=float).copy()
            if _frozen_prev[_side] is not None and np.array_equal(_pv, _frozen_prev[_side]):
                _frozen_ticks[_side] += 1
            else:
                _frozen_ticks[_side] = 0
            _frozen_prev[_side] = _pv
            if _frozen_ticks[_side] == 25:  # ~0.5 s bit-identical = asleep/untracked
                print(f"[tracking] {_side} controller pose is FROZEN -- asleep or "
                      "untracked. Wake it / bring it into view before enabling "
                      "that arm (probe measured 0.5 m of drift on re-acquire).")

        button_pressed = (headset_data.r_button_one or headset_data.l_button_one
                          or headset_data.l_button_two)

        # X (left one) = left arm, A (right one) = right arm.  The camera arm
        # follows the head whenever either gripper arm is driven, and Y alone
        # drives it, so the gaze trajectory matches the manipulation.
        arm_active = {
            "left": headset_data.l_button_one,
            "right": headset_data.r_button_one,
        }
        # Tool parity: a frozen device (asleep / untracked, probe-measured 0.5 m
        # drift on re-acquire) must not drive an arm.  Refuse activation and
        # hold mid-session rather than only warning.
        for _arm, _side, _pos in (("left", "left", headset_data.l_pos),
                                  ("right", "right", headset_data.r_pos)):
            # exact zeros = the headset lost this controller (hands above the
            # head / out of volume) -- hold the arm, do not chase (0,0,0)
            if arm_active.get(_arm) and float(np.linalg.norm(
                    np.asarray(_pos, dtype=float))) < 1e-6:
                arm_active[_arm] = False
                if tick_counter % 50 == 0:
                    print(f"[tracking] {_side} controller reads zeros (LOST) -- "
                          f"{_arm} arm held")
                continue
            if arm_active.get(_arm) and _frozen_ticks.get(_side, 0) > 25:
                arm_active[_arm] = False
                if tick_counter % 50 == 0:
                    print(f"[tracking] {_side} controller frozen -- {_arm} arm "
                          "held (wiggle the controller)")

        ## Discontinuity gate on the RAW controller pose, before composition or
        ## remap, so what is judged is what the headset reported.  Every side
        ## every tick: it needs unbroken history to tell a jump from a gap.
        _now_s = now()
        _gate_ok = {}
        for _arm, _side, _pos, _quat in (
                ("left", "left", headset_data.l_pos, headset_data.l_quat),
                ("right", "right", headset_data.r_pos, headset_data.r_quat),
                ("head", "head", headset_data.h_pos, headset_data.h_quat)):
            _ok, _why = jump_gate.check(_side, _pos, _quat, _now_s)
            _gate_ok[_arm] = _ok
            if not _ok and _why != "settling" and _arm in arm_active and arm_active[_arm]:
                print(f"[tracking] {_side} pose jumped ({_why}) -- {_arm} arm "
                      f"HELD until it settles")
            if _arm in arm_active and not _ok:
                arm_active[_arm] = False
        if not _gate_ok.get("head", True):
            ## The head drives the camera arm; a head-tracking glitch swings it
            ## like a controller glitch swings a gripper, and is worse to debug
            ## because the operator looks through it.
            if _gate_ok.get("head") is False and tick_counter % 50 == 0:
                print("[tracking] head pose jumped -- camera arm HELD")

        ## Decide middle AFTER the tracking guard, from the arms that actually
        ## drove: a controller that fell asleep keeps reporting its last state
        ## and would keep the camera following the head.
        arm_active["middle"] = _gate_ok.get("head", True) and (
            arm_active["left"] or arm_active["right"]
            or headset_data.l_button_two)

        ## Who the operator is CLAIMING, from raw buttons before the
        ## frozen/lost/jump overrides: those turn a claimed arm into a held
        ## one, never a policy-driven one.  Holding A while still is 'wait'.
        _human_claim = {
            "left": bool(headset_data.l_button_one),
            "right": bool(headset_data.r_button_one),
            "middle": bool(headset_data.l_button_one or headset_data.r_button_one
                           or headset_data.l_button_two),
        }

        ## Last word on whether anything may move this tick: the latch a long
        ## uplink gap leaves behind.  Placed AFTER the gate and
        ## tracking checks so a veto here cannot be undone below.
        button_pressed, arm_active = link_guard.apply(
            now(), headset_data, button_pressed, arm_active)

        for arm in arm_names:
            if arm not in teleop_state.arms:
                teleop_state.arms[arm] = ArmTeleopState()
            was_active = teleop_state.arms[arm].active
            if arm_active[arm] and not was_active and teleop_state.active:
                # Arm activated MID-session: re-anchor its reference frames to
                # now, else it would jump by everything the controller/head
                # moved since the session started.
                anchor_arm_state(
                    teleop_state.arms[arm], controller_poses[arm], cmd_kin.T_cmd[arm],
                    head_pose=controller_poses.get("middle"),
                    base_remap=(cfg.R_cam_remap if arm == "middle" else cfg.R_arm_remap),
                )
            teleop_state.arms[arm].active = arm_active[arm]


        ## Dead-man timer (GIAVA_MAX_ENGAGE_S).  The latch is what makes it a
        ## limit: without it the still-held button re-enables teleop next tick.
        ## Cleared only by letting go.
        if _engage_latched and not button_pressed:
            _engage_latched = False
            print("  [engage] button released -- teleop can be re-enabled")
        if _engage_latched:
            button_pressed = False

        if button_pressed and not teleop_state.active:
            # Re-anchor UNCONDITIONALLY on every teleop enable: outside motion
            # desynchronizes last_cmds, T_cmd and the driver's last accepted
            # command at once.  One read plus one FK, versus a stuck arm.
            if command_state_is_stale(robots=robots, arm_data=arm_data, arm_names=arm_names, cmd_state=cmd_state, tolerance=0.08):
                print("Resynchronizing teleoperation state with measured joints.")
            sync_robot_state(
                robots=robots,
                robot=robot,
                arm_data=arm_data,
                arm_names=arm_names,
                cmd_kin=cmd_kin,
                cmd_state=cmd_state,
                to_urdf=coupled_ik.driver_to_urdf,
            )
            ## Same reason, same moment: the tube filter's virtual plant is
            ## a fourth reference that can be stale after off-loop motion.
            if tube_filters is not None:
                for _a in tube_filters:
                    tube_filters[_a].reset(np.asarray(
                        robots[_a].dxl.joint_states.position[:ARM_CONFIG[_a]["num_joints"]],
                        dtype=float))
                cmd_kin.q_ik = None      # IK re-seeds from the synced command

            ## The gate must not be armed already-violated -- it would hold
            ## every command and read as "teleop is broken".  Checked at the
            ## just-synced commanded pose; the error names the pair to move.
            if capsule_gate is not None:
                ## Report only.  Starting with the grippers close (after a
                ## handover) is normal and the gate holds until they separate;
                ## it must never take the session down.
                capsule_gate.validate(
                    coupled_ik.driver_to_urdf(cmd_kin.q_cmd),
                    where="teleop enable")
            if table_gate is not None:
                table_gate.validate(
                    coupled_ik.driver_to_urdf(cmd_kin.q_cmd),
                    where="teleop enable")

            start_teleop_session(
                teleop_state,
                mode,
                controller_poses,
                cmd_kin,
                cfg=cfg,
            )

            print("\nTeleop ENABLED")
            if collecting_episode and not episode_armed:
                episode_armed = True
                if episode_stats.frames_skipped_pre_teleop:
                    print(f"[record] episode starts here; skipped "
                          f"{episode_stats.frames_skipped_pre_teleop} parked "
                          f"frames since 'r' "
                          f"({episode_stats.frames_skipped_pre_teleop * cfg.control_dt:.1f} s "
                          f"at the reset pose).")
            episode_stats.teleop_enable_count += 1
            _teleop_since = now()
        elif (not button_pressed) and teleop_state.active:
            stop_teleop_session(teleop_state)
            print("\nTeleop DISABLED")
            episode_stats.teleop_disable_count += 1

        ## Engaged too long: disengage and latch until the button is released.
        if (MAX_ENGAGE_S > 0 and teleop_state.active
                and (now() - _teleop_since) > MAX_ENGAGE_S):
            stop_teleop_session(teleop_state)
            episode_stats.teleop_disable_count += 1
            _engage_latched = True
            print(f"\nTeleop AUTO-DISABLED after {MAX_ENGAGE_S:g}s engaged "
                  f"(GIAVA_MAX_ENGAGE_S). Arms are holding. Release the "
                  f"button and grip again to carry on.")

        gripper_actions = {}
        joint_positions = {}
        joint_velocities = {}
        joint_efforts = {}
        gripper_states = {}
        gripper_velocities = {}
        gripper_efforts = {}

        for arm in arm_names:
            joint_state_msg = robots[arm].dxl.joint_states

            # joint_positions[arm] = np.asarray(joint_state_msg.position[:6], dtype=np.float32)
            n = ARM_CONFIG[arm]["num_joints"]

            joint_positions[arm] = np.asarray(
                joint_state_msg.position[:n],
                dtype=np.float32,
            )
            ## Present_Velocity off the register (0.024 rad/s resolution) --
            ## a finite difference of the 4096-count encoder is a 0.077 rad/s
            ## staircase and useless to the tube filter's measured mode.
            joint_velocities[arm] = (
                np.asarray(joint_state_msg.velocity[:n], dtype=np.float32)
                if len(joint_state_msg.velocity) >= n else np.zeros(n, dtype=np.float32))
            ## Present_Current, in the message already and previously dropped.
            ## It is this rig's contact sense: gripper current rising as
            ## fingers close IS the grasp, a joint spike IS a collision.
            joint_efforts[arm] = (
                np.asarray(joint_state_msg.effort[:n], dtype=np.float32)
                if len(joint_state_msg.effort) >= n else np.zeros(n, dtype=np.float32))

            if ARM_CONFIG[arm]["has_gripper"]:
                gripper_states[arm] = np.asarray([joint_state_msg.position[6]], dtype=np.float32)
                gripper_velocities[arm] = (
                    float(joint_state_msg.velocity[6])
                    if len(joint_state_msg.velocity) > 6 else 0.0)
                gripper_efforts[arm] = (
                    float(joint_state_msg.effort[6])
                    if len(joint_state_msg.effort) > 6 else 0.0)

        if _touch is not None:
            _tb = {"a": headset_data.r_button_one, "b": headset_data.r_button_two,
                   "x": headset_data.l_button_one, "y": headset_data.l_button_two,
                   "lstick": headset_data.l_button_thumbstick,
                   "rstick": headset_data.r_button_thumbstick}.get(_touch["button"], False)
            if _tb and not _touch["prev"] and (now() - _touch["last"]) > 1.0:
                _q_full = cmd_kin.q_cmd.copy()
                for _a in arm_names:
                    if _a in joint_positions:
                        _q_full[arm_data[_a]["joint_indices"]] = joint_positions[_a]
                _fk_t, _ee_t = compute_fk_and_ee(robot, coupled_ik.driver_to_urdf(_q_full), arm_data)
                _entry = {"point": f"t{len(_touch['touches'])}", "arms_touching": "both",
                          "time": time.time(), "q_driver": {},
                          "T_world_flange": {}, "gripper_closed": {}}
                for _a in ("left", "right"):
                    if _a not in joint_positions:
                        continue
                    _e = np.asarray(_ee_t[_a], dtype=float)
                    _T = np.eye(4)
                    ## pyroki FK returns wxyz; quat2mat (transform_utils) takes
                    ## xyzw.  Feeding wxyz straight in gave every recorded
                    ## touch a wrong orientation on 2026-09-03 -- reorder.
                    _T[:3, :3] = quat2mat(_e[[1, 2, 3, 0]])
                    _T[:3, 3] = _e[4:]
                    _entry["q_driver"][_a] = joint_positions[_a].astype(float).tolist()
                    _entry["T_world_flange"][_a] = _T.tolist()
                    _g = float(gripper_states[_a][0]) if _a in gripper_states else None
                    ## gripper motor angle: 0.0 open .. -1.5 closed (gripper.py)
                    _entry["gripper_closed"][_a] = bool(_g is not None and _g < -1.05)
                _touch["touches"].append(_entry)
                _touch["last"] = now()
                try:
                    with open(_touch["path"], "w") as _fh:
                        json.dump({"metadata": {"method": "touch_calibrate_record",
                                                "source": "data_collection.py button hook",
                                                "urdf": URDF_PATH, "units": "metres, radians"},
                                   "convention": "World frame is giava.urdf's root link 'base'. "
                                                 "T_world_flange are 4x4 poses of *_gripper_base from "
                                                 "FK of MEASURED joints through the URDF at record time.",
                                   "touches": _touch["touches"]}, _fh, indent=1)
                except Exception as _exc:
                    print(f"[touch] could not write {_touch['path']}: {_exc}")
                if "left" in _entry["T_world_flange"] and "right" in _entry["T_world_flange"]:
                    _tcp = np.array([0.0, 0.00006, 0.0722, 1.0])
                    _gap = (np.asarray(_entry["T_world_flange"]["left"]) @ _tcp
                            - np.asarray(_entry["T_world_flange"]["right"]) @ _tcp)[:3] * 1e3
                    _warn = "" if all(_entry["gripper_closed"].values()) else \
                        "   !! a gripper is NOT closed -- was this a real tip-to-tip touch?"
                    print(f"\a[touch] #{len(_touch['touches'])} recorded; FK says the tips are "
                          f"{np.linalg.norm(_gap):.1f} mm apart (dx {_gap[0]:+.1f}, dy {_gap[1]:+.1f}, "
                          f"dz {_gap[2]:+.1f}){_warn}")
                else:
                    print(f"\a[touch] #{len(_touch['touches'])} recorded (one arm only -- "
                          f"needs --mode bimanual or all to be useful)")
            _touch["prev"] = bool(_tb)

        ## Raw trigger in; GIAVA_GRIPPER_MODE makes it binary or continuous.
        ## The return is the COMMANDED position, recorded as the action.  A
        ## policy-driven arm takes its gripper from the action vector.
        _dagger_arm_live = {
            a: (policy_driver is not None and collecting_episode and dagger_play
                and not _human_claim.get(a))
            for a in arm_names}

        if "left" in arm_names and not _dagger_arm_live["left"]:
            gripper_actions["left"] = update_gripper_from_trigger(
                robots["left"], headset_data.l_index_trigger)

        if "right" in arm_names and not _dagger_arm_live["right"]:
            gripper_actions["right"] = update_gripper_from_trigger(
                robots["right"], headset_data.r_index_trigger)

        gripper_actions["middle"] = None

        targets = {}

        for arm in arm_names:

            arm_state = teleop_state.arms[arm]

            if not arm_state.active:
                continue

            controller_pose = controller_poses[arm]

            if arm == "middle":
                target_pos, target_wxyz = compute_camera_arm_target(
                    cfg,
                    arm_state,
                    controller_pose,
                    cmd_kin.T_cmd[arm],
                    cfg.R_cam_remap,
                )
            else:
                target_pos, target_wxyz = compute_gripper_arm_target(
                    cfg,
                    arm_state,
                    controller_pose,
                    cmd_kin.T_cmd[arm],
                    cfg.R_arm_remap,
                )

            targets[arm] = (target_pos, target_wxyz)

        _dagger_live = (policy_driver is not None and collecting_episode
                        and dagger_play)
        if teleop_state.active or _dagger_live:
            # start_teleop_session(teleop_state, mode, controller_poses, cmd_kin)
            t_solve_start = now()

            # Coupled three-arm IK: ONE solve per tick for all due arms.  Arms
            # without a fresh target hold their pose inside the same problem,
            # which is what makes the inter-arm collision term meaningful.
            due_arms = [
                arm for arm in arm_names
                if teleop_state.arms[arm].active
                and not _faulted[arm]
                and (t_solve_start - cmd_state.last_arm_cmd_time[arm]) >= cfg.arm_cmd_dt
                and arm in targets
            ]

            ## DAgger: arms the operator is NOT driving are driven by the
            ## policy, but ONLY while an episode is recording -- outside one
            ## the arms stay still, exactly as they do without --policy.
            policy_arms, policy_action = [], None
            _t_policy = now()
            if _dagger_live:
                ## Handoffs, both directions, said out loud.  Back to the
                ## policy also drops the queued chunk: it was planned from a
                ## scene that no longer exists.
                _human_now = frozenset(a for a in arm_names if _human_claim.get(a))
                if _human_now != _dagger_prev_human[0]:
                    _gained = sorted(_human_now - _dagger_prev_human[0])
                    _lost = sorted(_dagger_prev_human[0] - _human_now)
                    if _gained:
                        print(f"[dagger] >>> YOU have {_gained}")
                    if _lost:
                        ## The chunk goes stale on a handoff; the extractor's
                        ## hold-last does not: it is the last place the object
                        ## was actually seen.
                        policy_driver.reset()
                        print(f"[dagger] POLICY resumes {_lost} (re-planning)")
                    _dagger_prev_human[0] = _human_now
                _pstate = np.concatenate([
                    np.concatenate([joint_positions[a].astype(np.float32),
                                    [np.float32(gripper_states[a][0]
                                if a in gripper_states else 0.0)]])
                    if ARM_CONFIG[a]["has_gripper"]
                    else joint_positions[a].astype(np.float32)
                    for a in arm_names])
                with frame_lock:
                    _pframes = {c: (latest_frames.get(c).copy()
                                    if latest_frames.get(c) is not None else None)
                                for c in policy_driver.cameras}
                _penv, _pewhy = _pd_env_vec(_pframes)
                if _pewhy is not None:
                    policy_action, _pwhy = None, _pewhy
                else:
                    policy_action, _pwhy = policy_driver.act(
                        _pstate, _pframes, env_vec=_penv)
                if policy_action is None:
                    ## Never command on a partial observation -- hold.
                    if (tick_counter - _dagger_last_print[0]) >= 250:
                        _dagger_last_print[0] = tick_counter
                        print(f"[dagger] holding: {_pwhy}")
                else:
                    ## Not claimed by the operator, not faulted, not already
                    ## being teleoperated.  A claimed-but-frozen arm is in
                    ## none of these lists and simply holds.
                    policy_arms = [a for a in arm_names
                                   if a not in due_arms and not _faulted[a]
                                   and not _human_claim.get(a)]
                ## Policy-driven grippers: the action is the COMMANDED aperture
                ## the demos recorded (0 open .. -1.5 closed), clamped and
                ## published like the trigger path.  No action: hold.
                for _a in arm_names:
                    if not _dagger_arm_live.get(_a) or not ARM_CONFIG[_a]["has_gripper"]:
                        continue
                    _, _gi = _dagger_slices[_a]
                    if policy_action is not None and _gi is not None:
                        _g = float(np.clip(policy_action[_gi],
                                           min(GRIPPER_CLOSED, GRIPPER_OPEN),
                                           max(GRIPPER_CLOSED, GRIPPER_OPEN)))
                        _dagger_last_grip[_a] = _g
                    _g = _dagger_last_grip.get(_a, GRIPPER_OPEN)
                    command_gripper(robots[_a], _g)
                    gripper_actions[_a] = _g
                episode_stats.policy_ms.append((now() - _t_policy) * 1e3)

            if due_arms or policy_arms:
                for arm in due_arms:
                    episode_stats.arms[arm].ik_attempts += 1

                _t_ik = now()
                ## Seed IK from its OWN last solution, not the tube-filtered
                ## command: that lags while moving and made the wrist and elbow
                ## wander.  Past 0.5 rad drift, re-seed from the command.
                _seed = cmd_kin.q_cmd
                if not due_arms:
                    ## Policy-only tick: nothing to solve, and q_new is only
                    ## read for teleop arms below.
                    q_new = cmd_kin.q_cmd
                    ee_sol = {}
                if due_arms and tube_filters is not None:
                    _q_ik = getattr(cmd_kin, "q_ik", None)
                    if _q_ik is not None and np.max(np.abs(_q_ik - cmd_kin.q_cmd)) <= 0.5:
                        _seed = _q_ik
                if due_arms:
                    q_new = coupled_ik.solve(
                        _seed,
                        {arm: targets[arm] for arm in due_arms},
                    )
                if due_arms and tube_filters is not None:
                    cmd_kin.q_ik = np.asarray(q_new, dtype=float).copy()

                # Solve-time accounting: the study measured 5.2 ms median but
                # 64 ms worst-case p95 against a 20 ms budget.  Overruns are
                # the first thing to check when motion feels bad.
                if due_arms:
                    _ik_ms = (now() - _t_ik) * 1e3
                    episode_stats.ik_solve_ms.append(_ik_ms)
                    if _ik_ms > cfg.control_dt * 1e3:
                        episode_stats.ik_overrun_ticks += 1

                if due_arms:
                    fk_sol, ee_sol = compute_fk_and_ee(
                        robot, coupled_ik.driver_to_urdf(q_new), arm_data)

                pending_cmds = []  # (arm, joint_idx, q_arm_cmd, prev_cmd)
                for arm in due_arms + policy_arms:
                    joint_idx = arm_data[arm]["joint_indices"]
                    if arm in policy_arms:
                        ## The policy's joint targets, in driver coordinates.
                        ## They pass every clamp and both gates like a teleop
                        ## command; a policy is not trusted more than a human.
                        _sl, _ = _dagger_slices[arm]
                        target_q = np.asarray(policy_action[_sl], dtype=float)
                        prev_cmd = (cmd_state.last_cmds[arm]
                                    if arm in cmd_state.last_cmds
                                    else cmd_kin.q_cmd[joint_idx])
                    else:
                        target_pos, target_wxyz = targets[arm]

                        episode_stats.arms[arm].ik_successes += 1

                        pos_err = np.linalg.norm(ee_sol[arm][4:] - target_pos)
                        episode_stats.arms[arm].ik_position_errors.append(pos_err)

                        quat = np.asarray(ee_sol[arm][:4], dtype=np.float64).copy()
                        ## quat2mat takes xyzw; both of these are wxyz.  Fed
                        ## straight in, the logged orientation error was
                        ## garbage (found 2026-09-03).
                        R_sol = quat2mat(np.asarray(quat, dtype=float)[[1, 2, 3, 0]])
                        R_target = quat2mat(np.asarray(target_wxyz, dtype=float)[[1, 2, 3, 0]])
                        R_err = R_sol.T @ R_target
                        trace = np.clip(np.trace(R_err), -1.0, 3.0)
                        angle_rad = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
                        episode_stats.arms[arm].ik_orientation_errors.append(angle_rad)

                        target_q = np.asarray(q_new[joint_idx], dtype=float)

                        prev_cmd = (cmd_state.last_cmds[arm]
                                    if arm in cmd_state.last_cmds
                                    else cmd_kin.q_cmd[joint_idx])

                    ## Tube MPC (GIAVA_TUBE_MPC=1): the filter sits HERE on the
                    ## raw IK target, replacing the step clamps (the driver
                    ## clamp stays as proof).  The gates below still run.
                    if tube_filters is not None and arm in tube_filters:
                        target_q, _tinfo = tube_filters[arm].step(
                            joint_positions[arm].astype(float),
                            joint_velocities[arm].astype(float),
                            target_q)
                        if _tinfo["fallback"]:
                            episode_stats.tube_fallback_ticks += 1

                    # Post-solve step clamp -- off by default to match the
                    # ik_study conditions (see TeleopConfig.enable_joint_clamp).
                    if cfg.enable_joint_clamp:
                        max_step = (cfg.max_joint_step_middle if arm == "middle"
                                    else cfg.max_joint_step)
                        q_arm_cmd = clamp_joint_step(prev_cmd, target_q, max_step)
                        if np.any(
                            np.abs(target_q - prev_cmd) > np.asarray(max_step) * 0.99
                        ):
                            episode_stats.clamp_saturated_ticks += 1
                    else:
                        q_arm_cmd = target_q

                    # Driver-feasibility clamp: interbotix rejects the ENTIRE
                    # group command if one joint exceeds a limit, freezing the
                    # arm.  Clamp into the feasible set instead.
                    if cfg.enable_driver_clamp:
                        # Clamp against the DRIVER's limits, not the URDF's:
                        # they differ slightly (right wrist_angle: URDF +2.234,
                        # driver rejects +2.243) and the driver refuses.
                        lo = np.asarray(
                            robots[arm].arm.group_info.joint_lower_limits, dtype=float
                        )[: len(prev_cmd)]
                        hi = np.asarray(
                            robots[arm].arm.group_info.joint_upper_limits, dtype=float
                        )[: len(prev_cmd)]
                        ## Overload derate: a joint climbing toward the servo's
                        ## latch gets a smaller step, bleeding energy out of it
                        ## while the operator keeps control.
                        step = float(cfg.driver_max_step) * overload.derate(arm)
                        # Clamp against the DRIVER's reference, its last
                        # ACCEPTED command: after one rejection ours has
                        # diverged and would keep proposing steps it refuses.
                        ref = prev_cmd
                        getter = getattr(robots[arm].arm, "get_joint_commands", None)
                        if getter is not None:
                            try:
                                ref = np.asarray(getter(), dtype=float)[:len(prev_cmd)]
                            except Exception:
                                ref = prev_cmd
                        clamped = np.clip(q_arm_cmd, ref - step, ref + step)
                        clamped = np.clip(
                            clamped,
                            lo + cfg.driver_limit_margin,
                            hi - cfg.driver_limit_margin,
                        )
                        if np.any(np.abs(clamped - q_arm_cmd) > 1e-6):
                            episode_stats.driver_clamp_ticks += 1
                            hit = int(np.argmax(np.abs(clamped - q_arm_cmd)))
                            episode_stats.driver_clamp_joints[f"{arm}{hit}"] = (
                                episode_stats.driver_clamp_joints.get(f"{arm}{hit}", 0) + 1
                            )
                        q_arm_cmd = clamped

                    ## Stall hold, after every clamp: a jammed joint's goal
                    ## goes back to where it is so the motor stops pushing.
                    ## Here, not in the solver, so it survives the clamps.
                    if stallgate.held.get(arm):
                        q_arm_cmd = stallgate.apply(
                            arm, q_arm_cmd,
                            np.asarray(robots[arm].dxl.joint_states.position[
                                :len(q_arm_cmd)], dtype=float))
                        ## The filter's virtual state must not march on
                        ## while the arm is held: re-anchor it on the
                        ## encoders so release starts from where the arm is.
                        if tube_filters is not None and arm in tube_filters:
                            tube_filters[arm].reset(joint_positions[arm].astype(float))
                            cmd_kin.q_ik = None

                    ## Waist travel, last of all: the mechanical stop is not
                    ## something the solver can trade against, and no clamp
                    ## above works in a frame that sees it (waist_travel.py).
                    if arm == "middle":
                        q_arm_cmd, _wclamped = waist_travel.clamp(q_arm_cmd)
                        if _wclamped and (tick_counter
                                          - _waist_last_print[0]) >= 250:
                            _waist_last_print[0] = tick_counter
                            print(f"[waist] holding at the travel limit "
                                  f"({waist_travel.clamps} clamped ticks)")

                    ## COMPUTE ends; nothing sent yet.  The capsule gate must
                    ## see ALL due arms: the clamps changed what the solver
                    ## certified, and two arms fine alone can still meet.
                    pending_cmds.append((arm, joint_idx, q_arm_cmd, prev_cmd))

                ## Hard inter-arm gate on the final command.  Circumscribed
                ## capsules: distance > margin PROVES separation.  A violation
                ## holds every arm; nothing is edited.
                if capsule_gate is not None and pending_cmds:
                    ## SCALED, not refused: send the largest fraction of the
                    ## motion whose swept segment clears the margin, so the
                    ## arms slide to the boundary.  Uniform across arms.
                    q_prev_full = cmd_kin.q_cmd.copy()
                    q_target_full = q_prev_full.copy()
                    for _arm, _idx, _q, _ in pending_cmds:
                        q_target_full[_idx] = _q
                    _alpha, _dist, _pair = capsule_gate.largest_safe_fraction(
                        coupled_ik.driver_to_urdf(q_prev_full),
                        coupled_ik.driver_to_urdf(q_target_full))

                    if _alpha >= 1.0:
                        pass                      # full step is clear
                    elif _alpha <= 0.0:
                        episode_stats.capsule_gate_blocks += 1
                        if (tick_counter - _gate_last_print[0]) >= 25:  # ~2 Hz
                            _gate_last_print[0] = tick_counter
                            ## Per-pair margin: capsule_gate.margin is only the
                            ## structural default, and printing it next to an 8
                            ## mm fingertip pair misled tuning.
                            _pm = capsule_gate.margin_for_pair(_pair)
                            print(f"[capsule gate] HOLDING: {_pair[0]} <-> "
                                  f"{_pair[1]} at {_dist * 1e3:+.1f} mm "
                                  f"(margin {_pm * 1e3:.0f} mm). "
                                  f"Move the controllers apart.")
                        pending_cmds = []
                    else:
                        ## Partial step: interpolate in DRIVER space by the
                        ## same alpha.  driver->urdf is affine per joint, so
                        ## the fraction checked is exactly the fraction sent.
                        episode_stats.capsule_gate_scaled += 1
                        episode_stats.capsule_gate_min_alpha = min(
                            episode_stats.capsule_gate_min_alpha, float(_alpha))
                        scaled = []
                        for _arm, _idx, _q, _prev in pending_cmds:
                            _qs = (q_prev_full[_idx]
                                   + _alpha * (_q - q_prev_full[_idx]))
                            scaled.append((_arm, _idx, _qs, _prev))
                        pending_cmds = scaled
                        if (tick_counter - _gate_last_print[0]) >= 25:
                            _gate_last_print[0] = tick_counter
                            print(f"[capsule gate] limiting step to "
                                  f"{_alpha * 100:.0f}%: {_pair[0]} <-> "
                                  f"{_pair[1]} stopping at "
                                  f"{_dist * 1e3:+.1f} mm")

                ## Hard table-floor gate, same shrink-only logic, on whatever
                ## the inter-arm gate left: two shrink-only scalers compose
                ## conservatively.  See table_gate.py.
                if table_gate is not None and pending_cmds:
                    q_prev_full = cmd_kin.q_cmd.copy()
                    q_target_full = q_prev_full.copy()
                    for _arm, _idx, _q, _ in pending_cmds:
                        q_target_full[_idx] = _q
                    _alpha, _dist, _link = table_gate.largest_safe_fraction(
                        coupled_ik.driver_to_urdf(q_prev_full),
                        coupled_ik.driver_to_urdf(q_target_full))

                    if _alpha >= 1.0:
                        pass                      # full step is clear
                    elif _alpha <= 0.0:
                        episode_stats.table_gate_blocks += 1
                        if (tick_counter - _table_gate_last_print[0]) >= 25:
                            _table_gate_last_print[0] = tick_counter
                            print(f"[table gate] HOLDING: {_link} at "
                                  f"{_dist * 1e3:+.1f} mm above the table "
                                  f"(margin {table_gate.margin * 1e3:.0f} "
                                  f"mm). Move away from the table.")
                        pending_cmds = []
                    else:
                        episode_stats.table_gate_scaled += 1
                        episode_stats.table_gate_min_alpha = min(
                            episode_stats.table_gate_min_alpha, float(_alpha))
                        scaled = []
                        for _arm, _idx, _q, _prev in pending_cmds:
                            _qs = (q_prev_full[_idx]
                                   + _alpha * (_q - q_prev_full[_idx]))
                            scaled.append((_arm, _idx, _qs, _prev))
                        pending_cmds = scaled
                        if (tick_counter - _table_gate_last_print[0]) >= 25:
                            _table_gate_last_print[0] = tick_counter
                            print(f"[table gate] limiting step to "
                                  f"{_alpha * 100:.0f}%: {_link} stopping "
                                  f"at {_dist * 1e3:+.1f} mm above the table")

                for arm, joint_idx, q_arm_cmd, prev_cmd in pending_cmds:
                    cmd_step = np.linalg.norm(q_arm_cmd - prev_cmd)
                    episode_stats.arms[arm].joint_step_norms.append(cmd_step)

                    t_cmd_start = now()

                    robots[arm].arm.set_joint_positions(
                        q_arm_cmd.tolist(),
                        moving_time=cfg.moving_time,
                        accel_time=cfg.accel_time,
                        blocking=False,
                    )

                    episode_stats.cmd.append(now() - t_cmd_start)

                    episode_stats.arms[arm].waist_cmds.append(float(q_arm_cmd[0]))
                    if arm in targets:
                        episode_stats.arms[arm].target_positions.append(
                            np.asarray(targets[arm][0], dtype=float).copy()
                        )

                    cmd_kin.q_cmd[joint_idx] = q_arm_cmd
                    cmd_state.last_cmds[arm] = q_arm_cmd.copy()
                    cmd_state.last_arm_cmd_time[arm] = now()

            fk_cmd, ee_cmd = compute_fk_and_ee(robot, coupled_ik.driver_to_urdf(cmd_kin.q_cmd), arm_data)

            for arm in arm_names:
                cmd_kin.T_cmd[arm] = ee_cmd[arm]

            episode_stats.ik_solve.append(now() - t_solve_start)

        ## Record gate: nothing is written until teleop is first enabled.
        ## Frames before that are the parked reset pose, which dominated the
        ## dataset and taught the policy to snap back to it.  The tail is kept.
        if collecting_episode and not episode_armed:
            episode_stats.frames_skipped_pre_teleop += 1
            collecting_episode_now = False
        else:
            collecting_episode_now = collecting_episode

        if collecting_episode_now:
            ## WALL clock, not monotonic: camera timestamps are epoch-domain,
            ## and arm/obs stamps from now() made arm_ts - cam_ts (the latency
            ## number) uncomputable.  Scheduling stays monotonic.
            obs_ts = time.time()

            images = {}
            camera_timestamps = {}

            

            # Camera frames.  SYNC_FRAMES picks per camera the frame nearest a
            # shared instant, not the newest: the cameras free-run (5.2 vs 12.6
            # ms old in one step).  GIAVA_SYNC_FRAMES=0 = latest-wins.
            sync_info = None
            with frame_lock:
                if SYNC_FRAMES:
                    sel_frames, sel_ts, sync_info = select_synchronized_frames(
                        active_cameras)
                    for camera in active_cameras:
                        frame = sel_frames.get(camera)
                        ts = sel_ts.get(camera)
                        if frame is None or ts is None:
                            episode_stats.cameras[camera].frames_missing += 1
                            continue
                        images[camera] = frame.copy()
                        camera_timestamps[camera] = ts
                else:
                    for camera in active_cameras:
                        frame = latest_frames.get(camera)
                        ts = latest_timestamps.get(camera)

                        if frame is None or ts is None:
                            episode_stats.cameras[camera].frames_missing += 1
                            continue

                        images[camera] = frame.copy()
                        camera_timestamps[camera] = ts

            if sync_info is not None and sync_info["spread_s"] is not None:
                episode_stats.sync_spreads.append(sync_info["spread_s"])


            # Robot states
            robot_states = {}

            for arm in arm_names:

                joints = joint_positions[arm].astype(np.float32)
                cmd_track_err = np.linalg.norm(joint_positions[arm] - cmd_state.last_cmds[arm])
                episode_stats.arms[arm].cmd_track_err.append(cmd_track_err)

                robot_states[arm] = {
                    "joints": joints,
                    "gripper": float(gripper_states[arm][0])
                    if arm in gripper_states
                    else 0.0,
                    ## Same tick, same message as `joints` above -- so the
                    ## position, velocity and effort rows of a frame describe
                    ## one instant rather than three.
                    "velocity": joint_velocities.get(arm),
                    "gripper_velocity": gripper_velocities.get(arm, 0.0),
                    "effort": joint_efforts.get(arm),
                    "gripper_effort": gripper_efforts.get(arm, 0.0),
                }

            robot_actions = {}

            for arm in arm_names:

                joint_idx = arm_data[arm]["joint_indices"]

                q_cmd = (
                    cmd_state.last_cmds[arm]
                    if arm in cmd_state.last_cmds
                    else cmd_kin.q_cmd[joint_idx]
                )

                robot_actions[arm] = {
                    "joints": np.asarray(q_cmd, dtype=np.float32),
                    "gripper": (gripper_actions[arm] if arm in gripper_actions else 0.0),
                }

            ee_poses = {}

            fk, ee = compute_fk_and_ee(
                robot,
                coupled_ik.driver_to_urdf(cmd_kin.q_cmd),
                arm_data,
            )

            for arm in arm_names:
                ee_poses[arm] = np.asarray(ee[arm], dtype=np.float32)

            timestamps = {
                **camera_timestamps,
            }

            for arm in arm_names:
                timestamps[arm] = obs_ts

            frame = build_frame(
                mode=mode,
                active_cameras=active_cameras,
                robot_states=robot_states,
                robot_actions=robot_actions,
                ee_poses=ee_poses,
                timestamps=timestamps,
                images=images,
            )

            ## Who was driving this frame.  Counted rather than added to the
            ## dataset schema on purpose: a new feature would make these
            ## episodes unpoolable with the 138 already recorded.
            if policy_driver is not None:
                _human = [a for a in arm_names if _human_claim.get(a)]
                _dagger_frames["human" if _human else "policy"] += 1
                if _human:
                    episode_stats.dagger_human_frames += 1
                else:
                    episode_stats.dagger_policy_frames += 1

            dataset.add_frame(frame, task_ctx["task"])

            episode_stats.frames_added += 1

        ## Outside the recording block: the preview publishes every tick.
        ## `collecting_episode_now` is the frame writer's flag, so the REC
        ## badge shows what is written, not what was pressed.  Never raises.
        preview.publish(frame_lock, latest_frames,
                        recording=collecting_episode_now,
                        episode=episode_idx if collecting_episode_now else None)

        # sleep to reduce drift
        episode_stats.loop.append(now() - loop_start)
        next_tick += cfg.control_dt
        sleep_time = next_tick - now()
        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            episode_stats.overruns += 1
            ## After a stall longer than one period ('i' re-park, save pause),
            ## don't free-run to catch up: that bursts ticks recorded as
            ## control_dt apart.  Drop the lost time, resume from now.
            if -sleep_time > cfg.control_dt:
                next_tick = now()

if __name__ == "__main__":
    main()
