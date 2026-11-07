"""Run system-ID excitation programs on one real arm and record everything.

    # 1. dry run (default, no ROS needed): simulate every program, check the
    #    swept arm against the table/frame and the joint limits, print the plan
    python sim/sysid/excite_real.py --program standard

    # 2. on the robot (driver running, other arms parked, area clear)
    python sim/sysid/excite_real.py --program hold steps --joints 0 --go     # start small
    python sim/sysid/excite_real.py --program standard --go

    # 3. replay a recorded teleop episode's actions as a validation segment
    python sim/sysid/excite_real.py --replay-dataset <run_dir> --episode 3 --go

HOW IT DRIVES THE ARM
=====================
Exactly the data-collection path: `bot.arm.set_joint_positions(q,
moving_time=cfg.moving_time, accel_time=cfg.accel_time, blocking=False)` at
50 Hz on an absolute schedule, gripper via gripper.command_gripper.  So the
servos see the same profile registers and the same command rate as during
teleop, and the fitted model describes the regime the policy runs in.
Every command's return value is logged (a refused command is data too).

WHAT IT RECORDS (sim/sysid/logs/<stamp>_<arm>_<tag>/run.npz)
==========================================================
  cmd_t, cmd_q, cmd_g, cmd_ok, cmd_seg    every published command (epoch s)
  js_t, js_rx, js_q, js_v, js_e           EVERY joint_states message (header
                                          stamp + receive time; 6 joints +
                                          gripper motor angle; rad, rad/s, mA)
  segments, meta                          JSON strings
plus registers_before.json / registers_after.json (read_registers.py) --
temperatures and voltage at both ends of the session.

SAFETY
======
  * dry run first, always: the same programs run in the sim and every
    right-arm collision geom's distance to the table and frame is checked
    (mj_geomDistance) -- refuses with --go if any is under --min-clearance
  * --go is required to move anything
  * the arm goes to the home pose (default 'forward') with
    move_arms_together before the first segment
  * per-tick watchdog: sustained tracking error (> --trip-rad for 0.5 s),
    sustained current (> --trip-ma for 0.5 s), or a dead-bus reading
    -> calibration/estop.EmergencyStop halts the arm IN PLACE (torque on)
  * Ctrl-C does the same (estop installs the handler)
Start with one joint and --scale 0.5 the first time.
"""

from __future__ import annotations

## torch BEFORE numpy: in gym_av312, `import numpy` then `import lerobot.policies.factory`
## segfaults (2026-10-15); torch first does not.  Keep this the first import.
import torch  # noqa: F401

import _sim_paths  # noqa: F401

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

import _giava_paths

sys.path.append(str(_giava_paths.REPO_ROOT / "interbotix_ws" / "devel" / "lib" / "python3" / "dist-packages"))
sys.path.append(str(_giava_paths.AV_ALOHA / "calibration"))

import programs as P

SIM = Path(__file__).resolve().parent.parent
LOG_DIR = SIM / "sysid" / "logs"
DT = 0.02


# ---------------------------------------------------------------------- #
# dry run in the sim
# ---------------------------------------------------------------------- #
def simulate(segs, home, record=True):
    """Run the segments in the sim.  Returns (log dict, clearance report)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from sim_env import GiavaSim
    sim = GiavaSim(render=False)
    sim.reset(q_right=home)
    m, d = sim.model, sim.data
    arm_geoms = [g for g in range(m.ngeom)
                 if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("right_")
                 and "__collision" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
                 and not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("right_base_link")]
    ## (the base link is bolted down next to its rail; it cannot move toward it)
    world = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in
             ["table"] + [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)
                          if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("frame_")]]
    lo = m.jnt_range[[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"right_{j}") for j in P.JOINTS], 0]
    hi = m.jnt_range[[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"right_{j}") for j in P.JOINTS], 1]
    log = {k: [] for k in ("cmd_t", "cmd_q", "cmd_g", "cmd_seg", "js_t", "js_q", "js_v", "js_e")}
    report = []
    fromto = np.zeros(6)
    for si, s in enumerate(segs):
        worst, worst_pair = np.inf, None
        tcp_low = np.inf
        lim_viol = float(np.max(np.maximum(s.q - hi, lo - s.q)))
        for k in range(len(s.q)):
            a = np.concatenate([s.q[k], [s.g[k]]])
            log["cmd_t"].append(sim.t); log["cmd_q"].append(s.q[k]); log["cmd_g"].append(s.g[k])
            log["cmd_seg"].append(si)
            obs = sim.step(a, render=False)
            log["js_t"].append(sim.t); log["js_q"].append(obs["state"]); log["js_v"].append(obs["velocity"])
            log["js_e"].append(obs["effort"])
            tcp_low = min(tcp_low, float(d.site_xpos[sim.tcp_site][2]))
            if k % 5 == 0:
                for g in arm_geoms:
                    for w in world:
                        dist = mujoco.mj_geomDistance(m, d, g, w, 0.2, fromto)
                        if dist < worst:
                            worst, worst_pair = dist, (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g),
                                                       mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, w))
        report.append({"segment": s.name, "seconds": s.duration, "min_clearance_m": float(worst),
                       "tcp_min_z_m": tcp_low,
                       "closest": worst_pair, "joint_limit_violation_rad": max(lim_viol, 0.0)})
    sim.close()
    return {k: np.asarray(v) for k, v in log.items()}, report


# ---------------------------------------------------------------------- #
# the real arm
# ---------------------------------------------------------------------- #
class JointStateRecorder:
    """Every joint_states message, not the polled latest value."""

    def __init__(self, topic, names):
        import rospy
        from sensor_msgs.msg import JointState
        self.names = list(names)
        self.lock = threading.Lock()
        self.t, self.rx, self.q, self.v, self.e = [], [], [], [], []
        self.latest = None
        self._idx = None
        self.sub = rospy.Subscriber(topic, JointState, self._cb, queue_size=200, tcp_nodelay=True)

    def _cb(self, msg):
        rx = time.time()
        if self._idx is None:
            self._idx = [list(msg.name).index(n) for n in self.names]
        i = self._idx
        q = np.array([msg.position[k] for k in i])
        v = np.array([msg.velocity[k] if msg.velocity else np.nan for k in i])
        e = np.array([msg.effort[k] if msg.effort else np.nan for k in i])
        with self.lock:
            self.t.append(msg.header.stamp.to_sec()); self.rx.append(rx)
            self.q.append(q); self.v.append(v); self.e.append(e)
            self.latest = (rx, q, e)

    def arrays(self):
        with self.lock:
            return (np.array(self.t), np.array(self.rx), np.array(self.q),
                    np.array(self.v), np.array(self.e))


def run_real(args, segs, home, tag):
    import rospy
    from arm_config import ARM_CONFIG
    from data_col_config import TeleopConfig
    from estop import EmergencyStop
    from gripper import command_gripper
    from robot_control import create_and_configure_robot, move_arms_together
    from servo_health import bus_reading_is_dead
    from read_registers import read_all, summarize

    rospy.init_node("sim_sysid_excite", anonymous=True)
    cfg = TeleopConfig()
    bot = create_and_configure_robot(args.arm)
    stop = EmergencyStop()
    stop.register(args.arm, bot)
    stop.install_signal_handlers()

    out = LOG_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.arm}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[excite] reading registers (before) ...")
    regs_before = read_all(bot, args.arm)
    (out / "registers_before.json").write_text(json.dumps(
        {"motors": regs_before, "summary": summarize(bot, regs_before)}, indent=1))

    names = list(bot.arm.group_info.joint_names)[:6] + ["gripper"]
    rec = JointStateRecorder(f"/{ARM_CONFIG[args.arm]['robot_name']}/joint_states", names)
    rospy.sleep(0.5)

    print(f"[excite] moving to home {np.round(home, 3).tolist()}")
    move_arms_together({args.arm: bot}, {args.arm: home})
    rospy.sleep(1.0)

    cmd_t, cmd_q, cmd_g, cmd_ok, cmd_seg = [], [], [], [], []
    seg_meta = []
    aborted = None
    over_err_since = over_cur_since = None
    try:
        for si, s in enumerate(segs):
            t0 = time.time()
            print(f"[excite] {si + 1}/{len(segs)} {s.name} ({s.duration:.1f} s)")
            next_t = time.perf_counter()
            for k in range(len(s.q)):
                if stop.triggered:
                    aborted = "estop"
                    break
                q = s.q[k]
                ok = bot.arm.set_joint_positions(q.tolist(), moving_time=cfg.moving_time,
                                                 accel_time=cfg.accel_time, blocking=False)
                if k == 0 or s.g[k] != s.g[k - 1]:
                    command_gripper(bot, float(s.g[k]))
                cmd_t.append(time.time()); cmd_q.append(q); cmd_g.append(s.g[k])
                cmd_ok.append(bool(ok)); cmd_seg.append(si)

                lat = rec.latest
                if lat is not None:
                    now = time.time()
                    q_meas, eff = lat[1][:6], lat[2][:6]
                    if bus_reading_is_dead(q_meas):
                        aborted = "dead bus reading"
                    err = np.max(np.abs(q_meas - q))
                    over_err_since = (over_err_since or now) if err > args.trip_rad else None
                    over_cur_since = (over_cur_since or now) if np.nanmax(np.abs(eff)) > args.trip_ma else None
                    if over_err_since and now - over_err_since > 0.5:
                        aborted = f"tracking error {err:.2f} rad sustained"
                    if over_cur_since and now - over_cur_since > 0.5:
                        aborted = f"current {np.nanmax(np.abs(eff)):.0f} mA sustained"
                if aborted:
                    stop.halt(aborted)
                    break
                next_t += DT
                time.sleep(max(0.0, next_t - time.perf_counter()))
                if time.perf_counter() - next_t > DT:     # never burst to catch up
                    next_t = time.perf_counter()
            seg_meta.append({"index": si, "name": s.name, "kind": s.kind, "joint": s.joint,
                             "t0": t0, "t1": time.time(), "meta": s.meta})
            if aborted:
                break
            rospy.sleep(0.4)
    except KeyboardInterrupt:
        aborted = "ctrl-c"
        stop.halt("ctrl-c")

    rospy.sleep(0.5)
    js = rec.arrays()
    print(f"[excite] reading registers (after) ...")
    regs_after = read_all(bot, args.arm)
    (out / "registers_after.json").write_text(json.dumps(
        {"motors": regs_after, "summary": summarize(bot, regs_after)}, indent=1))
    meta = {"arm": args.arm, "home": list(map(float, home)), "programs": args.program,
            "scale": args.scale, "joints": args.joints, "moving_time": cfg.moving_time,
            "accel_time": cfg.accel_time, "control_dt": DT, "aborted": aborted,
            "joint_names": names, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": args.note, "payload_kg": args.payload_kg}
    np.savez_compressed(out / "run.npz",
                        cmd_t=np.array(cmd_t), cmd_q=np.array(cmd_q), cmd_g=np.array(cmd_g),
                        cmd_ok=np.array(cmd_ok), cmd_seg=np.array(cmd_seg),
                        js_t=js[0], js_rx=js[1], js_q=js[2], js_v=js[3], js_e=js[4],
                        segments=json.dumps(seg_meta), meta=json.dumps(meta))
    temps = {m: (regs_before.get(m, {}).get("Present_Temperature"),
                 regs_after.get(m, {}).get("Present_Temperature")) for m in regs_before}
    print(f"[excite] temperatures before/after (C): {temps}")
    print(f"[excite] {len(cmd_t)} commands ({len(cmd_t) - sum(cmd_ok)} refused), "
          f"{len(js[0])} joint_states ({len(js[0]) / max(js[1][-1] - js[1][0], 1e-9):.0f} Hz) -> {out}")
    if aborted:
        print(f"[excite] ABORTED: {aborted}.  The arm is holding position; the log is saved.")
    print(f"[excite] next: python sim/sysid/fit_actuator.py {out}")
    return out


def replay_segment(run_dir: Path, episode: int, home):
    """A recorded episode's right-arm actions as a validation segment."""
    import lerobot.policies.factory  # noqa: F401
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/replay", root=str(run_dir), video_backend="pyav")
    names = ds.meta.features["action"]["names"]
    idx = [names.index(f"right_{j}_cmd") for j in P.JOINTS] + [names.index("right_gripper_cmd")]
    eps = ds.hf_dataset.filter(lambda e: e["episode_index"] == episode)
    A = np.stack([np.asarray(a)[idx] for a in eps["action"]])
    fps = ds.meta.fps
    if abs(1.0 / fps - DT) > 1e-6:
        raise SystemExit(f"dataset is {fps} fps; this tool streams at {1 / DT:.0f} Hz")
    lead = P._smooth_move(np.asarray(home), A[0, :6], DT)
    tail = P._smooth_move(A[-1, :6], np.asarray(home), DT)
    q = np.concatenate([lead, A[:, :6], tail])
    g = np.concatenate([np.full(len(lead), A[0, 6]), A[:, 6], np.full(len(tail), A[-1, 6])])
    return P._seg(f"teleop_{run_dir.name}_ep{episode}", "teleop", -1, q, DT, g=g,
                  dataset=str(run_dir), episode=episode, lead=len(lead), tail=len(tail))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="right", choices=["right"])
    ap.add_argument("--program", nargs="+", default=["standard"])
    ap.add_argument("--joints", nargs="+", type=int, default=list(range(6)))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--home", default="forward", help="named pose from arm_config.py")
    ap.add_argument("--replay-dataset", type=Path)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--min-clearance", type=float, default=0.03, help="m, arm geoms to table/frame")
    ap.add_argument("--trip-rad", type=float, default=0.6)
    ap.add_argument("--trip-ma", type=float, default=1800.0)
    ap.add_argument("--go", action="store_true", help="actually move the robot")
    ap.add_argument("--payload-kg", type=float, default=0.0,
                    help="known mass held in the gripper for this run (payload test); stored in the log")
    ap.add_argument("--note", default="", help="free text stored in the log (e.g. 'arm warm, 2nd run')")
    args = ap.parse_args()

    from sim_env import named_pose_urdf
    home = named_pose_urdf(args.arm, args.home)
    if args.replay_dataset:
        segs, tag = [replay_segment(args.replay_dataset, args.episode, home)], "teleop"
    else:
        segs = P.build(args.program, home, DT, args.scale, args.joints)
        tag = "-".join(args.program)

    print(f"[excite] {len(segs)} segments, {P.total_seconds(segs) / 60:.1f} min of motion, "
          f"home '{args.home}'; dry run in the sim first ...")
    log, report = simulate(segs, home)
    bad = False
    for r in report:
        flag = ""
        if r["min_clearance_m"] < args.min_clearance:
            flag, bad = f"  <-- {r['closest'][0]} {r['min_clearance_m'] * 1000:.0f} mm from {r['closest'][1]}", True
        if r["joint_limit_violation_rad"] > 0:
            flag, bad = flag + f"  <-- {r['joint_limit_violation_rad']:.3f} rad past a joint limit", True
        print(f"   {r['segment']:22s} {r['seconds']:5.1f} s   clearance {r['min_clearance_m'] * 1000:5.0f} mm "
              f"({r['closest'][0].split('__')[0]} - {r['closest'][1]})   fingertip low {r['tcp_min_z_m'] * 1000:4.0f} mm{flag}")
    pred = LOG_DIR / "dry_runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}.npz"
    pred.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred, **log, segments=json.dumps(
        [{"index": i, "name": s.name, "kind": s.kind, "joint": s.joint, "meta": s.meta}
         for i, s in enumerate(segs)]), report=json.dumps(report))
    print(f"[excite] sim prediction saved -> {pred}")
    if bad:
        print("[excite] the dry run found a problem (above).  Lower --scale, pick another --home, "
              "or drop the segment.  Refusing to run on hardware.")
        sys.exit(2)
    if not args.go:
        print("[excite] dry run only.  Add --go to run on the robot.")
        return
    run_real(args, segs, home, tag)


if __name__ == "__main__":
    main()
