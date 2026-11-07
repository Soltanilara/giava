"""Load real command/measurement streams into one format, and replay them in sim.

Two sources, one Trial format:
  * sysid logs from excite_real.py (run.npz): ~100 Hz joint_states, every
    command, segment boundaries and kinds
  * recorded LeRobot teleop episodes: 50 Hz, `action` = the command that
    was published, `observation.state` / `observation.effort` = measured.
    Free validation data -- hundreds of episodes of the exact regime the
    policy runs in.

`simulate_trial(sim, trial)` streams the trial's commands through the sim
(same timestamps, same initial joint state) and returns the sim's
measurements at the real measurement times, so real and sim can be
differenced directly.
"""

from __future__ import annotations

## torch BEFORE numpy: in gym_av312, `import numpy` then `import lerobot.policies.factory`
## segfaults (2026-10-15); torch first does not.  Keep this the first import.
import torch  # noqa: F401

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import _sim_paths  # noqa: F401

JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]


@dataclass
class Trial:
    name: str
    kind: str
    joint: int
    cmd_t: np.ndarray          # (N,) seconds from trial start
    cmd_q: np.ndarray          # (N, 6)
    cmd_g: np.ndarray          # (N,)
    meas_t: np.ndarray         # (M,)
    meas_q: np.ndarray         # (M, 7)  6 joints + gripper motor angle
    meas_e: np.ndarray         # (M, 7)  mA
    meta: Dict = field(default_factory=dict)

    @property
    def duration(self):
        return float(self.cmd_t[-1] - self.cmd_t[0])


def from_sysid_log(run_dir: Path) -> List[Trial]:
    z = np.load(Path(run_dir) / "run.npz", allow_pickle=False)
    segs = json.loads(str(z["segments"]))
    meta = json.loads(str(z["meta"]))
    js_t = z["js_t"] if np.all(np.isfinite(z["js_t"])) and z["js_t"].max() > 1e8 else z["js_rx"]
    ## A REFUSED command never reached the servo: interbotix's own check
    ## rejects |goal - last accepted| / moving_time > velocity limit (pi rad/s
    ## x 0.14 s = 0.44 rad per tick), and the arm keeps the last ACCEPTED goal.
    ## Replay what the servo actually received.
    cmd_q = z["cmd_q"].copy()
    if "cmd_ok" in z.files:
        ok = z["cmd_ok"].astype(bool)
        for i in range(1, len(cmd_q)):
            if not ok[i]:
                cmd_q[i] = cmd_q[i - 1]
    trials = []
    for s in segs:
        m = z["cmd_seg"] == s["index"]
        if m.sum() < 5:
            continue
        ct = z["cmd_t"][m]
        t0 = ct[0]
        mm = (js_t >= t0 - 0.05) & (js_t <= ct[-1] + 0.3)
        trials.append(Trial(
            name=s["name"], kind=s["kind"], joint=s["joint"],
            cmd_t=ct - t0, cmd_q=cmd_q[m], cmd_g=z["cmd_g"][m],
            meas_t=js_t[mm] - t0, meas_q=z["js_q"][mm], meas_e=z["js_e"][mm],
            meta={"source": str(run_dir), **meta}))
    return trials


def from_dataset(run_dir: Path, episodes, max_seconds: Optional[float] = None) -> List[Trial]:
    import lerobot.policies.factory  # noqa: F401  (import-order guard)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/trials", root=str(run_dir), video_backend="pyav")
    an = ds.meta.features["action"]["names"]
    sn = ds.meta.features["observation.state"]["names"]
    ai = [an.index(f"right_{j}_cmd") for j in JOINTS] + [an.index("right_gripper_cmd")]
    si = [sn.index(f"right_{j}") for j in JOINTS] + [sn.index("right_gripper")]
    cols = ds.hf_dataset.with_format("numpy")
    ep_all = np.asarray(cols["episode_index"])
    act = np.stack(cols["action"])
    st = np.stack(cols["observation.state"])
    eff = np.stack(cols["observation.effort"]) if "observation.effort" in ds.meta.features else np.zeros_like(st)
    ts = np.asarray(cols["timestamp"], float)
    rt = (np.asarray(cols["observation.timestamps.right"], float)
          if "observation.timestamps.right" in ds.meta.features else None)
    trials = []
    for e in episodes:
        m = ep_all == e
        if m.sum() < 10:
            continue
        t = ts[m] - ts[m][0]
        if (rt is not None and np.all(np.isfinite(rt[m])) and rt[m].max() > 1e8
                and np.median(np.diff(rt[m])) > 1e-3):
            t = rt[m] - rt[m][0]      # real robot clock (the dataset timestamp is nominal)
        ## else: the nominal 1/fps clock.  In transfer_flower/20260903_214256
        ## observation.timestamps.right is CONSTANT within an episode (the
        ## epoch value lost its sub-second precision on the way to disk), so
        ## real tick jitter is not recoverable from those datasets.
        n = len(t) if max_seconds is None else int(np.searchsorted(t, max_seconds))
        trials.append(Trial(
            name=f"{Path(run_dir).name}_ep{e}", kind="teleop", joint=-1,
            cmd_t=t[:n], cmd_q=act[m][:n][:, ai[:6]], cmd_g=act[m][:n][:, ai[6]],
            meas_t=t[:n], meas_q=st[m][:n][:, si], meas_e=eff[m][:n][:, si],
            meta={"source": str(run_dir), "episode": int(e), "fps": ds.meta.fps}))
    return trials


def simulate_trial(sim, trial: Trial, dataset_order: bool = False):
    """Replay a trial's commands in the sim.  Returns (sim_q, sim_e) sampled
    at trial.meas_t, each (M, 7).

    The sim starts from the first MEASURED joint state, with the servo's
    goal and profile at the first COMMAND -- so the initial droop is already
    the real droop rather than something the fit has to explain."""
    from actuator import GripperServo
    q0 = trial.meas_q[0, :6].astype(float)
    sim.reset(q_right=q0, gripper_angle=float(trial.meas_q[0, 6]))
    sim.servo.reset(trial.cmd_q[0].astype(float), sim.t)
    sim.servo.p_des = trial.cmd_q[0].astype(float).copy()
    ts, qs, es = [sim.t], [], []
    obs = sim.observe(render=False)
    qs.append(obs["state"]); es.append(obs["effort"])
    t_base = sim.t
    for k in range(len(trial.cmd_t)):
        dur = (trial.cmd_t[k + 1] - trial.cmd_t[k]) if k + 1 < len(trial.cmd_t) else 0.02
        dur = float(np.clip(dur, 0.002, 0.2))
        a = np.concatenate([trial.cmd_q[k], [trial.cmd_g[k]]])
        obs = sim.step(a, render=False, duration=dur)
        ts.append(sim.t); qs.append(obs["state"]); es.append(obs["effort"])
    ts = np.asarray(ts) - t_base
    qs, es = np.asarray(qs), np.asarray(es)
    if dataset_order:
        ## dataset row k: state read BEFORE command k was sent = sim state
        ## before step k, which is qs[k] (qs[0] is the initial state)
        M = len(trial.meas_t)
        return qs[:M], es[:M]
    return (np.stack([np.interp(trial.meas_t, ts, qs[:, i]) for i in range(7)], -1),
            np.stack([np.interp(trial.meas_t, ts, es[:, i]) for i in range(7)], -1))


def metrics(trial: Trial, sim_q, sim_e) -> Dict:
    err = sim_q[:, :6] - trial.meas_q[:, :6]
    rmse = np.sqrt(np.mean(err ** 2, 0))
    out = {"rmse_rad": rmse.tolist(), "max_abs_rad": np.max(np.abs(err), 0).tolist()}
    e_err = sim_e[:, :6] - trial.meas_e[:, :6]
    if np.all(np.isfinite(trial.meas_e[:, :6])) and np.any(trial.meas_e[:, :6]):
        out["effort_rmse_ma"] = np.sqrt(np.mean(e_err ** 2, 0)).tolist()
    ## lag: shift that best aligns the measured and simulated velocity
    dt = np.median(np.diff(trial.meas_t))
    lags = []
    for j in range(6):
        a = np.diff(trial.meas_q[:, j])
        b = np.diff(sim_q[:, j])
        if a.std() < 1e-5 or b.std() < 1e-5:
            lags.append(np.nan)
            continue
        c = np.correlate(a - a.mean(), b - b.mean(), "full")
        lags.append(float((np.argmax(c) - (len(b) - 1)) * dt * 1000))
    out["lag_ms_real_minus_sim"] = lags
    return out
