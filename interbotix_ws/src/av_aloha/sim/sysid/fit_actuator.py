"""Fit the sim's actuator model to real data, and say how well it matches.

    # fit on a sysid session, validate on its multisine + recorded teleop episodes
    python sim/sysid/fit_actuator.py sim/sysid/logs/<session> \\
        --validate-dataset <lerobot run dir> --val-episodes 3 17 41

    # add the payload session so torque-per-amp and link mass separate
    python sim/sysid/fit_actuator.py logs/<no_payload> logs/<500g_payload> --fit-mass

    # no sysid session yet: a preliminary fit on teleop episodes alone
    python sim/sysid/fit_actuator.py --dataset <run dir> --episodes 0 5 10 20 --tag teleop_prelim

    # just score the current params, no fitting
    python sim/sysid/fit_actuator.py --validate-dataset <run dir> --val-episodes 3 17 --score-only

WHAT IS FITTED (per joint, log-space, bounded)
==============================================
    armature        reflected rotor inertia            kg m^2
    frictionloss    Coulomb friction                   N m
    damping         viscous friction beyond back-EMF   N m s/rad
    torque_scale    torque per unit duty vs datasheet  --
and globally:
    latency_s       command -> servo delay (incl. joint_states age)
    mass_scale      (--fit-mass) one factor on every right-arm link mass

torque_scale changes torque per AMP (current = I_stall * duty is untouched),
mass_scale changes the gravity load.  Both shrink droop, but only mass_scale
shrinks current at a given pose, so fitting position AND current separates
them -- and a payload session (a known mass, excite_real.py --payload-kg)
pins torque-per-amp outright.

WHAT IT REPORTS
===============
Per trial and per joint: position RMSE (mrad), max error, current RMSE (mA),
and the residual lag (ms) -- before and after, on the FIT trials and on the
held-out VALIDATION trials separately.  Only the validation numbers say
anything about how the sim will behave on motions it was not fitted to.

Writes params/actuators.json (the previous one is kept as
actuators.<stamp>.bak.json), a report.md and per-trial plots under
sim/outputs/sysid/<stamp>_<tag>/.
"""

from __future__ import annotations

## torch BEFORE numpy: see trials.py
import torch  # noqa: F401

import _sim_paths  # noqa: F401

import argparse
import copy
import json
import os
import shutil
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from actuator import ACTUATORS_JSON, ARM_JOINTS, load_params, save_params
import trials as TR

SIM = Path(__file__).resolve().parent.parent
OUT_ROOT = SIM / "outputs" / "sysid"
PER_JOINT = ["armature", "frictionloss", "damping", "torque_scale"]
BOUNDS = {"armature": (1e-3, 2.0), "frictionloss": (1e-3, 5.0), "damping": (1e-3, 20.0),
          "torque_scale": (0.3, 3.0)}
SIGMA_Q = 0.003         # rad  -- what "a good fit" is per sample
SIGMA_I = 150.0         # mA


# ---------------------------------------------------------------------- #
# parameter vector <-> params dict
# ---------------------------------------------------------------------- #
class Layout:
    def __init__(self, joints, fit_latency=True, fit_mass=False):
        self.joints = list(joints)
        self.fit_latency = fit_latency
        self.fit_mass = fit_mass

    def pack(self, p):
        x, lo, hi = [], [], []
        for j in self.joints:
            for k in PER_JOINT:
                v = p["joints"][ARM_JOINTS[j]][k]
                b = BOUNDS[k]
                x.append(np.log(np.clip(v, *b))); lo.append(np.log(b[0])); hi.append(np.log(b[1]))
        if self.fit_latency:
            x.append(p.get("latency_s", 0.008)); lo.append(0.0); hi.append(0.06)
        if self.fit_mass:
            x.append(np.log(p.get("mass_scale", 1.0))); lo.append(np.log(0.3)); hi.append(np.log(2.0))
        return np.array(x), (np.array(lo), np.array(hi))

    def unpack(self, x, base):
        p = copy.deepcopy(base)
        i = 0
        for j in self.joints:
            for k in PER_JOINT:
                p["joints"][ARM_JOINTS[j]][k] = float(np.exp(x[i])); i += 1
        if self.fit_latency:
            p["latency_s"] = float(x[i]); i += 1
        if self.fit_mass:
            p["mass_scale"] = float(np.exp(x[i])); i += 1
        return p


# ---------------------------------------------------------------------- #
# simulation workers
# ---------------------------------------------------------------------- #
_W = {}


def _apply(sim, p):
    """Push params into an existing sim without recompiling."""
    from actuator import ServoBank
    import mujoco
    m = sim.model
    for j, name in enumerate(ARM_JOINTS):
        jp = p["joints"][name]
        da = sim.r_dadr[j]
        m.dof_armature[da] = jp["armature"]
        m.dof_frictionloss[da] = jp["frictionloss"]
        m.dof_damping[da] = jp["damping"]
    if "mass0" not in _W:
        bodies = [b for b in range(m.nbody)
                  if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_")
                  and "base_link" not in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "")]
        _W["mass0"] = (bodies, m.body_mass[bodies].copy(), m.body_inertia[bodies].copy())
    bodies, m0, I0 = _W["mass0"]
    s = p.get("mass_scale", 1.0)
    m.body_mass[bodies] = m0 * s
    m.body_inertia[bodies] = I0 * s
    sim.act_params = p
    sim.servo = ServoBank(p)


def _init_worker(trials, base):
    from sim_env import GiavaSim
    _W["trials"] = trials
    _W["sim"] = GiavaSim(render=False, act_params=copy.deepcopy(base))


def _run_one(args):
    k, p, weight_effort = args
    sim = _W["sim"]
    t = _W["trials"][k]
    _apply(sim, p)
    sim.payload_kg = float(t.meta.get("payload_kg", 0.0) or 0.0)
    q, e = TR.simulate_trial(sim, t, dataset_order=(t.kind == "teleop"))
    step = max(1, int(round(0.02 / max(np.median(np.diff(t.meas_t)), 1e-3))))
    rq = ((q[::step, :6] - t.meas_q[::step, :6]) / SIGMA_Q)
    if t.joint >= 0:                  # single-joint segment: that joint counts most
        w = np.full(6, 0.3); w[t.joint] = 1.0
        rq = rq * w
    out = [rq.ravel()]
    if weight_effort > 0 and np.all(np.isfinite(t.meas_e[:, :6])) and np.any(t.meas_e[:, :6]):
        out.append((weight_effort * (e[::step, :6] - t.meas_e[::step, :6]) / SIGMA_I).ravel())
    return k, np.concatenate(out), q, e


class Evaluator:
    def __init__(self, trials, base, workers):
        self.trials = trials
        ctx = get_context("spawn")
        self.pool = ctx.Pool(workers, initializer=_init_worker, initargs=(trials, base))
        self.n_eval = 0

    def run(self, p, idx, weight_effort):
        res = self.pool.map(_run_one, [(k, p, weight_effort) for k in idx])
        self.n_eval += 1
        return {k: (r, q, e) for k, r, q, e in res}

    def close(self):
        self.pool.close()
        self.pool.join()


# ---------------------------------------------------------------------- #
# reporting
# ---------------------------------------------------------------------- #
def summarize(trials, idx, sims):
    rows = []
    for k in idx:
        t = trials[k]
        _, q, e = sims[k]
        m = TR.metrics(t, q, e)
        rows.append((t.name, t.kind, m))
    return rows


def table(rows, title):
    lines = [f"\n### {title}\n", "| trial | " + " | ".join(ARM_JOINTS) + " | current RMSE mA (sh/el) |",
             "|---|" + "---|" * 7]
    allr = []
    for name, kind, m in rows:
        r = np.array(m["rmse_rad"]) * 1000
        allr.append(r)
        cur = m.get("effort_rmse_ma")
        cur_s = f"{cur[1]:.0f} / {cur[2]:.0f}" if cur else "-"
        lines.append(f"| {name} | " + " | ".join(f"{v:.1f}" for v in r) + f" | {cur_s} |")
    if allr:
        lines.append("| **median** | " + " | ".join(f"**{v:.1f}**" for v in np.median(allr, 0)) + " | |")
    return "\n".join(lines) + "\n\n(position RMSE, mrad)\n"


def plot(trials, k, before, after, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = trials[k]
    joints = [t.joint] if t.joint >= 0 else list(range(6))
    fig, axes = plt.subplots(len(joints) + 1, 1, figsize=(11, 2.2 * (len(joints) + 1)), sharex=True)
    for ax, j in zip(axes, joints):
        ax.plot(t.cmd_t, t.cmd_q[:, j], color="0.75", lw=1, label="command")
        ax.plot(t.meas_t, t.meas_q[:, j], "k", lw=1.2, label="real")
        ax.plot(t.meas_t, before[1][:, j], "C1", lw=1, alpha=0.8, label="sim before")
        ax.plot(t.meas_t, after[1][:, j], "C0", lw=1, label="sim after")
        ax.set_ylabel(f"{ARM_JOINTS[j]} rad")
    ax = axes[-1]
    j = joints[0] if t.joint >= 0 else 1
    ax.plot(t.meas_t, t.meas_e[:, j], "k", lw=1, label="real")
    ax.plot(t.meas_t, before[2][:, j], "C1", lw=1, alpha=0.8, label="sim before")
    ax.plot(t.meas_t, after[2][:, j], "C0", lw=1, label="sim after")
    ax.set_ylabel(f"{ARM_JOINTS[j]} mA")
    ax.set_xlabel("s")
    axes[0].legend(loc="upper right", fontsize=8, ncol=4)
    axes[0].set_title(f"{t.name} ({t.kind})")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", type=Path, help="excite_real.py session dirs")
    ap.add_argument("--dataset", type=Path, help="fit on teleop episodes from this run")
    ap.add_argument("--episodes", nargs="+", type=int, default=[])
    ap.add_argument("--validate-dataset", type=Path)
    ap.add_argument("--val-episodes", nargs="+", type=int, default=[])
    ap.add_argument("--max-seconds", type=float, default=20.0, help="per teleop episode")
    ap.add_argument("--joints", nargs="+", type=int, default=list(range(6)))
    ap.add_argument("--fit-mass", action="store_true")
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--effort-weight", type=float, default=0.5)
    ap.add_argument("--max-nfev", type=int, default=600, help="cost evaluations (Powell) / iterations")
    ap.add_argument("--method", choices=["powell", "lsq"], default="powell")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--tag", default="fit")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    trials, fit_idx, val_idx = [], [], []
    for d in args.logs:
        for t in TR.from_sysid_log(d):
            trials.append(t)
            from programs import FIT_KINDS
            (fit_idx if t.kind in FIT_KINDS else val_idx).append(len(trials) - 1)
    if args.dataset is not None and args.episodes:
        for t in TR.from_dataset(args.dataset, args.episodes, args.max_seconds):
            trials.append(t); fit_idx.append(len(trials) - 1)
    if args.validate_dataset is not None and args.val_episodes:
        for t in TR.from_dataset(args.validate_dataset, args.val_episodes, args.max_seconds):
            trials.append(t); val_idx.append(len(trials) - 1)
    if not trials:
        ap.error("no data: give sysid log dirs and/or --dataset/--validate-dataset with episodes")
    print(f"[fit] {len(fit_idx)} fit trials ({sum(trials[k].duration for k in fit_idx):.0f} s), "
          f"{len(val_idx)} validation trials ({sum(trials[k].duration for k in val_idx):.0f} s)")

    base = load_params()
    lay = Layout(args.joints, fit_latency=not args.no_latency, fit_mass=args.fit_mass)
    ev = Evaluator(trials, base, args.workers)
    all_idx = fit_idx + val_idx
    t0 = time.time()
    before = ev.run(base, all_idx, args.effort_weight)
    print(f"[fit] one pass over all trials: {time.time() - t0:.1f} s")
    cost0 = float(sum(np.sum(before[k][0] ** 2) for k in fit_idx)) if fit_idx else float("nan")

    p_best = base
    if not args.score_only and fit_idx:
        x0, bounds = lay.pack(base)

        def resid(x):
            r = ev.run(lay.unpack(x, base), fit_idx, args.effort_weight)
            return np.concatenate([r[k][0] for k in fit_idx])

        def robust_cost(x):
            r = resid(x)
            c = float(np.sum(2 * 9.0 * (np.sqrt(1 + (r / 3.0) ** 2) - 1)))   # soft_l1, f_scale 3
            if ev.n_eval % 25 == 0:
                print(f"    eval {ev.n_eval:4d}  cost {c:.5g}", flush=True)
            return c

        print(f"[fit] fitting {len(x0)} parameters with {args.method} (cost before {cost0:.4g}) ...")
        ## WHY NOT GRADIENTS BY DEFAULT: the servo loop quantises position to
        ## encoder counts exactly as the firmware does, so the cost is
        ## piecewise-constant at small parameter steps and finite-difference
        ## Jacobians are noise (least_squares stalled after 20 evals on the
        ## first try).  Powell needs no gradient.
        if args.method == "powell":
            from scipy.optimize import minimize
            sol = minimize(robust_cost, x0, method="Powell",
                           bounds=list(zip(*bounds)),
                           options={"maxfev": args.max_nfev, "xtol": 1e-3, "ftol": 1e-4})
        else:
            from scipy.optimize import least_squares
            sol = least_squares(resid, x0, bounds=bounds, diff_step=0.15, x_scale=1.0,
                                max_nfev=args.max_nfev, loss="soft_l1", f_scale=3.0, verbose=1)
        p_best = lay.unpack(sol.x, base)
        print(f"[fit] done in {(time.time() - t0) / 60:.1f} min, {ev.n_eval} sim passes")
    after = ev.run(p_best, all_idx, args.effort_weight)
    ev.close()
    cost1 = float(sum(np.sum(after[k][0] ** 2) for k in fit_idx)) if fit_idx else float("nan")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / f"{stamp}_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    rep = [f"# Actuator fit {stamp} ({args.tag})\n",
           f"fit trials: {len(fit_idx)}, validation trials: {len(val_idx)}; "
           f"cost {cost0:.4g} -> {cost1:.4g}\n",
           "data: " + ", ".join(sorted({str(trials[k].meta.get('source')) for k in all_idx})) + "\n"]
    if fit_idx:
        rep.append(table(summarize(trials, fit_idx, before), "fit trials, BEFORE"))
        rep.append(table(summarize(trials, fit_idx, after), "fit trials, AFTER"))
    if val_idx:
        rep.append(table(summarize(trials, val_idx, before), "VALIDATION (held out), BEFORE"))
        rep.append(table(summarize(trials, val_idx, after), "VALIDATION (held out), AFTER"))
    rep.append("\n### parameters\n\n| joint | " + " | ".join(PER_JOINT) + " |\n|---|---|---|---|---|\n")
    for j in ARM_JOINTS:
        b, a = base["joints"][j], p_best["joints"][j]
        rep.append(f"| {j} | " + " | ".join(f"{b[k]:.3g} -> **{a[k]:.3g}**" for k in PER_JOINT) + " |\n")
    rep.append(f"\nlatency_s {base.get('latency_s')} -> {p_best.get('latency_s'):.4f}; "
               f"mass_scale {base.get('mass_scale', 1.0)} -> {p_best.get('mass_scale', 1.0):.3f}\n")
    (out / "report.md").write_text("".join(rep))
    for k in all_idx:
        plot(trials, k, before[k], after[k], out / f"{k:02d}_{trials[k].name}.png")
    print("".join(rep))
    print(f"[fit] report + plots -> {out}")

    if not args.score_only and not args.no_write:
        if ACTUATORS_JSON.exists():
            shutil.copy(ACTUATORS_JSON, ACTUATORS_JSON.with_name(f"actuators.{stamp}.bak.json"))
        p_best = copy.deepcopy(p_best)
        p_best["provenance"] = (f"fit_actuator.py {stamp} ({args.tag}): "
                                f"{len(fit_idx)} fit / {len(val_idx)} validation trials; report {out}")
        save_params(p_best)
        print(f"[fit] wrote {ACTUATORS_JSON}")


if __name__ == "__main__":
    main()
