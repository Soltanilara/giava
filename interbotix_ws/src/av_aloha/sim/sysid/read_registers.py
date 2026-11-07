"""Read every servo parameter that matters for the sim off the live motors.

    python sim/sysid/read_registers.py --arm right            # print + write params/motor_registers.json
    python sim/sysid/read_registers.py --arm right --no-write

Needs the driver running (same as data collection).  READ ONLY: nothing is
written to any motor, so the arm does not move or sag.

WHY: the actuator model in sim/actuator.py uses the Position P/I/D gains,
the feed-forward gains, the PWM limit and the profile registers.  Today
those are assumed to be factory defaults (memory: "no PID gains are set
anywhere"), and the profile is assumed to be PV=140, PA=40.  Read them
instead of assuming.  Also recorded:
  * Model_Number per motor, to confirm the 7x XM540-W270 + 2x XM430-W350
    assignment actuator.py assumes (1120 = XM540-W270, 1020 = XM430-W350,
    1060 = XL430-W250)
  * Present_Input_Voltage -- motor torque scales with it; a 11.1 V supply
    is 8 % weaker than the 12 V datasheet
  * Present_Temperature before and after a session -- winding resistance
    rises with temperature, so a hot motor is a weaker motor.  Note it in
    the sysid log; a fit on a cold arm and a validation on a hot one will
    disagree for a reason that is not the model.
"""

from __future__ import annotations

import _sim_paths  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import _giava_paths

sys.path.append(str(_giava_paths.REPO_ROOT / "interbotix_ws" / "devel" / "lib" / "python3" / "dist-packages"))

SIM = Path(__file__).resolve().parent.parent
OUT = SIM / "params" / "motor_registers.json"

REGISTERS = [
    "Model_Number", "Firmware_Version", "Return_Delay_Time", "Drive_Mode", "Operating_Mode",
    "Homing_Offset", "Moving_Threshold", "Temperature_Limit", "PWM_Limit", "Current_Limit",
    "Velocity_Limit", "Max_Position_Limit", "Min_Position_Limit",
    "Velocity_I_Gain", "Velocity_P_Gain", "Position_D_Gain", "Position_I_Gain", "Position_P_Gain",
    "Feedforward_2nd_Gain", "Feedforward_1st_Gain", "Profile_Acceleration", "Profile_Velocity",
    "Present_PWM", "Present_Current", "Present_Input_Voltage", "Present_Temperature",
    "Hardware_Error_Status", "Torque_Enable",
]
MODEL_NAMES = {1120: "XM540-W270", 1020: "XM430-W350", 1060: "XL430-W250", 1130: "XM540-W150",
               1030: "XM430-W210"}
SUMMARY_KEYS = ["Position_P_Gain", "Position_I_Gain", "Position_D_Gain", "Feedforward_1st_Gain",
                "Feedforward_2nd_Gain", "PWM_Limit", "Profile_Velocity", "Profile_Acceleration"]
EXPECTED = {"waist": "XM540-W270", "shoulder": "XM540-W270", "shoulder_shadow": "XM540-W270",
            "elbow": "XM540-W270", "elbow_shadow": "XM540-W270", "forearm_roll": "XM540-W270",
            "wrist_angle": "XM540-W270", "wrist_rotate": "XM430-W350", "gripper": "XM430-W350"}


def read_all(bot, arm: str) -> dict:
    from servo_health import motor_names, read_register
    motors = {}
    for m in motor_names(bot, arm):
        vals = {}
        for reg in REGISTERS:
            vals[reg] = read_register(bot, m, reg)
        if vals.get("Model_Number") is not None:
            vals["model_name"] = MODEL_NAMES.get(vals["Model_Number"], f"unknown({vals['Model_Number']})")
        motors[m] = vals
    return motors


def summarize(bot, motors: dict) -> dict:
    group = list(bot.arm.group_info.joint_names)
    summary, disagree = {}, {}
    for k in SUMMARY_KEYS:
        vals = {j: motors[j][k] for j in group if motors.get(j, {}).get(k) is not None}
        uniq = sorted(set(vals.values()))
        if not uniq:
            continue
        summary[k] = uniq[0] if len(uniq) == 1 else int(np.median(list(vals.values())))
        if len(uniq) > 1:
            disagree[k] = vals
    if disagree:
        summary["_disagree"] = disagree
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", default="right")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    import rospy
    from robot_control import create_robot
    rospy.init_node("sim_read_registers", anonymous=True)
    bot = create_robot(args.arm)
    motors = read_all(bot, args.arm)
    summary = summarize(bot, motors)
    volts = [v["Present_Input_Voltage"] / 10.0 for v in motors.values()
             if v.get("Present_Input_Voltage")]

    print(f"\n{'motor':16s} {'model':12s} {'P':>5s} {'I':>5s} {'D':>5s} {'FF1':>4s} {'FF2':>4s} "
          f"{'PWMlim':>6s} {'PV':>4s} {'PA':>4s} {'V':>5s} {'degC':>4s} {'mA':>6s} mode")
    for m, v in motors.items():
        ok = "" if EXPECTED.get(m) in (None, v.get("model_name")) else f"  <-- expected {EXPECTED[m]}"
        g = lambda k: "-" if v.get(k) is None else str(v[k])
        cur = "-" if v.get("Present_Current") is None else f"{v['Present_Current'] * 2.69:.0f}"
        drive = v.get("Drive_Mode")
        prof = "-" if drive is None else ("time" if drive & 0x04 else "vel")
        print(f"{m:16s} {v.get('model_name', '-'):12s} {g('Position_P_Gain'):>5s} {g('Position_I_Gain'):>5s} "
              f"{g('Position_D_Gain'):>5s} {g('Feedforward_1st_Gain'):>4s} {g('Feedforward_2nd_Gain'):>4s} "
              f"{g('PWM_Limit'):>6s} {g('Profile_Velocity'):>4s} {g('Profile_Acceleration'):>4s} "
              f"{(v['Present_Input_Voltage'] / 10 if v.get('Present_Input_Voltage') else float('nan')):5.1f} "
              f"{g('Present_Temperature'):>4s} {cur:>6s} {prof}/{g('Operating_Mode')}{ok}")
    print(f"\nsummary for the sim: {json.dumps({k: v for k, v in summary.items() if k != '_disagree'})}")
    if "_disagree" in summary:
        print(f"  ! group joints disagree on: {list(summary['_disagree'])} (median used)")
    print(f"  supply {np.mean(volts):.2f} V" if volts else "  supply voltage not read")

    doc = {
        "metadata": {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "arm": args.arm,
                     "tool": "sim/sysid/read_registers.py"},
        "motors": motors,
        "arm_group_summary": summary,
        "voltage_v": float(np.mean(volts)) if volts else None,
    }
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=2))
        print(f"wrote {args.out} -- actuator.load_params() picks it up automatically")
    return doc


if __name__ == "__main__":
    main()
