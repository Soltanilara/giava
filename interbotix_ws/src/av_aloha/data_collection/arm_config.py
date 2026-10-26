"""
Robot definitions, joint names, and predefined poses.
"""

import math
import os

import numpy as np

from paths import URDF_PATH as _URDF_PATH

URDF_PATH = str(_URDF_PATH)

RIGHT_EE_LINK = "right_gripper_base"
LEFT_EE_LINK = "left_gripper_base"
MIDDLE_EE_LINK = "middle_camera_cover"

LEFT_ARM_JOINT_NAMES = ["left_waist", "left_shoulder", "left_elbow", "left_forearm_roll", "left_wrist_angle", "left_wrist_rotate"]
RIGHT_ARM_JOINT_NAMES = ["right_waist", "right_shoulder", "right_elbow", "right_forearm_roll", "right_wrist_angle", "right_wrist_rotate"]
MIDDLE_ARM_JOINT_NAMES = ['middle_base', 'middle_shoulder', 'middle_upper_arm', 'middle_upper_forearm', 'middle_lower_forearm', 'middle_wrist', 'middle_pan']

ARM_CONFIG = {
    "left": {
        "robot_name": "puppet_left",
        "robot_model": "vx300s",
        "has_gripper": True,
        "num_joints": 6,
        "joint_names": LEFT_ARM_JOINT_NAMES,
        "ee_link": LEFT_EE_LINK,
    },

    "right": {
        "robot_name": "puppet_right",
        "robot_model": "vx300s",
        "has_gripper": True,
        "num_joints": 6,
        "joint_names": RIGHT_ARM_JOINT_NAMES,
        "ee_link": RIGHT_EE_LINK,
    },

    "middle": {
        "robot_name": "puppet_middle",
        "robot_model": "wx250s",
        "has_gripper": False,
        "num_joints": 7,
        "joint_names": MIDDLE_ARM_JOINT_NAMES,
        "ee_link": MIDDLE_EE_LINK,
    },
}

# Predefined joint configurations for left and right arms

HIGH = np.array([0.11, -0.48, 0.33, -0.03, 1.35, 0.05], dtype=float) # gripper position high camera pointing down at table
LOW = np.array([0.02, 0.037, 0.598, -0.143, 0.986, 0.038], dtype=float) # gripper position a few cm above the table
FORWARD = np.array([0.0, -1.27, 0.99, 0.0, 0.35, 0.0], dtype=float) # camera facing forward, arm lifted off from rest pose
REST = np.array([0.0, -1.9, 1.635, 0.0, 0.7, 0.0], dtype=float) # rest pose where the arm can be powered off safely
R_MED = np.array([0.064, -0.26, 0.495, 0.003, 1.25, -0.023], dtype=float) # New pose similar to but lower than high for easier teleoperation by sb with no experience (Caltrans demo)
DEFAULT_RESET_POSE = "forward"

# Predefined joint configurations for the middle arm
M_HIGH = np.array([3.1185829639434814, -0.13345633447170258, -0.7240389585494995, 0.0, 2.112116756439209, 1.6428934335708618, 2.3], dtype=float)
M_LOW = np.array([3.130854845046997, -1.3959225416183472, 1.087592363357544, -0.05675728991627693, 0.6856894493103027, 1.6444274187088013, 2.3], dtype=float)
# higher forward pose to be able to see tabletop setup and the left and right arm grippers for easier active vision control
M_FORWARD = np.array([2.8440005779266357, -1.3744468688964844, 0.31753402948379517, 0.12118448317050934, 1.4005244970321655, 1.5171070098876953, 2.4804470539093018], dtype=float)
M_REST = np.array([3.1323888301849365, -1.8944662809371948, 1.5938060283660889, -0.09357283264398575, 0.725572943687439, 1.5800002813339233, 2.3], dtype=float)

# Additional middle arm poses
M_FAR_SCENE = np.array([3.15079665184021, -1.4695535898208618, -0.49087387323379517, -0.01840776950120926, 2.112116756439209, 1.7241944074630737, 2.3], dtype=float)
M_LOOKING_LEFT = np.array([4.178563594818115, 0.6366020441055298, 0.04908738657832146, 1.3054176568984985, 1.8545827865600586, -0.6427379846572876, 2.3], dtype=float)
M_LOOKING_RIGHT = np.array([2.113825559616089, 0.771592378616333, -0.31139811873435974, 1.7272623777389526, -1.7717478275299072, 0.5629709362983704, 2.3], dtype=float)

# The previous forward pose which is not ideal for active vision because it is the same forward pose as the right and left, where visibility of the tabletop surface is not ideal
M_FORWARD_DEMO = np.array([-3.113981008529663, -1.4465439319610596, 0.9295923709869385, -0.003067961661145091, 1.2486604452133179, 1.58920419216156, 2.3193790912628174], dtype=float)

# Was considering having this as a pose for recording the arm and scene environment as a way to stand in for a person observing the actions of the arm and the block
# from a place where an observer would be standing in case I wanted to work on smth else while rolling out trained policies. Never actually deployed and will not be
# useful when the middle arm is being used in any data with active vision. 
M_WITNESS = np.array([-2.3331849575042725, -1.9773012399673462, -0.05368933081626892, -0.9433982372283936, 2.175184726715088, 1.228718638420105, 2.3163111209869385], dtype=float)

# RoboCode: the LEFT arm parked as a static camera mount.  The left_wrist camera was calibrated
# against the ChArUco board at exactly this pose (measured 2026-10-18 18:16, rest with the wrist
# tilted up 12 deg): real_robot/robocode_real/config/calibration/left_static_pose.json.  Data
# collection and rollout check the left arm is here before recording / engaging; after moving it
# back here, re-check the camera with the board (backlash can leave it a fraction of a degree off).
L_ROBOCODE_STATIC = np.array([0.0, -1.902136206626892, 1.6459614038467407, 0.004601942375302315,
                              0.42951464653015137, -0.12425244599580765], dtype=float)

# Left arm camera-mount pose saved by Devi on 2026-10-23: the joint angles MEASURED on
# /puppet_left/joint_states after `move_arms.py --mode left --pose robocode_static` (the arm settles
# ~0.009 rad short of that command under load).  Commanding these values sends the arm here as a
# target; it may again settle slightly short.  Measured gripper 1.5324468612670898 rad, fingers
# +-0.057973939925432205 m (poses hold the 6 arm joints only).
L_ARM_CAM_CALIB = np.array([0.0015339808305725455, -1.902136206626892, 1.639825463294983,
                            0.004601942375302315, 0.4387185275554657, -0.1257864236831665], dtype=float)

# Right arm start pose for RoboCode PUSH collection, saved by Devi on 2026-10-23 (measured joints,
# gripper closed: gripper -1.3897866010665894 rad, fingers +-0.014140907675027847 m; poses hold the 6
# arm joints only).  Fingertip ~6.4 cm above the table, ~15 cm behind the push start area, fingers
# ~21 deg from vertical: the arm starts low and comes forward to the cube.
#   data_collection.py ... --start-pose push_start      move_arms.py --mode right --pose push_start
R_PUSH_START = np.array([0.029145635664463043, -0.2178252786397934, 0.8436894416809082,
                         0.003067961661145091, 0.5307573676109314, -0.029145635664463043], dtype=float)

# Middle (OAK camera) arm parked for headset viewing during right-arm RoboCode collection, saved by
# Devi on 2026-10-23: lifted and back from rest, looking at the workspace, clear of the right arm.
# Measured on /puppet_middle/joint_states with waist 0.7915341258049011 (driver frame); stored in this
# table's frame (waist + pi), which get_pose() shifts back by MIDDLE_WAIST_DRIVER_SHIFT (-pi).
#   move_arms.py --mode middle --pose oak_view      data_collection.py ... --inactive-pose left=lcam_calib,middle=oak_view --headset-oak on
M_OAK_VIEW = np.array([3.9331267793946942, -1.7717478275299072, 1.193437099456787,
                       0.6596117615699768, 0.8436894416809082, 1.5385828018188477, 0.9311263561248779], dtype=float)

# Right arm start pose for RoboCode PICK-AND-PLACE collection, saved by Devi on 2026-10-23 (measured
# joints, gripper open: gripper 0.0 rad, fingers +-0.028495611622929573 m; poses hold the 6 arm joints
# only).  Fingertip ~13 cm above the table over the work area, fingers ~6 deg from vertical (scaled
# ManiSkill start: ~17 cm x 0.79).  Not the pick task's start pose.
#   data_collection.py --task pick_place ... --start-pose pick_place_start
R_PICK_PLACE_START = np.array([-0.02147573232650757, 0.200951486825943, 0.006135923322290182,
                               0.04601942375302315, 1.2133787870407104, -0.19481556117534637], dtype=float)

# Right arm start pose for RoboCode PICK collection (2026-10-23): the same joints as
# R_PICK_PLACE_START, kept as its own entry so either task's start pose can change independently.
#   data_collection.py --task pick ... --start-pose pick_start
R_PICK_START = np.array([-0.02147573232650757, 0.200951486825943, 0.006135923322290182,
                         0.04601942375302315, 1.2133787870407104, -0.19481556117534637], dtype=float)

POSES = {
    "left": {"high": HIGH, "forward": FORWARD, "rest": REST, "low": LOW, "robocode_static": L_ROBOCODE_STATIC,
             "left_arm_cam_calib": L_ARM_CAM_CALIB, "lcam_calib": L_ARM_CAM_CALIB},   # short alias
    "right": {"high": HIGH, "forward": FORWARD, "rest": REST, "low": LOW, "med": R_MED, "push_start": R_PUSH_START,
              "pick_place_start": R_PICK_PLACE_START,
              "pick_start": R_PICK_START},
    "middle": {"high": M_HIGH, "forward": M_FORWARD, "rest": M_REST, "low": M_LOW, "far_scene": M_FAR_SCENE, "looking_left": M_LOOKING_LEFT, "looking_right": M_LOOKING_RIGHT, "witness": M_WITNESS, "forward_demo": M_FORWARD_DEMO, "oak_view": M_OAK_VIEW},
}


## THE MIDDLE WAIST'S DRIVER FRAME.
##
## The motor was physically re-clocked (bolted to the arm at a different
## angle).  That is invisible to every register -- nothing on the bus can
## report it -- so it has to be configured here.  (The Homing_Offset register
## is not used: it is inert in ext_position mode and capped at +/-90 deg.)
##
## The re-clock is `theta` such that
##     driver_new = driver_old + theta
## which `get_pose` adds to every middle pose and `study_ik` / `kinematics`
## turn into  waist_urdf_offset = pi - theta.
##
## 2026-09-11: the motor was re-clocked by roughly a half turn to move the
## encoder seam out of the working range (rest went from driver ~+3.13 rad,
## six ticks off the 0/4096 wrap, to ~0 rad).  MEASURE the exact value and put
## it here -- do not infer it by differencing two approximate rest poses, and
## do not guess.  giava.urdf's middle chain was once "corrected" from an
## assumed relationship that looked right geometrically and sent the real arm
## to a completely wrong pose (see _2026_08_28_attempted_revert in
## middle_joint_offsets.json).  Verify with  python verify_middle_urdf.py.
##
## MEASURED 2026-09-11: the motor was remounted rotated a HALF TURN, so this
## is exactly -pi, not an approximation to it.  A half turn is an exact
## mechanical quantity -- the horn went back on 180 deg round -- so the value
## is known a priori and does not inherit any pose-measurement error.  (The
## -3.1309 a rest-pose subtraction suggests is NOT independent evidence: the
## waist had been jogged to ~0 while the other joints held their old goals, so
## that difference is just 0.0015 - 3.1324 and means nothing about theta.)
##
## Conveniently exact: waist_urdf_offset = pi - (-pi) = 2*pi, and
## driver_to_urdf wraps into [-pi, pi], so the driver frame and the URDF frame
## now COINCIDE.  urdf == driver for middle_base, for the first time.
##
## 0.0 would be the pre-re-clock frame, i.e. the pose tables in arm_config.py
## as written.  Override without editing:  GIAVA_MIDDLE_WAIST_RECLOCK=<radians>
MIDDLE_WAIST_RECLOCK_RAD = -math.pi


def middle_waist_reclock():
    """The configured PHYSICAL re-clock of the waist motor, in radians."""
    raw = os.environ.get("GIAVA_MIDDLE_WAIST_RECLOCK")
    if raw is None or not str(raw).strip():
        return float(MIDDLE_WAIST_RECLOCK_RAD)
    try:
        return float(raw)
    except ValueError:
        raise SystemExit(
            f"GIAVA_MIDDLE_WAIST_RECLOCK must be a number (radians), got {raw!r}")
