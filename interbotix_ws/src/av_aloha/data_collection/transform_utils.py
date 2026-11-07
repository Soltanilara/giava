import numpy as np
from numba import jit, float64, boolean
from numba.types import UniTuple
import math

PI = np.pi
EPS = np.finfo(float).eps * 4.0

@jit(float64[:](float64[:,:]), nopython=True, fastmath=True, cache=True)
def mat2quat(rmat):
    # https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/utils/transform_utils.py
    """
    Converts given rotation matrix to quaternion.

    Args:
        rmat (np.array): 3x3 rotation matrix

    Returns:
        np.array: (x,y,z,w) float quaternion angles
    """
    M = rmat

    m00 = M[0, 0]
    m01 = M[0, 1]
    m02 = M[0, 2]
    m10 = M[1, 0]
    m11 = M[1, 1]
    m12 = M[1, 2]
    m20 = M[2, 0]
    m21 = M[2, 1]
    m22 = M[2, 2]
    # symmetric matrix K
    K = np.array(
        [
            [m00 - m11 - m22, np.float32(0.0), np.float32(0.0), np.float32(0.0)],
            [m01 + m10, m11 - m00 - m22, np.float32(0.0), np.float32(0.0)],
            [m02 + m20, m12 + m21, m22 - m00 - m11, np.float32(0.0)],
            [m21 - m12, m02 - m20, m10 - m01, m00 + m11 + m22],
        ]
    )
    K /= 3.0
    # quaternion is Eigen vector of K that corresponds to largest eigenvalue
    w, V = np.linalg.eigh(K)
    inds = np.array([3, 0, 1, 2])
    q1 = V[inds, np.argmax(w)]
    if q1[0] < 0.0:
        np.negative(q1, q1)
    inds = np.array([1, 2, 3, 0])
    return q1[inds]


@jit(float64[:,:](float64[:]), nopython=True, fastmath=True, cache=True)
def quat2mat(quaternion):
    # https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/utils/transform_utils.py
    """
    Converts given quaternion to matrix.

    Args:
        quaternion (np.array): (x,y,z,w) vec4 float angles

    Returns:
        np.array: 3x3 rotation matrix
    """
    # awkward semantics for use with numba
    inds = np.array([3, 0, 1, 2])
    q = np.asarray(quaternion).copy().astype(np.float32)[inds]

    n = np.dot(q, q)
    if n < EPS:
        return np.identity(3)
    q *= math.sqrt(2.0 / n)
    q2 = np.outer(q, q)
    return np.array(
        [
            [1.0 - q2[2, 2] - q2[3, 3], q2[1, 2] - q2[3, 0], q2[1, 3] + q2[2, 0]],
            [q2[1, 2] + q2[3, 0], 1.0 - q2[1, 1] - q2[3, 3], q2[2, 3] - q2[1, 0]],
            [q2[1, 3] - q2[2, 0], q2[2, 3] + q2[1, 0], 1.0 - q2[1, 1] - q2[2, 2]],
        ]
    )


@jit(float64[:](float64[:]), nopython=True, fastmath=True, cache=True)
def axisangle2quat(vec):
    # https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/utils/transform_utils.py
    """
    Converts scaled axis-angle to quat.

    Args:
        vec (np.array): (ax,ay,az) axis-angle exponential coordinates

    Returns:
        np.array: (x,y,z,w) vec4 float angles
    """
    # Grab angle
    angle = np.linalg.norm(vec)

    # handle zero-rotation case
    if np.isclose(angle, 0.0):
        return np.array([0.0, 0.0, 0.0, 1.0])

    # make sure that axis is a unit vector
    axis = vec / angle

    q = np.zeros(4)
    q[3] = np.cos(angle / 2.0)
    q[:3] = axis * np.sin(angle / 2.0)
    return q


@jit(float64[:,:](float64[:], float64[:]), nopython=True, fastmath=True, cache=True)
def pose2mat(pos, quat):
    # https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/utils/transform_utils.py
    """
    Converts pose to homogeneous matrix.

    Args:
        pose (x,y,z,qx,qy,qz,qw): 7x1 pose vector

    Returns:
        np.array: 4x4 homogeneous matrix
    """
    homo_pose_mat = np.eye(4)
    homo_pose_mat[:3, :3] = quat2mat(quat)
    homo_pose_mat[:3, 3] = pos
    return homo_pose_mat

@jit(UniTuple(float64[:], 2)(float64[:,:]), nopython=True, fastmath=True, cache=True)
def mat2pose(homo_pose_mat):
    pos = homo_pose_mat[:3, 3]
    quat = mat2quat(homo_pose_mat[:3, :3])
    return pos, quat

@jit(nopython=True, fastmath=True, cache=True)
def xyzw_to_wxyz(quat):
    return np.array([quat[3], quat[0], quat[1], quat[2]])

@jit(nopython=True, fastmath=True, cache=True)
def wxyz_to_xyzw(quat):
    return np.array([quat[1], quat[2], quat[3], quat[0]])

## Session-yaw calibration (2026-08, see TELEOP_MATH.md).  The headset app's
## world frame -- after headset_utils' Unity->world ingestion conversion -- is
## z-up but with an ARBITRARY per-session yaw (anchored where the headset faced
## at app start; probe measured +43 deg one session).  These build the
## world->robot bridge by MEASURING the operator's heading at anchor time.

# Head-local gaze axis.  Was +x, probed on the WebRTC app; the gvlink app
# reports head orientation in Unity's own basis (+z forward), and the old
# value sat 76 deg off it -- a constant yaw error in every session_yaw_remap,
# i.e. in every arm's mapping.  Re-measured 2026-08-26 with frame_calibrate.py:
# +z is 1.9 deg from the operator's measured forward, with a 0.90 horizontal
# projection (the angle alone is not enough -- a near-vertical axis projects to
# almost nothing and its angle is noise; +y scored 3.8 deg on a 0.435 projection).
HEAD_LOCAL_FWD = np.array([0.0, 0.0, 1.0])


def session_yaw_remap(head_pose, base_remap):
    """Remap from the app world to the robot, calibrated to the operator's
    facing direction at this moment.

    forward = horizontal projection of the head's gaze (R_head @ HEAD_LOCAL_FWD),
    up = world +z (shared between app world and robot world), left = z x fwd.
    W maps app-world vectors to (fwd, left, up) components; base_remap maps
    (fwd, left, up) to the robot frame.  Returns base_remap @ W, or None when
    the gaze is too vertical to define a heading (caller keeps its previous or
    static mapping)."""
    f = np.asarray(head_pose)[:3, :3] @ HEAD_LOCAL_FWD
    f = np.array([f[0], f[1], 0.0])
    n = np.linalg.norm(f)
    if n < 0.2:
        return None
    f /= n
    u = np.array([0.0, 0.0, 1.0])
    l = np.cross(u, f)
    W = np.stack([f, l, u])
    return np.asarray(base_remap, dtype=float) @ W


@jit(float64[:,:](float64[:,:]), nopython=True, fastmath=True, cache=True)
def align_rotation_to_z_axis(matrix):     
    # Get the current z-axis of the quaternion
    current_z_axis = matrix[:, 2]
    
    # Calculate the rotation needed to align the z-axis with the global z-axis
    rotation_needed = quat2mat(axisangle2quat(np.cross(current_z_axis, [0, 0, 1])))

    matrix = np.ascontiguousarray(matrix)
    rotation_needed = np.ascontiguousarray(rotation_needed)
    
    # Combine the original rotation with the rotation needed to align the z-axis
    aligned_rotation = rotation_needed @ matrix

    return aligned_rotation

@jit(float64[:](float64[:,:], float64[:,:]), nopython=True, fastmath=True, cache=True)
def angular_error(desired, current):
    rc1 = current[0:3, 0]
    rc2 = current[0:3, 1]
    rc3 = current[0:3, 2]
    rd1 = desired[0:3, 0]
    rd2 = desired[0:3, 1]
    rd3 = desired[0:3, 2]

    error = 0.5 * (np.cross(rc1, rd1) + np.cross(rc2, rd2) + np.cross(rc3, rd3))

    return error

@jit(boolean(float64[:], float64[:,:], float64[:], float64[:,:], float64, float64), nopython=True, fastmath=True, cache=True)
def within_pose_threshold(current_xpos, current_xmat, target_xpos, target_xmat, position_threshold=0.001, rotation_threshold=0.001):
    pos_err = np.linalg.norm(target_xpos - current_xpos)
    rot_err = np.linalg.norm(angular_error(target_xmat, current_xmat))

    return pos_err < position_threshold and rot_err < rotation_threshold

@jit(float64[:,:](float64[:,:],float64[:,:],float64[:,:]), nopython=True, fastmath=True, cache=True)
def transform_coordinates(current_pose, current_frame, target_frame):
    current_frame = np.ascontiguousarray(current_frame)
    current_pose = np.ascontiguousarray(current_pose)
    target_frame = np.ascontiguousarray(target_frame)
    offset_matrix = np.dot(np.linalg.inv(current_frame), current_pose)
    new_pose = np.dot(target_frame, offset_matrix)
    return new_pose


def quat_xyzw_to_wxyz(q_xyzw):
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)
