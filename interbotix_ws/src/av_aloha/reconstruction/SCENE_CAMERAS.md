# Scene-camera reconstruction (top_scene + low_scene)

Added in giava `real-v2-spr26` @ 80b1dea, 2026-10-11.
Run everything from `interbotix_ws/src/av_aloha` in the `gym_av312` env.

## What is calibrated

- **Intrinsics:** D405 factory values, 640x480
  (`calibration/data/cameras/*/factory_intrinsics_*.json`). The model is
  `inverse_brown_conrady`: the coefficients map pixel -> ray, the opposite of
  OpenCV. Never pass them to `cv2.undistortPoints` / `solvePnP` directly;
  go through `reconstruction/camera.py`.
- **Extrinsics:** `calibration/data/extrinsics/stereo_20261011_162542.json`,
  low_scene's pose in top_scene's optical frame. 32 chessboard views
  (9x6 interior corners, 22.5 mm squares); closure 0.54 mm rms.
- **Table origin:** `calibration/data/measurements/pose_test_cube_20261011_164421/origin.json`,
  a chessboard laid flat, fitted from both cameras (0.64 mm rms). Valid only
  while the board stays where it was. Not tied to the robot/URDF frame.

## Main entry points

```bash
python reconstruction/selftest.py                          # 33 checks, no hardware
python reconstruction/measure.py list --frame stereo --prefer-intrinsics factory
python reconstruction/cube_pose_live.py --origin-file \
    calibration/data/measurements/pose_test_cube_20261011_164421/origin.json
```

`cube_pose_live.py` gives the green cube's 3-DOF pose (x, y, yaw; centre at
z = 20 mm) in the board frame from HSV masks in both cameras. Yaw comes from
the top-face edge directions (`box_fit.top_face_yaw`), and is reported in
+-45 deg since the cube repeats every 90 deg. Position comes from fitting
the box silhouette in both views (`box_fit.fit_box`). Measurement logs with
measured truth are in `.../pose_test_cube_20261011_164421/cube_hsv_*/`.

Other tools: `calibration/scene_extrinsics.py collect|solve --grid` to
recalibrate, `reconstruction/pose_live_test.py` to set a new table origin.

## Known limits

- Convex objects only (the cube). The flower is not convex, so it needs its own model.
- Yaw from the outline alone is unreliable at 640x480; use the edge-based yaw.
- Robot-frame coordinates need the `anchor` step
  (`calibration/scene_extrinsics.py anchor`); until then poses are in the
  board frame, not the URDF `base` frame.
