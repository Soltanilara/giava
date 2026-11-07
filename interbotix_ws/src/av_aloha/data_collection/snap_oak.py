"""Save one frame from the middle arm's OAK (left eye) to oak_snap.png.

    python snap_oak.py

Cannot run while a session holds the OAK.
"""

import cv2
from camera_manager import setup_oak_stereo, OAK_SWAP_EYES

pipeline, q_left, q_right = setup_oak_stereo()
for _ in range(30):   # let auto-exposure settle
    left, right = q_left.get().getCvFrame(), q_right.get().getCvFrame()
if OAK_SWAP_EYES["on"]:
    left = right
cv2.imwrite("oak_snap.png", left)
pipeline.stop()
print("saved oak_snap.png")
