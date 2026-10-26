"""Lossless depth for one RealSense camera, saved alongside a LeRobot run.

    python data_collection.py ... --scene-cams top,low --wrist-depth on [--wrist-depth-every 3]

Depth is aligned to the colour stream in camera_manager (same RealSense frame
set), so pixel (u, v) of depth frame k matches pixel (u, v) of that camera's
colour frame at the same timestamp.  It is NOT put through the dataset's video
encoder: lossy codecs destroy depth.  Instead each episode gets

    <run>/depth/<camera>/episode_000012/frame_000345.png   uint16, raw units
    <run>/depth/<camera>/episode_000012/index.json         frame_index -> timestamp

and <run>/depth/<camera>/depth_info.json holds the depth scale (metres per
unit) and the intrinsics.  frame_index is the dataset's own frame_index within
the episode, so depth joins the parquet rows exactly.

Writing happens on a background thread so the control loop never waits on
disk.  Episodes follow the dataset's lifecycle: written to
episode_xxxxxx.partial while recording, renamed to the saved index on save,
deleted on discard.  --wrist-depth-every N keeps every Nth frame (default 3,
~17 Hz at 50 Hz control): about 2 GB per 10 minutes at 640x480.
"""

from __future__ import annotations

import json
import queue
import shutil
import threading
from pathlib import Path
from typing import Optional

import numpy as np

RECORDER: Optional["DepthRecorder"] = None   # set by data_collection when enabled


class DepthRecorder:
    def __init__(self, run_root, camera: str, every: int = 3,
                 depth_scale: Optional[float] = None,
                 intrinsics: Optional[dict] = None):
        self.root = Path(run_root) / "depth" / camera
        self.root.mkdir(parents=True, exist_ok=True)
        self.camera, self.every = camera, max(1, int(every))
        (self.root / "depth_info.json").write_text(json.dumps({
            "camera": camera, "depth_scale_m_per_unit": depth_scale,
            "aligned_to": "color", "keep_every_nth_frame": self.every,
            "format": "16-bit PNG, raw depth units; 0 = no depth",
            "intrinsics": intrinsics}, indent=2) + "\n")
        self._attempt = 0                      # one per recorded attempt
        self._index: dict = {}                 # attempt -> {frame_index: timestamp}
        self._q: "queue.Queue" = queue.Queue(maxsize=512)
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"depth-{camera}")
        self._thread.start()

    def _partial(self, attempt: int) -> Path:
        return self.root / f"attempt_{attempt:06d}.partial"

    # ---------------------------------------------------- control-loop side
    def add(self, frame_index: int, timestamp: float, depth: Optional[np.ndarray]) -> None:
        """Queue one frame of the current episode; never blocks the loop."""
        if depth is None or frame_index % self.every:
            return
        try:
            self._q.put_nowait(("frame", self._attempt, int(frame_index),
                                float(timestamp), depth))
        except queue.Full:
            self.dropped += 1                  # disk too slow: drop, never stall

    def finalize(self, episode_index: int) -> None:
        """The current episode was saved as `episode_index`."""
        self._q.put(("save", self._attempt, int(episode_index), None, None))
        self._attempt += 1

    def discard(self) -> None:
        """The current episode was discarded (or nothing was saved)."""
        self._q.put(("discard", self._attempt, None, None, None))
        self._attempt += 1

    def close(self, timeout: float = 30.0) -> None:
        self._q.put(("stop", None, None, None, None))
        self._thread.join(timeout=timeout)
        if self.dropped:
            print(f"[depth] {self.dropped} depth frame(s) dropped: the writer "
                  f"could not keep up (raise --wrist-depth-every)")

    # ------------------------------------------------------- writer thread
    def _run(self) -> None:
        import cv2
        while True:
            kind, attempt, a, b, depth = self._q.get()
            if kind == "stop":
                return
            try:
                if kind == "frame":
                    d = self._partial(attempt)
                    d.mkdir(exist_ok=True)
                    cv2.imwrite(str(d / f"frame_{a:06d}.png"),
                                np.ascontiguousarray(depth, dtype=np.uint16),
                                [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    self._index.setdefault(attempt, {})[a] = b
                elif kind == "save":
                    d = self._partial(attempt)
                    final = self.root / f"episode_{a:06d}"
                    if final.exists():         # a re-used index: newest wins
                        shutil.rmtree(final)
                    d.mkdir(exist_ok=True)
                    frames = self._index.pop(attempt, {})
                    (d / "index.json").write_text(json.dumps({
                        "episode_index": a, "frames": len(frames),
                        "frame_index": sorted(frames),
                        "timestamp_s": [frames[k] for k in sorted(frames)]}) + "\n")
                    d.rename(final)
                elif kind == "discard":
                    shutil.rmtree(self._partial(attempt), ignore_errors=True)
                    self._index.pop(attempt, None)
            except Exception as exc:          # never take the session down
                print(f"[depth] {kind} failed: {exc}")
