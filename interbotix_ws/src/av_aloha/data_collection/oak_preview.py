"""On-screen OAK preview: the stereo feed on the monitor while the headset
operator teleoperates.

    python data_collection.py --preview [left|right|both]    off by default
    python oak_preview.py [left|right|both]                   camera only, no session

The window shows latest_frames["oak_*"], the 640x480 dataset view that lands
in the episode, with a badge saying whether it is being recorded.  That is
the one thing the frames themselves cannot tell the operator.

The viewer is a separate process.  Measured on this rig, cv2.imshow costs
3.3 ms per draw (the Qt repaint) on a 20 ms control loop that already
overruns, and Qt refuses to run outside the main thread.  So the loop pays
one memcpy into shared memory (~0.1 ms) and the viewer draws on its own core.
It is a plain subprocess running this file: `spawn` would re-import
data_collection.py, and `fork` of a process holding ROS, CUDA and depthai
threads deadlocks.  Keep the module-level imports to numpy and the stdlib,
since the child pays for every one of them again.

The standalone mode opens the OAK itself, so it cannot run alongside a
session: the device is claimed exclusively by whoever opens it first.
"""

import os
import sys
import time
import numpy as np

MODES = ("off", "left", "right", "both")
EYES = {"off": [], "left": ["oak_left"], "right": ["oak_right"],
        "both": ["oak_left", "oak_right"]}
WINDOW = "OAK -- data collection"
FRAME_H, FRAME_W = 480, 640     # the dataset view oak_worker publishes
FPS = 15                        # the OAK runs at 25 and the loop at 50

## Shared block: three int64s, then the RGB frame(s) side by side.
_SEQ, _RECORDING, _EPISODE = 0, 1, 2   # seqlock counter (odd mid-write), badge state
_IMG_OFFSET = 3 * 8


def resolve_mode(raw):
    """The --preview value or GIAVA_OAK_PREVIEW -> a name in MODES."""
    mode = str("off" if raw is None else raw).strip().lower()
    if mode not in MODES:
        raise SystemExit(f"--preview / GIAVA_OAK_PREVIEW must be one of "
                         f"{MODES}, got '{raw}'")
    os.environ["GIAVA_OAK_PREVIEW"] = mode   # so the run's config snapshot records it
    return mode


## ---------------------------------------------------------------------- ##
## The viewer: runs in the child process.
## ---------------------------------------------------------------------- ##

def _viewer(shm_name, width):
    import cv2
    from multiprocessing import shared_memory, resource_tracker

    shm = shared_memory.SharedMemory(name=shm_name)
    ## Attaching registers the block with this process's resource tracker too,
    ## which would unlink it when we exit.  The publisher owns it.  (bpo-38119)
    resource_tracker.unregister(shm._name, "shared_memory")
    hdr = np.ndarray((3,), np.int64, buffer=shm.buf)
    img = np.ndarray((FRAME_H, width, 3), np.uint8, buffer=shm.buf,
                     offset=_IMG_OFFSET)
    bgr = np.empty_like(img)    # cvtColor writes into it; nothing allocated per frame
    parent, last_seq = os.getppid(), -1
    try:
        ## getppid() changes if the session dies without its shutdown path
        ## (SIGKILL, OOM).  Not a silence timeout: startup pauses here are
        ## tens of seconds while the solver compiles.
        while os.getppid() == parent:
            seq = int(hdr[_SEQ])
            if seq == last_seq or seq & 1:      # no new frame, or writer mid-frame
                time.sleep(0.005)
                continue
            recording, episode = bool(hdr[_RECORDING]), int(hdr[_EPISODE])
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR, dst=bgr)
            if int(hdr[_SEQ]) != seq:
                continue                        # overwritten mid-copy; take the next
            if last_seq < 0:
                ## namedWindow first: on this Qt build a bare imshow can come
                ## up unmapped.
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW, width, FRAME_H)
            last_seq = seq
            _badge(cv2, bgr, recording, episode)
            cv2.imshow(WINDOW, bgr)
            ## pollKey is non-blocking, and the key is dropped on purpose: a
            ## keystroke that lands here must not be able to start or save an
            ## episode.
            cv2.pollKey()
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break   # closing the window stops the preview; the publisher sees us exit
            time.sleep(1 / FPS)
    except KeyboardInterrupt:
        pass
    finally:
        shm.close()


def _badge(cv2, canvas, recording, episode):
    """REC or not.  The frames look identical either way, and "I thought it
    was recording" is the one preview failure that costs a demonstration."""
    if recording:
        text = f"REC  ep {episode}" if episode >= 0 else "REC"
        colour = (0, 0, 255)                    # BGR red
        cv2.circle(canvas, (22, 24), 9, colour, -1)
    else:
        text, colour = "TELEOP - not recording", (0, 215, 255)   # amber
    ## Dark outline first: thin coloured text is unreadable on a bright table.
    for col, thick in ((0, 0, 0), 4), (colour, 2):
        cv2.putText(canvas, text, (38, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    col, thick, cv2.LINE_AA)


## ---------------------------------------------------------------------- ##
## The publisher: lives in the data-collection process.
## ---------------------------------------------------------------------- ##

class OakPreview:
    """Copies OAK frames into shared memory for the viewer process.

    Constructed even when off, so the loop can call publish() unconditionally.
    Any failure turns the preview off for the session instead of raising into
    the control loop."""

    def __init__(self, mode, active_cameras=()):
        self.eyes = EYES[mode]
        self.enabled = False
        self._proc = self._shm = None
        if not self.eyes:
            return
        if not set(self.eyes) <= set(active_cameras):
            print(f"[preview] --preview {mode} needs the OAK, which this --mode "
                  f"does not open; preview off")
            return
        import subprocess
        from multiprocessing import shared_memory

        width = FRAME_W * len(self.eyes)
        try:
            self._shm = shared_memory.SharedMemory(
                create=True, size=_IMG_OFFSET + FRAME_H * width * 3)
            self._hdr = np.ndarray((3,), np.int64, buffer=self._shm.buf)
            self._hdr[:] = (0, 0, -1)
            self._img = np.ndarray((FRAME_H, width, 3), np.uint8,
                                   buffer=self._shm.buf, offset=_IMG_OFFSET)
            ## QT_LOGGING_RULES silences Qt's "no fonts" warning, which this
            ## OpenCV build prints once per window into the operator's terminal.
            env = {"QT_LOGGING_RULES": "default.warning=false", **os.environ}
            self._proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--viewer",
                 self._shm.name, str(width)], env=env)
        except Exception as exc:
            print(f"[preview] could not start the viewer ({exc}); preview off")
            self.close()
            return
        self._next = 0.0
        self.enabled = True
        print(f"[preview] OAK preview ON ({mode}) -- close the window to stop it")

    def publish(self, frame_lock, latest_frames, recording=False, episode=None):
        """Copy the current frame(s) to the viewer if one is due.  Never raises.

        `recording` must be the recorder's real state (collecting_episode_now),
        so the badge says what is being written rather than what was pressed."""
        if not self.enabled or time.monotonic() < self._next:
            return
        self._next = time.monotonic() + 1 / FPS
        try:
            if self._proc.poll() is not None:   # window closed, or the viewer died
                self.close()
                return
            ## References only: the worker never writes into an array it has
            ## published, so the memcpy below can happen outside the lock.
            with frame_lock:
                views = [latest_frames.get(cam) for cam in self.eyes]
            if any(v is None for v in views):
                return                          # camera still starting
            self._hdr[_SEQ] += 1                # odd: writing
            for i, v in enumerate(views):
                self._img[:, i * FRAME_W:(i + 1) * FRAME_W] = v
            self._hdr[_RECORDING] = int(recording)
            self._hdr[_EPISODE] = -1 if episode is None else int(episode)
            self._hdr[_SEQ] += 1                # even: whole
        except Exception as exc:
            print(f"[preview] publish failed ({exc}); preview off")
            self.close()

    def close(self):
        """Stop the viewer and release the block.  Idempotent; also the atexit hook."""
        self.enabled = False
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.terminate()
            proc.wait()
        shm, self._shm = self._shm, None
        if shm is not None:
            self._hdr = self._img = None        # close() raises while views are alive
            shm.close()
            shm.unlink()


## ---------------------------------------------------------------------- ##
## Standalone: the OAK on the screen with nothing else running.
## ---------------------------------------------------------------------- ##

def run_standalone(mode="both"):
    """No ROS, no arms, no dataset.  Same setup_oak_stereo, oak_dataset_view
    and eye swap as a session, so the window shows exactly what an episode
    would contain.  Qt draws on the main thread here; there is no control
    loop to protect."""
    import cv2
    from camera_manager import setup_oak_stereo, oak_dataset_view, OAK_SWAP_EYES

    eyes = EYES[mode]
    if not eyes:
        return 0
    opened = setup_oak_stereo()
    if opened is None:
        print("[preview] no OAK device found")
        return 1
    pipeline, q_left, q_right = opened
    print(f"[preview] standalone OAK preview ({mode}) -- q or closing the "
          f"window quits")
    try:
        while True:
            left, right = q_left.get().getCvFrame(), q_right.get().getCvFrame()
            if OAK_SWAP_EYES["on"]:
                left, right = right, left
            frames = {"oak_left": left, "oak_right": right}
            canvas = np.ascontiguousarray(
                np.hstack([oak_dataset_view(frames[e]) for e in eyes]))
            cv2.imshow(WINDOW, canvas)
            if (cv2.waitKey(1) in (ord("q"), 27)
                    or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                break
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
    return 0


def _main(argv):
    if argv[1:2] == ["--viewer"]:   # internal: how OakPreview starts the child
        _viewer(argv[2], int(argv[3]))
        return 0
    if any(a in ("-h", "--help") for a in argv[1:]):
        print(__doc__)
        return 0
    return run_standalone(resolve_mode(argv[1] if len(argv) > 1 else "both"))


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
