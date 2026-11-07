"""Textures for the sim: procedural wood, lab backdrop, random distractor patterns.

All textures are fixed-size RGB arrays so domain_rand.py can swap one for
another at runtime by overwriting model.tex_data and re-uploading (no
recompile).  The sizes below are therefore part of the model contract.

Real textures, cut from recorded frames by textures_from_real.py, live in
textures/real/ (gitignored) and are preferred over procedural ones when
present: `real_textures(kind)` lists them.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REAL_DIR = HERE / "textures" / "real"

TABLE_TEX = (1024, 1024)     # (H, W) -- the table top, ~1.3 m x 1.05 m
WALL_TEX = (512, 1024)
FLOOR_TEX = (512, 512)


def _smooth_noise(rng, h, w, scale):
    """Value noise: random grid upsampled bilinearly (no extra deps)."""
    import cv2
    gh, gw = max(2, int(h / scale)), max(2, int(w / scale))
    g = rng.random((gh, gw)).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)


def wood(rng: np.random.Generator, shape=TABLE_TEX, strips: Optional[int] = None,
         base_rgb=None) -> np.ndarray:
    """Butcher-block wood: parallel glued strips of varying tone with grain.

    Matches the GIAVA table's look (light maple strips, ~4-6 cm wide, end
    joints staggered) closely enough for randomisation around it."""
    h, w = shape
    if base_rgb is None:
        base_rgb = np.array([0.80, 0.64, 0.45]) * rng.uniform(0.85, 1.12)
    base_rgb = np.clip(np.asarray(base_rgb, float), 0, 1)
    strips = strips or int(rng.integers(18, 30))
    img = np.zeros((h, w, 3), np.float32)
    edges = np.sort(rng.choice(np.arange(8, h - 8), strips - 1, replace=False))
    edges = np.concatenate([[0], edges, [h]])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for a, b in zip(edges[:-1], edges[1:]):
        ## each strip is several boards end to end
        cuts = np.sort(rng.choice(np.arange(16, w - 16), int(rng.integers(1, 4)), replace=False))
        cuts = np.concatenate([[0], cuts, [w]])
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            tone = rng.normal(1.0, 0.09)
            tint = base_rgb * tone * np.array([1.0, rng.normal(1, 0.03), rng.normal(1, 0.05)])
            img[a:b, c0:c1] = np.clip(tint, 0, 1)
    ## grain: stretched noise along x plus fine streaks
    g1 = _smooth_noise(rng, h, w // 8, 6)
    import cv2
    g1 = cv2.resize(g1, (w, h), interpolation=cv2.INTER_LINEAR)
    streak = np.sin(yy * rng.uniform(0.8, 1.6) + 6 * g1) * 0.5 + 0.5
    img *= (0.90 + 0.10 * streak)[..., None]
    img *= (0.94 + 0.06 * _smooth_noise(rng, h, w, 64))[..., None]
    ## glue lines
    for e in edges[1:-1]:
        img[max(e - 1, 0):e + 1] *= 0.86
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def lab_backdrop(rng: np.random.Generator, shape=WALL_TEX) -> np.ndarray:
    """Off-white shelving: bright panels, horizontal shelf lines, a few boxes."""
    h, w = shape
    base = rng.uniform(0.70, 0.92)
    img = np.full((h, w, 3), base, np.float32) * np.array([1.0, 1.0, rng.uniform(0.96, 1.04)])
    for y in np.linspace(h * 0.15, h * 0.9, int(rng.integers(3, 6))).astype(int):
        img[y:y + 6] *= 0.55
        img[y + 6:y + 18] *= 0.85
    for x in np.sort(rng.choice(np.arange(w), int(rng.integers(2, 6)), replace=False)):
        img[:, x:x + 10] *= 0.75
    for _ in range(int(rng.integers(3, 12))):
        bw, bh = int(rng.integers(30, 160)), int(rng.integers(20, 80))
        x0, y0 = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
        img[y0:y0 + bh, x0:x0 + bw] = rng.uniform(0.1, 0.9, 3)
    img *= (0.92 + 0.08 * _smooth_noise(rng, h, w, 40))[..., None]
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def random_pattern(rng: np.random.Generator, shape) -> np.ndarray:
    """Anything-goes texture for aggressive randomisation."""
    h, w = shape
    kind = rng.integers(0, 4)
    if kind == 0:          # flat colour
        img = np.ones((h, w, 3)) * rng.random(3)
    elif kind == 1:        # noise blobs
        img = np.stack([_smooth_noise(rng, h, w, rng.uniform(8, 80)) for _ in range(3)], -1)
    elif kind == 2:        # stripes
        yy, xx = np.mgrid[0:h, 0:w]
        ang = rng.uniform(0, np.pi)
        f = rng.uniform(0.01, 0.1)
        s = (np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * f * 2 * np.pi) > 0)[..., None]
        img = np.where(s, rng.random(3), rng.random(3))
    else:                  # checker
        n = int(rng.integers(4, 32))
        yy, xx = np.mgrid[0:h, 0:w]
        s = (((yy * n // h) + (xx * n // w)) % 2 == 0)[..., None]
        img = np.where(s, rng.random(3), rng.random(3))
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def real_textures(kind: str) -> List[Path]:
    """Real crops written by textures_from_real.py: kind in {table, backdrop}."""
    d = REAL_DIR / kind
    if not d.is_dir():
        return []
    prefix = {"table": "table_", "backdrop": "far_"}.get(kind, "")
    return sorted(p for p in d.glob(f"{prefix}*.png"))


def load_resized(path: Path, shape) -> np.ndarray:
    import cv2
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def write_png(path: Path, img: np.ndarray) -> Path:
    """Atomic: every GiavaSim build rewrites the scene textures and MuJoCo
    reads them straight back, so 16 parallel workers starting together used
    to read each other's half-written PNGs (2026-11-02: 4 of 16 generate.py
    workers died at start-up).  Encode to memory, write a private temp
    file, rename over the target: a reader sees the old file or the new
    one, never part of one."""
    import os
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"could not encode {path}")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(buf.tobytes())
    os.replace(tmp, path)
    return path
