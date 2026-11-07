"""Write printable STLs of the peg and the hole block, from the SAME numbers
the sim uses, so the real parts match the sim parts.

    python sim/tasks/export_stl.py                      # 2 mm clearance
    python sim/tasks/export_stl.py --clearance 0.001    # the hard version

Writes sim/outputs/stl/peg_<side>mm.stl and block_<clearance>mm.stl.  The
block is a floor plus four walls (touching, not overlapping); slicers merge
them.  Printers over- or under-size holes by a few tenths of a mm, so
measure the printed hole and peg with calipers and put the MEASURED
clearance back into PegInsertion(clearance=...) -- the sim should model the
part you have, not the part you drew.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _giava_paths  # noqa: E402,F401

from tasks.peg_insertion import PegInsertion  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "outputs" / "stl"


def main():
    import trimesh
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clearance", type=float, default=PegInsertion.clearance)
    args = ap.parse_args()
    t = PegInsertion(clearance=args.clearance)
    mm = 1000.0

    peg = trimesh.creation.box(extents=[t.peg_side * mm, t.peg_side * mm, t.peg_height * mm])
    peg.apply_translation([0, 0, t.peg_height * mm / 2])

    hw = (t.peg_side + t.clearance) / 2
    bw = t.block_side / 2
    wall = (bw - hw) / 2
    H = t.block_height
    floor_t = H - t.hole_depth
    zc = floor_t + t.hole_depth / 2
    parts = [((0, 0, floor_t / 2), (2 * bw, 2 * bw, floor_t)),
             ((hw + wall, 0, zc), (2 * wall, 2 * bw, t.hole_depth)),
             ((-hw - wall, 0, zc), (2 * wall, 2 * bw, t.hole_depth)),
             ((0, hw + wall, zc), (2 * hw, 2 * wall, t.hole_depth)),
             ((0, -hw - wall, zc), (2 * hw, 2 * wall, t.hole_depth))]
    meshes = []
    for c, e in parts:
        b = trimesh.creation.box(extents=np.array(e) * mm)
        b.apply_translation(np.array(c) * mm)
        meshes.append(b)
    block = trimesh.util.concatenate(meshes)

    OUT.mkdir(parents=True, exist_ok=True)
    p1 = OUT / f"peg_{t.peg_side * mm:.0f}mm.stl"
    p2 = OUT / f"block_{t.clearance * mm:.1f}mm_clearance.stl"
    peg.export(p1)
    block.export(p2)
    print(f"peg   {t.peg_side * mm:.1f} x {t.peg_side * mm:.1f} x {t.peg_height * mm:.1f} mm -> {p1}")
    print(f"block {t.block_side * mm:.0f} x {t.block_side * mm:.0f} x {H * mm:.0f} mm, hole "
          f"{2 * hw * mm:.1f} mm square x {t.hole_depth * mm:.0f} mm deep -> {p2}")


if __name__ == "__main__":
    main()
