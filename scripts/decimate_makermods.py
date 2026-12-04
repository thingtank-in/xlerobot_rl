"""Decimate the MakerMods XLeRobot base and head meshes into `robot/xlerobot/meshes/` (one-off, not a dependency).

    uv run --with trimesh --with fast-simplification --with networkx python scripts/decimate_makermods.py <MakerMods-XLeRobot/urdf/meshes>

Each mesh is split into its connected parts and every part is decimated by the same ratio with a floor of 150
triangles, so the small parts (wheels, brackets, the camera) survive while the big cart panels lose most of their
triangles. 18 MB of STL become about 4 MB.
"""

import sys
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh

TARGETS = {
    "makermods_base_dark": 14000,
    "makermods_base_grey": 20000,
    "makermods_base_light": 20000,
    "makermods_head_pan_dark": 3000,
    "makermods_head_pan_light": 3000,
    "makermods_head_tilt_dark": 2500,
    "makermods_head_tilt_grey": 3500,
    "makermods_head_tilt_light": 3500,
}
MIN_FACES = 150


def decimate(mesh: trimesh.Trimesh, target: int) -> trimesh.Trimesh:
    parts = mesh.split(only_watertight=False)
    ratio = target / len(mesh.faces)
    out = []
    for p in parts:
        want = max(MIN_FACES, int(len(p.faces) * ratio))
        if want >= len(p.faces):
            out.append(p)
            continue
        v, f = fast_simplification.simplify(p.vertices.astype(np.float32), p.faces.astype(np.int32), target_count=want)
        out.append(trimesh.Trimesh(v, f, process=False))
    return trimesh.util.concatenate(out)


def main(src: Path) -> None:
    dst = Path(__file__).resolve().parents[1] / "src/xlerobot_rl/robot/xlerobot/meshes"
    total = 0
    for name, target in TARGETS.items():
        mesh = trimesh.load(src / f"{name}.stl", force="mesh")
        out = decimate(mesh, target)
        path = dst / f"{name}.stl"
        out.export(path)
        total += path.stat().st_size
        print(f"{name:28s} {len(mesh.faces):7d} -> {len(out.faces):6d} tris, {path.stat().st_size / 1e6:.2f} MB,",
              f"bounds {out.bounds[0].round(3)} {out.bounds[1].round(3)}")
    print(f"total {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
