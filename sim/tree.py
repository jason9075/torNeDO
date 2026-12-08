"""Static collision geometry derived from the displayed dead tree."""
from pathlib import Path

import trimesh

TREE_SCALE = 1.0
TREE_FILE = Path(__file__).resolve().parents[1] / "assets" / "models" / "dead_tree.glb"


def collision_mesh():
    tree = trimesh.load_scene(TREE_FILE).to_mesh()
    tree.apply_scale(TREE_SCALE)
    tree.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=6)

    tree.fix_normals()
    if not tree.is_volume:
        raise ValueError("The dead tree collider must enclose a volume")

    return tree
