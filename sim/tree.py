"""Static collision meshes derived from the displayed dead tree."""
from pathlib import Path

import numpy as np
import trimesh

TREE_SCALE = 1.0
TREE_FILE = Path(__file__).resolve().parents[1] / "assets" / "models" / "dead_tree.glb"


def collision_meshes():
    tree = trimesh.load_scene(TREE_FILE).to_mesh()
    tree.apply_scale(TREE_SCALE)
    tree.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=6)

    # The GLB has an open ring at ground level. Add a cap for signed collision queries.
    edge_counts = np.bincount(tree.edges_unique_inverse)
    rim = tree.edges[edge_counts[tree.edges_unique_inverse] == 1]
    if len(rim) == 0 or np.abs(tree.vertices[rim, 1]).max() > 0.002:
        raise ValueError("Expected only a ground-level opening in the dead tree")
    center = tree.vertices[np.unique(rim)].mean(axis=0)
    cap = np.column_stack((rim[:, ::-1], np.full(len(rim), len(tree.vertices))))
    tree = trimesh.Trimesh(
        vertices=np.vstack((tree.vertices, center)),
        faces=np.vstack((tree.faces, cap)),
    )
    tree.fix_normals()
    if not tree.is_volume:
        raise ValueError("The dead tree collider must enclose a volume")

    # Exclude the trunk from the snag surface while retaining it as a collider.
    midpoints = tree.triangles_center
    branch_faces = (midpoints[:, 1] > 1.75) & (
        (np.abs(midpoints[:, 0]) > 0.46) | (midpoints[:, 1] > 2.65)
    )
    branches = tree.submesh([branch_faces], append=True)

    return tree, branches
