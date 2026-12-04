"""Measures of a mesh the golden tests read."""

import trimesh


def volume(mesh) -> float:
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
    tm.merge_vertices()
    return float(tm.volume)


def watertight(mesh) -> bool:
    tm = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
    tm.merge_vertices()
    return bool(tm.is_watertight)
