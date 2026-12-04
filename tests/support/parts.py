"""Small parts built by calling operators directly."""

import numpy as np

from moraine3d.core import mating
from moraine3d.core.mesh import Mesh
from moraine3d.ops import box, grid, noise_displace, transform
from moraine3d.ops import boolean as boolean_op
from moraine3d.ops import tag as tag_op
from moraine3d.ops import transform as transform_op


def _box(size):
    return box.evaluate([], {"size": size}, None)


def _tag(mesh, name="top", select=None, **params):
    select = select if select is not None else {"normal_y": {"gt": 0.9}}
    return tag_op.evaluate([mesh], {"name": name, "select": select, **params}, None)


def _moved(mesh, translate=(0.0, 0.0, 0.0), rotate_deg=(0.0, 0.0, 0.0)):
    return transform_op.evaluate(
        [mesh], {"translate": list(translate), "rotate_deg": list(rotate_deg)}, None
    )


def _holed_wall():
    """A +Z-facing wall face with an off-center port: y 0..3, x -2..2,
    hole 0.5 x 0.7 centered at (0.8, 1.8), front face at z = 0.1."""
    wall = _moved(_box([4.0, 3.0, 0.2]), (0.0, 1.5, 0.0))
    port = _moved(_box([0.5, 0.7, 0.6]), (0.8, 1.8, 0.0))
    cut = boolean_op.evaluate([wall, port], {"mode": "difference"}, None)
    return _tag(cut, "port", {"normal_z": {"gt": 0.9}, "center_z": {"gt": 0.09}})


def _duct():
    """A rectangular tube along z (outer 0.6 x 0.8, bore 0.5 x 0.7, length
    1) whose -Z mouth ring is tagged ``dock``."""
    tube = boolean_op.evaluate(
        [_box([0.6, 0.8, 1.0]), _box([0.5, 0.7, 1.4])], {"mode": "difference"}, None
    )
    return _tag(tube, "dock", {"normal_z": {"lt": -0.9}, "center_z": {"lt": -0.49}})


def _frame_of(mesh, name):
    return mating.group_frame(mating.group_triangles(mesh, mesh.face_groups[name]))


def _two_heights():
    """Two unit boxes side by side, the second raised 0.5 m: their tops are
    coplanar patches at different heights."""
    lo = _box([1.0, 1.0, 1.0])
    hi = _moved(_box([1.0, 1.0, 1.0]), (2.0, 0.5, 0.0))
    return Mesh(
        vertices=np.concatenate([lo.vertices, hi.vertices]),
        faces=np.concatenate([lo.faces, hi.faces + len(lo.vertices)]),
    )


def _unwrap_subject(name: str):
    """A box off the origin, whose six faces take the six projections,
    and a displaced grid, whose faces change projection across shared
    vertices."""
    if name == "crate":
        b = box.evaluate([], {"size": [1.0, 2.0, 3.0]}, None)
        return transform.evaluate([b], {"translate": [0.25, 0.5, -0.75]}, None)
    g = grid.evaluate([], {"size": [2.0, 2.0], "segments": [8, 8]}, None)
    return noise_displace.evaluate([g], {"amplitude": 1.0, "frequency": 1.0, "seed": 7}, None)
