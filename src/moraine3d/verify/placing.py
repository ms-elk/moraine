"""An evaluated value as one placement puts it (DESIGN 4.1): the form
the checks and the assert kinds measure where a parent holds the
output. An output's own value stays its unplaced form.
"""

from __future__ import annotations

import numpy as np

from ..core.mesh import Image, Instances, Mesh, Value

IDENTITY = np.eye(4)

# The largest magnitude a float32 holds: an export stores a vertex's
# position and a copy's translation in one (DESIGN 9.1).
FLOAT32_MAX = float(np.finfo(np.float32).max)


def placed(value: Value, matrix: np.ndarray) -> Value:
    """``value`` moved by a placement's ``matrix``, positions in
    float64: the declared matrix applied to the stored vertices, with
    no second rounding. An instanced output keeps its prototype and
    composes each copy's transform, so instancing stays instancing. A
    mesh carries its positions, faces, and material alone, which is
    what a measure reads. An image has no position and is returned as
    it is."""
    if isinstance(value, Image):
        return value
    if isinstance(value, Instances):
        xf = np.asarray(value.transforms, dtype=np.float64)
        return Instances(prototype=value.prototype, transforms=matrix @ xf)
    v = value.vertices.astype(np.float64)
    return Mesh(
        vertices=v @ matrix[:3, :3].T + matrix[:3, 3],
        faces=value.faces, material=value.material,
    )


def placed_solid(solid, matrix: np.ndarray):
    """A manifold3d solid moved by a placement's ``matrix``."""
    return solid.transform(np.ascontiguousarray(matrix[:3, :4]))
