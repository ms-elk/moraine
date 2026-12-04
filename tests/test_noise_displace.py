"""Golden-mesh tests for the ``noise_displace`` operator (DESIGN 5, 10)."""

import numpy as np
import pytest

from moraine3d.core.mesh import Mesh
from moraine3d.errors import OpError
from moraine3d.ops import box, grid, noise_displace, smooth_normals
from support.meshes import watertight


def test_noise_displace_flat_shaded_input_is_loud():
    """A flat-shaded input (coincident duplicated vertices with
    divergent normals) is refused (noise_displace semantics): displacing
    the duplicates apart tears the surface at every hard edge."""
    b = box.evaluate([], {}, None)
    with pytest.raises(OpError) as e:
        noise_displace.evaluate([b], {"amplitude": 0.05}, None)
    assert e.value.code == "bad_input"
    assert "angle_max_deg" in e.value.message  # the terminating remedy


def test_noise_displace_refusal_remedy_terminates():
    """The refusal's named remedy works (noise_displace semantics: weld
    the shading first with angle_max_deg above the hardest edge): the
    fully welded solid displaces without tearing."""
    b = box.evaluate([], {}, None)
    welded = smooth_normals.evaluate([b], {"angle_max_deg": 91.0}, None)
    m = noise_displace.evaluate([welded], {"amplitude": 0.02, "seed": 5}, None)
    assert np.isfinite(m.vertices).all()
    assert watertight(m)  # welded topology cannot tear


def test_noise_displace_nan_normals_are_loud():
    """Non-finite normals on duplicated vertices count as divergent
    (noise_displace semantics: the guard fails loud, never passes on a
    NaN comparison and emits NaN geometry)."""
    b = box.evaluate([], {}, None)
    n = b.normals.copy()
    n[0] = np.nan
    poisoned = Mesh(vertices=b.vertices, faces=b.faces, normals=n)
    with pytest.raises(OpError) as e:
        noise_displace.evaluate([poisoned], {"amplitude": 0.05}, None)
    assert e.value.code == "bad_input"


def test_noise_displace_uv_seam_duplicates_pass():
    """Coincident duplicates whose normals agree (UV seams) displace
    identically and pass (noise_displace semantics): the field is a
    function of position, so agreement in normals keeps them welded."""
    verts = np.array(
        [
            [0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1],  # sheet A
            [1, 0, 0], [2, 0, 0], [1, 0, 1], [2, 0, 1],  # sheet B (seam copies)
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [1, 2, 3], [4, 6, 5], [5, 6, 7]], dtype=np.int32)
    normals = np.tile(np.array([[0, 1, 0]], dtype=np.float32), (8, 1))
    m = noise_displace.evaluate(
        [Mesh(vertices=verts, faces=faces, normals=normals)],
        {"amplitude": 0.1, "seed": 3},
        None,
    )
    assert np.array_equal(m.vertices[1], m.vertices[4])
    assert np.array_equal(m.vertices[3], m.vertices[6])


def test_noise_displace_bounded_and_deterministic():
    """``noise_displace``: displacement along the normal peaks at about
    +-amplitude, and the field is a function of position and ``seed``
    only, so equal params reproduce and another seed decorrelates
    (DESIGN 4.4)."""
    g = grid.evaluate([], {"size": [4.0, 4.0], "segments": [32, 32]}, None)
    params = {"amplitude": 0.1, "frequency": 1.0, "seed": 7}
    m1 = noise_displace.evaluate([g], params, None)
    m2 = noise_displace.evaluate([g], params, None)
    assert m1.result_hash() == m2.result_hash()
    y = m1.vertices[:, 1]
    assert np.all(np.abs(y) <= 0.1 + 1e-6)
    assert y.std() > 0.005  # actually displaced
    assert not np.array_equal(
        m1.vertices,
        noise_displace.evaluate([g], {**params, "seed": 8}, None).vertices,
    )


def test_noise_displace_adjacent_seeds_decorrelate():
    """The field decorrelates via ``seed`` (noise_displace semantics):
    with a stride-1 octave derivation, seed s octave o+1 and seed s+1
    octave o would sample the identical lattice field, leaving
    adjacent-seed surfaces mostly correlated."""
    g = grid.evaluate([], {"size": [4.0, 4.0], "segments": [32, 32]}, None)
    # frequency 4 -> a 16x16-cell field: enough independent lattice
    # samples that two decorrelated fields measure near-zero correlation,
    # while stride-1 sharing would measure ~0.75.
    params = {
        "amplitude": 0.1, "frequency": 4.0, "octaves": 4,
        "lacunarity": 1.0, "gain": 1.0,
    }
    d0 = noise_displace.evaluate([g], {**params, "seed": 0}, None).vertices[:, 1]
    d1 = noise_displace.evaluate([g], {**params, "seed": 1}, None).vertices[:, 1]
    corr = np.corrcoef(d0, d1)[0, 1]
    assert abs(corr) < 0.3


def test_noise_displace_lattice_overflow_is_loud():
    """Deterministic across runs and platforms (noise_displace
    semantics): params that would overflow the int64 lattice must fail
    actionably, not cast platform-dependently."""
    b = box.evaluate([], {}, None)
    with pytest.raises(OpError) as e:
        noise_displace.evaluate([b], {"octaves": 70}, None)
    assert e.value.code == "bad_param"
