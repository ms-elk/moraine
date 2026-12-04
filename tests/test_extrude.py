"""Golden-mesh tests for the ``extrude`` operator (DESIGN 5, 10)."""

import numpy as np
import pytest

from moraine3d.core.mesh import Mesh
from moraine3d.errors import OpError
from moraine3d.ops import box, extrude, grid, smooth_normals, sphere, unwrap
from support.engine import evaluate_records
from support.ir import _asset
from support.meshes import volume, watertight


def test_extrude_grid_to_slab():
    """``extrude``: the output is the offset front, the flipped back, and
    hard-edged side quads along every boundary edge, so a unit grid at
    distance 0.5 is a watertight slab of volume 0.5."""
    g = grid.evaluate([], {"size": [1.0, 1.0]}, None)
    m = extrude.evaluate([g], {"distance": 0.5}, None)
    # front 4 + back 4 + 4 boundary edges * 4 = 24 verts; 2+2+8 tris.
    assert len(m.vertices) == 24
    assert len(m.faces) == 12
    assert volume(m) == pytest.approx(0.5, rel=1e-6)
    assert watertight(m)


def test_extrude_vector_direction():
    """``extrude``: a fixed ``direction`` vector is normalized and scaled
    by ``distance``, so its own length never reaches the sweep."""
    g = grid.evaluate([], {"size": [2.0, 2.0]}, None)
    m = extrude.evaluate([g], {"distance": 1.0, "direction": [0.0, 2.0, 0.0]}, None)
    s = m.stats()
    assert s["bounds"]["max"][1] == pytest.approx(1.0)  # direction is normalized
    assert volume(m) == pytest.approx(4.0, rel=1e-6)


def test_extrude_rejects_zero_distance():
    """``extrude``: ``distance`` must be > 0; a sweep of no length is
    refused, not emitted as a degenerate solid."""
    g = grid.evaluate([], {}, None)
    with pytest.raises(OpError):
        extrude.evaluate([g], {"distance": 0}, None)


def test_extrude_opposing_direction_builds_outward():
    """A vector that opposes every face normal sweeps the flipped sheet
    (extrude semantics): the output is the intended outward solid, not
    an inside-out one that passes watertight and fails downstream."""
    g = grid.evaluate([], {"size": [1.0, 1.0]}, None)
    m = extrude.evaluate([g], {"distance": 0.5, "direction": [0.0, -1.0, 0.0]}, None)
    assert watertight(m)
    assert volume(m) == pytest.approx(0.5, rel=1e-6)  # positive => outward
    s = m.stats()
    assert s["bounds"]["min"][1] == pytest.approx(-0.5)  # below the sheet
    assert s["bounds"]["max"][1] == pytest.approx(0.0)


def test_extrude_tangent_direction_is_loud():
    """A vector tangent to any face is an actionable error (extrude
    semantics): the sweep would produce degenerate side slabs."""
    g = grid.evaluate([], {}, None)
    with pytest.raises(OpError) as e:
        extrude.evaluate([g], {"direction": [1.0, 0.0, 0.0]}, None)
    assert e.value.code == "bad_param"
    assert e.value.detail["param"] == "direction"


def test_extrude_mixed_orientation_direction_is_loud():
    """A vector opposing some faces while aligning with others is an
    actionable error (extrude semantics): the sweep would
    self-intersect."""
    # Two triangles sharing an edge, wound to face +Y and -Y.
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1]], dtype=np.float32
    )
    faces = np.array([[0, 2, 1], [1, 3, 2]], dtype=np.int32)
    with pytest.raises(OpError) as e:
        extrude.evaluate(
            [Mesh(vertices=verts, faces=faces)],
            {"direction": [0.0, 1.0, 0.0]},
            None,
        )
    assert e.value.code == "bad_param"


def test_extrude_flat_shaded_closed_input_is_loud():
    """A flat-shaded closed surface (duplicated vertices with divergent
    normals) is refused (extrude semantics): it would extrude into
    per-face slabs with open wedges, not a thickened shell."""
    b = box.evaluate([], {}, None)
    with pytest.raises(OpError) as e:
        extrude.evaluate([b], {"distance": 0.1}, None)
    assert e.value.code == "bad_input"
    assert "angle_max_deg" in e.value.message  # the terminating remedy


def test_extrude_refusal_remedy_terminates():
    """The refusal's named remedy works (extrude semantics: weld it
    smooth first with angle_max_deg above the hardest edge): the welded
    closed surface has no boundary edges and yields a two-shell solid."""
    b = box.evaluate([], {}, None)
    welded = smooth_normals.evaluate([b], {"angle_max_deg": 91.0}, None)
    m = extrude.evaluate([welded], {"distance": 0.05}, None)
    assert watertight(m)
    assert volume(m) > 0  # outer shell minus inner shell


def test_extrude_seam_split_closed_smooth_input_passes():
    """Seam-split closed surfaces whose duplicates carry agreeing
    normals (UV seams) are smooth-shaded, not flat-shaded, and extrude
    as their boundary edges imply (extrude semantics)."""
    s = sphere.evaluate([], {"segments": 16, "rings": 8}, None)
    seamed = unwrap.evaluate([s], {"mode": "box"}, None)
    m = extrude.evaluate([seamed], {"distance": 0.05}, None)
    assert len(m.faces) >= 2 * len(seamed.faces)  # front + back shells built


def test_extrude_negative_distance_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    sc = _asset(
        [
            {"id": "g1", "op": "grid", "params": {}},
            {"id": "e1", "op": "extrude", "inputs": ["g1"], "params": {"distance": -0.5}},
        ],
        {"o": "e1"},
    )
    with pytest.raises(OpError) as exc:
        evaluate_records(sc)
    assert exc.value.detail["param"] == "distance"
