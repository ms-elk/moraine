"""Face predicates (DESIGN 5.1): what a predicate selects, how it is
validated, and how a pin resolves against the faces it points at.
"""

import numpy as np
import pytest

from moraine3d.core import predicates
from moraine3d.core.mesh import Mesh
from moraine3d.errors import MoraineError
from support.parts import _box, _tag


def test_predicate_selects_box_top():
    m = _box([1.0, 2.0, 3.0])
    mask = predicates.evaluate_predicate(m, {"normal_y": {"gt": 0.9}})
    assert mask.sum() == 2  # box top = 2 triangles
    tri = m.vertices[m.faces[mask]]
    assert np.allclose(tri[..., 1], 1.0)  # all corners at y = +sy/2


def test_predicate_fields_and_conjunction():
    m = _box([1.0, 1.0, 1.0])
    # +Y faces AND centered above 0.4: still the top.
    both = predicates.evaluate_predicate(
        m, {"normal_y": {"gt": 0.9}, "center_y": {"ge": 0.4}}
    )
    assert both.sum() == 2
    # Conjunction with an unsatisfiable bound is empty.
    none = predicates.evaluate_predicate(
        m, {"normal_y": {"gt": 0.9}, "center_y": {"lt": -0.4}}
    )
    assert none.sum() == 0
    # area: every unit-cube face triangle is 0.5 m^2.
    assert predicates.evaluate_predicate(m, {"area": {"eq": 0.5, "tol": 1e-9}}).all()


@pytest.mark.parametrize(
    "pred",
    [
        None,
        {},
        {"normal_w": {"gt": 0}},
        {"normal_y": 0.9},
        {"normal_y": {}},
        {"normal_y": {"gt": True}},
        {"normal_y": {"between": [0, 1]}},
        {"normal_y": {"tol": 0.1}},  # tol without eq
        {"normal_y": {"eq": 1.0, "tol": -1}},
    ],
)
def test_predicate_validation_rejects(pred):
    with pytest.raises(MoraineError) as exc:
        predicates.validate_predicate(pred)
    assert exc.value.code == "bad_predicate"


def test_cardinality_errors_are_structured():
    with pytest.raises(MoraineError) as exc:
        predicates.check_cardinality(0, "one_or_more", {"area": {"lt": 0}})
    assert exc.value.code == "empty_selection"
    with pytest.raises(MoraineError) as exc:
        predicates.check_cardinality(2, "exactly_one", {})
    assert exc.value.code == "ambiguous_selection"
    predicates.check_cardinality(0, "any", {})  # never raises


def test_resolve_pin_reads_groups_and_fields():
    """A pin resolves a pointed-at face into structural vocabulary: its
    tag-group membership plus the predicate-vocabulary face fields
    (DESIGN 7.2) — the gesture hands the agent the makings of a
    predicate, never just a bare index."""
    t = _tag(_box([1.0, 2.0, 3.0]))  # tags faces 4, 5 as "top"
    pin = predicates.resolve_pin(t, 4, None, subject="output 'part'")
    assert pin["groups"] == ["top"]
    assert pin["face"] == 4 and pin["instance"] is None
    assert pin["face_center"][1] == 1.0  # top plane of the 2 m box
    assert pin["face_normal"] == [0.0, 1.0, 0.0]
    assert pin["area"] == 1.5  # half of the 1 x 3 top rectangle
    # Plain mesh: world position is the local face center.
    assert pin["position"] == pin["face_center"]
    # An untagged face reports no groups, not an error.
    assert predicates.resolve_pin(t, 0, None, subject="s")["groups"] == []


def test_resolve_pin_instanced_uses_copy_frame():
    """On an instanced value the pin's face fields stay in the prototype's
    local frame while ``position`` is the face centroid placed in world
    space by the chosen copy's transform; the copy index is required,
    never guessed (DESIGN 7.2)."""
    from moraine3d.core.mesh import Instances
    from moraine3d.core.predicates import FaceGroupError

    xf = np.stack([np.eye(4), np.eye(4)])
    xf[1, :3, 3] = [10.0, 0.0, 0.0]
    inst = Instances(prototype=_box([1.0, 2.0, 3.0]), transforms=xf)
    pin = predicates.resolve_pin(inst, 4, 1, subject="output 'row'")
    assert pin["instance"] == 1
    assert pin["face_center"][1] == 1.0
    assert pin["position"][0] == pin["face_center"][0] + 10.0
    with pytest.raises(FaceGroupError) as exc:
        predicates.resolve_pin(inst, 4, None, subject="s")
    assert exc.value.code == "missing_instance"
    with pytest.raises(FaceGroupError) as exc:
        predicates.resolve_pin(inst, 4, 5, subject="s")
    assert exc.value.code == "bad_instance"
    with pytest.raises(FaceGroupError) as exc:
        predicates.resolve_pin(_box([1.0, 1.0, 1.0]), 0, 0, subject="s")
    assert exc.value.code == "bad_instance"  # plain mesh refuses a copy index


def test_predicate_pin_lists_matched_faces_capped(monkeypatch):
    """A predicate pin carries the matched face indices so display
    clients can highlight exactly the selected polygons, and omits the
    list past the display cap — marker only, never a truncated set
    passed off as complete (DESIGN 7.2)."""
    m = _box([1.0, 2.0, 3.0])
    pin = predicates.resolve_predicate_pin(
        m, {"normal_y": {"gt": 0.9}}, None, subject="s"
    )
    assert pin["faces"] == [4, 5]
    monkeypatch.setattr(predicates, "PIN_FACES_MAX", 1)
    pin = predicates.resolve_predicate_pin(
        m, {"normal_y": {"gt": 0.9}}, None, subject="s"
    )
    assert "faces" not in pin and pin["summary"]["matched"] == 2


def test_resolve_pin_barycentric_names_the_pointed_spot():
    """A click position yields ``bary`` — the click's barycentric
    coordinates in the face, clamped into the triangle, computed in the
    prototype's frame even when the click arrives in a copy's world
    space — so display clients re-derive the exact pointed spot on
    whatever shape the face currently has (DESIGN 7.2). Without a
    position there is no bary."""
    from moraine3d.core.mesh import Instances

    m = _box([1.0, 2.0, 3.0])
    tri = m.vertices[m.faces[4]].astype(float)
    pin = predicates.resolve_pin(
        m, 4, None, subject="s", position=[float(v) for v in tri[1]]
    )
    assert pin["bary"] == [0.0, 1.0, 0.0]
    # The reported position is the bary point on the file-state face —
    # a click cast against a preview shape cannot skew the record.
    assert pin["position"] == [round(float(v), 6) for v in tri[1]]
    # A hit a hair outside the face still names a point on it.
    outside = tri[0] + 2.0 * (tri[0] - (tri.sum(axis=0) / 3.0))
    bary = predicates.resolve_pin(
        m, 4, None, subject="s", position=[float(v) for v in outside]
    )["bary"]
    assert all(b >= 0.0 for b in bary) and abs(sum(bary) - 1.0) < 1e-6
    assert "bary" not in predicates.resolve_pin(m, 4, None, subject="s")
    xf = np.stack([np.eye(4), np.eye(4)])
    xf[1, :3, 3] = [10.0, 0.0, 0.0]
    inst = Instances(prototype=m, transforms=xf)
    world = [float(tri[2][0]) + 10.0, float(tri[2][1]), float(tri[2][2])]
    pin = predicates.resolve_pin(inst, 4, 1, subject="s", position=world)
    assert pin["bary"] == [0.0, 0.0, 1.0]


def test_resolve_pin_rejects_images_and_bad_faces():
    """Pins live on geometry: an image output and an out-of-range or
    non-integer face index are structured errors, never silent picks
    (DESIGN 7.2)."""
    from moraine3d.core.mesh import Image
    from moraine3d.core.predicates import FaceGroupError

    with pytest.raises(FaceGroupError) as exc:
        predicates.resolve_pin(
            Image(pixels=np.zeros((2, 2, 3), dtype=np.float32)), 0, None, subject="s"
        )
    assert exc.value.code == "image"
    m = _box([1.0, 1.0, 1.0])
    for face in (-1, len(m.faces), True, "4"):
        with pytest.raises(FaceGroupError) as exc:
            predicates.resolve_pin(m, face, None, subject="s")
        assert exc.value.code == "bad_face"


def test_degenerate_faces_never_match_normal_tests():
    """Degenerate faces get a zero normal and simply never match a
    normal test (predicates module contract): a zero normal must not
    satisfy le/lt/eq-0 comparators and silently join selections."""
    m = _box([1.0, 1.0, 1.0])
    nv = len(m.vertices)
    v = np.vstack(
        [m.vertices, [[0.0, 2.0, 0.0], [0.5, 2.0, 0.0], [1.0, 2.0, 0.0]]]
    ).astype(np.float32)
    f = np.vstack([m.faces, [[nv, nv + 1, nv + 2]]]).astype(np.int32)
    m2 = Mesh(vertices=v, faces=f)  # box + one zero-area sliver
    down = predicates.evaluate_predicate(m2, {"normal_y": {"le": 0.0}})
    assert not down[-1]  # the sliver joins no normal selection
    assert down.sum() == 10  # bottom 2 + sides 8, sliver excluded
    # Non-normal fields still see it: area 0 is a real value.
    assert predicates.evaluate_predicate(m2, {"area": {"eq": 0.0}})[-1]
