"""The ``mate`` operator (DESIGN 5.1): a part moved so its tagged face
meets an anchor's.
"""

import json

import numpy as np
import pytest

from moraine3d import ops
from moraine3d.app.cli import main
from moraine3d.core import mating
from moraine3d.core.mesh import Instances, Mesh
from moraine3d.errors import OpError
from moraine3d.ops import array as array_op
from moraine3d.ops import boolean as boolean_op
from moraine3d.ops import mate as mate_op
from support import flatten
from support.mate_assets import _asset, _duct_asset, _GUARDS, _MATE_NODE, _MATED
from support.parts import (
    _box,
    _duct,
    _frame_of,
    _holed_wall,
    _moved,
    _tag,
    _two_heights,
)


def test_mate_contract_moves_the_face_onto_the_anchor():
    """mate: the output's own face group lies on the anchor plane with
    centroid = anchor origin and normal = −anchor normal; geometry,
    groups, and material ride the rigid motion (the reference's contract)."""
    wall, duct = _holed_wall(), _duct()
    out = mate_op.evaluate([wall, duct], {"anchor": "port", "face": "dock"}, None)
    assert isinstance(out, Mesh)
    assert "dock" in out.face_groups
    f = _frame_of(out, "dock")
    a = _frame_of(wall, "port")
    assert np.allclose(f.origin, a.origin, atol=1e-6)
    assert np.allclose(f.normal, -a.normal, atol=1e-9)
    lo, hi = out.bounds()
    assert np.allclose(lo, [0.5, 1.4, 0.1], atol=1e-6)
    assert np.allclose(hi, [1.1, 2.2, 1.1], atol=1e-6)
    assert np.array_equal(out.faces, duct.faces)


def test_mate_rotates_attributes_and_keeps_identity():
    """A rigid motion: normals and TANGENT rotate as directions, UVs and
    material are untouched, face groups are kept (DESIGN 5.1)."""
    from dataclasses import replace

    from moraine3d.core.mesh import Material

    wall = _holed_wall()
    port_x = _tag(
        _moved(boolean_op.evaluate(
            [_moved(_box([4.0, 3.0, 0.2]), (0.0, 1.5, 0.0)),
             _moved(_box([0.5, 0.7, 0.6]), (0.8, 1.8, 0.0))],
            {"mode": "difference"}, None,
        ), rotate_deg=(0.0, 90.0, 0.0)),
        "port", {"normal_x": {"gt": 0.9}, "center_x": {"gt": 0.09}},
    )
    duct = _duct()
    n = len(duct.vertices)
    tangent = np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
    duct = replace(
        duct,
        normals=np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n, 1)),
        uv=np.zeros((n, 2), dtype=np.float32),
        attributes={"TANGENT": tangent},
        material=Material(name="duct_paint"),
        face_groups=dict(duct.face_groups),
    )
    out = mate_op.evaluate([port_x, duct], {"anchor": "port", "face": "dock"}, None)
    # -Z mouth now faces -X (opposing the +X anchor): normals rotated.
    assert np.allclose(out.normals, [-1.0, 0.0, 0.0], atol=1e-6)
    # TANGENT +X rotates with the part (Ry(+90) maps +X to -Z), w kept.
    assert np.allclose(out.attributes["TANGENT"][:, :3], [0.0, 0.0, -1.0], atol=1e-6)
    assert np.allclose(out.attributes["TANGENT"][:, 3], 1.0)
    assert np.array_equal(out.uv, duct.uv)
    assert out.material is duct.material
    assert set(out.face_groups) == {"dock"}
    assert wall is not out


def test_mate_instanced_part_moves_as_a_set():
    """An instanced part moves rigidly — transforms pre-multiplied,
    prototype untouched (instancing stays instancing); ``face_instance``
    picks the copy whose tagged face mates (DESIGN 5.1)."""
    wall = _holed_wall()
    row = array_op.evaluate(
        [_duct()], {"count": 3, "step_translate": [0.0, 0.0, 1.0]}, None
    )
    with pytest.raises(OpError) as exc:
        mate_op.evaluate([wall, row], {"anchor": "port", "face": "dock"}, None)
    assert exc.value.code == "missing_face_instance"
    assert "0..2" in exc.value.message
    out = mate_op.evaluate(
        [wall, row], {"anchor": "port", "face": "dock", "face_instance": 2}, None
    )
    assert isinstance(out, Instances)
    assert out.prototype is row.prototype
    # Copy 2's mouth (z = 1.5 in the row) lands on the port plane z = 0.1.
    f = mating.group_frame(
        mating.group_triangles(out.prototype, out.prototype.face_groups["dock"], out.transforms[2])
    )
    assert np.allclose(f.origin, [0.8, 1.8, 0.1], atol=1e-6)
    lo, _ = out.bounds()
    assert abs(float(lo[2]) - (0.1 - 2.0)) < 1e-6  # copies 0 and 1 sit behind the wall


def test_mate_rider_follows_the_leader():
    """A third input is the leader: the part receives the rigid motion that
    mates the leader's tagged face, for Mesh and Instances parts alike
    (DESIGN 5.1)."""
    wall, duct = _holed_wall(), _duct()
    flange = _moved(_box([0.8, 1.0, 0.04]), (0.0, 0.0, -0.48))
    out = mate_op.evaluate([wall, flange, duct], {"anchor": "port", "face": "dock"}, None)
    lo, hi = out.bounds()
    assert np.allclose(lo, [0.4, 1.3, 0.1], atol=1e-6)
    assert np.allclose(hi, [1.2, 2.3, 0.14], atol=1e-6)
    ring = array_op.evaluate([flange], {"count": 2, "step_translate": [0.0, 0.0, 0.5]}, None)
    outi = mate_op.evaluate([wall, ring, duct], {"anchor": "port", "face": "dock"}, None)
    assert isinstance(outi, Instances)
    lo, hi = outi.bounds()
    assert abs(float(lo[2]) - 0.1) < 1e-6 and abs(float(hi[2]) - 0.64) < 1e-6


def test_mate_instanced_anchor_and_roll():
    """``instance`` selects the anchor copy (world-space frame, required
    for an instanced base); ``roll_deg`` turns the part about the mated
    normal (DESIGN 5.1)."""
    walls = array_op.evaluate(
        [_holed_wall()], {"count": 2, "step_translate": [0.0, 0.0, -5.0]}, None
    )
    with pytest.raises(OpError) as exc:
        mate_op.evaluate([walls, _duct()], {"anchor": "port", "face": "dock"}, None)
    assert exc.value.code == "missing_instance"
    out = mate_op.evaluate(
        [walls, _duct()], {"anchor": "port", "face": "dock", "instance": 1}, None
    )
    lo, hi = out.bounds()
    assert abs(float(lo[2]) - (0.1 - 5.0)) < 1e-6
    rolled = mate_op.evaluate(
        [_holed_wall(), _duct()],
        {"anchor": "port", "face": "dock", "roll_deg": 90.0}, None,
    )
    lo, hi = rolled.bounds()
    # 0.6 x 0.8 section rolled a quarter turn about z: 0.8 wide, 0.6 tall.
    assert abs(float(hi[0] - lo[0]) - 0.8) < 1e-6
    assert abs(float(hi[1] - lo[1]) - 0.6) < 1e-6


@pytest.mark.parametrize(
    "inputs, params, code, needle",
    [
        (lambda: [_box([1, 1, 1]), _duct()], {"anchor": "port", "face": "dock"},
         "unknown_anchor", "carries no tags"),
        (lambda: [_holed_wall(), _duct()], {"anchor": "roof", "face": "dock"},
         "unknown_anchor", "port"),
        (lambda: [_holed_wall(), _duct()], {"anchor": "port", "face": "mouth"},
         "unknown_face", "dock"),
        (lambda: [_holed_wall(), _duct()], {"anchor": "port", "face": "dock", "instance": 0},
         "bad_param", "drop the copy index"),
        (lambda: [_holed_wall(), _duct()], {"anchor": "port", "face": "dock", "mode": "flush"},
         "bad_param", "coincident"),
        (lambda: [_holed_wall(), _duct()], {"anchor": "port", "face": "dock", "roll_deg": "x"},
         "bad_param", "finite"),
        (lambda: [_holed_wall(), _tag(_box([1, 1, 1]), "dock", {"normal_y": {"gt": -2}})],
         {"anchor": "port", "face": "dock"}, "face_degenerate", "one facing side"),
        (lambda: [_tag(_two_heights(), "port", {"normal_y": {"gt": 0.9}}), _duct()],
         {"anchor": "port", "face": "dock"}, "anchor_not_planar", "split the tag"),
    ],
)
def test_mate_errors_are_structured_and_name_a_fix(inputs, params, code, needle):
    """Every mate refusal is a structured code whose message names a
    terminating remedy — first-class batch scope, since a union-consumed
    joint has no assert behind it (DESIGN 5.1)."""
    with pytest.raises(OpError) as exc:
        mate_op.evaluate(inputs(), params, None)
    assert exc.value.code == code
    assert needle in exc.value.message


def test_mate_traits_and_arity():
    """mate declares its contract traits: arity 2-3, carried input 1 only,
    params frozen (ops registry contract)."""
    mod = ops.get("mate")
    assert mod.INPUT_ARITY == (2, 3)
    assert mod.CARRIED_INPUTS == (1,)
    assert mod.OP_IMPL_VERSION == 1
    with pytest.raises(OpError):
        ops.check_arity("mate", 1)
    with pytest.raises(OpError):
        ops.check_arity("mate", 4)


def test_docs_slice_mate(capsys):
    """`moraine docs mate` returns the mate section (docs CLI contract)."""
    assert main(["docs", "mate"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("### mate")
    assert "face_instance" in out and "roll_deg" in out
    assert "### place" not in out and "### Asset assertions" not in out


_BLANK_NODES = [
    {"id": "bs01", "op": "box", "params": {}},
    {"id": "bs02", "op": "transform", "inputs": ["bs01"], "params": {"translate": [0.0, 0.5, 0.0]}},
    {"id": "bs03", "op": "tag", "inputs": ["bs02"],
     "params": {"name": "top", "select": {"normal_y": {"gt": 0.9}}}},
    {"id": "pt01", "op": "box", "params": {"size": [0.4, 0.4, 0.4]}},
    {"id": "pt02", "op": "tag", "inputs": ["pt01"],
     "params": {"name": "bottom", "select": {"normal_y": {"lt": -0.9}}}},
    {"id": "pt03", "op": "mate", "inputs": ["bs03", "pt02"],
     "params": {"anchor": "top", "face": "bottom"}},
]


_SEATED = {"id": "seat", "kind": "mated", "mode": "contained",
           "faces": [["base", "top"], ["part", "bottom"]], "owner": "agent"}


def _validate_project(project, *flags) -> dict:
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["validate", str(project), *flags])
    assert rc == 0, buf.getvalue()
    return json.loads(buf.getvalue())


def test_mate_report_carries_the_centroid_fallback_and_the_stronger_mode(tmp_path, monkeypatch):
    """The mate op's own report (DESIGN 5.1): `validate` lists every root
    mate node under `mates` with the origin word per role — `centroid`
    is the silent fallback the paired mated shares and passes through,
    so the word is the only place it shows. A green `contained` entry
    whose origins also register carries `stronger: "coincident"` (DESIGN
    5.2) — the entry under-claims and nothing else reports it — and both
    survive the default report."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    project = tmp_path / "proj"
    project.mkdir()
    (project / "proj.mora").write_text(
        _asset(_BLANK_NODES, {"base": "bs03", "part": "pt03"}, [_SEATED]),
        encoding="utf-8",
    )
    flatten.write_project(project, project)
    report = _validate_project(project, "--full")
    assert report["mates"] == [
        {"node": "pt03", "anchor": "centroid", "face": "centroid", "site": "proj.star:6"}
    ]
    seat = next(e for e in report["asserts"] if e["assert"] == "seat")
    assert seat["ok"] is True and seat["mode"] == "contained"
    assert seat["stronger"] == "coincident"
    assert seat["detail"]["origin"] == ["centroid", "centroid"]

    slim = _validate_project(project)
    assert slim["stronger"] == {"entries": 1, "coincident": 1}
    assert slim["mates"] == report["mates"]
    assert "asserts" not in slim  # the green entry itself is still compressed

    # DESIGN 6: an export's `validation` is the gate's report, the rows
    # of its mates among it.
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        main(["export", str(project)])
    assert json.loads(buf.getvalue())["validation"]["mates"] == report["mates"]

    # The duct joint registers on openings: the words say so.
    duct = tmp_path / "duct"
    duct.mkdir()
    (duct / "duct.mora").write_text(
        _duct_asset(_MATE_NODE, [_MATED] + _GUARDS), encoding="utf-8"
    )
    flatten.write_project(duct, duct)
    [mate] = _validate_project(duct)["mates"]
    assert mate.pop("site").startswith("duct.star:")
    assert mate == {"node": "dt05", "anchor": "opening", "face": "opening"}
