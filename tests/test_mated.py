"""The ``mated`` assertion (DESIGN 5.2): two tagged faces checked as a
joint, coincident or contained.
"""

import json

import numpy as np
import pytest

from moraine3d.app.cli import main
from moraine3d.core import asserts as vocab
from moraine3d.core import asset as asset_mod
from moraine3d.core.mesh import FACE_GROUP_NAME_RE
from moraine3d.errors import AssetError
from support import flatten
from support.assert_assets import _run_asserts
from support.mate_assets import (
    _asset,
    _duct_asset,
    _GUARDS,
    _MATE_NODE,
    _MATED,
    _WALL_NODES,
)


def test_mated_passes_a_mated_joint_and_reports_the_numbers(tmp_path, monkeypatch):
    """mated reads evaluated world-space faces: a joint built by mate
    passes both stages and the entry carries angle/offset/distance even
    when green (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_duct_asset(_MATE_NODE, [_MATED] + _GUARDS))
    assert report["ok"] is True
    entry = next(e for e in report["asserts"] if e["assert"] == "duct_mated")
    assert entry["kind"] == "mated"
    assert entry["faces"] == [["wall", "port"], ["duct", "dock"]]
    assert entry["mode"] == "coincident"  # the default, echoed like owner
    assert entry["ok"] is True
    assert entry["detail"]["angle_deg"] < 1e-9
    assert entry["detail"]["distance"] < 1e-6
    assert "fix" not in entry


def test_mated_catches_the_slid_duct_that_contact_and_no_overlap_pass(tmp_path, monkeypatch):
    """The field repro (DESIGN 5.2): a duct slid 0.3 m across its port still
    touches (contact 0) and does not interpenetrate (no_overlap 0), but its
    mating origins are 0.3 m apart — mated fails at stage (b) with the
    offset, and the human-owned fix never steers toward the tol."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    slid = {"id": "dt05", "op": "transform", "inputs": ["dt04"],
            "params": {"translate": [1.1, 1.8, 0.6]}}
    report = _run_asserts(_duct_asset(slid, [_MATED] + _GUARDS))
    by_id = {e["assert"]: e for e in report["asserts"]}
    assert by_id["no_overlap"]["ok"] is True  # the built-in guard
    assert by_id["duct_meets_wall"]["ok"] is True
    m = by_id["duct_mated"]
    assert m["ok"] is False
    assert abs(m["detail"]["distance"] - 0.3) < 1e-5
    assert abs(m["detail"]["offset"][0] - 0.3) < 1e-5
    assert "0.3 m apart" in m["fix"]
    assert "fix the geometry, not the tol" in m["fix"]
    assert "raise" not in m["fix"]
    assert report["ok"] is False


def test_mated_tilt_fails_stage_a_and_agent_owner_may_weaken(tmp_path, monkeypatch):
    """Stage (a): normals not anti-parallel within angle_tol_deg fail with
    the measured angle; an agent-owned entry's fix may mention raising the
    tolerance (DESIGN 5.2 ownership)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    tilted = {"id": "dt05", "op": "transform", "inputs": ["dt04"],
              "params": {"translate": [0.8, 1.8, 0.6], "rotate_deg": [5.0, 0.0, 0.0]}}
    mated = dict(_MATED, owner="agent")
    report = _run_asserts(_duct_asset(tilted, [mated]))
    m = next(e for e in report["asserts"] if e["assert"] == "duct_mated")
    assert m["ok"] is False
    assert abs(m["detail"]["angle_deg"] - 5.0) < 1e-4
    assert "5 deg from anti-parallel" in m["fix"]
    assert "raise angle_tol_deg" in m["fix"]
    # A generous explicit tolerance accepts the tilt.
    loose = dict(mated, angle_tol_deg=10.0, tol=0.2)
    report = _run_asserts(_duct_asset(tilted, [loose]))
    assert next(e for e in report["asserts"]
                if e["assert"] == "duct_mated")["ok"] is True


def test_mated_unevaluatable_reasons(tmp_path, monkeypatch):
    """A face without a frame fails with the reason, never ok and never a
    crash: missing tag (lists available), instanced output without a copy
    index, out-of-range index, index on a plain mesh (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    row = {"id": "dt06", "op": "array", "inputs": ["dt05"],
           "params": {"count": 2, "step_translate": [0.0, 0.0, 2.0]}}
    asset = _asset(
        _WALL_NODES + [_MATE_NODE, row], {"wall": "wl04", "ducts": "dt06"},
        [
            {"id": "a", "kind": "mated", "faces": [["wall", "roof"], ["ducts", "dock", 0]], "owner": "agent"},
            {"id": "b", "kind": "mated", "faces": [["wall", "port"], ["ducts", "dock"]], "owner": "agent"},
            {"id": "c", "kind": "mated", "faces": [["wall", "port"], ["ducts", "dock", 5]], "owner": "agent"},
            {"id": "d", "kind": "mated", "faces": [["wall", "port", 0], ["ducts", "dock", 0]], "owner": "agent"},
            {"id": "e", "kind": "mated", "faces": [["wall", "port"], ["ducts", "dock", 0]], "owner": "agent"},
            {"id": "f", "kind": "mated", "faces": [["wall", "port"], ["ducts", "dock", 1]], "owner": "agent"},
        ],
    )
    by_id = {e["assert"]: e for e in _run_asserts(asset)["asserts"]}
    assert by_id["a"]["ok"] is False and "no face group 'roof'" in by_id["a"]["fix"]
    assert "port" in by_id["a"]["fix"]
    assert by_id["b"]["ok"] is False and "add the copy index" in by_id["b"]["fix"]
    assert by_id["c"]["ok"] is False and "out of range" in by_id["c"]["fix"]
    assert by_id["d"]["ok"] is False and "drop the copy index" in by_id["d"]["fix"]
    assert by_id["e"]["ok"] is True  # copy 0 is the mated duct
    assert by_id["f"]["ok"] is False and abs(by_id["f"]["detail"]["distance"] - 2.0) < 1e-5


_PLATE_NODES = [
    {"id": "bg01", "op": "box", "params": {"size": [2.5, 2.9, 0.12]}},
    {"id": "bg02", "op": "transform", "inputs": ["bg01"], "params": {"translate": [0.0, 1.45, 0.0]}},
    {"id": "bg03", "op": "tag", "inputs": ["bg02"],
     "params": {"name": "front", "select": {"normal_z": {"gt": 0.9}}}},
    {"id": "sm01", "op": "box", "params": {"size": [0.8, 0.8, 0.1]}},
    {"id": "sm02", "op": "transform", "inputs": ["sm01"], "params": {"translate": [0.4, 1.0, 0.11]}},
    {"id": "sm03", "op": "tag", "inputs": ["sm02"],
     "params": {"name": "back", "select": {"normal_z": {"lt": -0.9}}}},
]


_PLATE_OUTS = {"big": "bg03", "small": "sm03"}


def _contained(faces, **kw):
    kw.setdefault("owner", "agent")
    return {"id": "seated", "kind": "mated", "mode": "contained", "faces": faces, **kw}


def test_mated_contained_passes_the_offset_butt_joint_coincident_fails(tmp_path, monkeypatch):
    """The contained mode covers the joint coincidence cannot (DESIGN 5.2):
    a smaller part butted against a larger blank face, whose face
    centroids legitimately differ — coincident fails the correct geometry
    with the centroid offset, contained passes it."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    faces = [["big", "front"], ["small", "back"]]
    report = _run_asserts(_asset(
        _PLATE_NODES, _PLATE_OUTS,
        [_contained(faces),
         {"id": "co", "kind": "mated", "faces": faces, "owner": "agent"}],
    ))
    by_id = {e["assert"]: e for e in report["asserts"]}
    seated = by_id["seated"]
    assert seated["mode"] == "contained"  # the weaker registration is visible
    assert seated["ok"] is True
    assert seated["detail"]["plane_gap"] < 1e-6
    assert seated["detail"]["outside"] == 0.0
    assert seated["detail"]["crossings"] == 0
    co = by_id["co"]
    assert co["ok"] is False and co["detail"]["distance"] > 0.5


def test_mated_contained_fails_beyond_the_rim_and_on_a_plane_gap(tmp_path, monkeypatch):
    """Contained failures carry the measured numbers (DESIGN 5.2): a part
    overhanging the anchor fails with the rim excursion; a lifted part
    fails with the gap along the mating normal."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    faces = [["big", "front"], ["small", "back"]]
    over = [dict(n, params={"translate": [1.3, 1.0, 0.11]}) if n["id"] == "sm02" else n
            for n in _PLATE_NODES]
    report = _run_asserts(_asset(over, _PLATE_OUTS, [_contained(faces)]))
    entry = next(e for e in report["asserts"] if e["assert"] == "seated")
    assert entry["ok"] is False
    assert abs(entry["detail"]["outside"] - 0.45) < 1e-6
    assert "leaves the anchor contour" in entry["fix"]
    assert "raise angle_tol_deg" in entry["fix"]  # agent-owned may weaken
    lifted = [dict(n, params={"translate": [0.4, 1.0, 0.12]}) if n["id"] == "sm02" else n
              for n in _PLATE_NODES]
    report = _run_asserts(
        _asset(lifted, _PLATE_OUTS, [_contained(faces, owner="human")])
    )
    entry = next(e for e in report["asserts"] if e["assert"] == "seated")
    assert entry["ok"] is False
    assert abs(entry["detail"]["plane_gap"] - 0.01) < 1e-6
    assert "along the mating normal" in entry["fix"]
    assert "fix the geometry, not the tol" in entry["fix"]


def test_mated_contained_ignores_anchor_holes_and_order_carries_roles(tmp_path, monkeypatch):
    """Containment is against the anchor's outer extent — holes are
    ignored, so a blank plate may cover a bore — and faces[0] is the
    containing face: the reversed entry fails (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    nodes = _WALL_NODES + [
        {"id": "pl01", "op": "box", "params": {"size": [1.0, 1.2, 0.1]}},
        {"id": "pl02", "op": "transform", "inputs": ["pl01"], "params": {"translate": [0.8, 1.8, 0.15]}},
        {"id": "pl03", "op": "tag", "inputs": ["pl02"],
         "params": {"name": "back", "select": {"normal_z": {"lt": -0.9}}}},
    ]
    outs = {"wall": "wl04", "plate": "pl03"}
    report = _run_asserts(_asset(
        nodes, outs,
        [_contained([["wall", "port"], ["plate", "back"]]),
         dict(_contained([["plate", "back"], ["wall", "port"]]), id="reversed")],
    ))
    by_id = {e["assert"]: e for e in report["asserts"]}
    assert by_id["seated"]["ok"] is True
    assert by_id["reversed"]["ok"] is False
    assert by_id["reversed"]["detail"]["outside"] > 1.0


def test_mated_contained_crossing_catches_the_spanned_notch(tmp_path, monkeypatch):
    """A part region can leave a non-convex anchor between two interior
    vertices; the boundary-crossing test catches it where the vertex
    distances alone read 0 (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    nodes = [
        {"id": "wu01", "op": "box", "params": {"size": [4.0, 3.0, 0.2]}},
        {"id": "wu02", "op": "transform", "inputs": ["wu01"], "params": {"translate": [0.0, 1.5, 0.0]}},
        {"id": "nc01", "op": "box", "params": {"size": [1.0, 2.0, 0.6]}},
        {"id": "nc02", "op": "transform", "inputs": ["nc01"], "params": {"translate": [0.0, 2.5, 0.0]}},
        {"id": "wu03", "op": "boolean", "inputs": ["wu02", "nc02"], "params": {"mode": "difference"}},
        {"id": "wu04", "op": "tag", "inputs": ["wu03"],
         "params": {"name": "front", "select": {"normal_z": {"gt": 0.9}, "center_z": {"gt": 0.09}}}},
        {"id": "br01", "op": "box", "params": {"size": [3.0, 0.5, 0.1]}},
        {"id": "br02", "op": "transform", "inputs": ["br01"], "params": {"translate": [0.0, 2.0, 0.15]}},
        {"id": "br03", "op": "tag", "inputs": ["br02"],
         "params": {"name": "back", "select": {"normal_z": {"lt": -0.9}}}},
    ]
    report = _run_asserts(_asset(
        nodes, {"wall": "wu04", "bridge": "br03"},
        [_contained([["wall", "front"], ["bridge", "back"]])],
    ))
    entry = next(e for e in report["asserts"] if e["assert"] == "seated")
    assert entry["ok"] is False
    assert entry["detail"]["outside"] == 0.0  # every vertex is inside
    assert entry["detail"]["crossings"] == 2  # top and bottom edges span the notch
    assert "cross the anchor contour" in entry["fix"]


def test_mated_contained_rim_seat_within_tol_passes(tmp_path, monkeypatch):
    """The rim allowance holds for edges as it does for vertices
    (DESIGN 5.2: a part edge seated flush with the anchor's edge —
    collinear within `tol` — is containment, not a crossing): a part
    seated 1e-7 m below the anchor's bottom rim, inside the default
    tol but beyond collinear float noise, passes with zero crossings."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    nodes = [
        {"id": "an01", "op": "box", "params": {"size": [2.8167, 3.0, 0.12]}},
        {"id": "an02", "op": "transform", "inputs": ["an01"], "params": {"translate": [0.0, 1.5, 0.0]}},
        {"id": "an03", "op": "tag", "inputs": ["an02"],
         "params": {"name": "front", "select": {"normal_z": {"gt": 0.9}}}},
        {"id": "pt01", "op": "box", "params": {"size": [2.3, 2.7, 0.1]}},
        {"id": "pt02", "op": "transform", "inputs": ["pt01"], "params": {"translate": [0.0, 1.35 - 1e-7, 0.11]}},
        {"id": "pt03", "op": "tag", "inputs": ["pt02"],
         "params": {"name": "back", "select": {"normal_z": {"lt": -0.9}}}},
    ]
    report = _run_asserts(_asset(
        nodes, {"anchor": "an03", "part": "pt03"},
        [_contained([["anchor", "front"], ["part", "back"]])],
    ))
    entry = next(e for e in report["asserts"] if e["assert"] == "seated")
    assert entry["ok"] is True
    assert entry["detail"]["crossings"] == 0
    assert entry["detail"]["outside"] <= 1e-6


def test_mated_contained_flush_rim_is_contact_not_crossing():
    """A part boundary flush with the anchor contour rim is containment,
    not a crossing — grazing and collinear overlap are excluded from the
    strict-crossing count under arbitrary rigid placement, where the
    collinear orientation determinants are float noise (DESIGN 5.2)."""
    from moraine3d.core import mating

    def quad(x0, z0, x1, z1, flip=False):
        # CCW seen from +Y; flip for the mated face looking back at it.
        p00, p10 = [x0, 0.0, z0], [x1, 0.0, z0]
        p11, p01 = [x1, 0.0, z1], [x0, 0.0, z1]
        tris = np.array([[p00, p11, p10], [p00, p01, p11]], dtype=np.float64)
        return tris[:, ::-1, :] if flip else tris

    anchor = quad(0.0, 0.0, 2.0, 2.0)
    flush = quad(0.0, 0.0, 1.0, 1.0, flip=True)  # two edges on the rim
    rng = np.random.default_rng(12345)
    for _ in range(50):
        v = rng.normal(size=3)
        rot = mating._rotation_about(v / np.linalg.norm(v), rng.uniform(0, 360))
        t = rng.uniform(-5, 5, size=3)
        a, p = anchor @ rot.T + t, flush @ rot.T + t
        frame = mating.group_frame(a)
        outside, crossings = mating.contained_excursion(a, p, frame)
        assert crossings == 0
        assert outside <= 1e-4
    # The strict-crossing test must still catch a real excursion.
    over = quad(1.5, 0.5, 2.5, 1.5, flip=True)  # straddles the rim
    frame = mating.group_frame(anchor)
    outside, crossings = mating.contained_excursion(anchor, over, frame)
    assert crossings > 0 and outside > 0.4


def test_mated_parse_rejections_and_round_trip(tmp_path):
    """Parse-time shape of mated (core/asserts): faces required and well
    formed, outputs/self/every rejected, mated keys rejected elsewhere;
    entries round-trip through dumps in KEY_ORDER."""
    base = json.loads(_duct_asset(_MATE_NODE, [_MATED]))

    def with_assert(**kw):
        doc = json.loads(json.dumps(base))
        doc["asserts"] = [{"id": "x", "kind": "mated", **kw}]
        return json.dumps(doc)

    cases = [
        (with_assert(faces=[["wall", "port"], ["duct", "dock"]], outputs=["wall", "duct"]), "bad_assert"),
        (with_assert(faces=[["wall", "port"], ["duct", "dock"]], self=True), "bad_assert"),
        (with_assert(faces=[["wall", "port"], ["duct", "dock"]], every=["duct"]), "bad_assert"),
        (with_assert(), "bad_assert_faces"),
        (with_assert(faces=[["wall", "port"]]), "bad_assert_faces"),
        (with_assert(faces=[["wall", "port"], ["duct", "1bad"]]), "bad_assert_faces"),
        (with_assert(faces=[["wall", "port"], ["duct", "dock", -1]]), "bad_assert_faces"),
        (with_assert(faces=[["wall", "port"], ["duct", "dock", True]]), "bad_assert_faces"),
        (with_assert(faces=[["wall", "port"], ["ghost", "dock"]]), "bad_assert_faces"),
        (with_assert(faces=[["wall", "port"], ["wall", "port"]]), "bad_assert_faces"),
        (with_assert(faces=[["wall", "port"], ["duct", "dock"]], mode="equal"), "bad_assert"),
        (with_assert(faces=[["wall", "port"], ["duct", "dock"]], angle_tol_deg=-1), "bad_assert"),
        (with_assert(faces=[["wall", "port"], ["duct", "dock"]], tol=-1), "bad_assert"),
    ]
    for text, code in cases:
        with pytest.raises(AssetError) as exc:
            asset_mod.loads(text)
        assert exc.value.code == code, text
    # mated-only keys on other kinds.
    for key, val in (("faces", [["wall", "port"], ["duct", "dock"]]), ("mode", "coincident"),
                     ("angle_tol_deg", 1)):
        doc = json.loads(json.dumps(base))
        doc["asserts"] = [{"id": "x", "kind": "contact", "outputs": ["wall", "duct"], key: val}]
        with pytest.raises(AssetError) as exc:
            asset_mod.loads(json.dumps(doc))
        assert exc.value.code == "bad_assert"
    # Round trip keeps the entry and the key order.
    doc = json.loads(json.dumps(base))
    doc["asserts"] = [{"owner": "human", "angle_tol_deg": 0.5, "tol": 0.002, "mode": "coincident",
                       "faces": [["wall", "port"], ["duct", "dock", 0]], "kind": "mated", "id": "rt"}]
    sc = asset_mod.loads(json.dumps(doc))
    line = [ln for ln in asset_mod.dumps(sc).splitlines() if '"rt"' in ln][0]
    assert line.index('"kind"') < line.index('"faces"') < line.index('"mode"')
    assert line.index('"mode"') < line.index('"tol"') < line.index('"angle_tol_deg"') < line.index('"owner"')
    assert asset_mod.loads(asset_mod.dumps(sc)).asserts == sc.asserts
    assert vocab.output_names(sc.asserts[0]) == {"wall", "duct"}
    assert vocab.output_names({"kind": "contact", "outputs": ["a", "b"]}) == {"a", "b"}
    assert vocab.output_names({"kind": "no_overlap", "outputs": "all"}) == "all"
    assert vocab.common.FACE_TAG_RE.pattern == FACE_GROUP_NAME_RE.pattern
    assert vocab.mated.DEFAULT_TOL == 1e-5
    assert vocab.mated.DEFAULT_ANGLE_TOL_DEG == 0.01


def test_mated_in_a_sub_asset_gates_the_consumer(tmp_path, monkeypatch):
    """A mated entry authored inside a sub-asset gates the consuming root's
    validate like any sub-asset assert (DESIGN 4.6) — the evaluator
    resolves the faces' outputs, not an `outputs` key."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    project = tmp_path / "proj"
    (project / "subassets").mkdir(parents=True)
    (project / "subassets" / "joint.mora").write_text(
        _duct_asset(_MATE_NODE, [_MATED]), encoding="utf-8"
    )
    root = json.dumps({
        "build_version": "fixture",
        "nodes": [{"id": "r1", "op": "asset_ref",
                   "params": {"asset": "subassets/joint.mora", "output": "duct"}}],
        "outputs": {"duct": "r1"},
        "asset_checks": {"grounded": False},
    })
    (project / "proj.mora").write_text(root, encoding="utf-8")
    flatten.write_project(project, project)
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["validate", str(project), "--full"])
    report = json.loads(buf.getvalue())
    assert rc == 0
    # Green sub-asset entries fold to the per-identity row (DESIGN 4.6):
    # the guard and the mated entry both counted, both green.
    assert report["ref_assets"] == [
        {"asset": "subassets/joint.star", "asserts_total": 2, "asserts_ok": 2}
    ]
    assert not [e for e in report["asserts"] if e.get("asset")]


def test_mated_entry_echoes_the_origin_provenance(tmp_path, monkeypatch):
    """A mated entry's detail carries each face's frame provenance
    (DESIGN 5.2): `opening` when the origin is the single opening's
    centroid — the duct docks on the wall's port and its own mouth."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_duct_asset(_MATE_NODE, [_MATED] + _GUARDS))
    entry = next(e for e in report["asserts"] if e["assert"] == "duct_mated")
    assert entry["detail"]["origin"] == ["opening", "opening"]
    assert "stronger" not in entry  # coincident already is the stronger mode
