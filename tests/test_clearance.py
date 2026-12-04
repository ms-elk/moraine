"""The ``clearance`` assertion (DESIGN 5.2)."""

import json

import numpy as np
import pytest

from moraine3d.core import asset as asset_mod
from moraine3d.core.mesh import Instances, Mesh
from moraine3d.errors import AssetError
from moraine3d.verify.validate import validate_outputs
from support.assert_assets import _dist_asset, _entry, _guard, _run_asserts
from support.copy_rows import _row_asset
from support.parts import _box, _moved


def test_clearance_pass_fail_touch(tmp_path, monkeypatch):
    """clearance: minimum surface distance >= tol; touching or crossing
    surfaces are distance 0 and fail (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    entry = {"id": "g", "kind": "clearance", "outputs": ["lower", "upper"],
             "min": 0.05, "owner": "human"}
    e = _entry(_run_asserts(_dist_asset(1.6, [entry])), "g")
    # Green, and the gap is still reported: the broad phase only proved
    # ">= tol", so the exact search runs once here instead of in the
    # reader's raised-tolerance probe (DESIGN 5.2).
    assert e["ok"] is True and abs(e["distance"] - 0.1) < 1e-6

    e = _entry(_run_asserts(_dist_asset(1.52, [entry])), "g")
    assert e["ok"] is False
    assert abs(e["distance"] - 0.02) < 1e-4
    assert "0.02" in e["fix"] and "clearance min" in e["fix"]

    e = _entry(_run_asserts(_dist_asset(1.5, [entry])), "g")
    assert e["ok"] is False and e["distance"] == 0.0
    assert "touch or interpenetrate" in e["fix"]


def test_clearance_states_its_gap():
    """The gap is a design value with no default (DESIGN 5.2): an entry
    without `min` is refused with the key to write, `tol` is answered
    with what clearance takes, and `max` is an edge above `min`."""
    base = {"id": "g", "kind": "clearance", "outputs": ["lower", "upper"]}
    for extra, needle in (
        ({}, "needs 'min'"),
        ({"min": 0}, "finite number > 0"),
        ({"tol": 0.05}, "as 'min'"),
        ({"min": 0.05, "max": 0.05}, "above 'min'"),
    ):
        with pytest.raises(AssetError) as exc:
            asset_mod.loads(_dist_asset(1.6, [{**base, **extra}]))
        assert exc.value.code == "bad_assert" and needle in str(exc.value), extra


def test_clearance_blind_to_full_containment(tmp_path, monkeypatch):
    """A fully contained output is invisible to surface distance — the
    surface-to-surface gap is genuinely positive — so clearance passes and
    material separation stays the overlap guard's domain (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [2.0, 2.0, 2.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 1.0, 0.0]}},
                {"id": "b2", "op": "box", "params": {"size": [0.5, 0.5, 0.5]}},
                {"id": "g2", "op": "transform", "inputs": ["b2"],
                 "params": {"translate": [0.0, 1.0, 0.0]}},
            ],
            "outputs": {"shell": "g1", "core": "g2"},
            "checks": {"core": {"not_enclosed": False}},
            "asserts": [
                {"id": "gap", "kind": "clearance", "outputs": ["shell", "core"],
                 "min": 0.5, "owner": "agent"},
            ],
        }
    )
    report = _run_asserts(asset)
    assert _entry(report, "gap")["ok"] is True  # surface gap 0.75 >= 0.5
    assert _guard(report)["ok"] is False  # the guard sees the containment


def _spaced_row(step: float, entries: list[dict], count: int = 3) -> str:
    return json.dumps({
        "build_version": "fixture",
        "nodes": [
            {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
            {"id": "g1", "op": "transform", "inputs": ["b1"], "params": {"translate": [0.0, 0.5, 0.0]}},
            {"id": "a1", "op": "array", "inputs": ["g1"],
             "params": {"count": count, "step_translate": [step, 0.0, 0.0]}},
            {"id": "w1", "op": "box", "params": {"size": [0.2, 1.0, 1.0]}},
            {"id": "w2", "op": "transform", "inputs": ["w1"], "params": {"translate": [-2.0, 0.5, 0.0]}},
        ],
        "outputs": {"row": "a1", "wall": "w2"},
        "asserts": entries,
    })


def test_clearance_self_checks_copy_spacing(tmp_path, monkeypatch):
    """clearance against another output already holds for every copy; the
    copy-pair gap is what `self` adds: pairs closer than tol fail with
    name[i] labels, the count rides the entry, and without the opt-in the
    instanced output is named unchecked (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    plain = {"id": "gap", "kind": "clearance", "outputs": ["row", "wall"], "min": 0.05,
             "owner": "agent"}

    def gap_entry(report):
        return next(x for x in report["asserts"] if x["assert"] == "gap")

    e = gap_entry(_run_asserts(_spaced_row(1.02, [plain])))
    assert e["ok"] is True and e["unchecked"] == {"instanced_self_pairs": ["row"]}
    opt = dict(plain, self=True)

    e = gap_entry(_run_asserts(_spaced_row(1.02, [opt])))
    assert e["ok"] is False
    assert e["self_pairs"] == 3
    rows = e["detail"]["failing_pairs"]
    assert [r[:2] for r in rows] == [["row[0]", "row[1]"], ["row[1]", "row[2]"]]
    assert all(abs(r[2] - 0.02) < 1e-9 for r in rows)
    assert "increase the array step" in e["fix"]
    assert "unchecked" not in e
    assert e["self_min"][:2] == ["row[0]", "row[1]"] and abs(e["self_min"][2] - 0.02) < 1e-9
    e = gap_entry(_run_asserts(_spaced_row(1.1, [opt])))
    assert e["ok"] is True and e["self_pairs"] == 3 and "fix" not in e
    # The tightest copy gap rides a green entry too (DESIGN 5.2), found
    # by the doubling box search rather than measuring every pair.
    assert e["self_min"][:2] in (["row[0]", "row[1]"], ["row[1]", "row[2]"])  # equal gaps
    assert abs(e["self_min"][2] - 0.1) < 1e-9
    # Plain-mesh scope: vacuous.
    e = gap_entry(_run_asserts(_spaced_row(1.1, [dict(opt, outputs=["wall", "row"])])))
    assert e["self_pairs"] == 3


def test_clearance_self_min_is_the_true_closest_pair_on_a_green_entry(tmp_path, monkeypatch):
    """The closest copy pair a green `self` clearance names is the true
    closest approach (DESIGN 5.2), on a prototype whose clearance pass
    finds a farther triangle pair inside the copy boxes than the pair
    that sets the minimum: a large diagonal triangle and a small one
    inside its box but well off its surface, the second copy turned
    180 degrees about Y so the small triangles face each other 0.08 m
    apart while every pair the pass prices sits above 1 m."""
    from moraine3d.verify.distance import tri_pair_dist

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    verts = np.array([
        [0.0, 0.0, 0.0], [2.0, 0.0, 2.0], [0.0, 2.0, 0.0],
        [1.5, 1.0, 0.2], [1.6, 1.0, 0.2], [1.5, 1.1, 0.2],
    ], dtype=np.float32)
    proto = Mesh(vertices=verts, faces=np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32))
    xf = np.zeros((2, 4, 4))
    xf[0] = np.eye(4)
    xf[1] = np.diag([-1.0, 1.0, -1.0, 1.0])
    xf[1, :3, 3] = [3.28, 0.0, 0.4]
    row = Instances(prototype=proto, transforms=xf)
    wall = _moved(_box([0.2, 1.0, 1.0]), (-5.0, 0.5, 0.0))
    rep = validate_outputs({"row": row, "wall": wall}, asserts=[
        {"id": "gap", "kind": "clearance", "outputs": ["row", "wall"], "min": 0.05,
         "self": True, "owner": "agent"},
    ])
    e = next(x for x in rep["asserts"] if x["assert"] == "gap")
    assert e["ok"] is True and e["self_pairs"] == 1
    tris = verts.astype(np.float64)[proto.faces]
    world = [np.einsum("ij,mtj->mti", x[:3, :3], tris) + x[:3, 3] for x in xf]
    brute = tri_pair_dist(
        np.repeat(world[0], len(world[1]), axis=0), np.tile(world[1], (len(world[0]), 1, 1))
    ).min()
    assert abs(brute - 0.08) < 1e-6
    assert e["self_min"][:2] == ["row[0]", "row[1]"]
    assert abs(e["self_min"][2] - brute) < 1e-6


def test_clearance_self_fix_lists_a_bounded_number_of_pairs(tmp_path, monkeypatch):
    """A `self` clearance names at most a few failing copy pairs in its
    fix sentence and carries all of them in detail (token economy)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    opt = {"id": "gap", "kind": "clearance", "outputs": ["row", "wall"], "min": 0.05,
           "self": True, "owner": "agent"}
    rep = _run_asserts(_spaced_row(1.02, [opt], count=14))
    e = next(x for x in rep["asserts"] if x["assert"] == "gap")
    assert e["ok"] is False and e["self_pairs"] == 91
    assert len(e["detail"]["failing_pairs"]) == 13
    assert "and 3 more (see detail)" in e["fix"]
    assert e["fix"].count("row[") == 20
    assert "increase the array step" in e["fix"]


def _others_asset(entries: list[dict], *, extra: list[tuple[str, float]] = (), image: bool = False) -> str:
    """A unit drum at the origin with unit boxes a (gap 1.0) and b (gap
    1.5), plus caller-added boxes ``(name, x)`` and optionally an image
    output, for the one-vs-rest clearance form."""
    nodes = [
        {"id": "d", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
        {"id": "dt", "op": "transform", "inputs": ["d"], "params": {"translate": [0.0, 0.5, 0.0]}},
    ]
    outputs = {"drum": "dt"}
    for name, x in (("a", 2.0), ("b", -2.5), *extra):
        nodes.append({"id": f"{name}_b", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}})
        nodes.append({"id": f"{name}_t", "op": "transform", "inputs": [f"{name}_b"],
                      "params": {"translate": [x, 0.5, 0.0]}})
        outputs[name] = f"{name}_t"
    if image:
        nodes.append({"id": "tex", "op": "checker_texture", "params": {"tiles": 2, "size": [8, 8]}})
        outputs["tex"] = "tex"
    return json.dumps({"build_version": "fixture", "nodes": nodes, "outputs": outputs, "asserts": entries})


def test_clearance_others_covers_every_other_output(tmp_path, monkeypatch):
    """The one-vs-rest clearance (DESIGN 5.2): `"outputs": [a], "others":
    true` keeps `a` at least tol from every other geometry output the
    asset has at validate time — an output added later is covered
    automatically, images are not partners, and the entry reports the
    partner count, the nearest partner with its distance, and failing
    partners by name."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    entry = {"id": "clear", "kind": "clearance", "outputs": ["drum"], "others": True,
             "min": 0.5, "owner": "human"}

    def clear(report):
        return next(x for x in report["asserts"] if x["assert"] == "clear")

    e = clear(_run_asserts(_others_asset([entry], image=True)))
    assert e["ok"] is True and e["others"] is True and e["outputs"] == ["drum"]
    assert e["pairs"] == 2 and e["nearest"] == "a" and abs(e["distance"] - 1.0) < 1e-6
    # A part added later is a partner nobody had to write.
    report = _run_asserts(_others_asset([entry], extra=[("c", 1.3)]))
    e = clear(report)
    assert e["ok"] is False and report["ok"] is False
    assert e["pairs"] == 3 and e["nearest"] == "c" and abs(e["distance"] - 0.3) < 1e-6
    assert e["detail"]["failing_partners"] == [["c", e["distance"]]]
    assert "'drum' and 'c' come within 0.3 m" in e["fix"]
    assert "fix the geometry, not the 'min'" in e["fix"]  # human-owned: no weakening advice


def test_clearance_others_is_vacuous_alone_and_composes_with_self(tmp_path, monkeypatch):
    """With no other geometry output the one-vs-rest entry is vacuous and
    legal (pairs 0, no distance); `self` composes over the named output's
    copies alone (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.loads(_others_asset([
        {"id": "clear", "kind": "clearance", "outputs": ["drum"], "others": True,
         "min": 0.5, "owner": "agent"},
    ], image=True))
    for name in ("a", "b"):
        del asset["outputs"][name]
    e = next(x for x in _run_asserts(json.dumps(asset))["asserts"] if x["assert"] == "clear")
    assert e["ok"] is True and e["pairs"] == 0 and "distance" not in e and "nearest" not in e

    entry = {"id": "gap", "kind": "clearance", "outputs": ["row"], "others": True,
             "self": True, "min": 0.05, "owner": "agent"}
    e = next(x for x in _run_asserts(_spaced_row(1.02, [entry]))["asserts"] if x["assert"] == "gap")
    assert e["ok"] is False and e["pairs"] == 1 and e["nearest"] == "wall"
    assert e["self_pairs"] == 3 and [r[:2] for r in e["detail"]["failing_pairs"]] == [
        ["row[0]", "row[1]"], ["row[1]", "row[2]"]]
    assert "unchecked" not in e
    # The two failure lists keep their own keys and row shapes: copy pairs
    # `[a, b, distance]` under `failing_pairs`, partners `[other,
    # distance]` under `failing_partners` — never one overwriting the other.
    assert all(len(r) == 3 for r in e["detail"]["failing_pairs"])
    assert all(len(r) == 2 for r in e["detail"].get("failing_partners", []))
    assert ("failing_partners" in e["detail"]) == (e["distance"] < 0.05)


def test_clearance_others_parse_rules(tmp_path):
    """`others`: clearance only, JSON true, exactly one output named
    (asset.py gating); the two-output form stays as it was."""
    def load(entry):
        return asset_mod.loads(_row_asset([entry]))

    load({"id": "c", "kind": "clearance", "outputs": ["row"], "others": True, "owner": "agent", "min": 0.001})
    for entry, code, needle in [
        ({"id": "c", "kind": "contact", "outputs": ["row"], "others": True},
         "bad_assert", "only for clearance"),
        ({"id": "c", "kind": "clearance", "outputs": ["row", "probe"], "others": True, "min": 0.001},
         "bad_assert_outputs", "exactly one"),
        ({"id": "c", "kind": "clearance", "outputs": ["row"], "others": False, "min": 0.001},
         "bad_assert", "JSON true"),
        ({"id": "c", "kind": "clearance", "outputs": ["row"], "min": 0.001},
         "bad_assert_outputs", "nothing to measure it against"),
        ({"id": "c", "kind": "clearance", "outputs": ["ghost"], "others": True, "min": 0.001},
         "bad_assert_outputs", "unknown output"),
    ]:
        with pytest.raises(AssetError) as exc:
            load(dict(entry, owner="agent"))
        assert exc.value.code == code, entry
        assert needle in exc.value.message, entry
