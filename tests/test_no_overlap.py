"""The built-in overlap guard (DESIGN 5.2): interpenetration judged on
penetration depth, across outputs and across the copies of one.
"""

import json

import numpy as np

from moraine3d.core import asset as asset_mod
from moraine3d.ops import array as array_op
from moraine3d.verify.validate import validate_outputs
from support.assert_assets import (
    _dist_asset,
    _flush_wall_asset,
    _guard,
    _row_asset,
    _row_asset_with,
    _run_asserts,
)
from support.engine import evaluate_records
from support.parts import _box, _moved


def test_guard_ignores_image_outputs(tmp_path, monkeypatch):
    """The overlap guard quantifies over parts: an image output is
    outside its domain and neither fails the entry nor counts a pair."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 0.5, 0.0]}},
                {"id": "b2", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g2", "op": "transform", "inputs": ["b2"],
                 "params": {"translate": [1.2, 0.5, 0.0]}},
                {"id": "tx", "op": "noise_texture",
                 "params": {"seed": 1, "size": 16}},
            ],
            "outputs": {"a": "g1", "b": "g2", "tex": "tx"},
        }
    )
    sc = asset_mod.loads(asset)
    recs = evaluate_records(sc)
    report = validate_outputs(
        {n: r.value() for n, r in recs.items()},
        checks_policy=sc.checks, asserts=sc.asserts,
    )
    entry = next(e for e in report["asserts"] if e.get("builtin"))
    assert entry["ok"] and entry["pairs"] == 1  # a-b only; the image is no part


def _assert_asset(dy: float) -> str:
    # The stacked-box geometry of `_dist_asset` with no authored asserts:
    # the built-in overlap guard covers the pair (single source for the
    # dy=1.5-is-flush contract).
    return _dist_asset(dy, [])


def test_overlap_guard_pass_and_fail(tmp_path, monkeypatch):
    """The built-in overlap guard (DESIGN 5.2): every validate checks all
    output pairs with no authored entry — touching passes, material
    interpenetration fails — and the entry carries ``builtin: true``
    plus the spec-assigned human owner."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    # Stacked exactly: touching, no overlap.
    report = _run_asserts(_assert_asset(1.5))
    assert report["ok"] is True
    entry = _guard(report)
    assert entry["assert"] == "no_overlap" and entry["builtin"] is True
    assert entry["owner"] == "human" and entry["ok"] and entry["pairs"] == 1

    # Sunk 0.2 into the lower box: overlap volume 1*1*0.2.
    report = _run_asserts(_assert_asset(1.3))
    assert report["ok"] is False
    entry = _guard(report)
    assert not entry["ok"]
    pair = entry["detail"]["failing_pairs"][0]
    assert pair[:2] == ["lower", "upper"] and abs(pair[2] - 0.2) < 1e-6
    assert "overlap" in entry["fix"] and "embedded" in entry["fix"]

    from moraine3d.verify.validate import compact

    slim = compact(report)
    assert slim["asserts_total"] == 1 and slim["asserts_ok"] == 0
    assert slim["asserts"][0]["assert"] == "no_overlap"


def test_overlap_guard_depth_passes_large_area_fp_slab(tmp_path, monkeypatch):
    """A large-area false positive (DESIGN §5.2): a sub-um slab over
    a large contact area carries a volume far above the old 1e-9 m^3 bar,
    but its penetration depth is below the depth criterion — it must pass.
    (2^-22 m: the smallest flush-contact slab float32 vertices can carry
    at this coordinate scale, ~2 ulps at y=1.5.)"""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_flush_wall_asset(2**-22))  # vol ~9.5e-7 m^3, depth ~2.4e-7 m
    assert _guard(report)["ok"] is True
    assert report["ok"] is True


def test_overlap_guard_depth_fails_real_interpenetration(tmp_path, monkeypatch):
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_flush_wall_asset(1e-3))  # a real 1 mm sink
    entry = _guard(report)
    assert entry["ok"] is False
    assert abs(entry["detail"]["failing_pairs"][0][3] - 1e-3) < 1e-4
    assert "deep" in entry["fix"]


def test_no_overlap_depth_default_is_float32_floor(tmp_path, monkeypatch):
    """The depth default is contact's float32 floor (DESIGN 5.2): a
    flush-contact fp slab a few ulps thick is micron-scale at
    tens-of-meters coordinates, so a sub-1e-5 depth must pass."""
    from moraine3d.core.asserts.common import DEPTH_BAR

    assert DEPTH_BAR == 1e-5
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_flush_wall_asset(4e-6))  # depth ~4e-6 m
    assert _guard(report)["ok"] is True


def _seated_plate_pair(i: int, dip: float):
    """Module box + a plate seated flush on its top face whose tab dips
    ``dip`` meters in: the intersection is the tab column plus, at some
    transforms, kernel-exact coplanar sheets along the seat plane."""
    import trimesh

    from moraine3d.verify.solids import to_manifold

    def M(tm):
        return to_manifold(tm.vertices, tm.faces)

    module = trimesh.creation.box(extents=(1.0, 0.8, 0.6))
    plate = trimesh.creation.box(extents=(0.6, 0.05, 0.4))
    plate.apply_translation([0, 0.4 + 0.025, 0])
    tab = trimesh.creation.box(extents=(0.05, 0.02, 0.05))
    tab.apply_translation([0.1, 0.4 - dip + 0.01, 0.05])
    joined = (M(plate) + M(tab)).to_mesh()
    attach = trimesh.Trimesh(
        vertices=np.asarray(joined.vert_properties)[:, :3],
        faces=np.asarray(joined.tri_verts),
        process=False,
    )
    xf = trimesh.transformations.rotation_matrix(np.deg2rad(10 * i), [0, 1, 0])
    xf[:3, 3] = [i * 1.213, i * 0.00071, i * 0.577]
    a = module.copy()
    a.apply_transform(xf)
    b = attach.copy()
    b.apply_transform(xf)
    return M(a), M(b)


def test_no_overlap_depth_ignores_coplanar_residue():
    """The depth criterion measures the load-bearing surface (DESIGN 5.2):
    kernel-exact coplanar residue leaves the denominator, so identical
    intersection volumes read identical depths regardless of transform.
    Transform 12 fuses a ~0.3 m^2 seat sheet into the intersection's
    triangulation (40x depth dilution under a plain 2V/A)."""
    from moraine3d.verify.depth import overlap_exceeds

    depths = []
    for i in (0, 10, 12):
        ma, mb = _seated_plate_pair(i, dip=0.005)
        vol, depth, bad = overlap_exceeds(ma ^ mb)
        assert bad, "a 5 mm tab sink is a real interpenetration"
        assert abs(vol - 0.05 * 0.005 * 0.05) < 1e-8
        depths.append(depth)
    assert max(depths) / min(depths) < 1.01
    assert abs(depths[0] - 0.00417) < 2e-4  # 2V/A of the 5 mm tab column


def test_no_overlap_pure_coplanar_residue_reads_flush():
    """An intersection that is nothing but coplanar residue is flush
    contact (DESIGN 5.2): a cutter seated in the pocket it cut passes,
    whatever zero-volume sheets the kernel returns for it."""
    import trimesh

    from moraine3d.verify.depth import overlap_exceeds
    from moraine3d.verify.solids import to_manifold

    def M(tm):
        return to_manifold(tm.vertices, tm.faces)

    base = trimesh.creation.box(extents=(0.3, 0.1, 0.3))
    cutter = trimesh.creation.box(extents=(0.05, 0.04, 0.05))
    xf = trimesh.transformations.rotation_matrix(np.deg2rad(84), [0, 1, 0])
    xf[:3, 3] = [3.756, 0.0384, 1.32]
    b = base.copy()
    b.apply_transform(xf)
    c = cutter.copy()
    c.apply_translation([0.0, 0.03, 0.0])
    c.apply_transform(xf)
    vol, depth, bad = overlap_exceeds(M(c) ^ (M(b) - M(c)))
    assert not bad and depth == 0.0


def test_no_overlap_residue_cannot_hide_a_defect():
    """Residue dilutes a plain 2V/A below the depth bar, so a bar-scale
    defect next to a flush seat would pass silently; with the residue out
    of the denominator it fails (DESIGN 5.2)."""
    from moraine3d.core.asserts.common import DEPTH_BAR
    from moraine3d.verify.depth import overlap_exceeds

    ma, mb = _seated_plate_pair(12, dip=5e-5)
    vol, depth, bad = overlap_exceeds(ma ^ mb)
    assert vol < 2e-7  # tab column only: the sheets add no volume
    assert 2.0 * vol / 0.3 < DEPTH_BAR, "diluted mean sat under the bar"
    assert bad and depth > DEPTH_BAR


def test_overlap_guard_instanced_union(tmp_path, monkeypatch):
    """For cross-output pairs an instanced output counts as the union of
    its copies (guard semantics): a probe dipped into one copy fails the
    pair."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 0.5, 0.0]}},
                {"id": "a1", "op": "array", "inputs": ["g1"],
                 "params": {"count": 3, "step_translate": [2.0, 0.0, 0.0]}},
                {"id": "b2", "op": "box", "params": {"size": [0.5, 0.5, 0.5]}},
                # Dips 0.25 into copy 2 of the row (x = 4, top at y = 1).
                {"id": "g2", "op": "transform", "inputs": ["b2"],
                 "params": {"translate": [4.0, 1.0, 0.0]}},
            ],
            "outputs": {"row": "a1", "probe": "g2"},
        }
    )
    report = _run_asserts(asset)
    entry = _guard(report)
    assert not entry["ok"]
    pair = entry["detail"]["failing_pairs"][0]
    # 0.5^3 / 2 in the top half of the third copy: 0.5*0.5*0.25.
    assert pair[:2] == ["probe", "row"] and abs(pair[2] - 0.0625) < 1e-6


def test_overlap_guard_checks_copy_pairs_by_default(tmp_path, monkeypatch):
    """The guard checks every copy pair of each instanced output with no
    opt-in (guard semantics): copy interpenetration the union view makes
    structurally invisible — an array step below the prototype width —
    fails loud, and a separated row passes with the checked count."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_row_asset(0.8))
    entry = _guard(report)
    assert entry["ok"] is False and report["ok"] is False
    assert entry["self_pairs"] == 3  # every copy pair counts as checked
    pairs = entry["detail"]["failing_pairs"]
    assert [p[:2] for p in pairs] == [["row[0]", "row[1]"], ["row[1]", "row[2]"]]
    assert abs(pairs[0][2] - 0.2) < 1e-6  # 0.2 m overlap of unit boxes
    assert "array step" in entry["fix"]
    assert "unchecked" not in entry

    report = _run_asserts(_row_asset(2.0))
    entry = _guard(report)
    assert entry["ok"] is True and report["ok"] is True
    assert entry["self_pairs"] == 3
    assert "unchecked" not in entry


def test_guard_self_pairs_disjoint_open_copies_pass(tmp_path, monkeypatch):
    """The copy-pass watertight policy mirrors cross pairs (guard
    semantics): a non-watertight prototype fails only when AABB overlap
    leaves copy pairs unresolved — disjoint copies pass without a
    solid."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "g1", "op": "grid", "params": {"size": [1.0, 1.0]}},
                {"id": "a1", "op": "array", "inputs": ["g1"],
                 "params": {"count": 3, "step_translate": [5.0, 0.0, 0.0]}},
            ],
            "outputs": {"row": "a1"},
        }
    )
    report = _run_asserts(asset)
    entry = _guard(report)
    assert entry["ok"] is True and entry["self_pairs"] == 3


def test_guard_watertight_reason_reported_once(tmp_path, monkeypatch):
    """The cross-pair and copy-pair passes report the not-watertight
    defect with one sentence, deduped (guard semantics): the same
    reason must not repeat inside one entry's fix."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "g1", "op": "grid", "params": {"size": [1.0, 1.0]}},
                {"id": "s1", "op": "transform", "inputs": ["g1"],
                 "params": {"rotate_deg": [20.0, 0.0, 0.0]}},  # a thick box
                {"id": "a1", "op": "array", "inputs": ["s1"],
                 "params": {"count": 3, "step_translate": [0.5, 0.0, 0.0]}},
                {"id": "b1", "op": "box", "params": {}},
                {"id": "t1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.5, 0.4, 0.0]}},
            ],
            "outputs": {"row": "a1", "cube": "t1"},
        }
    )
    report = _run_asserts(asset)
    entry = _guard(report)
    assert entry["ok"] is False
    assert entry["fix"].count("cannot be built as a solid") == 1


def test_guard_self_pairs_vacuous_on_mesh_outputs(tmp_path, monkeypatch):
    """The guard's copy pass over a scope with no instanced output is
    vacuous with self_pairs 0 (guard semantics)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_all_assert_asset(2.4))
    entry = _guard(report)
    assert entry["ok"] is True and entry["self_pairs"] == 0


def _all_assert_asset(x3: float) -> str:
    # Three unit boxes on the ground: a at x 0, b at x 1.2, c at x3
    # (2.4 clears everything; 1.7 sinks 0.5 into b). The guard covers
    # every pair.
    return json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 0.5, 0.0]}},
                {"id": "b2", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g2", "op": "transform", "inputs": ["b2"],
                 "params": {"translate": [1.2, 0.5, 0.0]}},
                {"id": "b3", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g3", "op": "transform", "inputs": ["b3"],
                 "params": {"translate": [x3, 0.5, 0.0]}},
            ],
            "outputs": {"a": "g1", "b": "g2", "c": "g3"},
        }
    )


def test_guard_copy_pair_fix_names_the_bounded_declaration(tmp_path, monkeypatch):
    """The declaration that opens a hole in the guard carries its own
    ceiling in the same entry (DESIGN 5.2): the guard's fix for failing
    copy pairs names `embedded` with `self` together with its `max`."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    guard = _guard(_run_asserts(_row_asset_with(0.8, [])))
    assert guard["ok"] is False and "row[0]" in guard["fix"]
    assert "'embedded' with 'self'" in guard["fix"] and "'max'" in guard["fix"]


def test_guard_thin_box_overlap_needs_no_solid(tmp_path, monkeypatch):
    """A pair whose box overlap is thinner than the depth bar is under
    the bar before any solid is built (guard semantics): a flush row of
    open sheets passes, its pairs counted, with no watertight demand."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "g1", "op": "grid", "params": {"size": [1.0, 1.0]}},
                {"id": "a1", "op": "array", "inputs": ["g1"],
                 "params": {"count": 3, "step_translate": [1.0, 0.0, 0.0]}},
            ],
            "outputs": {"row": "a1"},
        }
    )
    entry = _guard(_run_asserts(asset))
    assert entry["ok"] is True and entry["self_pairs"] == 3


def test_assert_all_outputs_pass_and_fail(tmp_path, monkeypatch):
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_all_assert_asset(2.4))
    entry = _guard(report)
    assert entry["outputs"] == "all" and entry["pairs"] == 3 and entry["ok"]
    assert report["ok"] is True

    report = _run_asserts(_all_assert_asset(1.7))
    entry = _guard(report)
    assert report["ok"] is False and not entry["ok"]
    (pair,) = entry["detail"]["failing_pairs"]
    assert pair[0] == "b" and pair[1] == "c" and abs(pair[2] - 0.5) < 1e-6
    assert "'b' and 'c' overlap" in entry["fix"]


def test_assert_all_open_surface(tmp_path, monkeypatch):
    """A non-watertight output fails the guard only when its bounds meet
    another output's thicker than the depth bar — a disjoint or
    thinner-than-the-bar box overlap is sound proof the pair is under
    the bar and needs no solid (guard semantics)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))

    def asset(gx: float, tilt: float) -> str:
        return json.dumps(
            {
                "build_version": "fixture",
                "nodes": [
                    {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                    {"id": "g1", "op": "transform", "inputs": ["b1"],
                     "params": {"translate": [0.0, 0.5, 0.0]}},
                    {"id": "sheet", "op": "grid", "params": {"size": [1.0, 1.0]}},
                    {"id": "gs", "op": "transform", "inputs": ["sheet"],
                     "params": {"translate": [gx, 0.0, 0.0],
                                "rotate_deg": [tilt, 0.0, 0.0]}},
                ],
                "outputs": {"solid": "g1", "open": "gs"},
            }
        )

    for gx, tilt, expect_ok in ((5.0, 20.0, True), (0.2, 20.0, False)):
        report = _run_asserts(asset(gx, tilt))
        entry = _guard(report)
        assert entry["ok"] is expect_ok, gx
        if not expect_ok:
            assert "watertight" in entry["fix"]
    # A flat sheet lying on the cube's bottom plane: the box overlap is
    # zero-thick, so the pair is cleared without a solid.
    assert _guard(_run_asserts(asset(0.2, 0.0)))["ok"] is True


def test_guard_copy_pair_fix_lists_a_bounded_number_of_pairs(tmp_path, monkeypatch):
    """The overlap guard names at most a few failing copy pairs in its
    fix sentence and carries all of them in detail (token economy)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    row = array_op.evaluate(
        [_moved(_box([1.0, 1.0, 1.0]), (0.0, 0.5, 0.0))],
        {"count": 14, "step_translate": [0.5, 0.0, 0.0]}, None,
    )
    rep = validate_outputs({"row": row})
    e = next(x for x in rep["asserts"] if x["assert"] == "no_overlap")
    assert e["ok"] is False and e["self_pairs"] == 91
    assert len(e["detail"]["failing_pairs"]) == 13
    assert "and 3 more (see detail)" in e["fix"]
    assert e["fix"].count("row[") == 20
    assert "increase the array step" in e["fix"]
