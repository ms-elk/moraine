"""The ``extent`` assertion (DESIGN 5.2)."""

import numpy as np
import pytest

from moraine3d.core import asserts as vocab
from moraine3d.verify.validate import validate_outputs
from support.assert_assets import _dim, _entry
from support.parts import _box, _tag


def test_extent_value_pass_and_fail_report_measured(tmp_path, monkeypatch):
    """extent: one measure of the subject's world-space bounds must meet
    `value` within `tol`, and `measured` rides the entry pass or fail
    beside the requirement it echoes (DESIGN 5.2); the fix text follows
    the owner rule."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    rep = _dim([
        {"id": "top", "kind": "extent", "outputs": ["upper"], "measure": "max_y",
         "value": 2.5, "owner": "human"},
        {"id": "wide", "kind": "extent", "outputs": ["upper"], "measure": "size_x",
         "value": 1.2, "owner": "agent"},
        {"id": "deep", "kind": "extent", "outputs": ["lower"], "measure": "size_z",
         "value": 1.2, "owner": "human"},
    ])
    top = _entry(rep, "top")
    assert top["ok"] is True and top["measure"] == "max_y"
    assert top["value"] == 2.5 and top["tol"] == vocab.extent.DEFAULT_TOL
    assert top["measured"] == pytest.approx(2.5, abs=1e-6)
    wide = _entry(rep, "wide")
    assert wide["ok"] is False and wide["measured"] == pytest.approx(1.0, abs=1e-6)
    assert "size_x measures 1 m against value 1.2 m +/- 0.001 m (-0.2 m off)" in wide["fix"]
    assert "state the intended dimension" in wide["fix"]
    deep = _entry(rep, "deep")
    assert deep["ok"] is False and "not the number" in deep["fix"]
    assert "state the intended" not in deep["fix"]
    assert rep["ok"] is False


def test_extent_band_edges_inclusive_and_omitted_edge_visible(tmp_path, monkeypatch):
    """A `min`/`max` band needs one edge, both edges are inclusive, and
    the omitted edge is reported as null — declared-unbounded made
    visible, as embedded's `max: null` is (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    rep = _dim([
        {"id": "lo", "kind": "extent", "outputs": ["upper"], "measure": "min_y",
         "min": 1.5, "owner": "agent"},
        {"id": "hi", "kind": "extent", "outputs": ["upper"], "measure": "center_y",
         "max": 2.0, "owner": "agent"},
        {"id": "band", "kind": "extent", "outputs": ["lower"], "measure": "size_z",
         "min": 0.9, "max": 0.99, "owner": "human"},
    ])
    lo = _entry(rep, "lo")
    assert lo["ok"] is True and lo["min"] == 1.5 and lo["max"] is None
    hi = _entry(rep, "hi")
    assert hi["ok"] is True and hi["min"] is None and hi["max"] == 2.0
    assert hi["measured"] == pytest.approx(2.0, abs=1e-6)
    band = _entry(rep, "band")
    assert band["ok"] is False
    assert "outside the band [0.9, 0.99] m" in band["fix"] and "not the number" in band["fix"]


def test_extent_instanced_union_measures_actual_vertices():
    """The output form measures the union of the copies on actual
    transformed vertices, never on transformed box corners (DESIGN 5.2):
    a tilted curved prototype reads true where AABB-corner bounds dip."""
    from moraine3d.ops import array as array_op
    from moraine3d.ops import cylinder, transform

    proto = cylinder.evaluate([], {"radius": 0.5, "height": 2.0, "segments": 64}, None)
    lifted = transform.evaluate([proto], {"translate": [0.0, 1.0, 0.0]}, None)
    inst = array_op.evaluate([lifted], {"count": 2, "step_translate": [3.0, 0.0, 0.0]}, None)
    tilted = transform.evaluate([inst], {"rotate_deg": [8.0, 0.0, 8.0]}, None)
    v = np.c_[lifted.vertices.astype(np.float64), np.ones(len(lifted.vertices))]
    world = np.concatenate([v @ m.T for m in tilted.transforms])[:, :3]
    true_min = float(world[:, 1].min())
    span = float(world[:, 0].max() - world[:, 0].min())
    assert float(tilted.bounds()[0][1]) < true_min - 0.01  # the corner gap is real
    rep = validate_outputs({"t": tilted}, asserts=[
        {"id": "low", "kind": "extent", "outputs": ["t"], "measure": "min_y",
         "value": true_min, "tol": 1e-6, "owner": "agent"},
        {"id": "span", "kind": "extent", "outputs": ["t"], "measure": "size_x",
         "value": span, "tol": 1e-6, "owner": "agent"},
    ])
    assert _entry(rep, "low")["ok"] is True and _entry(rep, "span")["ok"] is True


def test_extent_face_set_form_and_refusals():
    """The face form reads one tagged face set on one copy (DESIGN 5.2):
    a copy index is required on an instanced output and refused on a
    plain mesh — a copy is never guessed, mated's rule — and an unknown
    tag fails naming the tags available; no `measured` on a refusal."""
    from moraine3d.ops import array as array_op
    from moraine3d.ops import transform

    top = _tag(_box([1.0, 1.0, 1.0]), "top")
    lid = _tag(transform.evaluate([top], {"translate": [0.0, 3.0, 0.0]}, None), "top")
    row = array_op.evaluate([top], {"count": 2, "step_translate": [2.0, 0.0, 0.0]}, None)
    rep = validate_outputs({"lid": lid, "row": row}, asserts=[
        {"id": "plain", "kind": "extent", "faces": ["lid", "top"], "measure": "min_y",
         "value": 3.5, "owner": "agent"},
        {"id": "copy1", "kind": "extent", "faces": ["row", "top", 1],
         "measure": "center_x", "value": 2.0, "owner": "agent"},
        {"id": "noidx", "kind": "extent", "faces": ["row", "top"], "measure": "size_x",
         "value": 1.0, "owner": "agent"},
        {"id": "notag", "kind": "extent", "faces": ["lid", "lip"], "measure": "size_x",
         "value": 1.0, "owner": "agent"},
        {"id": "badidx", "kind": "extent", "faces": ["lid", "top", 0],
         "measure": "size_x", "value": 1.0, "owner": "agent"},
    ])
    plain = _entry(rep, "plain")
    assert plain["ok"] is True and plain["faces"] == ["lid", "top"]
    assert plain["measured"] == pytest.approx(3.5, abs=1e-6)
    copy1 = _entry(rep, "copy1")
    assert copy1["ok"] is True and copy1["measured"] == pytest.approx(2.0, abs=1e-6)
    for aid, words in (
        ("noidx", "add the copy index"),
        ("notag", "available tags: ['top']"),
        ("badidx", "drop the copy index"),
    ):
        e = _entry(rep, aid)
        assert e["ok"] is False and words in e["fix"] and "measured" not in e


def test_extent_vocabulary_pinned():
    """extent's `value` allowance defaults to the 1 mm separation quantum
    — an author-owned design allowance, not a numerics floor — and its
    `measure` tokens are the predicate-field spelling read along an axis:
    size/min/max/center × x/y/z (DESIGN 5.2)."""
    assert vocab.extent.DEFAULT_TOL == 1e-3
    assert {"extent", "count"} <= vocab.AUTHORABLE_KINDS
    assert list(vocab.extent.MEASURES) == [
        f"{what}_{axis}"
        for what in ("size", "min", "max", "center")
        for axis in "xyz"
    ]
    order = vocab.KEY_ORDER
    assert order.index("measure") == order.index("faces") + 1
    assert order.index("value") == order.index("min") - 1
