"""What ``extent`` and ``count`` share (DESIGN 5.2)."""

import json

from moraine3d.core import asserts as vocab
from moraine3d.core import asset as asset_mod
from support.assert_assets import _dim, _dist_asset, _entry, _run_asserts


def test_dimension_asserts_image_unevaluatable(tmp_path, monkeypatch):
    """An image subject is unevaluatable for both dimension kinds and
    fails with the reason — never a silent pass (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 0.5, 0.0]}},
                {"id": "tx", "op": "noise_texture",
                 "params": {"seed": 1, "size": 16}},
            ],
            "outputs": {"a": "g1", "tex": "tx"},
            "asserts": [
                {"id": "e", "kind": "extent", "outputs": ["tex"], "measure": "size_x",
                 "value": 1.0, "owner": "agent"},
                {"id": "c", "kind": "count", "outputs": ["tex"], "value": 1,
                 "owner": "agent"},
            ],
        }
    )
    rep = _run_asserts(asset)
    for aid in ("e", "c"):
        e = _entry(rep, aid)
        assert e["ok"] is False and "image" in e["fix"] and "measured" not in e


def test_dimension_asserts_compact(tmp_path, monkeypatch):
    """The default report drops a green dimension entry and keeps a failing
    one with its `measured` (DESIGN 8.2 compression, 5.2 numbers first)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    from moraine3d.verify.validate import compact

    slim = compact(_dim([
        {"id": "top", "kind": "extent", "outputs": ["upper"], "measure": "max_y",
         "value": 2.5, "owner": "human"},
        {"id": "n", "kind": "count", "outputs": ["upper"], "value": 2, "owner": "agent"},
    ]))
    assert slim["asserts_total"] == 3 and slim["asserts_ok"] == 2
    (entry,) = slim["asserts"]
    assert entry["assert"] == "n" and entry["measured"] == 1


def test_dimension_asserts_serialize_and_leave_older_entries_intact():
    """`measure` follows the subject and `value` precedes the band in the
    canonical entry line (DESIGN 4.1 fixed key order), and an entry
    written before the dimension kinds serializes byte-identically — the
    key-order extension is not a schema change."""
    sc = asset_mod.loads(_dist_asset(2.0, [
        {"id": "seam", "kind": "embedded", "outputs": ["lower", "upper"],
         "owner": "human"},
        {"id": "top", "kind": "extent", "faces": ["upper", "cap", 0],
         "measure": "max_y", "value": 2.5, "tol": 0.01, "owner": "human"},
        {"id": "n", "kind": "count", "outputs": ["upper"], "min": 1, "max": 4,
         "owner": "agent"},
    ]))
    lines = asset_mod.dumps(sc).splitlines()
    assert '{"id": "seam", "kind": "embedded", "outputs": ["lower", "upper"], "owner": "human"},' in lines
    assert (
        '{"id": "top", "kind": "extent", "faces": ["upper", "cap", 0], "measure": "max_y", '
        '"value": 2.5, "tol": 0.01, "owner": "human"},'
    ) in lines
    assert '{"id": "n", "kind": "count", "outputs": ["upper"], "min": 1, "max": 4, "owner": "agent"}' in lines
    assert asset_mod.loads("\n".join(lines)).asserts == sc.asserts
    assert vocab.output_names(sc.asserts[1]) == {"upper"}
    assert vocab.output_names(sc.asserts[2]) == {"upper"}
