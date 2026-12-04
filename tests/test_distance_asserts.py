"""What ``contact`` and ``clearance`` share (DESIGN 5.2): the surface
distance both read.
"""

import json

import numpy as np
import pytest

from moraine3d.core import asset as asset_mod
from moraine3d.errors import AssetError
from support.assert_assets import _dist_asset, _entry, _run_asserts
from support.copy_rows import _row_asset


def test_distance_pierce_clamps_to_zero(tmp_path, monkeypatch):
    """Crossing surfaces count as distance 0 (DESIGN §5.2): a rod through
    a large face keeps every vertex-face and edge-edge feature distance
    large while the true surface distance is 0 — the transversal-pierce
    clamp must make clearance fail and contact pass."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "p1", "op": "box", "params": {"size": [4.0, 0.02, 4.0]}},
                {"id": "pl", "op": "transform", "inputs": ["p1"],
                 "params": {"translate": [0.0, 1.0, 0.0]}},
                {"id": "r1", "op": "box", "params": {"size": [0.02, 3.0, 0.02]}},
                {"id": "rd", "op": "transform", "inputs": ["r1"],
                 "params": {"translate": [0.0, 1.5, 0.0]}},
            ],
            "outputs": {"plate": "pl", "rod": "rd"},
            "asserts": [
                {"id": "gap", "kind": "clearance", "outputs": ["plate", "rod"],
                 "min": 0.05, "owner": "human"},
                {"id": "tch", "kind": "contact", "outputs": ["plate", "rod"],
                 "owner": "agent"},
            ],
        }
    )
    by_id = {e["assert"]: e for e in _run_asserts(asset)["asserts"]}
    assert by_id["gap"]["ok"] is False
    assert by_id["gap"]["distance"] == 0.0
    assert by_id["tch"]["ok"] is True


def test_distance_edge_edge_interior_closest(tmp_path, monkeypatch):
    """Two 45-degree ridges crossing in plan: the minimum is attained
    strictly between edge interiors (no vertex-face pair comes as close),
    pinning the edge-edge narrow-phase term."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    s2 = float(np.sqrt(2.0))
    gap = 0.25
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"rotate_deg": [45.0, 0.0, 0.0],
                            "translate": [0.0, s2 / 2, 0.0]}},
                {"id": "b2", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g2", "op": "transform", "inputs": ["b2"],
                 "params": {"rotate_deg": [0.0, 0.0, 45.0],
                            "translate": [0.0, s2 + gap + s2 / 2, 0.0]}},
            ],
            "outputs": {"ridge_x": "g1", "ridge_z": "g2"},
            "asserts": [
                {"id": "tch", "kind": "contact",
                 "outputs": ["ridge_x", "ridge_z"], "owner": "agent"},
                {"id": "gap", "kind": "clearance",
                 "outputs": ["ridge_x", "ridge_z"], "min": 0.2,
                 "owner": "agent"},
            ],
        }
    )
    by_id = {e["assert"]: e for e in _run_asserts(asset)["asserts"]}
    assert by_id["gap"]["ok"] is True
    assert by_id["tch"]["ok"] is False
    assert abs(by_id["tch"]["distance"] - gap) < 1e-3


def test_distance_kinds_work_on_open_surfaces(tmp_path, monkeypatch):
    """Distance kinds read raw world-space triangles — watertightness is
    not required (DESIGN 5.2), unlike no_overlap's solids."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 0.5, 0.0]}},
                {"id": "sheet", "op": "grid", "params": {"size": [1.0, 1.0]}},
                {"id": "gs", "op": "transform", "inputs": ["sheet"],
                 "params": {"translate": [0.0, 1.0, 0.0]}},
            ],
            "outputs": {"solid": "g1", "open": "gs"},
            "asserts": [
                {"id": "tch", "kind": "contact", "outputs": ["solid", "open"],
                 "owner": "agent"},
                {"id": "gap", "kind": "clearance", "outputs": ["solid", "open"],
                 "owner": "agent", "min": 0.001},
            ],
        }
    )
    by_id = {e["assert"]: e for e in _run_asserts(asset)["asserts"]}
    assert by_id["tch"]["ok"] is True
    assert by_id["gap"]["ok"] is False  # they touch


def test_distance_assert_image_unevaluatable(tmp_path, monkeypatch):
    """An unevaluatable assertion fails with the reason (DESIGN 5.2): a
    distance assert naming an image output cannot report ok."""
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
                {"id": "t", "kind": "contact", "outputs": ["a", "tex"],
                 "owner": "agent"}
            ],
        }
    )
    e = _entry(_run_asserts(asset), "t")
    assert e["ok"] is False and "image" in e["fix"]


def test_distance_instanced_nearest_copy_not_first(tmp_path, monkeypatch):
    """An instanced output is measured as placed, all copies included: the
    per-copy culling must keep the copy realizing the minimum even when it
    is neither the first nor the nearest-by-prototype copy."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))

    def asset(probe_y: float) -> str:
        return json.dumps(
            {
                "build_version": "fixture",
                "nodes": [
                    {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                    {"id": "g1", "op": "transform", "inputs": ["b1"],
                     "params": {"translate": [0.0, 0.5, 0.0]}},
                    {"id": "a1", "op": "array", "inputs": ["g1"],
                     "params": {"count": 3, "step_translate": [2.0, 0.0, 0.0]}},
                    {"id": "b2", "op": "box", "params": {"size": [0.5, 0.5, 0.5]}},
                    {"id": "g2", "op": "transform", "inputs": ["b2"],
                     "params": {"translate": [4.0, probe_y, 0.0]}},
                ],
                "outputs": {"row": "a1", "probe": "g2"},
                    "asserts": [
                    {"id": "t", "kind": "contact", "outputs": ["row", "probe"],
                     "owner": "agent"}
                ],
            }
        )

    # Probe resting on copy 3 (x = 4, top at y = 1): touching.
    assert _entry(_run_asserts(asset(1.25)), "t")["ok"] is True
    # Probe 0.05 above copy 3: the reported distance is to that copy.
    e = _entry(_run_asserts(asset(1.30)), "t")
    assert e["ok"] is False
    assert abs(e["distance"] - 0.05) < 1e-4


def test_distance_tol_boundary_inclusive(tmp_path, monkeypatch):
    """Both distance criteria are inclusive (DESIGN 5.2): a gap exactly at
    tol satisfies contact's <= and clearance's >= at once. 2^-10 m keeps
    the constructed gap binary-exact through float32 storage."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    gap = 2.0**-10
    entries = [
        {"id": "t", "kind": "contact", "outputs": ["lower", "upper"],
         "tol": gap, "owner": "agent"},
        {"id": "g", "kind": "clearance", "outputs": ["lower", "upper"],
         "min": gap, "owner": "agent"},
    ]
    by_id = {e["assert"]: e for e in
             _run_asserts(_dist_asset(1.5 + gap, entries))["asserts"]}
    assert by_id["t"]["ok"] is True
    assert by_id["g"]["ok"] is True


def test_distance_asserts_deterministic(tmp_path, monkeypatch):
    """Determinism (DESIGN 4.4): the same asset evaluates to bit-identical
    assert entries, floats included."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    entry = {"id": "t", "kind": "contact", "outputs": ["lower", "upper"],
             "owner": "agent"}
    first = _run_asserts(_dist_asset(1.6, [entry]))["asserts"]
    second = _run_asserts(_dist_asset(1.6, [entry]))["asserts"]
    assert first == second


def test_distance_compact_mixed_kinds(tmp_path, monkeypatch):
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    from moraine3d.verify.validate import compact

    entries = [
        {"id": "t", "kind": "contact", "outputs": ["lower", "upper"],
         "owner": "agent"},
        {"id": "g", "kind": "clearance", "outputs": ["lower", "upper"],
         "min": 0.2, "owner": "agent"},
    ]
    slim = compact(_run_asserts(_dist_asset(1.5, entries)))
    # The built-in guard rides every report: 3 entries, 1 failing.
    assert slim["asserts_total"] == 3 and slim["asserts_ok"] == 2
    assert slim["asserts"][0]["assert"] == "g"


def test_distance_default_constants_pinned():
    """The defaults are decisions, not implementation details: contact is
    the tool-owned float32-noise floor, and clearance has none (DESIGN
    5.2)."""
    from moraine3d.core.asserts import clearance, contact

    assert contact.DEFAULT_TOL == 1e-5
    assert not hasattr(clearance, "DEFAULT_TOL")


def test_distance_asserts_serialize_round_trip():
    entries = [
        {"id": "t", "kind": "contact", "outputs": ["lower", "upper"],
         "tol": 0.001, "owner": "human"}
    ]
    sc = asset_mod.loads(_dist_asset(1.5, entries))
    text = asset_mod.dumps(sc)
    line = next(l for l in text.splitlines() if l.startswith('{"id": "t"'))
    assert json.loads(line)["kind"] == "contact"
    assert asset_mod.loads(text).asserts == sc.asserts


def test_distance_fix_advice_respects_owner(tmp_path, monkeypatch):
    """The error channel must not advise weakening a human-owned assertion
    (DESIGN 5.2: a failing human-owned assertion means fix the geometry,
    not the constraint); tol advice appears only on agent-owned entries."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))

    def fix_for(kind, dy, owner, **extra):
        entry = {"id": "x", "kind": kind, "outputs": ["lower", "upper"],
                 "owner": owner, **extra}
        return _entry(_run_asserts(_dist_asset(dy, [entry])), "x")["fix"]

    human = fix_for("clearance", 1.52, "human", min=0.05)
    assert "lower 'min'" not in human and "fix the geometry, not the 'min'" in human
    agent = fix_for("clearance", 1.52, "agent", min=0.05)
    assert "lower 'min'" in agent

    human = fix_for("contact", 1.6, "human")
    assert "explicit tol" not in human and "fix the geometry" in human
    agent = fix_for("contact", 1.6, "agent")
    assert "explicit tol" in agent


def test_quantifier_parse_rules(tmp_path):
    """`every`: contact only, a non-empty distinct subset of `outputs`;
    rejected on clearance with the union-minimum reason; `self`:
    clearance and embedded, never contact or mated (asset.py gating)."""
    def load(entry):
        return asset_mod.loads(_row_asset([entry]))

    load({"id": "c", "kind": "contact", "outputs": ["row", "probe"], "every": ["row"],
          "owner": "agent"})
    load({"id": "c", "kind": "clearance", "outputs": ["row", "probe"], "self": True,
          "owner": "agent", "min": 0.001})
    for entry, needle in [
        ({"id": "c", "kind": "clearance", "outputs": ["row", "probe"], "every": ["row"], "min": 0.001},
         "already holds for every copy"),
        ({"id": "c", "kind": "embedded", "outputs": ["row", "probe"], "every": ["row"]},
         "only for contact"),
        ({"id": "c", "kind": "contact", "outputs": ["row", "probe"], "every": []}, "non-empty"),
        ({"id": "c", "kind": "contact", "outputs": ["row", "probe"], "every": ["ghost"]}, "drawn from"),
        ({"id": "c", "kind": "contact", "outputs": ["row", "probe"], "every": ["row", "row"]}, "distinct"),
        ({"id": "c", "kind": "contact", "outputs": ["row", "probe"], "every": "row"}, "list"),
        ({"id": "c", "kind": "contact", "outputs": ["row", "probe"], "self": True},
         "clearance and embedded"),
        ({"id": "c", "kind": "clearance", "outputs": ["row", "probe"], "self": False, "min": 0.001}, "JSON true"),
    ]:
        with pytest.raises(AssetError) as exc:
            load(entry)
        assert exc.value.code == "bad_assert"
        assert needle in exc.value.message
