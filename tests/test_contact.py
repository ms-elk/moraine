"""The ``contact`` assertion (DESIGN 5.2)."""

import json

import numpy as np

from support.assert_assets import _dist_asset, _entry, _guard, _run_asserts
from support.copy_rows import _row_asset


def test_contact_flush_passes_gap_fails(tmp_path, monkeypatch):
    """contact: minimum surface distance <= tol, default contact.DEFAULT_TOL
    (DESIGN 5.2); a failing entry reports the true closest approach, not a
    bounds approximation."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    entry = {"id": "t", "kind": "contact", "outputs": ["lower", "upper"],
             "owner": "human"}
    report = _run_asserts(_dist_asset(1.5, [entry]))
    e = _entry(report, "t")
    assert e["ok"] is True and e["distance"] <= 1e-5  # the number rides a green entry too
    assert report["ok"] is True

    report = _run_asserts(_dist_asset(1.6, [entry]))
    e = _entry(report, "t")
    assert e["ok"] is False and report["ok"] is False
    assert abs(e["distance"] - 0.1) < 1e-4
    assert "0.1" in e["fix"] and "contact tol" in e["fix"]


def test_contact_guard_composition(tmp_path, monkeypatch):
    """Crossing surfaces count as distance 0, so contact plus the
    built-in overlap guard assert resting contact (DESIGN 5.2): flush
    passes both, an interpenetration passes contact but fails the
    guard, a gap the reverse."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    entries = [
        {"id": "t", "kind": "contact", "outputs": ["lower", "upper"],
         "owner": "agent"},
    ]
    for dy, contact_ok, overlap_ok in ((1.5, True, True),
                                       (1.3, True, False),
                                       (1.7, False, True)):
        report = _run_asserts(_dist_asset(dy, entries))
        assert _entry(report, "t")["ok"] is contact_ok, dy
        assert _guard(report)["ok"] is overlap_ok, dy


def test_contact_failure_reports_true_distance_not_aabb_gap(tmp_path, monkeypatch):
    """A 45-degree-rotated box beside an axis-aligned one: the AABB gap is
    0.1 m but the surfaces are 0.6/sqrt(2) m apart — the failing entry must
    report the true closest approach (the descent-seeded exact search),
    never a bounds figure."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    s2 = float(np.sqrt(2.0))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 0.5, 0.0]}},
                {"id": "b2", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g2", "op": "transform", "inputs": ["b2"],
                 "params": {"rotate_deg": [0.0, 45.0, 0.0],
                            "translate": [0.6 + s2 / 2, 0.5, 1.0]}},
            ],
            "outputs": {"block": "g1", "diamond": "g2"},
            "asserts": [
                {"id": "tch", "kind": "contact", "outputs": ["block", "diamond"],
                 "owner": "agent"}
            ],
        }
    )
    e = _entry(_run_asserts(asset), "tch")
    assert e["ok"] is False
    assert abs(e["distance"] - 0.6 / s2) < 1e-3


def test_contact_flush_at_moderate_scale(tmp_path, monkeypatch):
    """The contact default is a float32-noise floor (DESIGN 5.2, revised
    1e-6 -> 1e-5): a sub-ulp authored gap at y ~ 50 m — indistinguishable
    from flush in float32 storage — must read as touching."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 50.2, 0.0]}},
                {"id": "b2", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g2", "op": "transform", "inputs": ["b2"],
                 "params": {"translate": [0.0, 51.2 + 2e-6, 0.0]}},
            ],
            "outputs": {"lower": "g1", "upper": "g2"},
            "checks": {"lower": {"not_sunk": False}},
            "asserts": [
                {"id": "t", "kind": "contact", "outputs": ["lower", "upper"],
                 "owner": "agent"}
            ],
        }
    )
    assert _run_asserts(asset)["asserts"][0]["ok"] is True


def test_contact_every_makes_the_guard_universal(tmp_path, monkeypatch):
    """contact over an instanced output is existential (one near copy passes
    for all); `every` checks each named copy and names the ones that do not
    touch (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    plain = {"id": "c", "kind": "contact", "outputs": ["row", "probe"],
             "owner": "agent"}
    report = _run_asserts(_row_asset([plain]))
    e = next(x for x in report["asserts"] if x["assert"] == "c")
    assert e["ok"] is True
    assert e["unchecked"] == {"instanced_copies": ["row"]}
    quantified = dict(plain, every=["row"], owner="human")
    report = _run_asserts(_row_asset([quantified]))
    e = next(x for x in report["asserts"] if x["assert"] == "c")
    assert e["ok"] is False
    assert e["every"] == {"row": 3}
    assert "unchecked" not in e

    rows = e["detail"]["failing_copies"]
    assert [r[0] for r in rows] == ["row[0]", "row[2]"]
    assert all(abs(r[1] - 0.25) < 1e-9 for r in rows)  # probe is 0.25 m inboard of them
    assert "row[0]" in e["fix"] and "fix the geometry, not the tol" in e["fix"]
    # Naming a plain mesh is vacuous (one copy); both names are legal.
    both = dict(plain, every=["probe", "row"])
    report = _run_asserts(_row_asset([both]))
    e = next(x for x in report["asserts"] if x["assert"] == "c")
    assert e["every"] == {"probe": 1, "row": 3}
    assert e["ok"] is False


def test_contact_unquantified_is_a_top_level_warning(tmp_path, monkeypatch):
    """A contact left existential over an instanced output is named in
    the report's warnings, not only inside its green entry (DESIGN 5.2):
    an output arrayed after the entry was written weakens the entry with
    no file diff, and the note names the `every` fix. Quantifying it
    removes the row; the default report keeps warnings."""
    from moraine3d.verify.validate import compact

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    plain = {"id": "c", "kind": "contact", "outputs": ["row", "probe"],
             "owner": "agent"}
    report = _run_asserts(_row_asset([plain]))
    rows = [w for w in report.get("warnings", []) if w["warning"] == "contact_unquantified"]
    assert len(rows) == 1
    assert rows[0]["assert"] == "c" and rows[0]["outputs"] == ["row"]
    assert '"every": ["row"]' in rows[0]["note"]
    assert report["ok"] is True  # advisory: the entry itself stays green
    slim = compact(report)
    assert any(w["warning"] == "contact_unquantified" for w in slim["warnings"])

    quantified = dict(plain, every=["row"])
    report = _run_asserts(_row_asset([quantified]))
    assert not any(
        w["warning"] == "contact_unquantified" for w in report.get("warnings", [])
    )


def test_contact_unquantified_carries_the_site_of_its_assert(tmp_path, monkeypatch):
    """Every entry that names an assert carries its recipe site (DESIGN
    6): the warning's row is where the `every` fix is read, so it names
    the line to write it at."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    plain = {"id": "c", "kind": "contact", "outputs": ["row", "probe"],
             "owner": "agent", "site": "row/row.star:12"}
    report = _run_asserts(_row_asset([plain]))
    [row] = [w for w in report["warnings"] if w["warning"] == "contact_unquantified"]
    assert row["site"] == "row/row.star:12"


def test_contact_every_passes_when_every_copy_touches(tmp_path, monkeypatch):
    """Every copy touching the other output passes and still reports the
    checked count (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.loads(_row_asset([{"id": "c", "kind": "contact", "outputs": ["row", "slab"],
                                    "every": ["row"], "owner": "agent"}]))
    asset["nodes"] += [
        {"id": "s1", "op": "box", "params": {"size": [4.0, 0.2, 2.0]}},
        {"id": "s2", "op": "transform", "inputs": ["s1"], "params": {"translate": [1.0, -0.1, 0.0]}},
    ]
    asset["outputs"] = {"row": "a1", "slab": "s2"}
    asset["checks"] = {"slab": {"not_sunk": False}}
    report = _run_asserts(json.dumps(asset))
    e = next(x for x in report["asserts"] if x["assert"] == "c")
    assert e["ok"] is True and e["every"] == {"row": 3} and "fix" not in e
    # The loosest copy rides the green entry (DESIGN 5.2): every copy is
    # flush here, so the largest per-copy distance is at the float floor.
    assert e["every_max"][0].startswith("row[") and e["every_max"][1] <= 1e-5


def test_every_fix_lists_a_bounded_number_of_copies(tmp_path, monkeypatch):
    """A quantified contact names at most a few failing copies in its fix
    sentence and carries all of them in detail (token economy)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = json.loads(_row_asset(
        [{"id": "c", "kind": "contact", "outputs": ["row", "probe"], "every": ["row"],
          "owner": "agent"}],
        probe_x=0.0, count=14,
    ))
    report = _run_asserts(json.dumps(asset))
    e = next(x for x in report["asserts"] if x["assert"] == "c")
    assert e["ok"] is False
    assert len(e["detail"]["failing_copies"]) == 13
    assert "13 copies not touching" in e["fix"]
    assert "and 3 more" in e["fix"]
    assert e["fix"].count("row[") == 10
