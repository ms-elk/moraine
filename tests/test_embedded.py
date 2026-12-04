"""The ``embedded`` assertion (DESIGN 5.2): declared interpenetration in
a depth band, in its pair and copy forms.
"""

import json

import pytest

from moraine3d.core import asset as asset_mod
from moraine3d.errors import AssetError
from support.assert_assets import (
    _entry,
    _flush_wall_asset,
    _guard,
    _parse_asset,
    _row_asset_with,
    _run_asserts,
)


def _wall_asset_with(embed: float, asserts: list[dict]) -> str:
    doc = json.loads(_flush_wall_asset(embed))
    doc["asserts"] = asserts
    return json.dumps(doc)


def test_embedded_pair_band_pass_and_report(tmp_path, monkeypatch):
    """embedded pair form (embedded semantics): the two outputs'
    intersection depth must lie in the declared band, and the entry
    always carries the resolved band and the measured depth — max: null
    is the visible spelling of a declared-unbounded embed."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_wall_asset_with(5e-3, [
        {"id": "seam", "kind": "embedded", "outputs": ["lower", "upper"],
         "min": 4e-3, "max": 6e-3, "owner": "human"},
    ]))
    entry = _entry(report, "seam")
    assert entry["ok"] is True and report["ok"] is True
    assert entry["min"] == 4e-3 and entry["max"] == 6e-3
    assert abs(entry["depth"] - 5e-3) < 5e-4
    assert entry["owner"] == "human"

    # Default min (the 1 mm separation quantum read from the inside),
    # unbounded max: a parameter-dependent embed needs no ceiling.
    report = _run_asserts(_wall_asset_with(5e-3, [
        {"id": "seam", "kind": "embedded", "outputs": ["lower", "upper"],
         "owner": "agent"},
    ]))
    entry = _entry(report, "seam")
    assert entry["ok"] is True
    assert entry["min"] == 1e-3 and entry["max"] is None


def test_embedded_pair_band_failures(tmp_path, monkeypatch):
    """embedded fails on both sides of the band, and on no overlap at
    all — the away direction no_overlap cannot see (embedded
    semantics)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    entry = _entry(_run_asserts(_wall_asset_with(2e-4, [
        {"id": "seam", "kind": "embedded", "outputs": ["lower", "upper"],
         "owner": "human"},
    ])), "seam")
    assert entry["ok"] is False and "under the declared embed min" in entry["fix"]

    entry = _entry(_run_asserts(_wall_asset_with(1e-2, [
        {"id": "seam", "kind": "embedded", "outputs": ["lower", "upper"],
         "min": 4e-3, "max": 6e-3, "owner": "human"},
    ])), "seam")
    assert entry["ok"] is False and "over the declared embed max" in entry["fix"]

    # A gap: the parts separate entirely; asset stays red, not silent.
    entry = _entry(_run_asserts(_wall_asset_with(-0.05, [
        {"id": "seam", "kind": "embedded", "outputs": ["lower", "upper"],
         "owner": "human"},
    ])), "seam")
    assert entry["ok"] is False
    assert entry["depth"] == 0.0 and "under the declared embed min" in entry["fix"]


def test_embedded_pair_written_min_zero_is_the_free_spelling(tmp_path, monkeypatch):
    """A written pair `min` 0 is the explicit free-overlap spelling
    (DESIGN 5.2): a depth with no design value passes at any depth, no
    overlap included, measuring nothing (``measured: false``, as the
    ``self`` form's free declaration), the pair is still ceded from the
    guard and reported, a written ceiling still polices, while the
    omitted min keeps the 1 mm floor and its refusal names the free
    spelling."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    free = [{"id": "sink", "kind": "embedded", "outputs": ["lower", "upper"],
             "min": 0, "owner": "agent"}]
    # A seed-sized overlap below the default floor: green under min 0.
    report = _run_asserts(_wall_asset_with(2e-4, free))
    entry = _entry(report, "sink")
    assert entry["ok"] is True and report["ok"] is True
    assert entry["min"] == 0 and entry["max"] is None
    assert entry["measured"] is False and "depth" not in entry
    assert _guard(report)["ceded"] == {"pairs": [["lower", "upper"]]}
    # No overlap at all: free means free, not "must meet".
    entry = _entry(_run_asserts(_wall_asset_with(-0.05, free)), "sink")
    assert entry["ok"] is True and entry["measured"] is False
    # A ceiling still polices under the free floor.
    entry = _entry(_run_asserts(_wall_asset_with(1e-2, [
        dict(free[0], max=5e-3),
    ])), "sink")
    assert entry["ok"] is False and "over the declared embed max" in entry["fix"]
    # The default floor is unchanged, and its refusal names the spelling.
    entry = _entry(_run_asserts(_wall_asset_with(2e-4, [
        {"id": "sink", "kind": "embedded", "outputs": ["lower", "upper"],
         "owner": "agent"},
    ])), "sink")
    assert entry["ok"] is False and entry["min"] == 1e-3
    assert "'min': 0" in entry["fix"]


def test_embedded_cedes_pair_from_guard(tmp_path, monkeypatch):
    """A declared embed cedes its pair from the built-in overlap guard:
    the embedded entry polices the pair under its own band and the guard
    reports what it ceded (guard semantics: ceded.pairs); without the
    declaration the same geometry fails the guard."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_wall_asset_with(5e-3, []))
    assert report["ok"] is False  # control: undeclared 5 mm overlap is red

    report = _run_asserts(_wall_asset_with(5e-3, [
        {"id": "seam", "kind": "embedded", "outputs": ["lower", "upper"],
         "min": 4e-3, "max": 6e-3, "owner": "agent"},
    ]))
    assert report["ok"] is True
    guard = _guard(report)
    assert guard["ok"] is True
    assert guard["ceded"] == {"pairs": [["lower", "upper"]]}
    assert guard["pairs"] == 0  # the asset's only pair went to the embed


def test_embedded_self_is_the_free_overlap_declaration(tmp_path, monkeypatch):
    """embedded `self` with both bounds omitted is the pure free-overlap
    declaration (embedded semantics): copies may interpenetrate, the
    guard cedes that output's copy pairs and reports it (ceded.self),
    and the entry measures nothing — a band admitting every depth reads
    no verdict from the kernel — reporting the copy pairs it would have
    measured under `measured: false` instead of a depth range."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    report = _run_asserts(_row_asset_with(0.8, [
        {"id": "weave", "kind": "embedded", "outputs": ["row"], "self": True,
         "owner": "agent"},
    ]))
    assert report["ok"] is True
    guard = _guard(report)
    weave = _entry(report, "weave")
    assert guard["ok"] is True and guard["ceded"] == {"self": ["row"]}
    assert guard["self_pairs"] == 0
    assert weave["ok"] is True
    assert weave["min"] == 0.0 and weave["max"] is None
    assert weave["self_pairs"] == 3 and weave["candidate_pairs"] == 2
    assert weave["measured"] is False
    assert "depth_range" not in weave and "overlapping" not in weave


def test_embedded_self_without_bounds_names_its_unbounded_depth(tmp_path, monkeypatch):
    """A `self` without bounds reads as a check of the copy pairs and
    bounds none, so while it has a candidate pair it names its output
    under `unchecked.embed_depth` (DESIGN 5.2), which the default report
    counts (DESIGN 6); with no candidate pair, or with a written `max`,
    the entry carries no such key."""
    from moraine3d.verify.validate import compact

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    free = {"id": "weave", "kind": "embedded", "outputs": ["row"], "self": True,
            "owner": "agent"}
    report = _run_asserts(_row_asset_with(0.8, [dict(free)]))
    entry = _entry(report, "weave")
    assert entry["ok"] is True and entry["candidate_pairs"] == 2
    assert entry["unchecked"] == {"embed_depth": ["row"]}
    assert compact(report)["unchecked"] == {"entries": 1, "embed_depth": 1}

    report = _run_asserts(_row_asset_with(2.0, [dict(free)]))
    assert _entry(report, "weave")["candidate_pairs"] == 0
    assert "unchecked" not in _entry(report, "weave")
    assert "unchecked" not in compact(report)

    report = _run_asserts(_row_asset_with(0.8, [dict(free, max=0.5)]))
    assert _entry(report, "weave")["ok"] is True
    assert "unchecked" not in _entry(report, "weave")


def test_embedded_free_overlap_declaration_skips_the_kernel(tmp_path, monkeypatch):
    """The pure free-overlap declaration never builds a copy solid or
    measures an intersection (embedded semantics: the exact depth of
    every overlapping copy pair was the comparison's largest single
    validate cost, paid for a band that polices nothing); a written
    bound brings the kernel back."""
    from moraine3d.verify import depth

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    calls = []
    real = depth.intersection_depth
    monkeypatch.setattr(
        depth, "intersection_depth",
        lambda inter: calls.append(1) or real(inter),
    )
    free = {"id": "weave", "kind": "embedded", "outputs": ["row"], "self": True,
            "owner": "agent"}
    entry = _entry(_run_asserts(_row_asset_with(0.8, [dict(free)])), "weave")
    assert entry["ok"] is True and entry["candidate_pairs"] == 2
    assert calls == []
    entry = _entry(
        _run_asserts(_row_asset_with(0.8, [dict(free, max=0.5)])), "weave"
    )
    assert entry["ok"] is True and entry["overlapping"] == 2
    assert len(calls) == 2


def test_embedded_free_overlap_declaration_needs_no_solid(tmp_path, monkeypatch):
    """A free-overlap `self` declaration over a non-watertight prototype
    passes (embedded semantics): a claim that polices nothing cannot fail
    for want of a solid, where a written bound over the same overlapping
    open copies fails with the watertight reason."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))

    def sheets(asserts):
        return json.dumps({
            "build_version": "fixture",
            "nodes": [
                {"id": "g1", "op": "grid", "params": {"size": [1.0, 1.0]}},
                {"id": "s1", "op": "transform", "inputs": ["g1"],
                 "params": {"rotate_deg": [20.0, 0.0, 0.0]}},
                {"id": "a1", "op": "array", "inputs": ["s1"],
                 "params": {"count": 3, "step_translate": [0.5, 0.0, 0.0]}},
            ],
            "outputs": {"row": "a1"},
            "asserts": asserts,
        })

    free = {"id": "w", "kind": "embedded", "outputs": ["row"], "self": True,
            "owner": "agent"}
    entry = _entry(_run_asserts(sheets([dict(free)])), "w")
    assert entry["ok"] is True and entry["measured"] is False
    assert entry["candidate_pairs"] == 2
    entry = _entry(_run_asserts(sheets([dict(free, max=0.5)])), "w")
    assert entry["ok"] is False and "solid" in entry["fix"]


def test_embedded_pair_free_overlap_needs_no_solid(tmp_path, monkeypatch):
    """The pair form's free-overlap spelling (`min` 0, no `max`) measures
    nothing and needs no solid, as the `self` form's does (DESIGN 5.2):
    over two overlapping open sheets it passes under `measured: false`,
    where the same pair with a written ceiling fails with the
    watertight reason."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))

    def sheets(asserts):
        return json.dumps({
            "build_version": "fixture",
            "nodes": [
                {"id": "g1", "op": "grid", "params": {"size": [1.0, 1.0]}},
                {"id": "s1", "op": "transform", "inputs": ["g1"],
                 "params": {"rotate_deg": [20.0, 0.0, 0.0]}},
                {"id": "s2", "op": "transform", "inputs": ["s1"],
                 "params": {"translate": [0.5, 0.0, 0.0]}},
            ],
            "outputs": {"a": "s1", "b": "s2"},
            "asserts": asserts,
        })

    free = {"id": "w", "kind": "embedded", "outputs": ["a", "b"], "min": 0,
            "owner": "agent"}
    entry = _entry(_run_asserts(sheets([dict(free)])), "w")
    assert entry["ok"] is True and entry["measured"] is False
    assert "depth" not in entry
    entry = _entry(_run_asserts(sheets([dict(free, max=0.5)])), "w")
    assert entry["ok"] is False and "solid" in entry["fix"]


def test_embedded_self_band_max_fails_deep_copies(tmp_path, monkeypatch):
    """embedded `self` with a ceiling still catches copies overlapping
    beyond the declared band (embedded semantics: the declaration that
    punches the hole carries its own guard)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    entry = _entry(_run_asserts(_row_asset_with(0.8, [
        {"id": "weave", "kind": "embedded", "outputs": ["row"], "self": True,
         "max": 0.1, "owner": "agent"},
    ])), "weave")
    assert entry["ok"] is False
    rows = entry["detail"]["failing_pairs"]
    assert [p[:2] for p in rows] == [["row[0]", "row[1]"], ["row[1]", "row[2]"]]
    assert "outside the declared band [0, 0.1] m" in entry["fix"]


def test_embedded_connected_chain_pass_and_split(tmp_path, monkeypatch):
    """embedded `connected` requires the copies to form one body through
    embeds >= min (embedded semantics): an embedding row passes; a
    separated row is as many bodies as copies — the away direction that
    was invisible to every overlap check."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    chain = {"id": "rail", "kind": "embedded", "outputs": ["row"],
             "connected": True, "min": 0.1, "max": 0.3, "owner": "human"}
    report = _run_asserts(_row_asset_with(0.8, [dict(chain)]))
    entry = _entry(report, "rail")
    assert entry["ok"] is True and "components" not in entry

    entry = _entry(_run_asserts(_row_asset_with(2.0, [dict(chain)])), "rail")
    assert entry["ok"] is False and entry["components"] == 3
    assert "form 3 bodies" in entry["fix"]
    assert entry["detail"]["components"] == [[1, 0], [1, 1], [1, 2]]


def test_embedded_connected_requires_embeds_not_contact(tmp_path, monkeypatch):
    """`connected` links copies through material embeds, never mere
    contact (embedded semantics): a flush-touching row is not one body —
    the guide's >= 1 mm embed rule is the floor for a reason."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    entry = _entry(_run_asserts(_row_asset_with(1.0, [
        {"id": "rail", "kind": "embedded", "outputs": ["row"],
         "connected": True, "owner": "human"},
    ])), "rail")
    assert entry["ok"] is False and entry["components"] == 3


def test_embedded_connected_split_halves_fail():
    """Connectivity is strictly stronger than "no isolated copy" (DESIGN
    5.2): a chain broken into two halves leaves every copy with a
    neighbor and still fails."""
    from moraine3d.verify.depth import copy_components

    comps = copy_components(4, [(0, 1), (2, 3)])
    assert [g for g in comps] == [[0, 1], [2, 3]]
    assert len(copy_components(4, [(0, 1), (1, 2), (2, 3)])) == 1


def test_embedded_copy_forms_vacuous_on_mesh_output(tmp_path, monkeypatch):
    """embedded's copy forms are vacuous on a plain-mesh output — one
    body, no copy pairs — so the declaration is legal before the first
    array/scatter node exists (embedded semantics), mirroring blanket
    `self`."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    for quant in ({"self": True}, {"connected": True}):
        report = _run_asserts(_wall_asset_with(5e-3, [
            {"id": "w", "kind": "embedded", "outputs": ["lower"],
             **quant, "owner": "agent"},
        ]))
        entry = _entry(report, "w")
        assert entry["ok"] is True and entry["self_pairs"] == 0


def test_embedded_self_written_min_fails_separated_copies(tmp_path, monkeypatch):
    """A written positive `min` on embedded `self` is a positive claim
    (embedded semantics): copies that have all separated fail it — the
    away direction the guard cannot see — while both bounds omitted
    stays the vacuous free-overlap declaration."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    floored = {"id": "weave", "kind": "embedded", "outputs": ["row"],
               "self": True, "min": 0.1, "owner": "agent"}
    entry = _entry(_run_asserts(_row_asset_with(2.0, [dict(floored)])), "weave")
    assert entry["ok"] is False and entry["overlapping"] == 0
    assert "have separated" in entry["fix"]

    entry = _entry(_run_asserts(_row_asset_with(0.8, [dict(floored)])), "weave")
    assert entry["ok"] is True and entry["overlapping"] == 2

    free = {"id": "weave", "kind": "embedded", "outputs": ["row"],
            "self": True, "owner": "agent"}
    entry = _entry(_run_asserts(_row_asset_with(2.0, [free])), "weave")
    assert entry["ok"] is True and entry["candidate_pairs"] == 0
    assert entry["measured"] is False


def test_embedded_band_refusals_name_the_fix():
    """The band refusals point at the guard and the floor, never at a
    retired key (DESIGN 8.2)."""
    doc = json.loads(_parse_asset())
    doc["asserts"][0].update(outputs=["lower"], connected=True, min=0)
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    msg = str(exc.value)
    assert "positive embed" in msg and "tol" not in msg

    doc = json.loads(_parse_asset())
    doc["asserts"][0]["min"] = 5e-6
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert "defect floor" in str(exc.value) and "1e-05" in str(exc.value)


@pytest.mark.parametrize(
    "keys,fragment",
    [
        # The pair form takes no copy quantifier: two outputs with
        # `self` or `connected` is refused toward the pair form.
        ({"self": True}, "take 1 output"),
        ({"connected": True}, "take 1 output"),
        # `connected` already includes `self`'s band; one of the two.
        ({"outputs": ["lower"], "self": True, "connected": True},
         "already includes"),
    ],
)
def test_embedded_form_refusals_name_the_other_form(keys, fragment):
    """DESIGN 5.2: embedded is a pair of subjects or one output's own
    copy pairs (`self`, `connected` adding one-body connectivity) —
    two outputs with a copy key, or `self` together with `connected`,
    is refused with the form to write instead."""
    doc = json.loads(_parse_asset())
    doc["asserts"][0].update(keys)
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert exc.value.code == "bad_assert"
    assert fragment in str(exc.value)


def test_embedded_fix_advice_respects_owner(tmp_path, monkeypatch):
    """DESIGN 5.2: a declared embed is the hole in the human-owned overlap
    guard, so a failing human-owned embedded entry says fix the geometry
    and never steers toward widening the band; band advice appears only
    on agent-owned entries — on every embedded fix path."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))

    def pair_fix(embed, owner, **band):
        entry = {"id": "seam", "kind": "embedded", "outputs": ["lower", "upper"],
                 "owner": owner, **band}
        return _entry(_run_asserts(_wall_asset_with(embed, [entry])), "seam")["fix"]

    def row_fix(step, owner, **band):
        entry = {"id": "weave", "kind": "embedded", "outputs": ["row"],
                 "self": True, "owner": owner, **band}
        return _entry(_run_asserts(_row_asset_with(step, [entry])), "weave")["fix"]

    # Pair form, under the band.
    human = pair_fix(2e-4, "human")
    assert "fix the geometry, not the band" in human
    assert "'min': 0" not in human and "drop the embedded" not in human
    assert "'min': 0" in pair_fix(2e-4, "agent")
    # Pair form, over the band.
    human = pair_fix(1e-2, "human", min=4e-3, max=6e-3)
    assert "fix the geometry, not the band" in human and "raise the band" not in human
    assert "raise the band" in pair_fix(1e-2, "agent", min=4e-3, max=6e-3)
    # Copy form, written floor with separated copies.
    human = row_fix(2.0, "human", min=0.1)
    assert "fix the geometry, not the band" in human and "drop 'min'" not in human
    assert "drop 'min'" in row_fix(2.0, "agent", min=0.1)
    # Copy form, a pair outside the band.
    human = row_fix(0.8, "human", max=0.1)
    assert "fix the geometry, not the band" in human and "adjust the band" not in human
    assert "adjust the band" in row_fix(0.8, "agent", max=0.1)
