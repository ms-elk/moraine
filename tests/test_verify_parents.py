"""Parents through verification (DESIGN 4.1, 5.2): an assert's names
resolved over the placements, the overlap guard where the parents put
the parts, and the checks that count placements as they count copies."""

import json

import pytest

from moraine3d.core import asset as asset_mod
from moraine3d.engine import validation
from moraine3d.verify import depth
from moraine3d.verify.validate import validate_outputs
from support.assert_assets import _entry, _guard
from support.engine import Evaluation, evaluate_records
from support.mate_assets import _MATE_NODE, _MATED, _WALL_NODES
from support.recipes import build_recipe, refusal

# A slab lying on the ground at the root.
SLAB = 'mo.output("slab", mo.transform(mo.box(id = "slab_box", size = [2, 0.2, 2]), id = "slab", translate = [0, 0.1, 0]))\n'

# A tire and a rim built once around the origin, the rim sunk 0.01 m
# into the tire's +Z face, and a body standing at the root.
PARTS = '''tire = mo.box(id = "tire", size = [0.6, 0.6, 0.2])
rim = mo.transform(mo.box(id = "rim_box", size = [0.3, 0.3, 0.2]), id = "rim", translate = [0, 0, 0.19])
body = mo.transform(mo.box(id = "body_box", size = [1, 0.4, 2]), id = "body", translate = [0, 0.5, 0])
mo.output("tire", tire)
mo.output("rim", rim)
mo.output("body", body)
'''
LEFT = 'mo.parent("left", ["tire", "rim"], translate = [0.85, 0.3, 0])\n'
RIGHT = 'mo.parent("right", ["tire", "rim"], translate = [-0.85, 0.3, 0])\n'
SPARE = 'mo.parent("spare", ["tire"], translate = [0, 0.3, -1.5])\n'
WHEELS = LEFT + RIGHT + SPARE
# Everything at the root under one parent that moves and turns it.
CAR = 'mo.parent("car", ["left", "right", "spare", "body"], translate = [3, 0, 1], rotate_deg = [0, 90, 0])\n'
SEAT = 'mo.assert_embedded(id = "seat", outputs = ["tire", "rim"], min = 0.004, max = 0.02)\n'
# The mean thickness of the 0.01 m embed, as the depth measure reads it.
SEATED = 0.009375

wrapped = pytest.mark.parametrize("car", ["", CAR], ids=["root", "car"])


def _report(tmp_path, monkeypatch, text, requirements=None, **kw) -> dict:
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    files = {"asset.requirements.star": requirements} if requirements else None
    sc = build_recipe(tmp_path / "asset", text, files=files, **kw).target.asset
    return validation.report(sc, Evaluation(sc))[0]


def _under(car: str, *paths: str) -> list[str]:
    return [f"car/{p}" if car else p for p in paths]


def _checks(report: dict, output: str) -> dict:
    return {c["check"]: c for c in report["outputs"][output]["checks"]}


# -- the names of an entry, over the placements ----------------------------------


@wrapped
def test_two_names_pair_inside_each_parent_and_are_measured_once(tmp_path, monkeypatch, car):
    """DESIGN 5.2: two names pair in the innermost frame that holds one
    unpaired placement of each, pairs whose relative positions are the
    same are measured once, and a placement no frame found a partner
    for is named under `unchecked.unpaired`. The entry carries the
    frame and the pairs it judged, by path."""
    measured = []
    real = depth.intersection_depth
    monkeypatch.setattr(
        depth, "intersection_depth", lambda solid: measured.append(1) or real(solid),
    )
    entry = _entry(_report(tmp_path, monkeypatch, PARTS + WHEELS + car + SEAT), "seat")
    assert entry["ok"] is True and len(measured) == 1
    assert entry["frame"] == _under(car, "left")[0]
    assert entry["judged"] == [
        [_under(car, "left/tire"), _under(car, "left/rim")],
        [_under(car, "right/tire"), _under(car, "right/rim")],
    ]
    assert entry["depth"] == pytest.approx(SEATED, abs=1e-6)
    assert entry["unchecked"] == {"unpaired": _under(car, "spare/tire")}
    assert "measures" not in entry and "members" not in entry


@wrapped
def test_a_parents_name_is_what_it_holds_placed_and_an_outputs_its_unplaced_form(
    tmp_path, monkeypatch, car,
):
    """DESIGN 5.2: in a measure without a partner a parent's name reads
    what it holds, placed, its own matrix included, in the frame that
    holds the parent, and an output's name its unplaced form. The entry
    echoes the placements a parent stood for under `members`."""
    asserts = (
        'mo.assert_extent(id = "left_reach", outputs = ["left"], measure = "max_x", value = 1.15)\n'
        'mo.assert_extent(id = "tire_half", outputs = ["tire"], measure = "max_x", value = 0.3)\n'
    )
    report = _report(tmp_path, monkeypatch, PARTS + WHEELS + car + asserts)
    placed, unplaced = _entry(report, "left_reach"), _entry(report, "tire_half")
    assert placed["ok"] is True and placed["measured"] == pytest.approx(1.15, abs=1e-6)
    assert placed["frame"] == ("car" if car else "")
    assert placed["members"] == {"left": _under(car, "left/rim", "left/tire")}
    assert unplaced["ok"] is True and unplaced["measured"] == pytest.approx(0.3, abs=1e-6)
    assert "frame" not in unplaced and "members" not in unplaced


@wrapped
def test_the_rest_of_a_subject_is_every_other_placement(tmp_path, monkeypatch, car):
    """DESIGN 5.2: the one-vs-rest form takes every placement outside
    its subject as a partner, counted by placement, so the tire another
    parent places is one of the rest."""
    line = 'mo.assert_clearance(id = "left_free", outputs = ["left"], others = True, min = 0.04)\n'
    entry = _entry(_report(tmp_path, monkeypatch, PARTS + WHEELS + car + line), "left_free")
    assert entry["ok"] is True and entry["pairs"] == 4  # right's two, the spare, the body
    assert entry["nearest"] == _under(car, "body")[0]
    assert entry["distance"] == pytest.approx(0.05, abs=1e-6)
    assert entry["frame"] == ""


@wrapped
def test_names_that_pair_in_no_one_way_are_refused(tmp_path, monkeypatch, car):
    """DESIGN 5.2: a frame that holds unpaired placements of both names
    and two or more of one is ambiguous. An entry of the asset file
    fails the build, one of the requirements file fails in the report,
    and each names the placements and the spelling that says which. A
    parent's name in the output's place is that spelling."""
    line = 'mo.assert_clearance(id = "tire_free", outputs = ["tire", "body"], min = 0.01)\n'
    e = refusal(tmp_path / "agent", PARTS + WHEELS + car + line)
    assert e.code == "bad_assert_outputs"
    for path in _under(car, "left/tire", "right/tire", "spare/tire", "body"):
        assert f"'{path}'" in e.message
    assert ("under parent 'car'" if car else "under the asset's root") in e.message
    assert "A parent's name in the output's place" in e.message

    entry = _entry(
        _report(tmp_path / "human", monkeypatch, PARTS + WHEELS + car, line), "tire_free",
    )
    assert entry["ok"] is False and "do not say which placement" in entry["fix"]
    assert "ask the human" in entry["fix"] and "distance" not in entry

    named = line.replace('"tire"', '"left"')
    entry = _entry(
        _report(tmp_path / "named", monkeypatch, PARTS + WHEELS + car + named), "tire_free",
    )
    assert entry["ok"] is True and entry["distance"] == pytest.approx(0.05, abs=1e-6)


def test_pairs_placed_differently_are_each_measured(tmp_path, monkeypatch):
    """DESIGN 5.2: pairs whose relative positions differ are measured
    each, a row of `measures` for each with its frame and its pairs,
    and the entry passes when every one does. Whether two are the same
    is read from the declared matrices alone."""
    nested = PARTS + LEFT + (
        'mo.parent("hub", ["rim"], translate = [0, 0, 0.005])\n'
        'mo.parent("right", ["tire", "hub"], translate = [-0.85, 0.3, 0])\n'
    )
    entry = _entry(_report(tmp_path / "in", monkeypatch, nested + SEAT), "seat")
    assert entry["ok"] is True and "frame" not in entry and "depth" not in entry
    left, right = entry["measures"]
    assert (left["frame"], left["judged"]) == ("left", [[["left/tire"], ["left/rim"]]])
    assert (right["frame"], right["judged"]) == ("right", [[["right/tire"], ["right/hub/rim"]]])
    assert left["depth"] == pytest.approx(SEATED, abs=1e-6)
    assert right["depth"] < left["depth"] - 0.004

    tight = SEAT.replace("min = 0.004", "min = 0.008")
    entry = _entry(_report(tmp_path / "out", monkeypatch, nested + tight), "seat")
    assert entry["ok"] is False
    assert [row["ok"] for row in entry["measures"]] == [True, False]
    assert entry["fix"].startswith("right/tire against right/hub/rim: ")


def test_placements_left_over_pair_further_out_and_the_pair_is_ceded(tmp_path, monkeypatch):
    """DESIGN 5.2: what no inner frame paired pairs in an outer one, the
    root a frame like any other. That pair is the entry's too, so its
    overlap is declared: the guard cedes it, and names it by path."""
    spare_rim = 'mo.parent("spare_rim", ["rim"], translate = [0, 0.3, -1.495])\n'
    report = _report(tmp_path, monkeypatch, PARTS + WHEELS + spare_rim + SEAT)
    entry = _entry(report, "seat")
    assert entry["ok"] is True and "unchecked" not in entry
    inner, outer = entry["measures"]
    assert len(inner["judged"]) == 2 and inner["frame"] == "left"
    assert (outer["frame"], outer["judged"]) == ("", [[["spare/tire"], ["spare_rim/rim"]]])
    assert ["spare/tire", "spare_rim/rim"] in _guard(report)["ceded"]["pairs"]


def test_an_offset_is_read_in_the_frame_that_paired_its_names(tmp_path, monkeypatch):
    """DESIGN 5.2: a two-sided measure is made in the frame that paired
    its names, so a parent that turns what it holds turns the axis the
    offset is read along with it."""
    turned = PARTS + (
        'mo.parent("left", ["tire", "rim"], translate = [0.85, 0.3, 0], rotate_deg = [0, 90, 0])\n'
        'mo.assert_offset(id = "rim_out", outputs = ["tire", "rim"], measure = "max_z", value = 0.19)\n'
    )
    entry = _entry(_report(tmp_path, monkeypatch, turned), "rim_out")
    assert entry["ok"] is True and entry["frame"] == "left"
    assert entry["measured"] == pytest.approx(0.19, abs=1e-6)


def test_mated_faces_are_read_where_the_parents_put_them(tmp_path, monkeypatch):
    """DESIGN 5.2: `mated` reads the faces of two outputs on the
    corresponding pair of their placements, so a joint a parent moves
    whole stays mated, and one whose part another parent shifts does
    not."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))

    def mated(parents: dict) -> dict:
        full = {
            name: {"pivot": [0.0, 0.0, 0.0], "rotate_deg": [0.0, 0.0, 0.0], **entry}
            for name, entry in parents.items()
        }
        sc = asset_mod.loads(json.dumps({
            "build_version": "fixture", "nodes": _WALL_NODES + [_MATE_NODE],
            "outputs": {"wall": "wl04", "duct": "dt05"}, "parents": full,
            "asserts": [_MATED],
        }))
        values = {n: r.value() for n, r in evaluate_records(sc).items()}
        report = validate_outputs(values, asserts=sc.asserts, parents=sc.parents)
        return _entry(report, "duct_mated")

    whole = mated({"bay": {
        "children": ["wall", "duct"], "translate": [5.0, 0.0, 0.0],
        "rotate_deg": [0.0, 90.0, 0.0],
    }})
    assert whole["ok"] is True and whole["frame"] == "bay"
    assert whole["detail"]["distance"] < 1e-5
    slid = mated({
        "bay": {"children": ["wall", "slide"], "translate": [5.0, 0.0, 0.0]},
        "slide": {"children": ["duct"], "translate": [0.3, 0.0, 0.0]},
    })
    assert slid["ok"] is False and slid["detail"]["distance"] == pytest.approx(0.3, abs=1e-5)
    assert slid["judged"] == [[["bay/wall"], ["bay/slide/duct"]]]


def test_a_group_holds_parents_and_a_copy_form_takes_none(tmp_path, monkeypatch):
    """DESIGN 4.1: a group's member is an output or a parent. DESIGN
    5.2: a group of parents stands for what they hold, placed, and a
    form that reads one output's own copies or faces refuses a parent
    with the outputs it holds."""
    lines = (
        'mo.group("wheels", ["left", "right"])\n'
        'mo.assert_extent(id = "track", outputs = ["wheels"], measure = "size_x", value = 2.3)\n'
    )
    entry = _entry(_report(tmp_path / "group", monkeypatch, PARTS + WHEELS + lines), "track")
    assert entry["ok"] is True and entry["frame"] == ""
    assert entry["members"] == {
        "wheels": ["left", "right"],
        "left": ["left/rim", "left/tire"], "right": ["right/rim", "right/tire"],
    }
    count = 'mo.assert_count(id = "one", outputs = ["left"], value = 1)\n'
    e = refusal(tmp_path / "count", PARTS + WHEELS + count)
    assert e.code == "bad_assert_outputs" and "'left' is a parent" in e.message
    assert "['tire', 'rim']" in e.message


def test_a_requirements_file_names_a_parent(tmp_path, monkeypatch):
    """DESIGN 5.2: a requirements file names a parent as it names an
    output, and the entry is the human's."""
    line = 'mo.assert_clearance(id = "left_free", outputs = ["left", "body"], min = 0.04)\n'
    report = _report(tmp_path, monkeypatch, PARTS + WHEELS, line)
    entry = _entry(report, "left_free")
    assert entry["ok"] is True and entry["owner"] == "human"
    assert "warnings" not in report


def test_an_optional_parent_is_judged_while_its_knob_is_on(tmp_path, monkeypatch):
    """DESIGN 5.2: `mo.optional` names a parent, and the same
    requirements file judges an entry over it while the knob is on and
    judges nothing while it is off."""
    text = 'spare = mo.param("spare", True)\n' + PARTS + LEFT + RIGHT + SEAT + (
        'if spare:\n'
        '    mo.parent("boot", ["tire"], translate = [0, 0.3, -1.5])\n'
    )
    requirements = (
        'mo.optional(["boot"], "spare")\n'
        'mo.assert_clearance(id = "boot_free", outputs = ["boot", "body"], min = 0.04)\n'
    )
    on = _entry(_report(tmp_path / "on", monkeypatch, text, requirements), "boot_free")
    assert on["ok"] is True and on["distance"] == pytest.approx(0.4, abs=1e-6)
    off = _report(
        tmp_path / "off", monkeypatch, text.replace("True", "False"), requirements,
    )
    assert off["ok"] is True
    assert _entry(off, "boot_free")["unchecked"] == {"optional": ["boot"]}
    assert "distance" not in _entry(off, "boot_free")


def test_an_optional_parent_excuses_only_what_is_reached_through_it(tmp_path, monkeypatch):
    """DESIGN 5.2: an optional parent excuses an absent output for the
    entry that reaches it through that parent, and for no entry that
    reaches it through another name."""
    text = 'posts = mo.param("posts", 0, min = 0, max = 3)\n' + SLAB + (
        'post = mo.transform(mo.box(id = "post", size = 0.2), id = "post_up", translate = [0, 0.3, 0])\n'
        'mo.output("posts", mo.array(post, id = "row", count = posts, step_translate = [0.5, 0, 0]))\n'
        'mo.parent("extra", ["posts"])\n'
        'mo.parent("needed", ["posts"], translate = [0, 0, 0.5])\n'
    )
    requirements = 'mo.optional(["extra"], "posts")\n' + "".join(
        f'mo.assert_extent(id = "{name}_tall", outputs = ["{name}"], measure = "size_y", min = 0.1)\n'
        for name in ("extra", "needed", "posts")
    )
    report = _report(tmp_path, monkeypatch, text, requirements)
    assert _entry(report, "extra_tall")["unchecked"] == {"optional": ["posts"]}
    for name in ("needed_tall", "posts_tall"):
        entry = _entry(report, name)
        assert entry["ok"] is False and entry["absent"] == ["posts"]
        assert "unchecked" not in entry
    assert report["ok"] is False


def test_a_group_reads_a_placement_once_however_often_it_names_it(tmp_path, monkeypatch):
    """DESIGN 5.2: a group stands for the union of its members, so a
    placement a parent and an output of the group both stand for is
    one piece of the side: its contact area is counted once."""
    text = SLAB + (
        'mo.output("block", mo.transform(mo.box(id = "block", size = 1), id = "block_up", translate = [0, 0.7, 0]))\n'
        'mo.parent("tray", ["block"])\n'
        'mo.group("load", ["tray", "block"])\n'
        'mo.assert_contact(id = "seated", outputs = ["load", "slab"], min_area = 1.5)\n'
    )
    entry = _entry(_report(tmp_path, monkeypatch, text), "seated")
    assert entry["area"] == pytest.approx(1.0, abs=1e-6) and entry["ok"] is False
    assert entry["judged"] == [[["tray"], ["slab"]]]


def test_a_form_that_takes_no_parent_is_told_where_to_hold_the_two(tmp_path):
    """DESIGN 5.2: names that pair in no one way are refused with the
    spelling that says which placement is meant. A face spec takes no
    parent's name, so its entry is told to hold the two under one
    parent, and pairs there once it does."""
    text = (
        'mo.output("pad", mo.tag(mo.transform(mo.box(id = "pad_box", size = 1), id = "pad_up", translate = [0, 1.5, 0]), id = "pad", name = "bottom", select = {"normal": [0, -1, 0]}))\n'
        'mo.output("plinth", mo.tag(mo.transform(mo.box(id = "plinth_box", size = 1), id = "plinth_up", translate = [0, 0.5, 0]), id = "plinth", name = "top", select = {"normal": [0, 1, 0]}))\n'
        'mo.parent("left", ["pad"], translate = [-2, 0, 0])\n'
        'mo.parent("right", ["pad"], translate = [2, 0, 0])\n'
        'mo.assert_mated(id = "sits", faces = [["pad", "bottom"], ["plinth", "top"]])\n'
    )
    e = refusal(tmp_path / "apart", text)
    assert e.code == "bad_assert_outputs" and "'left/pad', 'right/pad'" in e.message
    assert "hold the two under one parent" in e.message
    assert "in the output's place" not in e.message
    held = text.replace('mo.parent("left", ["pad"]', 'mo.parent("left", ["pad", "plinth"]')
    asset = build_recipe(tmp_path / "held", held).target.asset
    assert [a["id"] for a in asset.asserts] == ["sits"]


def test_a_form_that_reads_copy_pairs_is_not_told_to_name_a_parent(tmp_path):
    """DESIGN 5.2: under `self` each name of a `clearance` is one
    output, so names that pair in no one way are told where to hold
    the two, never to write a parent the form refuses."""
    line = 'mo.assert_clearance(id = "apart", outputs = ["tire", "body"], self = True, min = 0.01)\n'
    e = refusal(tmp_path, PARTS + WHEELS + line)
    assert e.code == "bad_assert_outputs" and "'tire' as one output" in e.message
    assert "hold the two under one parent" in e.message
    assert "in the output's place" not in e.message


def test_one_subject_reads_a_placement_once_however_often_it_names_it(tmp_path, monkeypatch):
    """DESIGN 5.2: a group stands for the union of its members, so a
    placement two parents of the group both hold is judged once."""
    text = SLAB + (
        'mo.output("block", mo.transform(mo.box(id = "block", size = 1), id = "block_up", translate = [0, 0.7, 0]))\n'
        'mo.parent("tray", ["block"])\n'
        'mo.parent("tower", ["tray"])\n'
        'mo.group("stack", ["tower", "tray"])\n'
        'mo.assert_extent(id = "wide", outputs = ["stack"], measure = "size_x", value = 2, every = True)\n'
    )
    entry = _entry(_report(tmp_path, monkeypatch, text), "wide")
    assert entry["every"] == {"tower/tray/block": 1}
    assert entry["detail"]["failing_copies"] == [["tower/tray/block", 1.0]]


def test_parents_nested_past_the_interpreters_depth_are_judged(tmp_path, monkeypatch):
    """DESIGN 4.1: the depth of a hierarchy is the author's. A chain of
    parents deeper than the interpreter's recursion limit, with nothing
    to place and one of them optional, is still judged."""
    deep = 1200
    text = 'posts = mo.param("posts", 0, min = 0, max = 3)\n' + SLAB + (
        'mo.output("posts", mo.array(mo.box(id = "post", size = 0.2), id = "row", count = posts, step_translate = [0.5, 0, 0]))\n'
        'mo.parent("p0", ["posts"])\n'
    ) + "".join(f'mo.parent("p{i}", ["p{i - 1}"])\n' for i in range(1, deep))
    requirements = (
        'mo.optional(["p1"], "posts")\n'
        f'mo.assert_extent(id = "tall", outputs = ["p{deep - 1}"], measure = "size_y", min = 0.1)\n'
    )
    report = _report(tmp_path, monkeypatch, text, requirements)
    assert _entry(report, "tall")["unchecked"] == {"optional": ["posts"]}
    assert report["ok"] is True


# -- the overlap guard -----------------------------------------------------------


@wrapped
def test_an_embed_cedes_the_placements_it_pairs_and_no_others(tmp_path, monkeypatch, car):
    """DESIGN 5.2: the guard reads every pair of placements where the
    parents put them, and cedes to an `embedded` entry the pairs that
    entry paired, named by path."""
    guard = _guard(_report(tmp_path, monkeypatch, PARTS + WHEELS + car + SEAT))
    assert guard["ok"] is True
    assert guard["ceded"]["pairs"] == [
        _under(car, "left/rim", "left/tire"), _under(car, "right/rim", "right/tire"),
    ]
    assert guard["pairs"] == 15 - 2  # six placements


def test_an_embed_inside_each_wheel_does_not_excuse_wheels_that_collide(tmp_path, monkeypatch):
    """DESIGN 5.2: an embed declared between two names covers the pairs
    inside each parent, so parts of two parents that interpenetrate
    fail the guard while the entry itself passes."""
    close = PARTS + LEFT + 'mo.parent("right", ["tire", "rim"], translate = [0.8, 0.3, 0.1])\n'
    report = _report(tmp_path, monkeypatch, close + SEAT)
    assert _entry(report, "seat")["ok"] is True
    guard = _guard(report)
    assert guard["ok"] is False
    failing = [row[:2] for row in guard["detail"]["failing_pairs"]]
    assert ["left/tire", "right/tire"] in failing
    assert ["left/rim", "left/tire"] not in failing
    assert "'left/tire' and 'right/tire' overlap" in guard["fix"]


def test_an_undeclared_overlap_inside_every_parent_names_each_placement(tmp_path, monkeypatch):
    """DESIGN 5.2: pairs of placements the parents place alike are
    intersected once, and each failing pair is named by its paths."""
    intersected = []
    real = depth.overlap_exceeds
    monkeypatch.setattr(
        depth, "overlap_exceeds", lambda solid: intersected.append(1) or real(solid),
    )
    guard = _guard(_report(tmp_path, monkeypatch, PARTS + LEFT + RIGHT))
    assert [row[:2] for row in guard["detail"]["failing_pairs"]] == [
        ["left/rim", "left/tire"], ["right/rim", "right/tire"],
    ]
    assert len(intersected) == 1


# -- the checks ------------------------------------------------------------------

PART = 'mo.output("part", mo.box(id = "part", size = 0.2))\n'


def test_a_part_built_around_the_origin_is_judged_where_it_is_placed(tmp_path, monkeypatch):
    """DESIGN 4.1: `not_sunk` and `grounded` read an output parents
    hold where each places it, so a part built around the origin and
    lifted by its parent needs no waiver, and the lowest placement that
    sinks is the one named."""
    lifted = PART + 'mo.parent("stand", ["part"], translate = [0, 0.1, 0])\n'
    report = _report(tmp_path / "lifted", monkeypatch, lifted)
    assert report["ok"] is True and _checks(report, "part")["not_sunk"] == {
        "check": "not_sunk", "ok": True,
    }
    low = lifted + 'mo.parent("pit", ["part"], translate = [1, -0.2, 0])\n'
    sunk = _checks(_report(tmp_path / "low", monkeypatch, low), "part")["not_sunk"]
    assert sunk["ok"] is False and sunk["detail"] == {"min_y": -0.3, "placement": "pit/part"}
    assert "placement 'pit/part' sinks 0.3 m" in sunk["fix"]
    high = PART + 'mo.parent("shelf", ["part"], translate = [0, 1, 0])\n'
    grounded = _report(tmp_path / "high", monkeypatch, high)["asset_checks"][0]
    assert grounded["ok"] is False and grounded["detail"] == {"min_y": 0.9}


def test_an_output_is_enclosed_when_every_placement_is(tmp_path, monkeypatch):
    """DESIGN 4.1: `not_enclosed` counts placements as it counts
    copies: the output fails when an opaque output encloses every
    placement, and where it encloses some, the green entry names them
    under `unchecked.placements`."""
    shell = PART + (
        'shell = mo.transform(mo.box(id = "shell_box", size = 1), id = "shell", translate = [0, 0.5, 0])\n'
        'mo.output("shell", shell)\n'
        'mo.parent("core", ["part"], translate = [0, 0.5, 0])\n'
    )
    hidden = _checks(_report(tmp_path / "all", monkeypatch, shell), "part")["not_enclosed"]
    assert hidden["ok"] is False and hidden["detail"] == {"container": "shell"}
    shown = shell + 'mo.parent("beside", ["part"], translate = [2, 0.1, 0])\n'
    partly = _checks(_report(tmp_path / "some", monkeypatch, shown), "part")["not_enclosed"]
    assert partly == {
        "check": "not_enclosed", "ok": True, "unchecked": {"placements": ["core/part"]},
    }


def test_scale_is_read_over_every_placement_and_shape_once(tmp_path, monkeypatch):
    """DESIGN 4.1: `scale_sane` reads the box over all of an output's
    placements, and the checks of the shape read the unplaced form
    once, an output keeping one entry however often it is placed."""
    spread = PART + (
        'mo.parent("here", ["part"], translate = [0, 0.1, 0])\n'
        'mo.parent("there", ["part"], translate = [2000, 0.1, 0])\n'
    )
    report = _report(tmp_path, monkeypatch, spread)
    checks = _checks(report, "part")
    assert list(report["outputs"]) == ["part"]
    assert checks["scale_sane"]["ok"] is False
    assert checks["scale_sane"]["detail"] == {"largest_dim_m": 2000.2}
    assert checks["watertight"]["ok"] is True


# Two posts a float32 holds, the second a parent's turn carries past one.
TURNED = (
    'post = mo.transform(mo.box(id = "post", size = 0.2), id = "post_up", translate = [0, 0.1, 0])\n'
    'mo.output("posts", mo.array(post, id = "row", count = 2, step_translate = [3e38, 3e38, 0]))\n'
    'mo.parent("turned", ["posts"], rotate_deg = [0, 0, 45])\n'
)


def test_copies_a_parent_carries_beyond_a_float32_fail_finite(tmp_path, monkeypatch):
    """DESIGN 4.1: a placement whose vertices or copies land beyond
    what a float32 holds fails `finite`, named by its path, though the
    parent itself is within reach."""
    finite = _checks(_report(tmp_path, monkeypatch, TURNED), "posts")["finite"]
    assert finite["ok"] is False and finite["detail"] == {"placements": ["turned/posts"]}


def test_a_placement_no_measure_can_read_fails_its_entry_with_the_reason(tmp_path, monkeypatch):
    """DESIGN 5.2: an unevaluatable entry fails with the reason. A
    placement beyond what a float32 holds, its copies read with it, and
    an image a parent moves, fail the entries that measure them, and
    the report stays whole and carries no number that is not finite."""
    text = SLAB + PART + TURNED + (
        'mo.output("card", mo.checker_texture(id = "card", size = 16, tiles = 2))\n'
        'mo.parent("near", ["part"], translate = [0, 0.3, 0])\n'
        'mo.parent("held", ["card"], translate = [1, 0, 0])\n'
        'mo.assert_contact(id = "near_sits", outputs = ["near", "slab"])\n'
        'mo.assert_contact(id = "far_sits", outputs = ["turned", "slab"])\n'
        'mo.assert_extent(id = "far_top", outputs = ["turned"], measure = "max_y", min = 1)\n'
        'mo.assert_contact(id = "card_sits", outputs = ["held", "slab"])\n'
    )
    report = _report(tmp_path, monkeypatch, text)
    json.dumps(report, allow_nan=False)
    assert _entry(report, "near_sits")["ok"] is True
    for name, reason in (
        ("far_sits", "beyond what a float32 holds"),
        ("far_top", "beyond what a float32 holds"),
        ("card_sits", "is an image"),
    ):
        entry = _entry(report, name)
        assert entry["ok"] is False and reason in entry["fix"]
        assert not {"distance", "measured"} & set(entry)


# -- what a measure does not depend on -------------------------------------------

# Three unit boxes on the ground: two under parents that move them, the
# third at the root, 0.25 m from the first.
BOXES = (
    'mo.output("a", mo.transform(mo.box(id = "a_box", size = 1), id = "a", translate = [0, 0.5, 0]))\n'
    'mo.output("b", mo.transform(mo.box(id = "b_box", size = 1), id = "b", translate = [3, 0.5, 0]))\n'
    'mo.output("c", mo.transform(mo.box(id = "c_box", size = 1), id = "c", translate = [1.25, 0.5, 0]))\n'
    'mo.parent("l", ["a"], translate = [0, 0, 0.2])\n'
    'mo.parent("r", ["b"], translate = [0.5, 0, 0])\n'
)
_NUMBERS = ("ok", "distance", "area", "measured", "measured_range", "pairs")


def _numbers(report: dict, name: str) -> dict:
    entry = _entry(report, name)
    return {k: entry[k] for k in _NUMBERS if k in entry}


def test_a_measure_is_the_same_from_either_side(tmp_path, monkeypatch):
    """DESIGN 5.2: `contact` and `clearance` relate two names, and
    which is written first changes neither the number nor the verdict."""
    lines = "".join(
        f'mo.assert_{kind}(id = "{kind}_{tag}", outputs = {names}, {bound})\n'
        for kind, bound in (("contact", "tol = 0.3"), ("clearance", "min = 0.3"))
        for tag, names in (("lc", '["l", "c"]'), ("cl", '["c", "l"]'))
    )
    report = _report(tmp_path, monkeypatch, BOXES + lines)
    for kind, ok in (("contact", True), ("clearance", False)):
        one, other = _numbers(report, f"{kind}_lc"), _numbers(report, f"{kind}_cl")
        assert one == other and one["ok"] is ok
        assert one["distance"] == pytest.approx(0.25, abs=1e-6)


def test_a_group_reads_the_same_in_either_order(tmp_path, monkeypatch):
    """DESIGN 5.2: a group stands for the union of its members, so the
    order they are written in changes no measure."""
    lines = (
        'mo.group("lr", ["l", "r"])\n'
        'mo.group("rl", ["r", "l"])\n'
    ) + "".join(
        f'mo.assert_contact(id = "near_{g}", outputs = ["{g}", "c"], tol = 0.3)\n'
        f'mo.assert_extent(id = "low_{g}", outputs = ["{g}"], measure = "min_x", value = -0.5)\n'
        f'mo.assert_extent(id = "each_{g}", outputs = ["{g}"], measure = "size_x", value = 1, every = True)\n'
        for g in ("lr", "rl")
    )
    report = _report(tmp_path, monkeypatch, BOXES + lines)
    for name in ("near", "low", "each"):
        one, other = _numbers(report, f"{name}_lr"), _numbers(report, f"{name}_rl")
        assert one == other and one["ok"] is True
    assert _numbers(report, "near_lr")["distance"] == pytest.approx(0.25, abs=1e-6)


def test_the_rest_of_one_partner_is_that_partner(tmp_path, monkeypatch):
    """DESIGN 5.2: `others` takes every placement outside its subject
    as a partner, so where one is there the entry reads what the pair
    form reads."""
    two = BOXES.replace(BOXES.splitlines(keepends=True)[2], "")
    lines = (
        'mo.assert_clearance(id = "pair", outputs = ["l", "r"], min = 0.1)\n'
        'mo.assert_clearance(id = "rest", outputs = ["l"], others = True, min = 0.1)\n'
    )
    report = _report(tmp_path, monkeypatch, two + lines)
    pair, rest = _entry(report, "pair"), _entry(report, "rest")
    assert pair["ok"] is rest["ok"] is True
    assert pair["distance"] == rest["distance"] == pytest.approx(2.5, abs=1e-6)
    assert (rest["pairs"], rest["nearest"]) == (1, "r/b")


# -- no parent -------------------------------------------------------------------


def test_an_asset_without_parents_reads_as_before(tmp_path, monkeypatch):
    """DESIGN 5.2: an output no parent holds is its one placement, named
    by its own name, so an entry of an asset without parents carries no
    frame, no pair list, and the names it always carried."""
    flat = (
        'tire = mo.transform(mo.box(id = "tire", size = [0.6, 0.6, 0.2]), id = "tire_up", translate = [0, 0.3, 0])\n'
        'rim = mo.transform(mo.box(id = "rim", size = [0.3, 0.3, 0.2]), id = "rim_up", translate = [0, 0.3, 0.19])\n'
        'mo.output("tire", tire)\n'
        'mo.output("rim", rim)\n'
        'mo.output("block", mo.transform(mo.box(id = "block", size = 0.2), id = "block_up", translate = [2, 0.1, 0]))\n'
        'mo.assert_clearance(id = "block_free", outputs = ["block"], others = True, min = 0.5)\n'
    )
    report = _report(tmp_path, monkeypatch, flat + SEAT)
    seat, free, guard = _entry(report, "seat"), _entry(report, "block_free"), _guard(report)
    assert report["ok"] is True
    for entry in (seat, free, guard):
        assert not {"frame", "judged", "measures", "members", "unchecked"} & set(entry)
    assert guard["ceded"] == {"pairs": [["rim", "tire"]]} and guard["pairs"] == 2
    assert (free["pairs"], free["nearest"]) == (2, "tire")
