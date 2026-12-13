"""Parents (DESIGN 4.1, 4.8): the declaration that holds outputs and
other parents and places them, as the recipe states it and the IR
carries it."""

import json

import pytest

from moraine3d.core import asset as asset_mod
from moraine3d.core import irdiff
from moraine3d.errors import AssetError
from support.engine import evaluate_records
from support.recipes import build_recipe, ir, refusal

PARTS = '''mo.output("tire", mo.cylinder(id = "tire", radius = 0.3, height = 0.2))
mo.output("rim", mo.cylinder(id = "rim", radius = 0.2, height = 0.22))
mo.output("body", mo.box(id = "body", size = [1.2, 0.4, 2]))
'''
WHEELS = PARTS + '''mo.parent("left", ["tire", "rim"], translate = [0.8, 0.3, 0])
mo.parent("right", ["tire", "rim"], translate = [-0.8, 0.3, 0])
'''


def _doc(parents: dict, **extra) -> str:
    built = {
        name: {"pivot": [0.0, 0.0, 0.0], "translate": [0.0, 0.0, 0.0],
               "rotate_deg": [0.0, 0.0, 0.0], **entry}
        for name, entry in parents.items()
    }
    return json.dumps({
        "build_version": "test",
        "nodes": [
            {"id": "tire", "op": "box", "params": {"size": 1.0}},
            {"id": "rim", "op": "box", "params": {"size": 0.5}},
        ],
        "outputs": {"tire": "tire", "rim": "rim"},
        "parents": built,
        **extra,
    })


def test_the_declaration_is_written_with_every_key(tmp_path):
    """DESIGN 4.1: root `parents` holds each parent with its children
    and its placement, every key written, one parent per line. DESIGN
    4.8: `pivot` defaults to the origin, `translate` to the pivot, and
    `rotate_deg` to no turn."""
    result = build_recipe(tmp_path, PARTS + (
        'mo.parent("left", ["tire", "rim"], translate = [1, 0, 0])\n'
        'mo.parent("door", ["body"], pivot = [0.6, 0, 1], rotate_deg = [0, 30, 0])\n'
    ))
    doc = ir(result)
    assert doc["parents"] == {
        "left": {"children": ["tire", "rim"], "pivot": [0.0, 0.0, 0.0],
                 "translate": [1.0, 0.0, 0.0], "rotate_deg": [0.0, 0.0, 0.0]},
        "door": {"children": ["body"], "pivot": [0.6, 0.0, 1.0],
                 "translate": [0.6, 0.0, 1.0], "rotate_deg": [0.0, 30.0, 0.0]},
    }
    assert list(doc) == [k for k in asset_mod.ROOT_KEY_ORDER if k in doc]
    text = result.target.text
    assert sum(line.startswith(('"left"', '"door"')) for line in text.splitlines()) == 2
    assert asset_mod.dumps(asset_mod.loads(text)) == text


def test_evaluation_ignores_the_declaration(tmp_path, monkeypatch):
    """DESIGN 4.1: evaluation and the cache ignore root `parents`; an
    output's value is its unplaced form."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    bare = evaluate_records(build_recipe(tmp_path / "a", PARTS).target.asset)
    held = evaluate_records(build_recipe(tmp_path / "b", WHEELS).target.asset)
    assert {n: (r.key, r.result_hash) for n, r in held.items()} == {
        n: (r.key, r.result_hash) for n, r in bare.items()
    }


def test_an_output_is_held_by_several_parents_and_at_several_depths(tmp_path):
    """DESIGN 4.1: an output may be held by several parents, each
    holding one placement of it, and a parent by one parent at most."""
    result = build_recipe(tmp_path, WHEELS + (
        'mo.parent("axle", ["left", "right", "tire"])\n'
        'mo.parent("car", ["axle", "body", "tire"])\n'
    ))
    assert ir(result)["parents"]["car"]["children"] == ["axle", "body", "tire"]


def test_a_knob_turns_a_parent(tmp_path):
    """DESIGN 4.8: a placement takes numbers the recipe computed, so a
    knob's value reaches it as any value does, and the IR holds the
    number the build resolved."""
    text = 'steer = mo.param("steer", 20, min = -40, max = 40)\n' + PARTS + (
        'mo.parent("left", ["tire", "rim"], rotate_deg = [0, steer, 0])\n'
    )
    assert ir(build_recipe(tmp_path, text))["parents"]["left"]["rotate_deg"] == [0.0, 20.0, 0.0]
    turned = build_recipe(tmp_path, text, offered={"steer": -5}, write=False)
    assert ir(turned)["parents"]["left"]["rotate_deg"] == [0.0, -5.0, 0.0]


def test_a_changed_parent_shows_in_the_build_diff(tmp_path):
    """DESIGN 6: `build --diff` names the declarations that changed."""
    old = build_recipe(tmp_path / "a", WHEELS)
    new = build_recipe(tmp_path / "b", WHEELS.replace("[-0.8, 0.3, 0]", "[-0.9, 0.3, 0]"))
    diff = irdiff.asset_diff(old.target.asset, new.target.asset)
    assert diff.declarations == ["parents"]
    assert diff.outputs_dirty == []


REFUSED = {
    "no_children": (
        'mo.parent("left", [])\n', "bad_parent", "1 or more children"),
    "a_child_twice": (
        'mo.parent("left", ["tire", "rim", "tire"])\n', "bad_parent", "holds 'tire' twice"),
    "two_holders": (
        'mo.parent("hub", ["rim"])\n'
        'mo.parent("left", ["tire", "hub"])\n'
        'mo.parent("right", ["tire", "hub"])\n',
        "bad_parent", "held by both 'left' and 'right'"),
    "a_cycle": (
        'mo.parent("a", ["tire", "b"])\n'
        'mo.parent("b", ["rim", "c"])\n'
        'mo.parent("c", ["a"])\n',
        "bad_parent", "cycle"),
    "itself": (
        'mo.parent("a", ["tire", "a"])\n', "bad_parent", "cycle: a -> a"),
    "an_unknown_child": (
        'mo.parent("left", ["tire", "hubcap"])\n', "bad_parent", "unknown child 'hubcap'"),
    "a_group_as_a_child": (
        'mo.group("wheel", ["tire", "rim"])\n'
        'mo.parent("left", ["wheel"])\n',
        "bad_parent", "holds the group 'wheel'"),
    "an_outputs_name": (
        'mo.parent("body", ["tire"])\n', "bad_parent", "collides with output 'body'"),
    "an_outputs_name_in_another_case": (
        'mo.parent("Body", ["tire"])\n', "bad_parent", "collides with output 'body'"),
    "a_groups_name": (
        'mo.group("wheel", ["tire", "rim"])\n'
        'mo.parent("wheel", ["tire"])\n',
        "bad_parent", "collides with group 'wheel'"),
    "a_parents_name_in_another_case": (
        'mo.parent("left", ["tire"])\n'
        'mo.parent("LEFT", ["rim"])\n',
        "bad_parent", "collides with parent 'left'"),
    "declared_twice": (
        'mo.parent("left", ["tire"])\n'
        'mo.parent("left", ["rim"])\n',
        "bad_parent", "declared twice"),
    "a_name_no_export_can_carry": (
        'mo.parent("left wheel", ["tire"])\n', "bad_parent", "must match"),
    "a_node_as_the_name": (
        'mo.parent(mo.box(id = "b", size = 1), ["tire"])\n', "bad_parent", "must match"),
    "a_node_as_a_child": (
        'mo.parent("left", [mo.box(id = "b", size = 1)])\n',
        "bad_declaration", "holds its children by name"),
    "a_pivot_of_two_numbers": (
        'mo.parent("left", ["tire"], pivot = [0, 1])\n', "bad_parent", "'pivot' must be [x, y, z]"),
    "a_turn_that_is_one_number": (
        'mo.parent("left", ["tire"], rotate_deg = 90)\n',
        "bad_parent", "'rotate_deg' must be [x, y, z]"),
    "a_scale": (
        'mo.parent("left", ["tire"], scale = 2)\n', "bad_declaration", "scale"),
    "a_pivot_past_the_reach": (
        'mo.parent("left", ["tire"], pivot = [0, -1.1e6, 0])\n',
        "bad_parent", "parent 'left' reaches past 1,000,000 m from the asset's origin: 'pivot'"),
    "a_translate_past_the_reach": (
        'mo.parent("left", ["tire"], translate = [8e5, 8e5, 0])\n',
        "bad_parent", "parent 'left' reaches past 1,000,000 m from the asset's origin: 'translate'"),
    "a_pivot_a_millimeter_past_the_reach": (
        'mo.parent("left", ["tire"], pivot = [1000000.001, 0, 0], translate = [0, 0, 0])\n',
        "bad_parent", "parent 'left' reaches past 1,000,000 m from the asset's origin: 'pivot'"),
    "a_translate_a_millimeter_past_the_reach": (
        'mo.parent("left", ["tire"], translate = [0, 0, -1000000.001])\n',
        "bad_parent", "parent 'left' reaches past 1,000,000 m from the asset's origin: 'translate'"),
    "a_reach_the_parents_above_add_up_to": (
        'mo.parent("inner", ["tire"], translate = [6e5, 0, 0])\n'
        'mo.parent("outer", ["inner"], translate = [6e5, 0, 0])\n',
        "bad_parent", "parent 'inner' reaches past 1,000,000 m"),
    "a_reach_that_comes_back": (
        'mo.parent("d", ["tire"], translate = [-8e5, 0, 0])\n'
        'mo.parent("c", ["d"], translate = [-8e5, 0, 0])\n'
        'mo.parent("b", ["c"], translate = [8e5, 0, 0])\n'
        'mo.parent("a", ["b"], translate = [8e5, 0, 0])\n',
        "bad_parent", "parent 'b' reaches past 1,000,000 m"),
    "numbers_that_cancel": (
        'mo.parent("inner", ["tire"], translate = [1e16, 0, 0])\n'
        'mo.parent("outer", ["inner"], pivot = [1e16, 0, 0], translate = [0, 0, 0])\n',
        "bad_parent", "parent 'outer' reaches past 1,000,000 m from the asset's origin: 'pivot'"),
    "a_placement_that_overflows": (
        'mo.parent("inner", ["tire"], translate = [1e308, 0, 0])\n'
        'mo.parent("outer", ["inner"], translate = [1e308, 0, 0])\n',
        "bad_parent", "parent 'outer' reaches past 1,000,000 m"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_parent_the_tree_cannot_hold_is_refused(tmp_path, case):
    """DESIGN 4.1: a parent holds one or more distinct children, each
    an output or another parent; a parent is held by one parent at
    most and never by itself; its name shares the namespace of outputs
    and groups; its placement is three vectors, with no scale; and
    its `pivot` and `translate`, as declared and as the parents above
    place them, lie within 1e6 m of the asset's origin.
    DESIGN 8.2: the refusal states what failed and the fix."""
    lines, code, said = REFUSED[case]
    e = refusal(tmp_path, PARTS + lines)
    assert e.code == code and said in e.message, e.message
    assert e.detail["site"].startswith("asset.star:")
    json.dumps(e.to_dict())


def test_a_parent_at_the_reach_is_held(tmp_path):
    """DESIGN 4.1: a parent reaches 1e6 m from the asset's origin and
    no further, the distance the straight one, so a parent above that
    only turns keeps what it holds within reach: a composed position
    is refused past the rounding of the turns above it."""
    lines = (
        'mo.parent("left", ["tire"], translate = [1e6, 0, 0])\n'
        'mo.parent("turned", ["left"], rotate_deg = [0, 0, 2])\n'
        'mo.parent("again", ["turned"], rotate_deg = [10, 45, 80])\n'
    )
    built = ir(build_recipe(tmp_path, PARTS + lines))
    assert set(built["parents"]) == {"left", "turned", "again"}


def test_a_requirements_file_declares_no_parent(tmp_path):
    """DESIGN 4.8: a parent is declared in the asset file, as the
    outputs it holds are."""
    e = refusal(tmp_path, PARTS, files={
        "asset.requirements.star": 'mo.parent("left", ["tire", "rim"])\n',
    })
    assert e.code == "requirements_builtin"
    assert "mo.parent" in e.message and "asset.star" in e.message


def test_a_child_under_a_condition_is_held_under_it(tmp_path):
    """DESIGN 4.8: a name nothing declares fails the build in an asset
    file, so a parent holds a conditional output under the output's
    own condition, whatever the requirements file names."""
    text = 'spare = mo.param("spare", False)\n' + PARTS + (
        'if spare:\n'
        '    mo.output("spare_tire", mo.box(id = "spare_tire", size = 0.2))\n'
        'mo.parent("boot", ["rim"] + ["spare_tire"]{cond})\n'
    )
    requirement = {"asset.requirements.star": (
        'mo.optional(["spare_tire"], "spare")\n'
        'mo.assert_extent(id = "spare_fits", outputs = ["spare_tire"], measure = "size_x", max = 1)\n'
    )}
    e = refusal(tmp_path / "a", text.format(cond=""), files=requirement)
    assert e.code == "bad_parent" and "unknown child 'spare_tire'" in e.message
    assert "same condition" in e.message
    held = text.replace('+ ["spare_tire"]{cond}', '+ (["spare_tire"] if spare else [])')
    doc = ir(build_recipe(tmp_path / "b", held, files=requirement))
    assert doc["parents"]["boot"]["children"] == ["rim"]
    assert doc["absent"] == ["spare_tire"]


def test_optional_names_a_parent(tmp_path):
    """DESIGN 5.2: `mo.optional` names the outputs, groups, or parents
    that may be absent while the knob is off. A parent the asset
    declares is no absent name; one it does not declare is."""
    text = 'spare = mo.param("spare", True)\n' + PARTS + (
        'if spare:\n'
        '    mo.parent("boot", ["tire"])\n'
    )
    files = {"asset.requirements.star": 'mo.optional(["boot"], "spare")\n'}
    on = ir(build_recipe(tmp_path / "a", text, files=files))
    assert on["optional"] == {"boot": "spare"} and "absent" not in on
    off = ir(build_recipe(tmp_path / "b", text.replace("True", "False"), files=files))
    assert off["optional"] == {"boot": "spare"} and off["absent"] == ["boot"]
    assert "parents" not in off
    assert asset_mod.loads(json.dumps(on)).optional == {"boot": "spare"}


def test_an_assert_and_a_group_take_a_parent(tmp_path):
    """DESIGN 5.2: an entry takes a parent's name where it takes an
    output's. DESIGN 4.1: a group's member is an output or a parent.
    Either file declares both."""
    lines = (
        'mo.group("pair", ["left", "body"])\n'
        'mo.assert_extent(id = "wide", outputs = ["left"], measure = "size_x", max = 1)\n'
    )
    for files in ({}, {"asset.requirements.star": lines}):
        text = WHEELS + ("" if files else lines)
        doc = ir(build_recipe(tmp_path / ("human" if files else "agent"), text, files=files))
        assert doc["groups"] == {"pair": ["left", "body"]}
        assert doc["asserts"][0]["outputs"] == ["left"]
        assert doc["asserts"][0]["owner"] == ("human" if files else "agent")


LOADED = {
    "no_children": ({"left": {"children": []}}, "1 or more children"),
    "a_child_twice": ({"left": {"children": ["tire", "tire"]}}, "twice"),
    "an_unknown_child": ({"left": {"children": ["hubcap"]}}, "unknown child"),
    "two_holders": (
        {"hub": {"children": ["rim"]}, "a": {"children": ["hub"]},
         "b": {"children": ["hub"]}},
        "held by both"),
    "a_cycle": (
        {"a": {"children": ["b"]}, "b": {"children": ["a"]}}, "cycle"),
    "an_outputs_name": ({"Tire": {"children": ["rim"]}}, "collides with output 'tire'"),
    "a_missing_key": (
        {"left": {"children": ["tire"], "pivot": None}}, "'pivot' must be [x, y, z]"),
    "a_component_that_is_no_number": (
        {"left": {"children": ["tire"], "translate": [0.0, "1", 0.0]}},
        "'translate' must be [x, y, z]"),
    "a_translate_past_the_reach": (
        {"left": {"children": ["tire"], "translate": [1.1e6, 0.0, 0.0]}},
        "parent 'left' reaches past 1,000,000 m"),
    "a_translate_a_millimeter_past_the_reach": (
        {"left": {"children": ["tire"], "translate": [1000000.001, 0.0, 0.0]}},
        "parent 'left' reaches past 1,000,000 m from the asset's origin: 'translate'"),
    "a_pivot_a_millimeter_past_the_reach": (
        {"left": {"children": ["tire"], "pivot": [0.0, 1000000.001, 0.0]}},
        "parent 'left' reaches past 1,000,000 m from the asset's origin: 'pivot'"),
    "a_reach_the_parents_above_add_up_to": (
        {"inner": {"children": ["tire"], "translate": [6e5, 0.0, 0.0]},
         "outer": {"children": ["inner"], "translate": [6e5, 0.0, 0.0]}},
        "parent 'inner' reaches past 1,000,000 m"),
    "numbers_that_cancel": (
        {"inner": {"children": ["tire"], "translate": [1e16, 0.0, 0.0]},
         "outer": {"children": ["inner"], "pivot": [1e16, 0.0, 0.0],
                   "translate": [0.0, 0.0, 0.0]}},
        "parent 'outer' reaches past 1,000,000 m"),
}


@pytest.mark.parametrize("case", LOADED)
def test_an_ir_read_as_it_is_gets_the_same_checks(case):
    """DESIGN 4.1: the format rules of root `parents` hold for an IR
    however it was written, so reading one checks its tree as the
    build does, down to how far every parent reaches."""
    parents, said = LOADED[case]
    with pytest.raises(AssetError) as e:
        asset_mod.loads(_doc(parents))
    assert e.value.code == "bad_parent" and said in e.value.message, e.value.message


def test_an_ir_entry_holds_exactly_its_keys():
    """DESIGN 4.1: an entry holds `children`, `pivot`, `translate`, and
    `rotate_deg`, every key written."""
    doc = json.loads(_doc({"left": {"children": ["tire"]}}))
    del doc["parents"]["left"]["rotate_deg"]
    with pytest.raises(AssetError) as e:
        asset_mod.loads(json.dumps(doc))
    assert e.value.code == "bad_parent" and "exactly" in e.value.message
    doc["parents"] = {}
    with pytest.raises(AssetError) as e:
        asset_mod.loads(json.dumps(doc))
    assert e.value.code == "bad_parent" and "omit the key" in e.value.message


def test_an_absent_name_is_no_parents(tmp_path):
    """DESIGN 4.1: root `absent` lists the names nothing declares."""
    with pytest.raises(AssetError) as e:
        asset_mod.loads(_doc({"left": {"children": ["tire"]}}, absent=["left"]))
    assert e.value.code == "bad_absent"
