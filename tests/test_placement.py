"""Placements (DESIGN 4.1): where a parent puts what it holds, the
path that names one placement of an output, and how the names of a
measure resolve over the placements (`core.placement`)."""

import numpy as np
import pytest

from moraine3d.core import placement
from moraine3d.core.placement import ROOT, Tree
from moraine3d.ops import transform


def _parent(children, pivot=(0, 0, 0), translate=None, rotate_deg=(0, 0, 0)):
    pivot = [float(c) for c in pivot]
    return {
        "children": list(children), "pivot": pivot,
        "translate": [float(c) for c in translate] if translate is not None else pivot,
        "rotate_deg": [float(c) for c in rotate_deg],
    }


OUTPUTS = ["tire", "rim", "body"]
# Two wheels of a tire and a rim, a spare of a tire alone, and a body
# no parent holds.
CAR = {
    "left": _parent(["tire", "rim"], translate=[0.8, 0.3, 0]),
    "right": _parent(["tire", "rim"], translate=[-0.8, 0.3, 0]),
    "spare": _parent(["tire"], translate=[0, 0.5, -1], rotate_deg=[90, 0, 0]),
}


def _wrapped(parents: dict) -> dict:
    """The same parents, and everything no parent holds, under one
    parent `car`."""
    tree = Tree(parents, OUTPUTS)
    held = {c for e in parents.values() for c in e["children"]}
    tops = [n for n in parents if len(tree.frame_of(n)) == 1]
    loose = [o for o in OUTPUTS if o not in held]
    return {**parents, "car": _parent(tops + loose, translate=[3, 0, 2], rotate_deg=[0, 40, 0])}


def _under_car(path):
    return ("car", *path)


def _pairs(pairing):
    return [(p.frame, [u.path for u in p.a], [u.path for u in p.b]) for p in pairing.pairs]


def test_a_parent_puts_its_pivot_on_translate_and_turns_about_it():
    """DESIGN 4.1: a parent places what it holds by `T(translate) .
    R(rotate_deg) . T(-pivot)`, the rotation `transform` applies."""
    entry = _parent(["tire"], pivot=[1, 2, 3], translate=[4, 5, 6], rotate_deg=[10, 20, 30])
    m = placement.parent_matrix(entry)
    assert np.allclose(m @ [1, 2, 3, 1], [4, 5, 6, 1], atol=1e-12)
    turn = transform.matrix({"rotate_deg": [10, 20, 30]})
    assert np.array_equal(m[:3, :3], turn[:3, :3])
    still = placement.parent_matrix(_parent(["tire"], pivot=[1, 2, 3], rotate_deg=[0, 90, 0]))
    assert np.allclose(still @ [1, 2, 3, 1], [1, 2, 3, 1], atol=1e-12)


def test_a_placement_is_named_by_its_path():
    """DESIGN 4.1: a placement's path is the parents above it,
    outermost first, then the output; an output no parent holds has
    the path of its name alone, and one a parent holds has no
    placement outside it."""
    tree = Tree(CAR, OUTPUTS)
    assert [p.path for p in tree.placements] == [
        ("body",), ("left", "rim"), ("left", "tire"), ("right", "rim"),
        ("right", "tire"), ("spare", "tire"),
    ]
    assert placement.path_text(("left", "tire")) == "left/tire"
    bare = Tree(None, OUTPUTS)
    assert [p.path for p in bare.placements] == [("body",), ("rim",), ("tire",)]
    assert np.array_equal(bare.placements[0].matrix(), np.eye(4))


def test_a_nested_placement_multiplies_its_parents_outermost_first():
    """DESIGN 4.1: a placement's matrix in a frame is the product of
    the parents below that frame, outermost first."""
    parents = _wrapped(CAR)
    tree = Tree(parents, OUTPUTS)
    leaf = next(p for p in tree.placements if p.path == ("car", "spare", "tire"))
    car, spare = (placement.parent_matrix(parents[n]) for n in ("car", "spare"))
    assert np.array_equal(leaf.matrix(ROOT), car @ spare)
    assert np.array_equal(leaf.matrix(("car",)), spare)
    assert np.array_equal(leaf.matrix(("car", "spare")), np.eye(4))
    assert tree.frame_of("spare") == ("car", "spare")
    assert tree.frames() == [("car", "left"), ("car", "right"), ("car", "spare"), ("car",), ROOT]


@pytest.mark.parametrize("wrap", [False, True], ids=["at_the_root", "under_one_parent"])
def test_names_pair_inside_the_innermost_frame_that_holds_both(wrap):
    """`Tree.pairing`: frames are taken innermost first; a frame with
    one unpaired placement of each name pairs them, a placement with
    no partner in any frame is returned unpaired, and pairs whose
    relative positions are the same are measured once. The root is a
    frame like any other, so one parent over everything changes
    nothing."""
    at = _under_car if wrap else (lambda p: p)
    tree = Tree(_wrapped(CAR) if wrap else CAR, OUTPUTS)
    found = tree.pairing(["tire"], ["rim"])
    assert _pairs(found) == [
        (at(("left",)), [at(("left", "tire"))], [at(("left", "rim"))]),
        (at(("right",)), [at(("right", "tire"))], [at(("right", "rim"))]),
    ]
    assert found.ambiguous is None
    assert found.unpaired == (at(("spare", "tire")),)
    assert [len(g) for g in found.distinct()] == [2]


@pytest.mark.parametrize("wrap", [False, True], ids=["at_the_root", "under_one_parent"])
def test_pairs_placed_differently_are_measured_each(wrap):
    """`Pair.key`: two pairs are the same measure when each side's
    declared matrices, from the frame that paired them down, are
    exactly equal."""
    parents = {
        **CAR,
        "right": _parent(["tire", "hub"], translate=[-0.8, 0.3, 0]),
        "hub": _parent(["rim"], translate=[0, 0.05, 0]),
    }
    at = _under_car if wrap else (lambda p: p)
    tree = Tree(_wrapped(parents) if wrap else parents, OUTPUTS)
    found = tree.pairing(["tire"], ["rim"])
    assert _pairs(found) == [
        (at(("left",)), [at(("left", "tire"))], [at(("left", "rim"))]),
        (at(("right",)), [at(("right", "tire"))], [at(("right", "hub", "rim"))]),
    ]
    assert [len(g) for g in found.distinct()] == [1, 1]
    rim = found.pairs[1].parts(found.pairs[1].b)[0]
    assert rim.output == "rim" and np.array_equal(rim.matrix[:3, 3], [0, 0.05, 0])


@pytest.mark.parametrize("wrap", [False, True], ids=["at_the_root", "under_one_parent"])
def test_two_placements_of_one_name_against_another_are_ambiguous(wrap):
    """`Tree.pairing`: a frame that holds unpaired placements of both
    sides, and two or more of one name, is ambiguous; a parent's name
    in the output's place says which placement is meant."""
    at = _under_car if wrap else (lambda p: p)
    tree = Tree(_wrapped(CAR) if wrap else CAR, OUTPUTS)
    found = tree.pairing(["tire"], ["body"])
    assert found.pairs == ()
    assert found.ambiguous.frame == (at(()) if wrap else ROOT)
    assert found.ambiguous.a == tuple(at((p, "tire")) for p in ("left", "right", "spare"))
    assert found.ambiguous.b == (at(("body",)),)
    named = tree.pairing(["left"], ["body"])
    assert _pairs(named) == [(at(()) if wrap else ROOT, [at(("left",))], [at(("body",))])]
    assert [p.path for p in named.pairs[0].parts(named.pairs[0].a)] == [
        at(("left", "rim")), at(("left", "tire")),
    ]


def test_placements_left_over_pair_further_out():
    """`Tree.pairing`: what is paired is never paired again further
    out, and what is left waits for an outer frame, where one left of
    each name pairs."""
    parents = {**CAR, "shelf": _parent(["rim"], translate=[0, 1, -1])}
    found = Tree(parents, OUTPUTS).pairing(["tire"], ["rim"])
    assert _pairs(found)[-1] == (ROOT, [("spare", "tire")], [("shelf", "rim")])
    assert len(found.pairs) == 3 and found.unpaired == ()
    assert [len(g) for g in found.distinct()] == [2, 1]


def test_a_side_of_several_names_pairs_whole():
    """`Tree.pairing`: a side is the names it stands for, and it pairs
    in the frame where each of them has exactly one unpaired
    placement."""
    found = Tree(CAR, OUTPUTS).pairing(["tire", "rim"], ["body"])
    assert found.ambiguous.frame == ROOT
    lone = {"left": CAR["left"]}
    found = Tree(lone, OUTPUTS).pairing(["tire", "rim"], ["body"])
    assert _pairs(found) == [(ROOT, [("left", "tire"), ("left", "rim")], [("body",)])]


def test_an_outputs_name_is_its_unplaced_form_and_a_parents_what_it_holds():
    """`Tree.subject`: in a measure without a partner an output's name
    is its unplaced form, read once; a parent's name is what it holds,
    its own matrix included, in the frame that holds the parent."""
    parents = _wrapped(CAR)
    tree = Tree(parents, OUTPUTS)
    tire = tree.subject(["tire"])
    assert tire.frame is None
    assert [(p.output, p.path) for p in tire.parts] == [("tire", None)]
    assert np.array_equal(tire.parts[0].matrix, np.eye(4))
    spare = tree.subject(["spare"])
    assert spare.frame == ("car",)
    assert [p.path for p in spare.parts] == [("car", "spare", "tire")]
    assert np.array_equal(spare.parts[0].matrix, placement.parent_matrix(parents["spare"]))
    both = tree.subject(["left", "right"])
    assert both.frame == ("car",) and len(both.parts) == 4
    assert tree.subject(["car"]).frame == ROOT


def test_the_rest_of_a_subject_counts_by_placement():
    """`Tree.against_rest`: the rest of a subject is every placement
    outside it, by path, in the root frame, so another placement of an
    output the subject holds is one of the rest."""
    tree = Tree(CAR, OUTPUTS)
    mine, rest = tree.against_rest(["left"])
    assert [p.path for p in mine] == [("left", "rim"), ("left", "tire")]
    assert [p.path for p in rest] == [
        ("body",), ("right", "rim"), ("right", "tire"), ("spare", "tire"),
    ]
    assert np.array_equal(mine[0].matrix, placement.parent_matrix(CAR["left"]))
    assert tree.shared(["left"], ["tire"]) == [("left", "tire")]
    assert tree.shared(["left"], ["right"]) == []


def test_an_absent_child_is_skipped_and_a_parent_of_none_is_absent():
    """DESIGN 4.1: a parent skips a child that is absent, and is
    absent itself when every child is."""
    tree = Tree(_wrapped(CAR), OUTPUTS, absent=["tire"])
    assert [p.path for p in tree.placements] == [
        ("car", "body"), ("car", "left", "rim"), ("car", "right", "rim"),
    ]
    assert tree.present("left") and not tree.present("spare")
    assert tree.units("spare") == () and tree.units("tire") == ()
    assert ("car", "spare") not in tree.frames()
    assert not Tree(CAR, OUTPUTS, absent=OUTPUTS).placements
