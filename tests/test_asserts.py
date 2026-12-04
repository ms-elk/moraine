"""Rules every assert kind shares (DESIGN 5.2): parsing, ownership,
tolerance keys, and serialization.
"""

import json

import pytest

from moraine3d.core import asset as asset_mod
from moraine3d.errors import AssetError
from moraine3d.verify.validate import check_asserts
from support.assert_assets import _parse_asset
from support.parts import _box


@pytest.mark.parametrize(
    "mutate,code",
    [
        (lambda d: d["asserts"].append(dict(d["asserts"][0])), "duplicate_assert_id"),
        (lambda d: d["asserts"][0].update(kind="no_gap"), "bad_assert_kind"),
        # The overlap guard is built in: an authored no_overlap entry is
        # refused with the redirect to `embedded`, and the guard's report
        # id is reserved.
        (lambda d: d["asserts"][0].update(kind="no_overlap", outputs="all"),
         "bad_assert_kind"),
        (lambda d: d["asserts"][0].update(id="no_overlap"), "bad_assert_id"),
        (lambda d: d["asserts"][0].update(outputs=["lower", "ghost"]), "bad_assert_outputs"),
        (lambda d: d["asserts"][0].update(kind="contact", outputs="some"),
         "bad_assert_outputs"),
        # `volume_tol` left the vocabulary with the authored no_overlap.
        (lambda d: d["asserts"][0].update(volume_tol=1e-9), "bad_assert"),
        # A band edge at or below the defect floor could never be policed.
        (lambda d: d["asserts"][0].update(min=5e-6), "bad_assert"),
        (lambda d: d["asserts"][0].update(max=1e-5), "bad_assert"),
        (lambda d: d["asserts"][0].update(owner="tool"), "bad_assert"),
        (lambda d: d["asserts"][0].pop("owner"), "bad_assert"),
        (lambda d: d["asserts"][0].update(note="hi"), "bad_assert"),
        (lambda d: d["asserts"][0].pop("id"), "bad_assert_id"),
        # Distance kinds take exactly two named outputs, never "all"
        # (DESIGN 5.2), and a zero clearance asserts nothing.
        (lambda d: d["asserts"][0].update(kind="contact", outputs="all"),
         "bad_assert_outputs"),
        (lambda d: d["asserts"][0].update(kind="clearance", outputs="all"),
         "bad_assert_outputs"),
        (lambda d: d["asserts"][0].update(kind="clearance", min=0),
         "bad_assert"),
        # 'self' never applies to contact, and when present must be JSON
        # true (absence is the off state — one spelling per meaning).
        (lambda d: d["asserts"][0].update(kind="contact", self=True),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(kind="clearance", self=False),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(kind="clearance", self="yes"),
         "bad_assert"),
        # The dimension kinds (DESIGN 5.2): one subject, one measure
        # token, one judgment — value (+ tol) or a band, never both or
        # neither; count is integers of copies and takes no tol.
        (lambda d: d["asserts"][0].update(kind="extent", outputs=["lower"], value=1.0),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(
            kind="extent", outputs=["lower"], measure="size_w", value=1.0), "bad_assert"),
        (lambda d: d["asserts"][0].update(
            kind="extent", outputs=["lower"], measure="size_x", value=1.0, min=0.5),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(kind="extent", outputs=["lower"], measure="size_x"),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(
            kind="extent", outputs=["lower"], measure="size_x", tol=0.1, min=0.5),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(
            kind="extent", outputs=["lower"], measure="size_x", value=1.0, tol=-1),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(kind="extent", measure="size_x", value=1.0),
         "bad_assert_outputs"),
        (lambda d: d["asserts"][0].update(
            kind="extent", outputs=["lower"], faces=["lower", "top"], measure="size_x",
            value=1.0), "bad_assert_outputs"),
        (lambda d: (d["asserts"][0].pop("outputs"), d["asserts"][0].update(
            kind="extent", faces=[["lower", "top"], ["upper", "top"]], measure="size_x",
            value=1.0)), "bad_assert_faces"),
        (lambda d: d["asserts"][0].update(kind="count", outputs=["lower"], value=2, tol=1),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(kind="count", outputs=["lower"], value=2.5),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(kind="count", outputs=["lower"], value=True),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(kind="count", outputs=["lower"], min=2, max=2),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(kind="count", outputs=["lower"], min=-1),
         "bad_assert"),
        (lambda d: d["asserts"][0].update(kind="contact", measure="size_x"), "bad_assert"),
        (lambda d: d["asserts"][0].update(kind="clearance", value=1.0), "bad_assert"),
    ],
)
def test_assert_parse_rejects(mutate, code):
    doc = json.loads(_parse_asset())
    mutate(doc)
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert exc.value.code == code


def test_legacy_no_overlap_entry_gets_the_retirement_message_first():
    """An authored no_overlap entry is refused by the one message that
    states its fix — removal and `embedded` — ahead of the key and id
    gates (DESIGN 8.2: the shortest path to a fix), whatever legacy keys
    or id it carries."""
    doc = json.loads(_parse_asset())
    doc["asserts"][0] = {"id": "no_overlap", "kind": "no_overlap",
                         "outputs": "all", "volume_tol": 1e-6, "owner": "human"}
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert exc.value.code == "bad_assert_kind"
    assert "built in" in str(exc.value) and "embedded" in str(exc.value)
    # The guard holds the requirement at owner human, so the refusal
    # says the deletion it forces needs no approval round (DESIGN 4.1).
    assert "owner 'human'" in str(exc.value) and "no approval" in str(exc.value)


def test_asserts_serialize_one_per_line():
    sc = asset_mod.loads(_parse_asset())
    text = asset_mod.dumps(sc)
    assert '"asserts": [' in text
    line = next(l for l in text.splitlines() if l.startswith('{"id": "seam"'))
    assert asset_mod.loads(text).asserts == sc.asserts
    assert json.loads(line)["kind"] == "embedded"


def test_tol_keys_are_unit_stable_per_kind():
    """`tol`, `min`, `max`, and `value` are meters on every length
    kind, and on `count` integers of what the entry names (DESIGN 5.2):
    value errors name the unit, and a misplaced key's refusal names the
    right key."""
    doc = json.loads(_parse_asset())
    doc["asserts"][0].update(kind="contact", tol=-1)
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert "tolerance, m)" in str(exc.value)

    doc = json.loads(_parse_asset())
    doc["asserts"][0].update(kind="extent", outputs=["lower"], measure="size_x",
                             value=1.0, tol=-1)
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert "around 'value', m)" in str(exc.value)

    doc = json.loads(_parse_asset())
    doc["asserts"][0].update(kind="count", outputs=["lower"], min=-1)
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert "(copies)" in str(exc.value)

    doc = json.loads(_parse_asset())
    doc["asserts"][0].update(kind="count", outputs=["lower"], value=2, tol=1)
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert "no tolerance on a count" in str(exc.value)

    doc = json.loads(_parse_asset())
    doc["asserts"][0].update(min=-1)
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert "penetration-depth band, m" in str(exc.value)

    doc = json.loads(_parse_asset())
    doc["asserts"][0].update(tol=0.01)  # embedded takes the band, not tol
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert "'min'/'max'" in str(exc.value)

    doc = json.loads(_parse_asset())
    doc["asserts"][0].update(kind="contact", min=0.001)
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert "bound for clearance" in str(exc.value) and "takes 'tol'" in str(exc.value)


def test_assert_owner_required_never_defaulted():
    """Ownership is explicit (DESIGN 5.2): an entry without `owner` is a
    parse error naming both owners — a default of agent would silently
    make a forgotten human requirement agent-editable."""
    doc = json.loads(_parse_asset())
    del doc["asserts"][0]["owner"]
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(json.dumps(doc))
    assert exc.value.code == "bad_assert"
    msg = str(exc.value)
    assert "owner" in msg and "human" in msg and "agent" in msg


def test_check_asserts_unknown_kind_is_loud():
    """A kind that parses (future vocabulary) but has no evaluation branch
    must raise, never fall through to another kind's semantics — the
    silent-pick class the vocabulary exists to prevent (DESIGN 5.2)."""
    from moraine3d.verify.validate import check_asserts

    values = {"a": _box([1.0, 1.0, 1.0]), "b": _box([1.0, 1.0, 1.0])}
    with pytest.raises(ValueError, match="unhandled assert kind"):
        check_asserts(
            values,
            [{"id": "x", "kind": "symmetry", "outputs": ["a", "b"],
              "owner": "agent"}],
        )


def test_check_asserts_unknown_kind_is_still_loud():
    """A parsed-but-unhandled kind must never fall through to another
    kind's semantics (the silent-pick class)."""
    with pytest.raises(ValueError):
        check_asserts({}, [{"id": "x", "kind": "mystery", "outputs": ["a", "b"],
                            "owner": "agent"}])
