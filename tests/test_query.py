"""``moraine query`` and the per-kind output query behind it (DESIGN 6)."""

import json

import numpy as np
import pytest

from moraine3d.app.cli import main
from moraine3d.core import predicates
from support import flatten
from support.assert_assets import TAGGED_ASSET
from support.parts import _box


def test_output_query_dispatches_per_kind():
    """One output's answer to a predicate dispatches on the value's kind:
    an image is skipped (face predicates apply to meshes), an instanced
    output is read on its prototype in its local frame — the same frame
    `tag` uses — and says so, a plain mesh is summarized directly (Face
    predicates contract)."""
    from moraine3d.core.mesh import Image, Instances

    pred = {"normal_y": {"gt": 0.9}}
    m = _box([1.0, 2.0, 3.0])
    plain = predicates.output_query(m, pred)
    assert plain["matched"] == 2 and plain["faces"] == len(m.faces)
    inst = predicates.output_query(
        Instances(prototype=m, transforms=np.stack([np.eye(4)] * 3)), pred
    )
    assert inst["matched"] == 2
    assert inst["instanced"] == 3
    assert inst["frame"].startswith("prototype")
    img = predicates.output_query(
        Image(pixels=np.zeros((2, 2, 3), dtype=np.float32)), pred
    )
    assert "skipped" in img and "matched" not in img


def test_query_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "stack.mora").write_text(TAGGED_ASSET, encoding="utf-8")
    flatten.write_project(proj, proj)

    rc = main(["query", str(proj), "--select", '{"center_y": {"gt": 1.0}}'])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    # The base ends at y=1.0; only the placed crate has faces above it.
    assert out["outputs"]["base"]["matched"] == 0
    crate = out["outputs"]["crate"]
    assert 0 < crate["matched"] <= 12
    assert crate["bounds"]["min"][1] >= 1.0 - 1e-6

    rc = main(["query", str(proj), "--select", "{bad json"])
    assert rc == 1
    err = json.loads(capsys.readouterr().out)
    assert err["error"]["code"] == "bad_predicate"

    rc = main(
        ["query", str(proj), "--select", '{"height": {"gt": 0}}']
    )
    assert rc == 1
    err = json.loads(capsys.readouterr().out)
    assert err["error"]["code"] == "bad_predicate"
    assert "known fields" in err["error"]["message"]


def test_query_reads_a_tags_faces_and_their_centroid(tmp_path, monkeypatch, capsys):
    """DESIGN 6: `query --group` answers for the faces a tag caught,
    alone or narrowed by `--select`, and every answer holds the
    matched faces' area-weighted `centroid`, the origin `place`
    anchors on (DESIGN 5.1). An output without the tag is skipped with
    what it carries, and the others still answer."""
    from support.recipes import write_files

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = (
        'slab = mo.transform(mo.box(id = "slab_box", size = [2.0, 0.2, 1.0]),'
        ' id = "slab_up", translate = [0.5, 0.1, 0])\n'
        'slab = mo.tag(slab, id = "slab", name = "top", select = {"normal_y": {"gt": 0.9}})\n'
        'mo.output("slab", slab)\n'
        'mo.output("post", mo.transform(mo.box(id = "post_box", size = [0.1, 1, 0.1]),'
        ' id = "post", translate = [3, 0.5, 0]))\n'
    )
    project = write_files(tmp_path / "proj", {"asset.star": asset})
    assert main(["query", str(project), "--tag", "top"]) == 0
    out = json.loads(capsys.readouterr().out)["outputs"]
    assert out["slab"]["matched"] == 2 and out["slab"]["area"] == 2.0
    assert out["slab"]["centroid"] == [0.5, 0.2, 0.0]
    assert out["post"]["skipped"].startswith("no tag 'top'; it carries no tags")

    assert main(["query", str(project), "--tag", "top",
                     "--select", '{"center_x": {"gt": 100}}']) == 0
    narrowed = json.loads(capsys.readouterr().out)["outputs"]["slab"]
    assert narrowed["matched"] == 0 and "centroid" not in narrowed

    assert main(["query", str(project), "--select", '{"normal_y": {"gt": 0.9}}',
                     "--output", "post"]) == 0
    post = json.loads(capsys.readouterr().out)["outputs"]["post"]
    assert post["centroid"] == [3.0, 1.0, 0.0]
    assert main(["query", str(project)]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "bad_predicate"


def test_the_queried_centroid_is_where_place_anchors(tmp_path, monkeypatch, capsys):
    """DESIGN 5.1, 6: the `centroid` `query --tag` reports is the origin
    `place` anchors on, so a part placed with no offset stands on it.
    On an arrayed anchor `--instance` reads the copy in the world, the
    frame `place` takes it in, where the default answer is the
    prototype's own. A tag no output carries is an error."""
    from support.recipes import write_files

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = (
        'step = mo.transform(mo.box(id = "step_box", size = [1.0, 0.2, 0.4]),'
        ' id = "step_up", translate = [0.3, 0.1, 0])\n'
        'step = mo.tag(step, id = "step", name = "top", select = {"normal_y": {"gt": 0.9}})\n'
        'steps = mo.array(step, id = "steps", count = 3, step_translate = [2.0, 0.5, 0])\n'
        'mo.output("steps", steps)\n'
        'post = mo.place(steps, mo.box(id = "post_box", size = [0.1, 1, 0.1]),'
        ' id = "post", anchor = "top", instance = 2)\n'
        'mo.output("post", post)\n'
    )
    project = write_files(tmp_path / "proj", {"asset.star": asset})
    assert main(["query", str(project), "--tag", "top", "--output", "steps"]) == 0
    local = json.loads(capsys.readouterr().out)["outputs"]["steps"]
    assert local["centroid"] == [0.3, 0.2, 0.0] and local["frame"].startswith("prototype")
    assert main(["query", str(project), "--tag", "top", "--instance", "2",
                 "--output", "steps"]) == 0
    copy = json.loads(capsys.readouterr().out)["outputs"]["steps"]
    assert copy["centroid"] == [4.3, 1.2, 0.0] and copy["frame"] == "copy 2 (world)"
    assert copy["bounds"]["min"] == [3.8, 1.2, -0.2]

    assert main(["stats", str(project)]) == 0
    post = json.loads(capsys.readouterr().out)["outputs"]["post"]["bounds"]
    stands_at = [(post["min"][0] + post["max"][0]) / 2, post["min"][1],
                 (post["min"][2] + post["max"][2]) / 2]
    assert stands_at == pytest.approx(copy["centroid"], abs=1e-6)

    assert main(["query", str(project), "--tag", "top", "--instance", "9",
                 "--output", "steps"]) == 0
    assert "skipped" in json.loads(capsys.readouterr().out)["outputs"]["steps"]
    assert main(["query", str(project), "--tag", "top",
                 "--select", '{"center_x": {"gt": 0.3}}', "--output", "steps"]) == 0
    half = json.loads(capsys.readouterr().out)["outputs"]["steps"]
    assert half["matched"] == 1
    assert main(["query", str(project), "--tag", "tpo"]) == 1
    err = json.loads(capsys.readouterr().out)["error"]
    assert err["code"] == "unknown_tag" and err["detail"]["tags"] == ["top"]


def test_query_reads_instanced_outputs_on_the_prototype(tmp_path, monkeypatch, capsys):
    """`moraine query` on an instanced output evaluates the predicate on the
    prototype in its local frame — the same frame `tag` uses — and says so
    (Face predicates contract)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    project = tmp_path / "q"
    project.mkdir()
    (project / "q.mora").write_text(json.dumps({
        "build_version": "fixture",
        "nodes": [
            {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
            {"id": "a1", "op": "array", "inputs": ["b1"],
             "params": {"count": 3, "step_rotate_deg": [0.0, 0.0, 90.0]}},
        ],
        "outputs": {"row": "a1"},
        "checks": {"row": {"not_sunk": False}},
    }), encoding="utf-8")
    flatten.write_project(project, project)
    rc = main(["query", str(project), "--output", "row", "--select",
               json.dumps({"normal_y": {"gt": 0.9}})])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    row = out["outputs"]["row"]
    assert row["instanced"] == 3
    assert row["frame"].startswith("prototype")
    assert row["matched"] == 2
