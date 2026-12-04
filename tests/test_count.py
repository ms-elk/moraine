"""The ``count`` assertion (DESIGN 5.2)."""

from support.assert_assets import _dim, _entry, _row_asset_with, _run_asserts


def test_count_value_band_and_plain_mesh(tmp_path, monkeypatch):
    """count: an output's copy count against `value` or an integer
    `min`/`max` band, a plain mesh counting one (DESIGN 5.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    rep = _run_asserts(_row_asset_with(1.5, [
        {"id": "three", "kind": "count", "outputs": ["row"], "value": 3, "owner": "human"},
        {"id": "two", "kind": "count", "outputs": ["row"], "value": 2, "owner": "human"},
        {"id": "least", "kind": "count", "outputs": ["row"], "min": 3, "owner": "agent"},
        {"id": "most", "kind": "count", "outputs": ["row"], "max": 2, "owner": "agent"},
    ]))
    three = _entry(rep, "three")
    assert three["ok"] is True and three["measured"] == 3 and three["value"] == 3
    two = _entry(rep, "two")
    assert two["ok"] is False
    assert "has 3 copies against value 2 (+1 off)" in two["fix"] and "not the number" in two["fix"]
    least = _entry(rep, "least")
    assert least["ok"] is True and least["min"] == 3 and least["max"] is None
    most = _entry(rep, "most")
    assert most["ok"] is False and "above max 2" in most["fix"]
    assert "state the intended count" in most["fix"]
    one = _entry(_dim([
        {"id": "one", "kind": "count", "outputs": ["lower"], "value": 1, "owner": "agent"},
    ]), "one")
    assert one["ok"] is True and one["measured"] == 1
