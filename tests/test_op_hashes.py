"""Frozen result hashes (DESIGN 4.5): an operator's output for fixed
params, pinned so a change of output semantics cannot land unseen.
"""

import pytest

from moraine3d.engine.evaluator import OpContext
from moraine3d.ops import bevel, box, cylinder, grid, noise_displace, scatter, unwrap
from support.parts import _unwrap_subject


def test_scatter_result_hash_frozen():
    """Frozen at scatter op_impl_version 3 — a change here means bump
    (DESIGN 4.5): the node-salted streams (hash(seed, node_id, index))
    and the transform construction are pinned across runs by the result
    hash, not only in-process. Captured on one x86-64 platform; the output is IEEE float arithmetic
    only, so any conformant platform must reproduce it bit-for-bit — a
    mismatch is a semantics change or a determinism gap (DESIGN 4.4),
    never noise."""
    assert scatter.OP_IMPL_VERSION == 3
    proto = box.evaluate([], {"size": [0.1, 0.1, 0.1]}, None)
    target = grid.evaluate([], {"size": [2.0, 2.0]}, None)
    inst = scatter.evaluate([target, proto], {"count": 20, "seed": 1}, OpContext("sc01"))
    assert inst.result_hash() == (
        "af729edf598b7c8431ef656190ac41358d9c843cae6a8072e9cea8fd6dec9edc"
    )


def test_bevel_result_hash_frozen():
    """Frozen at bevel op_impl_version 4 — a change here means bump
    (DESIGN 4.5). Version 4 collapses edges of no length and returns a
    mesh that held none as it was, so these two, which passed the
    post-conditions under version 3, carry their hashes over. Captured on
    one x86-64 platform, and unlike the scatter hash it also pins the
    vertex and triangle order the manifold3d kernel emits: a mismatch
    on another platform or kernel release, with the golden bevel tests
    green, is that order alone, and is answered by freezing again."""
    assert bevel.OP_IMPL_VERSION == 4
    b = bevel.evaluate([box.evaluate([], {}, None)], {"width": 0.1}, None)
    assert b.result_hash() == (
        "30998d5cea535fa8558f5c53d574b16431ee1a970f6e7a0e40598abcdd5ecb09"
    )
    c = cylinder.evaluate([], {"segments": 32}, None)
    r = bevel.evaluate([c], {"width": 0.02, "angle_min_deg": 10.0}, None)
    assert r.result_hash() == (
        "ea481e4e35221edb7e6cf3ead33f9e49714ede976f04c1ecf9fb0058d00a0dfd"
    )


def test_noise_displace_result_hash_frozen():
    """Frozen at noise_displace op_impl_version 3 — a change here means
    bump (DESIGN 4.5): the value-noise field and the octave seed stride
    are pinned across runs by the result hash. Same platform caveat as
    the scatter hash: IEEE float arithmetic only, reproduced bit-for-bit
    on any conformant platform."""
    assert noise_displace.OP_IMPL_VERSION == 3
    g = grid.evaluate([], {"size": [4.0, 4.0], "segments": [32, 32]}, None)
    m = noise_displace.evaluate([g], {"amplitude": 0.1, "frequency": 1.0, "seed": 7}, None)
    assert m.result_hash() == (
        "b6ce47819c4b1350242f72e4d45b0913922c533a68fc141a40a4f3c0e1f5347d"
    )


@pytest.mark.parametrize("subject,params,verts,frozen", [
    ("crate", {}, 24,
     "d6df3b6defbfc88176f5f6f77801aa97439629317c6156b69952311037248c36"),
    ("crate", {"uv_scale": 2.0}, 24,
     "64b830cb8e34d6c831974e7a36b854841fd991f2c02e6124ef759abc4227d3f7"),
    ("crate", {"mode": "planar", "axis": "x", "uv_scale": 0.5}, 24,
     "36eeb754aaabdcb5c800ac4800cef416d0d584cd0fe9d9ea64e9a6b9bb141ef6"),
    ("hill", {}, 130,
     "d1e402d202743e7c21fbf7b595faa4007aa7e9e0195c1d088f01e743a8d45a34"),
    ("hill", {"uv_scale": 2.0}, 130,
     "d8d9390e91cd792442a7c980e29b204ea9b39c4e07b3a1bebe82fa64086c7e59"),
    ("hill", {"mode": "planar", "axis": "x", "uv_scale": 0.5}, 81,
     "99e508a0fa078f7720a429ec577a2950ac9b663e4d6b494932a1eafe9a4f3776"),
])
def test_unwrap_result_hash_frozen(subject, params, verts, frozen):
    """Frozen at unwrap op_impl_version 2 — a change here means bump
    (DESIGN 4.5): what `box` and `planar` return under one number for
    `uv_scale` is pinned, the split at a projection seam included. Same
    platform caveat as the scatter hash: IEEE float arithmetic only,
    reproduced bit-for-bit on any conformant platform."""
    assert unwrap.OP_IMPL_VERSION == 2
    m = unwrap.evaluate([_unwrap_subject(subject)], params, None)
    assert len(m.vertices) == verts
    assert m.result_hash() == frozen
