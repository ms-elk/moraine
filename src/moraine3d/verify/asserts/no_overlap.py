"""``no_overlap``, the built-in overlap guard (DESIGN 5.2): never
authored (the parse-side registry's built-in entries are injected),
it checks every pair of placements of geometry outputs, each where its
parents put it, and every copy pair of each instanced output for
material interpenetration: A ∩ B (manifold3d
kernel — exact, never a bounds approximation) must not be deeper than
the depth bar, where depth is the intersection solid's mean thickness
over its load-bearing faces (``depth.overlap_depth``) — flush contact of
any area passes. An AABB broad phase culls provably disjoint pairs;
failing pairs only are listed. Image outputs are outside its domain; a
non-watertight output fails it with the reason unless AABB
disjointness already proves every one of its pairs clear, and a
non-watertight prototype fails the copy pass only when AABB overlap
leaves copy pairs unresolved. Pairs of placements whose relative
positions are the same are intersected once, and each is named by its
paths. Declared embeds cede the pairs of placements they pair, and the
entry reports what it ceded under ``ceded``.
"""

from __future__ import annotations

from ...core.asserts.common import DEPTH_BAR
from ...core.mesh import Instances
from ...core.placement import common_frame, path_text
from .. import depth
from . import common

_OVERLAP_CRITERION = f"depth tol {DEPTH_BAR:.6g} m"


def _overlap_item(pair) -> str:
    x, y, v, d = pair
    return f"'{x}' and '{y}' overlap ~{d:.4g} m deep ({v:.6g} m^3)"


def _self_pair_fix(self_failing) -> tuple[str, list[list]]:
    """Fix sentence + detail rows for the guard's failing copy pairs."""
    listed = common.listed(self_failing, _overlap_item)
    fix = (
        f"{listed} ({_OVERLAP_CRITERION}); increase "
        f"the array step, reseed the scatter, or shrink the prototype - "
        f"an intended overlap is a declared 'embedded' with 'self', and "
        f"its 'max' bounds the depth"
    )
    rows = [[x, y, round(v, 12), round(d, 12)] for x, y, v, d in self_failing]
    return fix, rows


def _guard_self(ctx: common.Context, entry: dict, embed_self: set[str]):
    """The guard's copy pass: per-copy pairs of each instanced
    output, minus those a declared embedded entry polices instead
    (reported under the entry's ``ceded.self``)."""
    inst = [n for n in ctx.geometry if isinstance(ctx.values[n], Instances)]
    ceded_here = sorted(n for n in inst if n in embed_self)
    if ceded_here:
        inst = [n for n in inst if n not in embed_self]
        entry.setdefault("ceded", {})["self"] = ceded_here
    checked = 0
    failing: list[tuple[str, str, float, float]] = []
    reasons: list[str] = []
    for n in inst:
        pairs_n, over_n, why = depth.copy_pair_depths(ctx.values[n], n, ctx.proto_solid(n))
        checked += pairs_n
        if why is not None and why not in reasons:
            reasons.append(why)
        failing.extend(
            (f"{n}[{i}]", f"{n}[{j}]", vol, dep)
            for i, j, vol, dep in over_n
            if dep > DEPTH_BAR
        )
    entry["self_pairs"] = checked
    return failing, reasons


def _overlap(ctx: common.Context, kx, ky) -> tuple[float, float] | str | None:
    """One pair of placed forms: the ``(volume, depth)`` of an overlap
    over the bar, the reason a solid cannot be built, or None."""
    if ctx.under_bar(kx, ky):
        return None
    (mx, why_x), (my, why_y) = ctx.solid(kx), ctx.solid(ky)
    why = why_x or why_y
    if why is not None:
        return why
    vol, dep, bad = depth.overlap_exceeds(mx ^ my)
    return (vol, dep) if bad else None


def check(entry: dict, a: dict, ctx: common.Context) -> None:
    """Fill the guard's entry: see the module docstring; ``pairs`` counts
    the cross pairs of placements checked, ``self_pairs`` the copy
    pairs, and failing pairs ride ``detail.failing_pairs`` as ``[a, b,
    volume, depth]``, a placement by its path."""
    embed_pairs, embed_self = ctx.ceded
    geometry = set(ctx.geometry)
    placed = [p for p in ctx.tree.placements if p.output in geometry]
    all_pairs = [(p, q) for i, p in enumerate(placed) for q in placed[i + 1:]]
    ceded = [
        pq for pq in all_pairs if frozenset((pq[0].path, pq[1].path)) in embed_pairs
    ]
    pairs = all_pairs
    if ceded:
        gone = {(p.path, q.path) for p, q in ceded}
        pairs = [(p, q) for p, q in all_pairs if (p.path, q.path) not in gone]
        entry.setdefault("ceded", {})["pairs"] = [
            [path_text(p.path), path_text(q.path)] for p, q in ceded
        ]
    failing: list[tuple[str, str, float, float]] = []
    reasons: list[str] = []
    # A pair is read in the innermost frame that holds both, so two
    # pairs the parents place alike are one measure.
    measured: dict[tuple, tuple | str | None] = {}
    keys: dict[tuple, object] = {}

    def key_in(p, frame):
        # An output no parent holds is its own form in every frame.
        if len(p.path) == 1:
            return p.output
        at = (p.path, len(frame))
        if at not in keys:
            keys[at] = ctx.key(p.output, p.matrix(frame))
        return keys[at]

    for p, q in pairs:
        frame = common_frame(p.path, q.path)
        kx, ky = key_in(p, frame), key_in(q, frame)
        if (kx, ky) not in measured:
            measured[(kx, ky)] = _overlap(ctx, kx, ky)
        found = measured[(kx, ky)]
        if isinstance(found, str):
            if found not in reasons:
                reasons.append(found)
        elif found is not None:
            failing.append((path_text(p.path), path_text(q.path), *found))
    self_failing, self_reasons = _guard_self(ctx, entry, embed_self)
    entry["pairs"] = len(pairs)
    entry["ok"] = not (failing or reasons or self_failing or self_reasons)
    if not entry["ok"]:
        fix: list[str] = []
        rows = [
            [x, y, round(v, 12), round(d, 12)] for x, y, v, d in failing
        ]
        if failing:
            listed = common.listed(failing, _overlap_item)
            fix.append(
                f"{listed} ({_OVERLAP_CRITERION}); move or "
                f"shrink a part - anchored placement (place) keeps parts "
                f"separated by construction, and an intended overlap is "
                f"a declared 'embedded' assert"
            )
        if self_failing:
            self_fix, self_rows = _self_pair_fix(self_failing)
            fix.append(self_fix)
            rows.extend(self_rows)
        fix.extend(reasons)
        fix.extend(r for r in self_reasons if r not in reasons)
        entry["fix"] = "; ".join(fix)
        if rows:
            entry["detail"] = {"failing_pairs": rows}
