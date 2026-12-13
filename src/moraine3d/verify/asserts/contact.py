"""``contact`` (DESIGN 5.2): the minimum surface distance between two
subjects — measured on world-space triangles, crossing surfaces
counting as 0 — is at most ``tol`` (default the parse side's
DEFAULT_TOL), both bounds inclusive; with the overlap guard this
asserts resting contact. An instanced subject is the union of its
copies, so the plain form is existential (one near copy passes for
all); ``every`` checks each copy of the named outputs and reports the
checked counts (a group's plain member is its one copy, judged apart
from the other members), and an entry left existential over instanced
outputs names them under ``unchecked.instanced_copies``; one whose
``every`` judged no more than the union also draws a top-level warning.
An ``[output, copy]`` side is that one copy, a subject labeled
``output[copy]``: its own distance and its own shared area, where a
side named whole reads the union's, and no instanced output left
existential on that side (the other side keeps its conditions).
``distance`` rides every evaluable entry, pass or fail.
``min_area`` is the bearing form: the face area the two subjects
share within ``tol`` along the normal (``bearing.shared_area``) must
be at least that many square meters, so an edge or corner contact,
distance 0 like a face, no longer passes for a seat; the entry then
carries ``area`` and, under ``every``, the copy sharing least as
``area_min``. The storage-noise floor applies to the side length of
the area (the square roots are compared).
"""

from __future__ import annotations

import dataclasses
import json
import math

from ...core.asserts import contact as spec
from ...core.placement import PATH_SEPARATOR, Pair
from ...core.sites import where
from ..bearing import shared_area
from ..distance import (
    copy_bounds,
    copy_source,
    cull_source,
    exact_surface_distance,
    surface_distance,
    surface_sample_bound,
)
from . import common


def check(entry: dict, a: dict, ctx: common.Context) -> None:
    """Fill a contact entry: see the module docstring; ``every`` names
    failing copies as ``name[i]`` (``detail.failing_copies``) and the
    loosest copy rides the entry as ``every_max``. The entry is judged
    over the corresponding pairs of its two names' placements."""
    common.over_pairs(
        entry, spec.pair_names(a), ctx, lambda sub, pair: _check(sub, a, ctx, pair),
        plain=spec.pair_plain(a),
    )


def _check(entry: dict, a: dict, ctx: common.Context, pair: Pair) -> None:
    s = common.PairScope(ctx, entry, a, spec.DEFAULT_TOL, pair=pair)
    if s.why is not None:
        entry["ok"] = False
        entry["fix"] = s.why
        return
    fix: list[str] = []
    detail: dict = {}
    every = a.get("every") or []
    every_names = [m for n in every for m in s.members(n)]

    def side(n: str) -> list[str]:
        return s.mem_a if n in s.mem_a else s.mem_b

    # A plain output named alone is its side: the union check is its
    # one copy. A group's member is judged apart from the other members.
    quantified = [n for n in every_names if s.srcs[n][1] is not None or len(side(n)) > 1]
    min_area = a.get("min_area")
    _check_union(entry, s, quantified, min_area, fix)
    if every:
        _check_every(entry, s, every_names, quantified, min_area, fix, detail)
    common.unchecked_instanced(entry, "instanced_copies", [n for n in s.inst if n not in every_names])
    common.conclude(entry, fix, detail)


def _check_union(
    entry: dict, s: common.PairScope,
    quantified: list[str], min_area: float | None, fix: list[str],
) -> None:
    """The two sides as unions: the area they share, and, where
    ``every`` quantifies no instanced side, their closest approach."""
    tol = s.tol
    if min_area is not None:
        # The union's shared area rides every bearing entry; it is the
        # verdict's measure where no instanced side is quantified.
        entry["min_area"] = min_area
        area = sum(
            _area_between(s, p, q, tol)
            for p in s.mem_a for q in s.mem_b
        )
        entry["area"] = round(area, 12)
        if not quantified and _short(entry, area, min_area):
            advice = common.owner_advice(
                entry, "seat the part on a face", "lower min_area", knob="min_area"
            )
            fix.append(
                f"'{s.name_a}' and '{s.name_b}' share {area:.4g} m^2 of face "
                f"(min_area {min_area:.6g} m^2); an edge or corner contact has "
                f"no area - {advice}"
            )
    if not quantified:
        # The union check; when `every` quantifies an instanced side the
        # per-copy minima imply it (their minimum is the union's).
        broad = s.pair_broad(s.name_a, s.name_b)
        best = s.pair_best(broad)
        if best is not None and best <= tol:
            entry["distance"] = round(best, 12)  # exact: within the inflation
        else:
            exact = s.pair_exact(broad)
            entry["distance"] = round(exact, 12)
            if common.misses(entry, exact - tol):
                advice = common.owner_advice(entry, "close the gap", "set an explicit tol")
                fix.append(
                    f"closest approach between '{s.name_a}' and '{s.name_b}' is "
                    f"{exact:.4g} m (contact tol {tol:.6g} m); {advice}"
                )


@dataclasses.dataclass
class _Tally:
    """What ``every`` found over the copies it judged."""

    # copies not touching
    failing: list[tuple[str, float]] = dataclasses.field(default_factory=list)
    loosest: tuple[str, float] | None = None  # the copy farthest from touching
    closest: float | None = None  # the union's closest approach
    # copies sharing too little face
    bare: list[tuple[str, float]] = dataclasses.field(default_factory=list)
    least: tuple[str, float] | None = None  # the copy sharing least

    def measured(self, label: str, d: float) -> None:
        if self.loosest is None or d > self.loosest[1]:
            self.loosest = (label, d)
        if self.closest is None or d < self.closest:
            self.closest = d


def _check_every(
    entry: dict, s: common.PairScope,
    every_names: list[str], quantified: list[str], min_area: float | None,
    fix: list[str], detail: dict,
) -> None:
    """The ``every`` form: each copy of the named outputs against the
    other side."""
    tol = s.tol
    counts: dict[str, int] = {}
    tally = _Tally()
    for n in every_names:
        if n not in quantified:
            # Its one copy is the union: the pair check, or, where the
            # other side is quantified, what that side's per-copy
            # checks imply.
            counts[n] = 1
            continue
        counts[n] = _judge_copies(entry, s, n, min_area, tally)
    entry["every"] = counts
    if tally.closest is not None and "distance" not in entry:
        # The union's minimum is the per-copy minimum, every copy
        # measured exactly: the entry carries `distance` like an
        # unquantified one (DESIGN 5.2).
        entry["distance"] = round(tally.closest, 12)
    if tally.loosest is not None:
        # The loosest copy rides the entry pass or fail (DESIGN
        # 5.2): on a green entry it is the contact closest to
        # not being one.
        entry["every_max"] = [tally.loosest[0], round(tally.loosest[1], 12)]
    if tally.failing:
        listed = common.listed(tally.failing, lambda f: f"'{f[0]}' is {f[1]:.4g} m away")
        advice = common.owner_advice(entry, "close the gaps", "set an explicit tol")
        fix.append(
            f"{len(tally.failing)} copies not touching the other output: "
            f"{listed} (contact tol {tol:.6g} m); {advice}"
        )
        detail["failing_copies"] = [[c, round(d, 12)] for c, d in tally.failing]
    if tally.least is not None:
        # The copy sharing least rides the entry pass or fail: on a
        # green entry it is the seat closest to not being one.
        entry["area_min"] = [tally.least[0], round(tally.least[1], 12)]
    if tally.bare:
        listed = common.listed(tally.bare, lambda f: f"'{f[0]}' shares {f[1]:.4g} m^2")
        advice = common.owner_advice(
            entry, "seat the copies on a face", "lower min_area", knob="min_area"
        )
        fix.append(
            f"{len(tally.bare)} copies share less than min_area {min_area:.6g} m^2 "
            f"of face with the other output: {listed}; an edge or corner "
            f"contact has no area - {advice}"
        )
        detail["bare_copies"] = [[c, round(v, 12)] for c, v in tally.bare]


def _judge_copies(
    entry: dict, s: common.PairScope,
    n: str, min_area: float | None, tally: _Tally,
) -> int:
    """Each copy of member ``n`` against the other side, into ``tally``:
    its distance and, in the bearing form, the face area it shares.
    Returns the copies judged."""
    tol = s.tol
    src = s.srcs[n]
    plain = src[1] is None

    def copy(i: int):
        if plain:
            return src, s.bounds[n], n
        return copy_source(src, i), copy_bounds(src, i), f"{n}[{i}]"

    # The other side's members (a group's union is the minimum
    # over them; an output is its own one member).
    others = s.mem_b if n in s.mem_a else s.mem_a
    k = 1 if plain else len(src[1])
    # The other output culled once to within tol of this output's
    # union box (sound for every copy's threshold test); each
    # copy culls that again by its own box.
    lo, hi = s.bounds[n]
    near = {q: cull_source(s.srcs[q], lo - tol, hi + tol) for q in others}
    pending: list[tuple[int, dict[str, float | None]]] = []
    for i in range(k):
        cs, cb, label = copy(i)
        if min_area is None:
            ds = {q: surface_distance(cs, cb, near[q][0], near[q][1], tol) for q in others}
        else:
            # This copy's triangles within tol of each partner's
            # box, built once and read by both measures (the
            # threshold's minimizer lies inside that box, so the
            # distance over the culled set is the copy's).
            shared, ds = 0.0, {}
            for q in others:
                cq, cqb = cull_source(cs, s.bounds[q][0] - tol, s.bounds[q][1] + tol)
                tq = cull_source(near[q][0], cb[0] - tol, cb[1] + tol)[0][0]
                shared += shared_area(cq[0], tq, tol)
                ds[q] = surface_distance(cq, cqb, near[q][0], near[q][1], tol)
            if tally.least is None or shared < tally.least[1]:
                tally.least = (label, shared)
            if _short(entry, shared, min_area):
                tally.bare.append((label, shared))
        found = [d for d in ds.values() if d is not None]
        d = min(found) if found else None
        if d is None or d > tol:
            pending.append((i, ds))
            continue
        tally.measured(label, d)  # exact: within the inflation
    if pending:
        # Exact distances for the message: one cull of the other
        # side at the largest proven reach serves every failing
        # copy (each minimizer lies within its own bound of its
        # copy, hence inside the union box inflated by the max);
        # every (copy, member) pair searches under its own bound.
        uppers = {
            (i, q): ds[q] if ds[q] is not None
            else surface_sample_bound(copy(i)[0], s.srcs[q])
            for i, ds in pending for q in others
        }
        reach = max(uppers.values()) * (1.0 + 1e-9) + 1e-12
        wide = {q: cull_source(s.srcs[q], lo - reach, hi + reach) for q in others}
        for i, _ds in pending:
            cs, cb, label = copy(i)
            exact = min(
                exact_surface_distance(
                    cs, cb, wide[q][0], wide[q][1], upper=uppers[(i, q)],
                )
                for q in others
            )
            if common.misses(entry, exact - tol):
                tally.failing.append((label, exact))
            tally.measured(label, exact)
    return k


def _area_between(s: common.PairScope, p: str, q: str, tol: float) -> float:
    """The face area members ``p`` and ``q`` share, each culled to within
    ``tol`` of the other's box first (a minimizer of the overlap lies in
    both boxes, so the cull drops nothing that bears)."""
    (lo_p, hi_p), (lo_q, hi_q) = s.bounds[p], s.bounds[q]
    tp = cull_source(s.srcs[p], lo_q - tol, hi_q + tol)[0][0]
    tq = cull_source(s.srcs[q], lo_p - tol, hi_p + tol)[0][0]
    return shared_area(tp, tq, tol)


def _short(entry: dict, area: float, min_area: float) -> bool:
    """Whether ``area`` misses ``min_area`` beyond the storage-noise
    floor, applied to the side length (a face 1e-6 m short on one side
    is the same float32 residue a length comparison forgives)."""
    return common.misses(entry, math.sqrt(min_area) - math.sqrt(max(area, 0.0)))


def _output_of(label: str) -> str:
    """The output a member's label names: a placement's path ends in
    it."""
    return label.rsplit(PATH_SEPARATOR, 1)[-1]


def _quantified_a_side(entry: dict) -> bool:
    """Whether the entry's ``every`` judged anything apart from the
    union: more than one copy of an output, or the members of a group
    or a parent one by one."""
    grouped = {
        m for members in (entry.get("members") or {}).values()
        if len(members) > 1 for m in members
    }
    every = dict(entry.get("every") or {})
    for row in entry.get("measures") or []:
        every.update(row.get("every") or {})
    return any(
        k > 1 or n in grouped or _output_of(n) in grouped for n, k in every.items()
    )


def _kind_of(entry: dict, name: str) -> str:
    """Whether a name the entry resolved is a group or a parent: a
    parent stands for placements, named by path."""
    held = (entry.get("members") or {}).get(name) or []
    return "parent" if any(PATH_SEPARATOR in m for m in held) else "group"


def _named_side(entry: dict, label: str) -> str:
    """The name the entry takes for the side a member is on: the
    member's own, or the group or the parent that stood for it."""
    side = {
        m: g for g, members in (entry.get("members") or {}).items() for m in members
    }
    name = label if label in side else _output_of(label)
    while name in side:
        name = side[name]
    return name


def report_warnings(entries: list[dict]) -> list[dict]:
    """Advisory rows for contact entries left existential over instanced
    outputs (DESIGN 5.2): the entry's ``unchecked.instanced_copies``
    already names them, but a key inside a green entry is read only by
    whoever reads every entry, and the weakening it marks arrives with
    no file diff — an output arrayed after the entry was written turns
    "touches its support" into "some copy touches". The report's
    warnings say so at the top level. An entry whose ``every`` judged
    one side copy by copy chose its quantifier, the other side's
    existential reading included, and draws no row (an ``every`` over
    one plain output judged the union and nothing else, so its row
    stays); clearance's unchecked copy pairs
    get no row, since its cross-output meaning does not weaken (the
    union minimum is the per-copy minimum). The row's fix is written in
    the names the entry takes: ``every`` names the side, which is the
    group where the instanced output is a group's member, and the copy
    form replaces that side with the member's own ``[output, copy]``,
    a group and a parent having no copy."""
    out: list[dict] = []
    for e in entries:
        if e.get("kind") != "contact":
            continue
        names = (e.get("unchecked") or {}).get("instanced_copies")
        if not names or _quantified_a_side(e):
            continue
        w: dict = {
            "warning": "contact_unquantified",
            "assert": e["assert"],
            "outputs": list(names),
        }
        if "asset" in e:
            w["asset"] = e["asset"]
        w.update(where(e))
        sides = list(dict.fromkeys(_named_side(e, n) for n in names))
        first = _output_of(names[0])
        whole = sides[0]
        w["note"] = (
            f"contact '{e['assert']}' is existential over instanced "
            f"{list(names)}: one near copy satisfies it for all, and an output "
            f"arrayed after the entry was written weakened it with no file "
            f"diff; write \"every\": {json.dumps(sides)} if every copy "
            f"must touch, or one copy as the side if one copy does, "
            f"{json.dumps([first, 0])[:-2]}<copy>] in place of "
            f"{json.dumps(whole)}"
            + (f" (a {_kind_of(e, whole)} has no copy)" if whole != first else "")
        )
        out.append(w)
    return out
