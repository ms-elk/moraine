"""What every kind's evaluation shares (DESIGN 5.2): one validate's
``Context`` (the memos every kind reads an output through, the
resolution of a name over the groups and the placements, the geometry
roster), the entry conventions (honesty keys, owner-ruled fix advice,
the unchecked roster, the storage-noise floor), the face-set readers,
the dimension judgment, the pair scope the distance kinds start from,
and the pass over the corresponding pairs of a two-sided entry.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ...core import mating
from ...core.asserts.common import NOISE_FLOOR, ambiguity
from ...core.mesh import Image, Instances, Value, proto_of
from ...core.placement import ROOT, Pair, Part, Tree, path_text
from ...core.predicates import FaceGroupError, resolve_face_group
from .. import bounds, depth, placing, solids
from ..distance import (
    aabb_gap,
    copy_bounds as source_copy_bounds,
    copy_source,
    exact_surface_distance,
    source_why,
    surface_distance,
    world_tri_source,
)

# A key a kind echoes into its entry header with no default: the parser
# guarantees it (KeyError = unparsed).
REQUIRED = object()

# The honesty keys: what a green entry still tells the reader — a scope
# it did not quantify (``unchecked``), pairs it ceded to a declared
# embed (``ceded``), a stronger mode that also holds (``stronger``).
# One roster: the sub-asset fold keeps entries carrying any of them and
# ``compact`` rolls each up by name, so a key added here is never
# silently folded away by one consumer and kept by another.
HONESTY_KEYS = ("unchecked", "ceded", "stronger")

# Failing items named in a fix sentence before it points at `detail`,
# which lists them all (token economy — the sentence says what failed,
# the data says all of it); `listed` applies it.
LISTED_COPIES = 10


def listed(items: list, render) -> str:
    """The fix sentence's roster: the first LISTED_COPIES ``items``
    rendered and joined, then "and N more (see detail)"."""
    shown = items[:LISTED_COPIES]
    text = "; ".join(render(x) for x in shown)
    if len(items) > len(shown):
        text += f"; and {len(items) - len(shown)} more (see detail)"
    return text


def refuse(entry: dict, why: str) -> None:
    """Fail an entry that cannot be evaluated, with the reason as its fix
    (DESIGN 5.2: an unevaluatable subject fails with the reason)."""
    entry["ok"] = False
    entry["fix"] = why


def leave_unjudged(entry: dict, names: list[str]) -> None:
    """Settle an entry whose absent outputs are optional under a knob
    that is off (DESIGN 5.2): it judges nothing. ``ok`` is what
    ``validate`` gates on, and ``unchecked`` names what was not there
    to measure, so a report counts what it did not judge."""
    entry["ok"] = True
    entry["unchecked"] = {"optional": names}


def refuse_absent(
    entry: dict, names: list[str], required: list[str], empty=frozenset(),
) -> None:
    """Fail an entry that reaches absent outputs (DESIGN 5.2): nothing
    is there to measure, and the requirement is not met by the asset
    losing the part. ``required`` are the ones to build, those no knob
    that is off excuses: the entry names every absent output, and its
    fix only these, each by why it is absent (declared nowhere, or
    declared with no copies, ``empty``). A human-owned entry is never steered toward its
    own removal, which is the human's to approve."""
    entry["absent"] = names

    def named(some: list[str]) -> str:
        text = ", ".join(f"'{n}'" for n in some[:LISTED_COPIES])
        if len(some) > LISTED_COPIES:
            text += f", and {len(some) - LISTED_COPIES} more"
        return text

    undeclared = [n for n in required if n not in empty]
    copyless = [n for n in required if n in empty]
    why = []
    if undeclared:
        why.append(f"no mo.output declares {named(undeclared)}")
    if copyless:
        why.append(
            f"{named(copyless)} {'has' if len(copyless) == 1 else 'have'} no copies"
        )
    what = f"{' and '.join(why)} at these knob values"
    if entry["owner"] == "human":
        refuse(
            entry,
            f"{what}; build the output, or ask the human whether the "
            f"requirement still stands - a line of a requirements file "
            f"changes with their approval",
        )
    else:
        refuse(entry, f"{what}; build the output, or remove the entry")


def owner_advice(entry: dict, repair: str, weaken: str, knob: str = "tol") -> str:
    """The fix advice's owner rule, one home for every assert kind
    (DESIGN 5.2): weakening the constraint (``weaken``) is offered only
    on an agent-owned entry; a failing human-owned assertion means fix
    the geometry (``repair``), never the ``knob`` — the error channel is
    the shortest path to a fix and must not steer the reader toward the
    forbidden edit."""
    if entry["owner"] == "agent":
        return f"{repair} or {weaken}"
    return (
        f"{repair} - a failing human-owned assertion means fix the geometry, "
        f"not the {knob}"
    )


def missing_copy(entry: dict, name: str, index: int, copies: int | None) -> str:
    """Why an entry that names copy ``index`` of ``name`` cannot be
    judged (DESIGN 5.2): the output is a plain mesh (``copies`` None)
    or has fewer copies. The index is the entry's own, so the advice
    follows the owner: a human-owned entry is pointed at the geometry
    alone, never at dropping or changing its index."""
    if copies is None:
        advice = owner_advice(
            entry, f"build '{name}' as an array or scatter that has the copy",
            "drop the copy index", knob="copy index",
        )
        return f"output '{name}' is a plain mesh and has no copy {index}; {advice}"
    advice = owner_advice(
        entry, "build the copy", "name a copy the output has", knob="copy index",
    )
    return (
        f"output '{name}' has {copies} {'copy' if copies == 1 else 'copies'}; "
        f"copy index {index} is out of range (0..{copies - 1}); {advice}"
    )


def face_reason(entry: dict, value: Value, spec, err: FaceGroupError) -> str:
    """Why a face spec ``[output, tag, copy?]`` resolved to no face set
    (DESIGN 5.2), from the resolver's refusal. What the refusal says
    about the copy index is advice on the entry's own line, so it
    follows the owner: a copy the output lacks is ``missing_copy``, and
    an instanced output whose face names no copy steers a human-owned
    entry to the geometry or to the human, never to an index the agent
    would pick."""
    name = spec[0]
    copies = len(value.transforms) if isinstance(value, Instances) else None
    if err.code == "bad_instance" and len(spec) > 2:
        return missing_copy(entry, name, spec[2], copies)
    if err.code == "missing_instance" and entry["owner"] == "human":
        return (
            f"output '{name}' is instanced ({copies} copies) and the face "
            f"names no copy; build '{name}' as one mesh, or ask the human "
            f"which copies the requirement means - a line of a requirements "
            f"file changes with their approval"
        )
    return err.message


def unchecked_instanced(entry: dict, key: str, names) -> None:
    """Name the instanced outputs an entry did not quantify over — the
    report says what it skipped, never a silent gap (one home for the
    three opt-in quantifiers and the enclosure check)."""
    names = list(names)
    if names:
        entry.setdefault("unchecked", {})[key] = names


def misses(entry: dict, shortfall: float) -> bool:
    """Judge one length comparison under the storage-noise floor (DESIGN
    5.2): ``shortfall`` is how far the measurement misses its authored
    bound (positive = misses, zero or negative = meets). A miss under
    NOISE_FLOOR passes, and the entry records ``noise_floor`` so
    the pass is legible as one the floor decided — ``settle_floor``
    drops the key from an entry that fails on some other comparison."""
    if shortfall <= 0:
        return False
    if shortfall <= NOISE_FLOOR:
        entry["noise_floor"] = NOISE_FLOOR
        return False
    return True


def settle_floor(entry: dict) -> None:
    """Drop ``noise_floor`` from a failing entry (DESIGN 5.2): the floor
    only ever turns a miss into a pass, so a fail was decided elsewhere.
    A one-vs-rest clearance or an ``every`` contact makes many
    comparisons, and one waived partner must not read as the reason a
    failure meters wide is reported."""
    if "noise_floor" in entry and not entry.get("ok"):
        del entry["noise_floor"]


def face_label(spec) -> str:
    return f"{spec[0]}.{spec[1]}" + (f"[{spec[2]}]" if len(spec) > 2 else "")


def face_triangles(values: dict[str, Value], spec, matrix=None):
    """World triangles of one mated face ``[output, tag, instance?]``, or
    ``(None, error)`` — the shared resolver's refusal, whose message is
    the unevaluatable reason and whose code names it (tag presence, copy
    index, emptiness are evaluation facts). ``matrix`` moves them as
    one placement of the output does."""
    name, tag = spec[0], spec[1]
    inst = spec[2] if len(spec) > 2 else None
    try:
        tf = resolve_face_group(values[name], tag, inst, subject=f"output '{name}'")
    except FaceGroupError as e:
        return None, e
    tri = mating.group_triangles(tf.mesh, tf.faces, tf.matrix)
    if matrix is not None and not np.array_equal(matrix, placing.IDENTITY):
        tri = tri @ matrix[:3, :3].T + matrix[:3, 3]
    return tri, None


def read_bound(lo, hi, what: str, ax: int):
    """One ``measure`` along axis ``ax`` of boxes ``lo``/``hi`` — ``(k, 3)``
    arrays give ``(k,)`` numbers, one box gives one."""
    if what == "size":
        return hi[..., ax] - lo[..., ax]
    if what == "min":
        return lo[..., ax]
    if what == "max":
        return hi[..., ax]
    return (lo[..., ax] + hi[..., ax]) / 2.0


def dimension_requirement(entry: dict, a: dict, default_tol) -> None:
    """Echo the judgment a dimension entry states (DESIGN 5.2): the
    resolved ``value``/``tol``, or the band with the omitted edge as
    ``null`` — the requirement rides every entry, evaluable or not, the
    way embedded's resolved band does."""
    if "value" in a:
        entry["value"] = a["value"]
        if default_tol is not None:
            tol = a.get("tol")
            entry["tol"] = default_tol if tol is None else tol
    else:
        entry["min"] = a.get("min")
        entry["max"] = a.get("max")


def dimension_verdict(entry: dict, measured: float, unit: str = "") -> str | None:
    """Judge ``measured`` against the entry's echoed requirement; the
    returned string names the miss (``None`` = within), in the entry's
    own numbers so the fix text and the report agree. A length (unit
    given) is judged under the storage-noise floor; a count is exact."""
    def under(shortfall: float) -> bool:
        return misses(entry, shortfall) if unit else shortfall > 0

    if "value" in entry:
        value, tol = entry["value"], entry.get("tol", 0)
        if not under(abs(measured - value) - tol):
            return None
        allowance = f" +/- {tol:.6g}{unit}" if tol else ""
        return (
            f"against value {value:.6g}{unit}{allowance} "
            f"({measured - value:+.4g}{unit} off)"
        )
    lo, hi = entry["min"], entry["max"]
    if not (lo is not None and under(lo - measured)) and not (
        hi is not None and under(measured - hi)
    ):
        return None
    if lo is None:
        return f"above max {hi:.6g}{unit}"
    if hi is None:
        return f"below min {lo:.6g}{unit}"
    return f"outside the band [{lo:.6g}, {hi:.6g}]{unit}"


def conclude(entry: dict, fix: list[str], detail: dict | None = None) -> None:
    """Settle an entry from its collected fix sentences: green when there
    are none, else the sentences joined and the detail rows attached."""
    entry["ok"] = not fix
    if fix:
        entry["fix"] = "; ".join(fix)
        if detail:
            entry["detail"] = detail


@dataclasses.dataclass(frozen=True)
class Member:
    """One output's form in a measure. ``label`` is how the report
    names it: the placement's path, or the output's name for its
    unplaced form and for an output no parent holds. ``key`` is what
    the ``Context`` memos read it by."""

    label: str
    key: object
    output: str


class Context:
    """One validate's shared state for every assert kind (DESIGN 5.2):
    the evaluated ``values``, each an output's unplaced form, the root
    output ``groups``, the asset's placements (``tree``, over root
    ``parents``), what declared kinds cede from the guard (``ceded``,
    collected by the dispatcher from the kinds' ``cedes`` hooks), and
    one memo per measured form for the refusal reason, the solid, the
    exact bounds (united and per copy) and the triangle source, so a
    kind never rebuilds what another already built. A form is read by
    its key: an output's name for the unplaced form, and the output
    with a matrix for the form one placement gives it in one frame
    (``key``). Two placements that put an output the same way share a
    key, and with it every memo. ``proto_manifold`` and ``copy_bounds``
    are the caller's memos shared with the enclosure check.
    """

    def __init__(
        self, values: dict[str, Value], *, proto_manifold=None, copy_bounds=None,
        groups: dict[str, list[str]] | None = None, empty=(),
        parents: dict[str, dict] | None = None,
    ) -> None:
        self.values = values
        # The outputs declared with no copies (DESIGN 4.1): absent, so
        # not among ``values``, and counted as 0 by the kind that counts.
        self.empty = frozenset(empty)
        self.proto_manifold = proto_manifold
        self._copy_bounds_of = copy_bounds
        self.groups = groups or {}
        self.tree = Tree(parents, values)
        # (cross pairs of placements by path, outputs whose copy pairs)
        # declared kinds police instead of the guard — filled before
        # any check runs.
        self.ceded: tuple[set[frozenset], set[str]] = (set(), set())
        self._refusals: dict = {}
        self._placed: dict = {}
        self._manifolds: dict = {}
        self._unions: dict = {}
        self._tri_sources: dict = {}
        self._bounds: dict = {}
        self._copy_bounds: dict = {}
        # The asset's geometry outputs: the guard's pair universe and the
        # partner set of a one-vs-rest clearance (images are not parts).
        self.geometry = sorted(n for n, v in values.items() if not isinstance(v, Image))

    # -- names ----------------------------------------------------

    def names(self, name: str) -> list[str]:
        """The names one name of an entry stands for: a group's
        members, and an output or a parent itself."""
        return self.groups.get(name, [name])

    def vacant(self) -> dict[str, list[str]]:
        """Each parent that has nothing to place (DESIGN 4.1), with
        the outputs it holds, all of them absent."""
        return {
            p: self.tree.holds(p) for p in self.tree.parents
            if not self.tree.present(p)
        }

    def unexcused(self, excused) -> dict[str, list[str]]:
        """For each parent that has nothing to place, the outputs it
        holds that ``excused``, the optional names whose knob is off,
        does not excuse for an entry that reaches them through it
        (DESIGN 5.2): those neither optional themselves nor below an
        optional parent on the way down."""
        tree = self.tree
        owed: dict[str, set[str]] = {}
        # Innermost first, without recursion: the depth is the author's.
        for name in sorted(tree.parents, key=lambda n: -len(tree.frame_of(n))):
            found: set[str] = set()
            if name not in excused:
                for child in tree.parents[name]["children"]:
                    if child in tree.parents:
                        found |= owed[child]
                    elif child not in excused:
                        found.add(child)
            owed[name] = found
        return {p: sorted(owed[p]) for p in tree.parents if not tree.present(p)}

    def resolution(self, names) -> dict[str, list[str]]:
        """What the names an entry takes stand for, for the entry's
        ``members``: a group's members, and the placements a parent
        holds, by path, a parent that is a group's member included."""
        found: dict[str, list[str]] = {}
        for name in names:
            if name in self.groups:
                found[name] = list(self.groups[name])
        for name in [*names, *(m for held in list(found.values()) for m in held)]:
            if name in self.tree.parents and name not in found:
                found[name] = [
                    path_text(leaf.path)
                    for unit in self.tree.units(name) for leaf in unit.leaves
                ]
        return found

    @staticmethod
    def key(output: str, matrix: np.ndarray):
        """The key of an output's form under ``matrix``: the output's
        name where the matrix moves nothing."""
        if np.array_equal(matrix, placing.IDENTITY):
            return output
        return (output, np.ascontiguousarray(matrix, dtype=np.float64).tobytes())

    def member(self, part: Part) -> Member:
        return Member(
            part.output if part.path is None else path_text(part.path),
            self.key(part.output, part.matrix), part.output,
        )

    def subject(self, names) -> tuple[tuple[str, ...] | None, list[Member]]:
        """What a measure without a partner reads (DESIGN 5.2): the
        frame, None where every name is an output's, and the forms. An
        output's name is its unplaced form; a parent's is what it
        holds, placed, the parent's own matrix included."""
        found = self.tree.subject([m for n in names for m in self.names(n)])
        return found.frame, [self.member(p) for p in found.parts]

    # -- memos, by key --------------------------------------------

    @staticmethod
    def _output(key) -> str:
        return key if isinstance(key, str) else key[0]

    @staticmethod
    def _matrix(key) -> np.ndarray:
        return np.frombuffer(key[1], dtype=np.float64).reshape(4, 4)

    def value(self, key) -> Value:
        """The value a key reads: the output's own, or that value as
        the key's matrix places it."""
        if isinstance(key, str):
            return self.values[key]
        if key not in self._placed:
            self._placed[key] = placing.placed(self.values[key[0]], self._matrix(key))
        return self._placed[key]

    def refusal(self, key) -> str | None:
        """Why a form cannot be measured (an image, empty, non-finite,
        or placed, its copies with it, beyond what a float32 holds), or
        None — the predicates and the bounds alone, no triangle
        gather."""
        name = self._output(key)
        if name not in self._refusals:
            self._refusals[name] = source_why(self.values[name], name)
        if key not in self._refusals:
            why = self._refusals[name]
            if why is None:
                # Not ``> FLOAT32_MAX``: a NaN is out of range too.
                with np.errstate(over="ignore", invalid="ignore"):
                    reach = np.abs(self.world_bounds(key))
                if not bool((reach <= placing.FLOAT32_MAX).all()):
                    why = (
                        f"output '{name}' is placed beyond what a float32 "
                        f"holds; fix the finite check first"
                    )
            self._refusals[key] = why
        return self._refusals[key]

    def solid(self, key):
        """World-space solid of one form, or ``(None, why)``."""
        name = self._output(key)
        if not isinstance(key, str) and self.refusal(key) is not None:
            return None, self.refusal(key)
        if name not in self._manifolds:
            v = self.values[name]
            if self.proto_manifold is not None and not isinstance(v, Image):
                self._manifolds[name] = solids.world_manifold(v, name, self.proto_manifold(name))
            else:
                self._manifolds[name] = solids.world_manifold(v, name)
        if key not in self._manifolds:
            base, why = self._manifolds[name]
            self._manifolds[key] = (
                (None, why) if why is not None
                else (placing.placed_solid(base, self._matrix(key)), None)
            )
        return self._manifolds[key]

    def union(self, keys):
        """The solid of several forms together, or ``(None, why)``:
        the first form that cannot be built is the reason."""
        keys = tuple(keys)
        if len(keys) == 1:
            return self.solid(keys[0])
        if keys not in self._unions:
            parts = []
            for k in keys:
                s, why = self.solid(k)
                if why is not None:
                    self._unions[keys] = (None, why)
                    break
                parts.append(s)
            else:
                import manifold3d

                self._unions[keys] = (
                    manifold3d.Manifold.batch_boolean(parts, manifold3d.OpType.Add),
                    None,
                )
        return self._unions[keys]

    def world_bounds(self, key):
        # One bounds memo and one bounds source for every assert kind:
        # exact world AABBs, sound for disjointness culling and for the
        # distance path's gap/cull boxes alike.
        if key not in self._bounds:
            self._bounds[key] = bounds.world_bounds(self.value(key))
        return self._bounds[key]

    def copy_bounds(self, key):
        """Exact per-copy world AABBs ``(lo (k, 3), hi (k, 3))`` of an
        instanced output."""
        if key not in self._copy_bounds:
            if self._copy_bounds_of is not None and isinstance(key, str):
                self._copy_bounds[key] = self._copy_bounds_of(key)
            else:
                self._copy_bounds[key] = bounds.copy_world_bounds(self.value(key))
        return self._copy_bounds[key]

    def under_bar(self, ka, kb) -> bool:
        (lo_a, hi_a), (lo_b, hi_b) = self.world_bounds(ka), self.world_bounds(kb)
        return bool(depth.under_depth_bar(lo_a, hi_a, lo_b, hi_b))

    def tri_source(self, key):
        if key not in self._tri_sources:
            why = self.refusal(key)
            self._tri_sources[key] = (
                (None, why) if why is not None
                else world_tri_source(self.value(key), self._output(key))
            )
        return self._tri_sources[key]

    def proto_solid(self, name: str):
        if self.proto_manifold is not None:
            return self.proto_manifold(name)
        mesh = proto_of(self.values[name])
        return solids.to_manifold(mesh.vertices, mesh.faces)


def _held(parts) -> bool:
    """Whether a parent holds any of the placements measured."""
    return any(p.path is not None and len(p.path) > 1 for p in parts)


def over_pairs(entry: dict, names, ctx: Context, measure, plain=(True, True)) -> None:
    """Judge a two-sided entry over the corresponding pairs of the
    placements of its two ``names`` (DESIGN 5.2). ``measure(entry, pair)`` fills an
    entry for one pair, in the frame that paired it. Pairs whose
    relative positions are the same are measured once, and the entry
    passes when every measure does. Where no parent holds what is
    measured there is one pair, and the entry is that measure's alone.
    Otherwise it carries the ``frame`` measured in and the pairs
    ``judged``, side by side and by path, the measured one first; and
    several measures ride ``measures``, each with its frame, its pairs,
    and its numbers. Names that pair in no one way fail the entry with
    the spelling that does (``plain``: whether each name is one a
    parent's can stand in for), and a placement no frame found a
    partner for is named under ``unchecked.unpaired``."""
    found = ctx.tree.pairing(ctx.names(names[0]), ctx.names(names[1]))
    if found.ambiguous is not None:
        said = ambiguity(names, found.ambiguous, plain)
        if entry["owner"] == "human":
            said += (
                "; ask the human which placement the requirement means - a "
                "line of a requirements file changes with their approval"
            )
        refuse(entry, said)
        return
    runs: list[dict] = []
    for same in found.distinct():
        pair = same[0]
        sub = dict(entry)
        held = _held([q for p in same for q in (*p.parts(p.a), *p.parts(p.b))])
        if held:
            sub["frame"] = path_text(pair.frame)
            sub["judged"] = [
                [[path_text(u.path) for u in p.units(side)] for side in (p.a, p.b)]
                for p in same
            ]
        measure(sub, pair)
        if held and not sub["ok"]:
            a_side, b_side = sub["judged"][0]
            sub["fix"] = (
                f"{', '.join(a_side)} against {', '.join(b_side)}: {sub['fix']}"
            )
        runs.append(sub)
    if not runs:  # every name is present, so some frame pairs them
        refuse(entry, f"'{names[0]}' and '{names[1]}' have no placement to pair")
        return
    if len(runs) == 1:
        entry.update(runs[0])
    else:
        _merge(entry, runs)
    if found.unpaired:
        entry.setdefault("unchecked", {})["unpaired"] = [
            path_text(p) for p in found.unpaired
        ]


def _merge(entry: dict, runs: list[dict]) -> None:
    """Several measures in one entry: each run's own keys ride a row of
    ``measures``, the entry passes when all do, and the honesty keys
    are the entry's, where the report's rollups read them."""
    header = dict(entry)
    rows: list[dict] = []
    fixes: list[str] = []
    unchecked: dict[str, list] = {}
    floor = False
    for sub in runs:
        settle_floor(sub)
        row = {k: v for k, v in sub.items() if k not in header or header[k] != v}
        if not row["ok"]:
            fixes.append(row.pop("fix"))
        for key, held in (row.pop("unchecked", None) or {}).items():
            seen = unchecked.setdefault(key, [])
            seen.extend(x for x in held if x not in seen)
        floor = floor or row.pop("noise_floor", None) is not None
        rows.append(row)
    stronger = {row.get("stronger") for row in rows}
    if len(stronger) == 1 and None not in stronger:
        entry["stronger"] = stronger.pop()
        for row in rows:
            del row["stronger"]
    entry["measures"] = rows
    entry["ok"] = not fixes
    if fixes:
        entry["fix"] = "; ".join(fixes)
    elif floor:
        entry["noise_floor"] = NOISE_FLOOR
    if unchecked:
        entry["unchecked"] = unchecked


class PairScope:
    """The subjects a distance kind measures between, resolved once
    (DESIGN 5.2): one side against its partners — the other side of
    ``pair``, one corresponding pair of the entry's two names; every
    other placement of a geometry output in the one-vs-rest form
    (``others``, echoed with the partner count), read in the asset's
    root frame; or none in clearance's copy form, which reads the
    output's unplaced form. A side stands for the union of its members
    (``mem_a``, ``mem_b``: the placements of what it names, by label),
    and an ``[output, copy]`` side for that one copy, a subject labeled
    ``output[copy]`` (``copies``) that views the output's prototype and
    its one transform, never a world-space duplicate of the mesh.
    ``name_a`` and ``name_b`` are the sides as the entry names them.
    ``srcs`` and ``bounds`` are the members' triangle sources and exact
    boxes, by label (a named copy's box is the corner box ``every``
    reads a copy under, outward of the exact one); ``why`` is set when
    a member has no source or an output lacks the copy a side names
    (the entry fails with that reason). ``scope`` is the ``self``
    quantifier's range — both sides of a pair, the subject alone in the
    one-vs-rest form — and ``inst`` its instanced members, a named copy
    not among them. The pair helpers measure between two sides
    member-pair by member-pair, each pair under its own proven bound (a
    union's bound is not a member's). ``tol`` is the distance the kind
    judges by: the entry's ``key``, or ``default_tol`` where the kind
    has one.
    """

    def __init__(
        self, ctx: Context, entry: dict, a: dict, default_tol: float | None,
        key: str = "tol", pair: Pair | None = None,
    ) -> None:
        self.ctx = ctx
        # An absent tol is the kind's default (the parser admits null too).
        tol = a.get(key)
        self.tol = default_tol if tol is None else tol
        self.why: str | None = None
        if self.tol is None:
            # Refused by the parser; an entry that reaches evaluation
            # without it still fails as one entry, never as a traceback.
            self.why = f"'{key}' is missing: the parser requires it on this kind"
        self.srcs: dict = {}
        self.bounds: dict = {}
        # The sides that name one copy, by label.
        self.copies: set[str] = set()
        self._members: dict[str, list[str]] = {}
        outs = entry["outputs"]
        # The one-vs-rest form (clearance only, DESIGN 5.2): the partners are
        # every other placement of a geometry output the asset has now, so an
        # output added later is covered instead of being a pair nobody wrote;
        # what the subject holds is the piece, never its partners.
        self.others_mode = bool(a.get("others"))
        rest: list[Member] = []
        if pair is None and not self.others_mode and len(outs) == 2:
            # A caller with no pair in hand reads the first one.
            x, y = (o if isinstance(o, str) else o[0] for o in outs)
            pair = ctx.tree.pairing(ctx.names(x), ctx.names(y)).pairs[0]
        if pair is not None:
            sides = [[ctx.member(p) for p in pair.parts(side)] for side in (pair.a, pair.b)]
        elif self.others_mode:
            mine, others = ctx.tree.against_rest(ctx.names(outs[0]))
            # The subject in the order its names give, as a pair's side is.
            order = [
                leaf.path for n in ctx.names(outs[0])
                for unit in ctx.tree.units(n) for leaf in unit.leaves
            ]
            mine = sorted(mine, key=lambda part: order.index(part.path))
            geometry = set(ctx.geometry)
            others = [p for p in others if p.output in geometry]
            sides = [[ctx.member(p) for p in mine]]
            rest = [ctx.member(p) for p in others]
            if _held([*mine, *others]):
                entry["frame"] = path_text(ROOT)
        else:
            sides = [ctx.subject([outs[0]])[1]]
        loaded: list[Member] = []
        shown: list[str] = []
        for o, side in zip(outs, sides):
            if isinstance(o, str):
                shown.append(o)
                self._members[o] = [m.label for m in side]
                loaded.extend(side)
            else:
                label = self._copy(ctx, entry, side[0], o[1])
                shown.append(label)
                self._members[label] = self._members[o[0]] = [label]
        self.name_a = shown[0]
        self.mem_a = self._members[self.name_a]
        for m in rest:
            self._members[m.label] = [m.label]
        loaded.extend(rest)
        self.partners = [m.label for m in rest] if self.others_mode else shown[1:]
        if self.others_mode:
            entry["others"] = True
            entry["pairs"] = len(self.partners)
        self.name_b = self.partners[0] if self.partners else None
        self.mem_b = self._members[self.name_b] if self.name_b is not None else []
        self.flat = list(dict.fromkeys(
            m for n in [self.name_a, *self.partners] for m in self._members[n]
        ))
        if self.why is not None:
            return
        for m in loaded:
            src, why = ctx.tri_source(m.key)
            if why is not None:
                self.why = why
                return
            self.srcs[m.label] = src
            self.bounds[m.label] = ctx.world_bounds(m.key)
        # `self`'s scope: both sides of a pair; the named side alone in
        # the one-vs-rest form (its partners are the rest of the asset, and
        # clearance against them already holds per copy).
        self.scope = self.mem_a if self.others_mode else self.flat
        self.inst = [
            n for n in self.scope
            if self.srcs[n][1] is not None and n not in self.copies
        ]

    def members(self, name: str) -> list[str]:
        """The members of a side, by the name the entry gives it (a
        copy's by its output too), and a partner of the one-vs-rest
        form as its own one member."""
        return self._members[name]

    def _copy(self, ctx: Context, entry: dict, member: Member, index: int) -> str:
        """Resolve an ``[output, copy]`` side to its label (DESIGN 5.2).
        A copy the output does not have sets ``why`` (``missing_copy``)."""
        label = f"{member.label}[{index}]"
        self.copies.add(label)
        if self.why is not None:
            return label
        src, why = ctx.tri_source(member.key)
        if why is not None:
            self.why = why
        elif src[1] is None or index >= len(src[1]):
            self.why = missing_copy(
                entry, member.output, index, None if src[1] is None else len(src[1]),
            )
        else:
            self.srcs[label] = copy_source(src, index)
            self.bounds[label] = source_copy_bounds(src, index)
        return label

    def pair_broad(self, x: str, y: str) -> dict[tuple[str, str], float | None]:
        """The broad-phase result per member pair of two sides."""
        return {
            (p, q): surface_distance(self.srcs[p], self.bounds[p], self.srcs[q], self.bounds[q], self.tol)
            for p in self.members(x) for q in self.members(y)
        }

    @staticmethod
    def pair_best(broad: dict) -> float | None:
        found = [d for d in broad.values() if d is not None]
        return min(found) if found else None

    def pair_gap(self, x: str, y: str) -> float:
        return min(
            aabb_gap(*self.bounds[p], *self.bounds[q])
            for p in self.members(x) for q in self.members(y)
        )

    def pair_exact(self, broad: dict) -> float:
        """The exact closest approach over member pairs, each pair under
        its own proven bound (a union's bound is not a member's)."""
        return min(
            exact_surface_distance(self.srcs[p], self.bounds[p], self.srcs[q], self.bounds[q], upper=up)
            for (p, q), up in broad.items()
        )
