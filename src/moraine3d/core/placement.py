"""Where a parent puts what it holds (DESIGN 4.1).

An output's value is its unplaced form. A parent places each child by
``T(translate) . R . T(-pivot)``, ``R`` the rotation ``transform``
applies (``rotation``, the one definition). An output held by several
parents has one placement under each, and a placement is named by its
path: the parents above it, outermost first, then the output.

Everything that reads the hierarchy reads it here, so a placement is
one matrix whoever asks.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# The path of the asset's root, the outermost frame.
ROOT: tuple[str, ...] = ()
PATH_SEPARATOR = "/"


def rotation(rotate_deg) -> np.ndarray:
    """The 3x3 rotation of ``[rx, ry, rz]`` degrees, applied
    extrinsically in X, Y, Z order: ``Rz @ Ry @ Rx``."""
    r = np.deg2rad(np.asarray(rotate_deg, dtype=np.float64))
    cx, cy, cz = np.cos(r)
    sx, sy, sz = np.sin(r)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def parent_matrix(entry: Mapping) -> np.ndarray:
    """A parent's own 4x4 matrix, ``T(translate) . R . T(-pivot)``: the
    point ``pivot`` of what it holds lands on ``translate``, turned
    about it by ``rotate_deg``."""
    r = rotation(entry["rotate_deg"])
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = (
        np.asarray(entry["translate"], dtype=np.float64)
        - r @ np.asarray(entry["pivot"], dtype=np.float64)
    )
    return m


def path_text(path: Sequence[str]) -> str:
    return PATH_SEPARATOR.join(path)


@dataclass(frozen=True, eq=False)
class Placement:
    """One placement of one output. ``steps`` holds the matrix of each
    parent on the path, in the path's order."""

    path: tuple[str, ...]
    steps: tuple[np.ndarray, ...] = ()

    @property
    def output(self) -> str:
        return self.path[-1]

    def matrix(self, frame: Sequence[str] = ROOT) -> np.ndarray:
        """The placement's matrix in ``frame``, a prefix of its path:
        the matrices of the parents below that frame, multiplied
        outermost first. Identity where none is."""
        m = np.eye(4)
        for step in self.steps[len(frame):]:
            m = m @ step
        return m


def _under(path: tuple[str, ...], frame: tuple[str, ...]) -> bool:
    """Whether ``path`` lies below ``frame``. A parent's own path is
    not below the frame it makes."""
    return len(path) > len(frame) and path[:len(frame)] == frame


@dataclass(frozen=True, eq=False)
class Unit:
    """What one name stands for at one place: one placement of an
    output, or a parent with every placement below it."""

    name: str
    path: tuple[str, ...]
    leaves: tuple[Placement, ...]


@dataclass(frozen=True, eq=False)
class Part:
    """An output's form in a measure: ``matrix`` moves the unplaced
    form into the measure's frame. ``path`` is the placement measured,
    None for the unplaced form itself."""

    output: str
    matrix: np.ndarray
    path: tuple[str, ...] | None


@dataclass(frozen=True, eq=False)
class Subject:
    """What a measure without a partner reads. ``frame`` is None
    where every name is an output: each is read unplaced."""

    frame: tuple[str, ...] | None
    parts: tuple[Part, ...]


@dataclass(frozen=True, eq=False)
class Pair:
    """One corresponding pair of a two-sided measure, in the frame
    that decided it."""

    frame: tuple[str, ...]
    a: tuple[Unit, ...]
    b: tuple[Unit, ...]

    def parts(self, side: tuple[Unit, ...]) -> tuple[Part, ...]:
        return tuple(
            Part(leaf.output, leaf.matrix(self.frame), leaf.path)
            for unit in side for leaf in unit.leaves
        )

    @property
    def key(self) -> tuple:
        """Equal for two pairs whose relative positions are the same:
        each side's outputs with the matrices declared from the frame
        down, compared exactly. Shapes are never compared."""
        def side(units):
            return tuple(sorted(
                (p.output, p.matrix.tobytes()) for p in self.parts(units)
            ))
        return side(self.a), side(self.b)


@dataclass(frozen=True, eq=False)
class Ambiguity:
    """A frame that holds unpaired placements of both sides, and two
    or more of one name: no rule says which goes with which."""

    frame: tuple[str, ...]
    a: tuple[tuple[str, ...], ...]
    b: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, eq=False)
class Pairing:
    """How a two-sided measure resolves over the placements of its
    names. ``unpaired`` holds the placements no frame found a partner
    for, by path."""

    pairs: tuple[Pair, ...] = ()
    ambiguous: Ambiguity | None = None
    unpaired: tuple[tuple[str, ...], ...] = ()

    def distinct(self) -> list[list[Pair]]:
        """The pairs grouped by relative position, in first-seen
        order: one of a group is measured for all of it."""
        groups: dict[tuple, list[Pair]] = {}
        for pair in self.pairs:
            groups.setdefault(pair.key, []).append(pair)
        return list(groups.values())


class Tree:
    """An asset's placements. ``outputs`` are the declared output
    names, ``absent`` those among them, or among the children, that
    have nothing to place: a parent skips an absent child, and is
    absent itself when it holds nothing else."""

    def __init__(
        self, parents: Mapping[str, Mapping] | None, outputs: Iterable[str],
        absent: Iterable[str] = (),
    ):
        self.parents = dict(parents or {})
        gone = frozenset(absent)
        self.outputs = tuple(o for o in outputs if o not in gone)
        present = frozenset(self.outputs)
        holder: dict[str, str] = {}
        held: set[str] = set()
        for name, entry in self.parents.items():
            for child in entry["children"]:
                if child in self.parents:
                    holder[child] = name
                else:
                    held.add(child)
        matrices = {n: parent_matrix(e) for n, e in self.parents.items()}

        # Each parent's own path: its holders, outermost first, then
        # itself.
        self._frames: dict[str, tuple[str, ...]] = {}
        for name in self.parents:
            chain = [name]
            while chain[-1] in holder:
                chain.append(holder[chain[-1]])
            self._frames[name] = tuple(reversed(chain))

        placements: list[Placement] = [
            Placement((o,)) for o in self.outputs if o not in held
        ]
        for name, entry in self.parents.items():
            frame = self._frames[name]
            steps = tuple(matrices[p] for p in frame)
            placements += [
                Placement(frame + (child,), steps)
                for child in entry["children"]
                if child in present and child not in self.parents
            ]
        # A fixed order whatever order the declarations came in.
        self.placements: tuple[Placement, ...] = tuple(
            sorted(placements, key=lambda p: p.path)
        )

    # -- names ----------------------------------------------------

    def frame_of(self, parent: str) -> tuple[str, ...]:
        """A parent's own path, the frame its children are placed in."""
        return self._frames[parent]

    def present(self, parent: str) -> bool:
        """Whether a parent holds anything that is there to place."""
        frame = self._frames[parent]
        return any(_under(p.path, frame) for p in self.placements)

    def frames(self) -> list[tuple[str, ...]]:
        """Every frame that holds a placement, innermost first, the
        root last."""
        found = {self._frames[n] for n in self.parents if self.present(n)}
        return sorted(found, key=lambda f: (-len(f), f)) + [ROOT]

    def units(self, name: str) -> tuple[Unit, ...]:
        """What a name stands for, place by place: an output's
        placements one by one, a parent with all it holds, and nothing
        for a name that is absent."""
        if name in self.parents:
            frame = self._frames[name]
            leaves = tuple(p for p in self.placements if _under(p.path, frame))
            return (Unit(name, frame, leaves),) if leaves else ()
        return tuple(
            Unit(name, p.path, (p,)) for p in self.placements if p.output == name
        )

    def shared(self, a: Iterable[str], b: Iterable[str]) -> list[tuple[str, ...]]:
        """The placements both sides stand for, by path: two sides
        that share one are measured against themselves there."""
        def reach(names):
            return {
                leaf.path for n in names for u in self.units(n) for leaf in u.leaves
            }
        return sorted(reach(a) & reach(b))

    # -- measures -------------------------------------------------

    def subject(self, names: Sequence[str]) -> Subject:
        """What a measure without a partner reads. An output's name is
        its unplaced form, read once however often it is placed. A
        parent's name is what it holds, placed, its own matrix
        included: it is read in the frame that holds the parent, or,
        for several parents, in the innermost frame that holds them
        all."""
        held = [n for n in names if n in self.parents]
        parts: list[Part] = [
            Part(n, np.eye(4), None) for n in names
            if n not in self.parents and self.units(n)
        ]
        if not held:
            return Subject(None, tuple(parts))
        above = [self._frames[n][:-1] for n in held]
        frame = above[0]
        for other in above[1:]:
            common = 0
            while (
                common < min(len(frame), len(other))
                and frame[common] == other[common]
            ):
                common += 1
            frame = frame[:common]
        for name in held:
            for unit in self.units(name):
                parts += [
                    Part(leaf.output, leaf.matrix(frame), leaf.path)
                    for leaf in unit.leaves
                ]
        return Subject(frame, tuple(parts))

    def pairing(self, a: Sequence[str], b: Sequence[str]) -> Pairing:
        """The corresponding pairs of a two-sided measure. A side is
        the names it stands for, one for a plain name and the members
        for a group. Frames are taken innermost first,
        the root last and like any other. In a frame, a side is whole
        when each of its names has exactly one placement there not yet
        paired: two whole sides pair, and what is paired is never
        paired again further out. A side with nothing there, or not
        yet whole, waits for an outer frame. Both sides there and two
        or more placements of one name is ambiguous. What never pairs
        is returned unpaired."""
        units = {n: self.units(n) for n in {*a, *b}}
        used: set[tuple[str, tuple[str, ...]]] = set()
        pairs: list[Pair] = []

        def side(names, frame):
            found = {
                n: [
                    u for u in units[n]
                    if (n, u.path) not in used and _under(u.path, frame)
                ]
                for n in names
            }
            counts = [len(v) for v in found.values()]
            if max(counts) > 1:
                state = "many"
            elif min(counts) == 1:
                state = "whole"
            else:
                state = "some" if max(counts) else "none"
            return state, found

        for frame in self.frames():
            (sa, fa), (sb, fb) = side(a, frame), side(b, frame)
            if sa == "whole" and sb == "whole":
                ua = tuple(fa[n][0] for n in a)
                ub = tuple(fb[n][0] for n in b)
                pairs.append(Pair(frame, ua, ub))
                used.update((u.name, u.path) for u in ua + ub)
            elif "many" in (sa, sb) and "none" not in (sa, sb):
                def paths(found):
                    return tuple(sorted(u.path for v in found.values() for u in v))
                return Pairing(
                    tuple(pairs), Ambiguity(frame, paths(fa), paths(fb)),
                )
        unpaired = sorted(
            u.path for n, us in units.items() for u in us
            if (n, u.path) not in used
        )
        return Pairing(tuple(pairs), None, tuple(unpaired))

    def against_rest(self, names: Sequence[str]) -> tuple[tuple[Part, ...], tuple[Part, ...]]:
        """A subject against every other placement (the one-against-
        the-rest form): what the names stand for, and each placement
        outside it, all in the root frame. The rest counts by
        placement, so another placement of an output the subject also
        holds is one of the rest."""
        mine = {
            leaf.path: leaf
            for n in names for u in self.units(n) for leaf in u.leaves
        }

        def part(p: Placement) -> Part:
            return Part(p.output, p.matrix(ROOT), p.path)

        rest = tuple(part(p) for p in self.placements if p.path not in mine)
        return tuple(part(mine[k]) for k in sorted(mine)), rest
