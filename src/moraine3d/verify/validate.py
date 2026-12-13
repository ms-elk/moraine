"""Deterministic geometry validation (verify tier 1 — DESIGN 8.3).

Zero-token checks the engine can settle without stats or pixels. Every
failing check states the shortest path to a fix (DESIGN 8.2). Profile
validation (container conformance etc.) lives with the export profiles
(DESIGN 9); these are the profile-independent invariants.
"""

from __future__ import annotations

import json

import numpy as np
import trimesh

from ..core import asserts as vocab
from ..core.asset import BUDGET_ORDER, KNOWN_BUDGETS
from ..core.placement import Tree, path_text
from ..core.mesh import (
    DEGEN_HEIGHT_TOL,
    NEUTRAL_MATERIAL_NAME,
    Image,
    Instances,
    Value,
    degenerate_tri_count,
    proto_of,
)
from . import bounds, placing, solids
from .asserts import HONESTY_KEYS, check_asserts, warnings as assert_warnings
from .asserts.common import unchecked_instanced

# Real-world scale sanity range for a single asset, meters.
_SCALE_MIN, _SCALE_MAX = 0.001, 1000.0

# Ground tolerance, meters (DESIGN 4.1 ground checks): asset-level
# ``grounded`` passes when the asset's true minimum y is at most this
# above 0; per-output ``not_sunk`` fails below -this.
GROUND_TOL = 1e-3


def _check(name: str, ok: bool, message: str | None = None, **detail) -> dict:
    c: dict = {"check": name, "ok": bool(ok)}
    if not ok and message:
        c["fix"] = message
    if detail:
        c["detail"] = detail
    return c


def _min_y(value: Value) -> float:
    """True minimum y of a geometry value, measured on actual vertices.

    For Instances the conservative AABB-corner bounds() can dip below the
    real surface (a compound-rotated curved prototype reads ~40 mm low at
    8°+8°), so both ground checks measure vertices. Only min y is needed,
    so it is the y row of each instance matrix against the prototype —
    cheap at a tier that already loads the mesh. stats() bounds stay the
    fast conservative AABB; the ground checks are the authority on
    ground contact.
    """
    if isinstance(value, Instances):
        v = value.prototype.vertices.astype(np.float64)
        xf = value.transforms
        ys = v @ xf[:, 1, :3].T + xf[:, 1, 3]  # (n, k) transformed y only
        return float(ys.min())
    lo, _hi = value.bounds()
    return float(lo[1])


# One form of an output the ground and enclosure checks read: its
# label (a placement's path, or the output's name where no parent
# holds it), the value where its parents put it in the asset's root
# frame, and the matrix that put it there (None: the value itself).
_Form = tuple[str, Value, "np.ndarray | None"]


def _placed_forms(values: dict[str, Value], tree: Tree | None) -> dict[str, list[_Form]]:
    """The forms of each geometry output a parent holds (DESIGN 4.1),
    one for each placement: the checks that count copies count
    placements. An output no parent holds has no entry, and is read as
    it is."""
    found: dict[str, list[_Form]] = {}
    if tree is None:
        return found
    with np.errstate(all="ignore"):  # a non-finite output is `finite`'s to report
        for p in tree.placements:
            value = values[p.output]
            if len(p.path) > 1 and not isinstance(value, Image):
                matrix = p.matrix()
                found.setdefault(p.output, []).append(
                    (path_text(p.path), placing.placed(value, matrix), matrix)
                )
    return found


def _forms(values: dict[str, Value], forms: dict[str, list[_Form]], name: str) -> list[_Form]:
    return forms.get(name) or [(name, values[name], None)]


def _check_not_sunk(
    value: Value, output: str, policy: dict | None, placed: list[_Form] | None = None,
) -> dict:
    """Below-ground check (DESIGN 4.1): the output's true minimum y no
    lower than GROUND_TOL below the ground plane, or waived. An output
    parents hold is read where each places it (``placed``), and the
    lowest placement is the one named.

    The sinking direction of the ground split: sinking is an output
    property — the report names the culprit and the fix is one upward
    translate — while resting on the ground is an asset property
    (``_check_asset_grounded``). The waiver documents geometry that
    intentionally extends below ground (a foundation, a terrain slab).
    """
    if policy is not None and policy.get("not_sunk") is False:
        return {"check": "not_sunk", "ok": True, "waived": True}
    if placed:
        min_y, lowest = min((_min_y(form), label) for label, form, _ in placed)
        if min_y < -GROUND_TOL:
            return _check(
                "not_sunk", False,
                f"placement '{lowest}' sinks {-min_y:.6g} m below the ground "
                f"plane (min y = {min_y:.6g}); raise the parent that places "
                f"it, or the output, by {-min_y:.6g} in y, or waive with "
                f'mo.waive("{output}", "not_sunk") if it '
                f"intentionally extends below ground",
                min_y=round(min_y, 6), placement=lowest,
            )
        return _check("not_sunk", True)
    min_y = _min_y(value)
    if min_y < -GROUND_TOL:
        return _check(
            "not_sunk", False,
            f"sinks {-min_y:.6g} m below the ground plane (min y = "
            f"{min_y:.6g}); translate +{-min_y:.6g} in y, or waive with "
            f'mo.waive("{output}", "not_sunk") if it '
            f"intentionally extends below ground",
            min_y=round(min_y, 6),
        )
    return _check("not_sunk", True)


def _check_asset_grounded(
    values: dict[str, Value],
    per_checks: dict[str, list[dict]],
    asset_checks: dict | None,
    forms: dict[str, list[_Form]] | None = None,
) -> dict | None:
    """Asset-level ground contact (DESIGN 4.1 asset_checks): the true
    minimum y across all geometry outputs, each where its parents
    place it (``forms``), reaches the ground plane —
    within GROUND_TOL of 0, from above or below.

    The floating direction of the ground split: red means the whole
    asset hovers, and the fix is one downward translate of the asset.
    A sunk output already reaches the plane, so it satisfies this check
    and is named by its own ``not_sunk`` entry — one culprit, one red.
    The waiver documents support outside the asset (a hanging fixture,
    a parts-bin sub-asset). None = no geometry outputs to measure.
    """
    eligible = [
        form for name, v in values.items()
        if not isinstance(v, Image) and _finite_ok(per_checks[name])
        for _, form, _ in _forms(values, forms or {}, name)
    ]
    if not eligible:
        return None
    if asset_checks is not None and asset_checks.get("grounded") is False:
        return {"check": "grounded", "ok": True, "waived": True}
    min_y = min(_min_y(v) for v in eligible)
    if min_y > GROUND_TOL:
        return _check(
            "grounded", False,
            f"the asset floats {min_y:.6g} m above the ground plane "
            f"(lowest output min y = {min_y:.6g}); translate the asset "
            f"-{min_y:.6g} in y, or waive with "
            f'mo.waive_asset("grounded") if its support is '
            f"outside this asset",
            min_y=round(min_y, 6),
        )
    return _check("grounded", True)


def _extent(value: Value) -> tuple[np.ndarray, np.ndarray]:
    """The box ``scale_sane`` reads a geometry value by: an instanced
    one's conservative bounds, a mesh's own vertices."""
    if isinstance(value, Instances):
        return value.bounds()
    v = value.vertices.astype(np.float64)
    return v.min(axis=0), v.max(axis=0)


def validate_value(value: Value, placed: list[_Form] | None = None) -> list[dict]:
    """The checks of one output's own value (DESIGN 4.1). The shape
    checks read the value as it is, once however often it is placed.
    ``placed`` holds the forms of an output parents hold: ``scale_sane``
    reads the box over all of them, and ``finite`` fails for a
    placement whose vertices or copies land beyond what a float32
    holds."""
    checks: list[dict] = []
    if isinstance(value, Image):
        # Texture buffers: geometry checks do not apply; finiteness does.
        finite = bool(np.isfinite(value.pixels).all())
        checks.append(_check("finite", finite, "image has NaN/inf pixels; check op params"))
        return checks
    proto = proto_of(value)
    v = proto.vertices.astype(np.float64)
    f = proto.faces.astype(np.int64)

    # Finiteness covers everything the value carries: vertices, normals,
    # UVs, extra attribute slots, instance transforms, and bound-material
    # factors and texture pixels — NaN in any of them would otherwise slip
    # through every threshold comparison downstream (never-silent, P6).
    bad = [] if np.isfinite(v).all() else ["vertices"]
    if proto.normals is not None and not np.isfinite(proto.normals).all():
        bad.append("normals")
    if proto.uv is not None and not np.isfinite(proto.uv).all():
        bad.append("uv")
    for slot in sorted(proto.attributes or {}):
        arr = proto.attributes[slot]
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            bad.append(f"attribute '{slot}'")
    if isinstance(value, Instances) and not np.isfinite(value.transforms).all():
        bad.append("instance transforms")
    if proto.material is not None:
        factors = [
            *proto.material.base_color_factor,
            proto.material.metallic_factor,
            proto.material.roughness_factor,
            *proto.material.emissive_factor,
            proto.material.normal_scale,
        ]
        if not np.isfinite(factors).all():
            bad.append("material factors")
        for slot in sorted(proto.material.textures):
            if not np.isfinite(proto.material.textures[slot].pixels).all():
                bad.append(f"material texture '{slot}'")
    checks.append(
        _check(
            "finite", not bad,
            f"NaN/inf in {', '.join(bad)}; check op params" if bad else None,
        )
    )
    if bad:
        return checks  # everything downstream would be noise
    if placed:
        far = sorted(
            label for label, form, _ in placed
            if not all(np.abs(b).max() <= placing.FLOAT32_MAX for b in _extent(form))
        )
        if far:
            checks[-1] = _check(
                "finite", False,
                f"placement(s) {far} land beyond what a float32 holds, and an "
                f"export writes positions in one: the parents carry the "
                f"output's own vertices or copies past it; bring those "
                f"nearer the origin",
                placements=far,
            )
            return checks

    degen = degenerate_tri_count(v, f)
    checks.append(
        _check(
            "no_degenerate_tris", degen == 0,
            f"{degen} triangle(s) thinner than {DEGEN_HEIGHT_TOL:g} m; usually "
            f"exactly-coplanar boolean operands (embed a joined part >= 1 mm, "
            f"overshoot a cutter past the face it cuts), duplicate points, or "
            f"a collapsed scale",
            count=degen,
        )
    )

    tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
    tm.merge_vertices()
    checks.append(
        _check(
            "watertight", bool(tm.is_watertight),
            "surface has open boundary edges; extrude/close it before boolean or export",
        )
    )

    if placed:
        boxes = [_extent(form) for _, form, _ in placed]
        lo = np.minimum.reduce([b[0] for b in boxes])
        hi = np.maximum.reduce([b[1] for b in boxes])
    elif isinstance(value, Instances):
        lo, hi = value.bounds()
    else:
        lo, hi = v.min(axis=0), v.max(axis=0)
    dim = float((hi - lo).max())
    checks.append(
        _check(
            "scale_sane", _SCALE_MIN <= dim <= _SCALE_MAX,
            f"largest dimension is {dim:.6g} m - outside [{_SCALE_MIN}, {_SCALE_MAX}]; "
            f"moraine units are meters (DESIGN 4.3), check size params",
            largest_dim_m=round(dim, 6),
        )
    )

    if isinstance(value, Instances):
        checks.append(_check("instancing_intact", True, instances=len(value.transforms)))
    return checks


def _finite_ok(checks: list[dict]) -> bool:
    return all(c["ok"] for c in checks if c["check"] == "finite")


def _opaque(material) -> bool:
    """Can this material hide what is behind it? (Conservative.)

    The neutral default is opaque. A base-color alpha factor below 1
    makes an output ineligible as an enclosure container — false
    negatives are fine here, false "invisible" verdicts are not. Textures
    carry no alpha (a base-color texture is 3-channel by contract), so
    the factor is the whole transparency signal.
    """
    if material is None:
        return True
    return bool(material.base_color_factor[3] >= 1.0)


# The material channels a verdict reads for more than finiteness and
# identity (DESIGN 7.2): a base color's alpha decides what encloses
# (``not_enclosed``). A check that comes to read another channel names
# it here, since the viewer's accept validates nothing for a pick of
# the others alone.
VERDICT_CHANNELS = frozenset({"base_color"})


def _append_material_name_checks(
    values: dict[str, Value],
    per_checks: dict[str, list[dict]],
    origins: dict[str, dict] | None,
) -> None:
    """Material-name uniqueness: the ``material_name_unique`` check.

    A material name is export identity (DESIGN 4.1/9.1): one name bound
    to two different contents is a GLB writer hard error, so plain
    ``validate`` gates it — green must never outrun ``export``. Every
    output carrying a colliding name fails; the fix routes to ``asset_ref``
    ``material_rename`` when the output's material arrives through a
    reference (``origins[name]["refs"]`` names the ref nodes — the
    consumer's only handle on a name authored elsewhere), else to the
    local rename or content merge. The fix names every colliding side
    with its route and offers either: which side deviates from the
    design is the author's call, and steering at the majority side would
    invert a deliberate variant. Never waivable: the export failure it
    mirrors is not waivable either.
    """
    by_name: dict[str, dict[str, list[str]]] = {}  # name -> content hash -> outputs
    for name, value in values.items():
        if isinstance(value, Image):
            continue
        mat = proto_of(value).material
        if mat is not None:
            by_name.setdefault(mat.name, {}).setdefault(mat.content_hash(), []).append(name)
    for mat_name, by_hash in by_name.items():
        if len(by_hash) < 2:
            continue
        involved = sorted(n for outs in by_hash.values() for n in outs)
        refs_of = {
            n: ((origins or {}).get(n) or {}).get("refs") or [] for n in involved
        }
        sides = ", ".join(
            f"'{n}' (via asset_ref {refs_of[n]})" if refs_of[n] else f"'{n}' (authored here)"
            for n in involved
        )
        routes = []
        if any(refs_of.values()):
            routes.append(
                f"set \"material_rename\": {{\"{mat_name}\": \"<new name>\"}} on the "
                f"asset_ref node of the reference-borne side"
            )
        if not all(refs_of.values()):
            routes.append("rename the material node of the locally authored side")
        fix = (
            f"material name '{mat_name}' is bound to different params across "
            f"outputs {sides}; material names are export identity - give the "
            f"side that deviates from the design its own identity "
            f"({' / '.join(routes)}), or make the params identical"
        )
        for name in involved:
            per_checks[name].append(
                _check(
                    "material_name_unique", False, fix,
                    material=mat_name, outputs=[n for n in involved if n != name],
                )
            )


def check_budgets(
    values: dict[str, Value],
    budgets: dict[str, int],
    tree: Tree | None = None,
) -> list[dict]:
    """Asset-declared budgets (DESIGN 4.1/9.1), gating like asserts:
    one entry per declared key, each judged on its own, in the
    vocabulary's order. A budget counts what the asset's outputs ship,
    reference-borne content included, and ``values`` holds no absent
    output. ``tree`` is the asset's placements over those outputs: an
    output parents hold ships once under each."""
    unknown = set(budgets) - KNOWN_BUDGETS
    if unknown:  # the loader rejects these; a direct caller must not get a silent pass
        raise ValueError(f"unknown budget(s) {sorted(unknown)}")
    return [
        _BUDGETS[key](values, budgets[key], tree)
        for key in BUDGET_ORDER if key in budgets
    ]


def _placed(tree: Tree | None, name: str) -> int:
    """How many times an output is placed: once without parents."""
    return 1 if tree is None else tree.count(name)


def _materials_budget(values: dict[str, Value], limit: int, tree=None) -> dict:
    """``materials``: distinct material identities the asset ships —
    content identities (name + params + textures) over every mesh
    output, identities arriving through a reference included (a budget
    bounds the exported asset, DESIGN 4.1; shared identities count
    once, so deliberate kit-wide sharing is never penalized), plus the
    neutral default once when any output binds no material (it ships
    as a real glTF material). Each identity reports the outputs
    binding it and whether it is structurally its own identity
    (transparent or emissive materials cannot share with opaque ones),
    so the fix can tell "share these" from "this one cannot merge".
    """
    by_hash: dict[str, dict] = {}
    for name, value in values.items():
        if isinstance(value, Image):
            continue
        mat = proto_of(value).material
        key, mat_name, transparent, emissive = (
            ("neutral", NEUTRAL_MATERIAL_NAME, False, False) if mat is None
            else (mat.content_hash(), mat.name, not _opaque(mat), mat.is_emissive())
        )
        ident = by_hash.setdefault(key, {
            "name": mat_name, "outputs": [],
            "transparent": transparent, "emissive": emissive,
        })
        ident["outputs"].append(name)
    for ident in by_hash.values():
        ident["outputs"].sort()
    identities = sorted(by_hash.values(), key=lambda i: (i["name"], i["outputs"]))
    count = len(identities)
    entry: dict = {
        "budget": "materials", "ok": count <= limit, "count": count, "limit": limit,
        "identities": identities,
    }
    if count > limit:
        structural = [i["name"] for i in identities if i["transparent"] or i["emissive"]]
        fix = (
            f"{count} distinct material identities exceed the declared budget "
            f"of {limit}; share one material name+params across parts where "
            f"the look allows, or ask the human to raise mo.budget(materials = "
            f"{count}) in the requirements file if the budget was wrong"
        )
        if structural:
            fix += (
                f" (transparent/emissive identities cannot merge with opaque "
                f"ones: {structural})"
            )
        entry["fix"] = fix
    return entry


# Outputs a failing ``triangles`` entry names, the ones carrying the most.
_LISTED_OUTPUTS = 3


def _triangles_budget(values: dict[str, Value], limit: int, tree=None) -> dict:
    """``triangles``: the rendered triangle total, each instanced
    output's prototype multiplied by its copies, and each output by
    its placements (DESIGN 4.1) — the number ``stats`` rolls up as
    ``asset.tris``."""
    drawn = {
        name: len(proto_of(value).faces)
        * (len(value.transforms) if isinstance(value, Instances) else 1)
        * _placed(tree, name)
        for name, value in values.items() if not isinstance(value, Image)
    }
    count = sum(drawn.values())
    entry: dict = {"budget": "triangles", "ok": count <= limit, "count": count, "limit": limit}
    if count > limit:
        most = sorted(drawn.items(), key=lambda kv: (-kv[1], kv[0]))[:_LISTED_OUTPUTS]
        listed = ", ".join(f"'{name}' ({tris})" for name, tris in most)
        entry["fix"] = (
            f"{count} rendered triangles exceed the declared budget of {limit}; "
            f"the outputs that carry the most: {listed}; lower their segment "
            f"or copy counts, or ask the human to raise mo.budget(triangles = "
            f"{count}) in the requirements file if the budget was wrong"
        )
    return entry


def _parts_budget(values: dict[str, Value], limit: int, tree=None) -> dict:
    """``parts``: the exportable parts (DESIGN 4.1, 9.1) — a mesh
    output is one, an instanced output one, an image output none, and
    an output parents hold one for each placement — the number
    ``stats`` rolls up as ``asset.parts``."""
    placed = {
        name: _placed(tree, name)
        for name, value in values.items() if not isinstance(value, Image)
    }
    count = sum(placed.values())
    entry: dict = {"budget": "parts", "ok": count <= limit, "count": count, "limit": limit}
    if count > limit:
        held = (
            ", an output parents hold as one for each placement"
            if count > len(placed) else ""
        )
        entry["fix"] = (
            f"{count} parts exceed the declared budget of {limit} (every "
            f"geometry output ships as one part, an instanced output as "
            f"one{held}); put under one output what needs no part of its own, or "
            f"ask the human to raise mo.budget(parts = {count}) in the "
            f"requirements file if the budget was wrong"
        )
    return entry


_BUDGETS = {
    "materials": _materials_budget,
    "triangles": _triangles_budget,
    "parts": _parts_budget,
}


# Relative volume slack for "intersection == inner": the manifold round-trip
# stores float32 vertices, so exact equality is not available.
_ENCLOSE_VOL_RTOL = 1e-4


def _encloses(container, inner, container_vol: float | None = None) -> bool:
    """True iff manifold ``inner`` lies entirely inside ``container``.

    The container must be strictly larger: coincident duplicates would
    otherwise "enclose" each other and both flag. (A coincident duplicate
    is its own kind of defect — z-fighting — but not this check's.)
    ``container_vol`` lets a per-instance caller hoist the loop-invariant
    container volume.
    """
    vol = solids.manifold_volume(inner)
    if container_vol is None:
        container_vol = solids.manifold_volume(container)
    if container_vol <= vol * (1.0 + _ENCLOSE_VOL_RTOL):
        return False
    inter = container ^ inner
    if inter.is_empty():
        return False
    return solids.manifold_volume(inter) >= vol * (1.0 - _ENCLOSE_VOL_RTOL)


def _append_enclosure_checks(
    values: dict[str, Value],
    per_checks: dict[str, list[dict]],
    checks_policy: dict[str, dict] | None,
    proto_manifold=None,
    copy_bounds=None,
    forms: dict[str, list[_Form]] | None = None,
) -> None:
    """Full-enclosure detection: the ``not_enclosed`` check.

    An output completely inside another opaque output contributes no
    visible pixels while passing every structural check (DESIGN §4.1).
    Containment is exact, via the manifold3d kernel: enclosed iff
    volume(inner ∩ container) equals volume(inner) (within float32
    round-trip slack). Candidate
    containers are single-Mesh outputs that are finite, watertight, and
    opaque (`_opaque`); Instances are tested as inner candidates — the
    output fails only when *every* instance is enclosed — never as
    containers (per-instance enclosure has no single answer). An inner
    surface that is not watertight cannot be built as a solid and is
    skipped: the check under-reports, it never false-fails.

    Gating, waivable per output like ``not_sunk``
    (``"checks": {"<output>": {"not_enclosed": false}}`` documents an
    intentional interior part). The check entry appears only on failure,
    waiver, or an unresolved copy — absence means "no opaque container
    encloses it". An instanced output is judged over all of its copies
    together, so one fully swallowed copy passes; when some copy's box
    lies inside an opaque container's box and the output did not fail,
    a green entry names the output under ``unchecked.instanced_copies``
    (the asserts convention — the report says what it did not
    quantify, never a silent gap; per-copy enclosure is not tested).

    Placements count as copies do (``forms``, DESIGN 4.1): an output
    parents hold is read where each places it, each placement of a
    container is a container, and the output fails only when every
    placement is enclosed. Where some are, the green entry names them
    under ``unchecked.placements``.
    """
    # Exact-vertex AABBs for the cheap prefilter; manifolds built lazily —
    # most validates never run a single CSG intersection.
    forms = forms or {}
    spots: dict[str, list[_Form]] = {}
    boxes: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for name, v in values.items():
        if isinstance(v, Image) or not _finite_ok(per_checks[name]):
            continue
        spots[name] = _forms(values, forms, name)
        boxes[name] = [bounds.world_bounds(form) for _, form, _ in spots[name]]
    manifolds: dict[str, object | None] = {}
    placed_solids: dict[str, object] = {}

    def manifold_of(name: str):
        # Prefer the caller's shared memo (validate_outputs shares one
        # prototype-solid build between this check and check_asserts —
        # each build re-welds the mesh, ~seconds on large outputs).
        if proto_manifold is not None:
            return proto_manifold(name)
        if name not in manifolds:
            mesh = proto_of(values[name])
            manifolds[name] = solids.to_manifold(mesh.vertices, mesh.faces)
        return manifolds[name]

    def solid_at(name: str, spot: _Form):
        """A single-mesh output's solid where one placement puts it."""
        base = manifold_of(name)
        label, _, matrix = spot
        if matrix is None or isinstance(base, solids.NoSolid):
            return base
        if label not in placed_solids:
            placed_solids[label] = placing.placed_solid(base, matrix)
        return placed_solids[label]

    def enclosed_by(name: str, spot: _Form, cname: str, cspot: _Form) -> bool:
        container = solid_at(cname, cspot)
        if isinstance(container, solids.NoSolid):
            return False
        inner = manifold_of(name)
        if isinstance(inner, solids.NoSolid):
            return False
        form = spot[1]
        if isinstance(form, Instances):
            vol_container = solids.manifold_volume(container)
            return all(
                _encloses(
                    container,
                    inner.transform(np.ascontiguousarray(t[:3, :4])),
                    vol_container,
                )
                for t in form.transforms
            )
        return _encloses(container, solid_at(name, spot))

    containers = [
        (cname, cspot, box)
        for cname in boxes
        if not isinstance(values[cname], Instances) and _opaque(values[cname].material)
        for cspot, box in zip(spots[cname], boxes[cname])
    ]
    for name in boxes:
        policy = (checks_policy or {}).get(name)
        if policy is not None and policy.get("not_enclosed") is False:
            per_checks[name].append({"check": "not_enclosed", "ok": True, "waived": True})
            continue
        inside: list[tuple[str, str]] = []  # (placement, the container around it)
        for spot, (lo, hi) in zip(spots[name], boxes[name]):
            for cname, cspot, (clo, chi) in containers:
                if cname == name:
                    continue
                if not (np.all(lo >= clo) and np.all(hi <= chi)):
                    continue
                if enclosed_by(name, spot, cname, cspot):
                    inside.append((spot[0], cspot[0]))
                    break
        waive = f'mo.waive("{name}", "not_enclosed") if intentional'
        if len(inside) == len(spots[name]):
            if len(inside) == 1:
                per_checks[name].append(
                    _check(
                        "not_enclosed", False,
                        f"completely enclosed in opaque output '{inside[0][1]}' - "
                        f"contributes no visible pixels; reposition it, use it "
                        f"as a boolean cutter, or waive with {waive}",
                        container=inside[0][1],
                    )
                )
            else:
                listed = ", ".join(f"'{p}' in '{c}'" for p, c in inside)
                per_checks[name].append(
                    _check(
                        "not_enclosed", False,
                        f"every placement is completely enclosed in an opaque "
                        f"output ({listed}) - contributes no visible pixels; "
                        f"reposition it, use it as a boolean cutter, or waive "
                        f"with {waive}",
                        placements=[list(row) for row in inside],
                    )
                )
            continue
        entry: dict | None = None
        if inside:
            # Some placement shows: the output passes, and the report
            # names the placements that do not.
            entry = _check("not_enclosed", True)
            entry["unchecked"] = {"placements": [p for p, _ in inside]}
        if isinstance(values[name], Instances) and containers:
            # The union verdict says nothing about one copy sitting inside a
            # container on its own: name the output as unquantified when a
            # copy's exact box lies inside some container's box.
            for label, form, matrix in spots[name]:
                klo, khi = (
                    copy_bounds(name) if copy_bounds is not None and matrix is None
                    else bounds.copy_world_bounds(form)
                )
                if any(
                    bool(np.any(np.all(klo >= clo, axis=1) & np.all(khi <= chi, axis=1)))
                    for cname, _, (clo, chi) in containers if cname != name
                ):
                    entry = entry or _check("not_enclosed", True)
                    unchecked_instanced(entry, "instanced_copies", [name])
                    break
        if entry is not None:
            per_checks[name].append(entry)


def validate_outputs(
    values: dict[str, Value],
    checks_policy: dict[str, dict] | None = None,
    warnings: list[dict] | None = None,
    asserts: list[dict] | None = None,
    *,
    asset_checks: dict | None = None,
    budgets: dict[str, int] | None = None,
    origins: dict[str, dict] | None = None,
    ref_embeds: dict | None = None,
    groups: dict[str, list[str]] | None = None,
    params: list[dict] | None = None,
    sites: dict[str, dict] | None = None,
    absent: list[str] | None = None,
    excused=(),
    empty=(),
    parents: dict[str, dict] | None = None,
) -> dict:
    """Tier-1 report over named outputs.

    ``checks_policy`` is the asset's root "checks" object (per-output
    waivers); ``asset_checks`` the root "asset_checks" object
    (asset-level waivers), consumed by the asset-level ``grounded``
    check and reported as the top-level ``asset_checks`` list.
    ``warnings`` are advisory graph-level findings (attribute
    drops); they ride in the report but never affect ``ok``. ``asserts``
    are the asset's root assertions; they gate ``ok`` like checks, and
    the built-in entries (vocab.BUILTIN_ENTRIES, the overlap guard)
    join them on every run — overlap is checked by default, not by
    authorship.
    ``budgets`` are the asset's root budgets (DESIGN 9.1): reported under
    ``budgets`` and gating like asserts; absent = not checked.
    ``origins`` (``walks.material_origins``) says per output
    which asset_ref nodes its material identity arrives through — the
    uniqueness fix routing (None = no routing). ``ref_embeds``
    (``Evaluation.embedded_via_refs()``) extends the guard's cede with
    embedded declarations arriving through references. ``groups`` is
    the asset's root ``groups`` object, the assert-side name vocabulary
    (``check_asserts``). ``params`` are the declared knobs' range
    entries (``core.params.range_entries``, DESIGN 6): reported under
    ``params`` and gating like budgets; absent = no knob carries a range.
    ``sites`` (``Evaluation.output_sites()``) is each output's recipe
    position, carried on its entry. ``absent`` names the outputs the
    asset does not have (DESIGN 4.1): reported under ``absent``, and an
    assert that reaches one fails as its own entry, unless every one it
    reaches is among ``excused``, the optional outputs whose knob is off
    (``core.asset.excused_outputs``). ``empty`` are the absent ones that
    are declared and have no copies, which ``count`` still measures.
    ``parents`` is the asset's root ``parents`` object (DESIGN 4.1):
    the budgets count an output once for each placement, the checks
    that count copies read it where each placement puts it, and an
    assert's names resolve over the placements (``check_asserts``).
    """
    tree = Tree(parents, values) if parents else None
    forms = _placed_forms(values, tree)
    per_checks: dict[str, list[dict]] = {}
    for name, value in values.items():
        checks = validate_value(value, forms.get(name))
        # Skip the ground checks on images (no geometry) and on
        # non-finite geometry: NaN bounds compare False against every
        # threshold and would silently pass the check.
        if not isinstance(value, Image) and _finite_ok(checks):
            checks.append(
                _check_not_sunk(
                    value, name, (checks_policy or {}).get(name), forms.get(name),
                )
            )
        per_checks[name] = checks
    # One prototype-solid build and one per-copy bounds pass per output,
    # shared by the enclosure check and the asserts below — a build
    # re-welds the whole mesh, a bounds pass touches every copy.
    proto_manifolds: dict[str, object | None] = {}
    copy_boxes: dict[str, tuple] = {}

    def proto_manifold(name: str):
        if name not in proto_manifolds:
            mesh = proto_of(values[name])
            proto_manifolds[name] = solids.to_manifold(mesh.vertices, mesh.faces)
        return proto_manifolds[name]

    def copy_bounds(name: str):
        if name not in copy_boxes:
            copy_boxes[name] = bounds.copy_world_bounds(values[name])
        return copy_boxes[name]

    _append_enclosure_checks(
        values, per_checks, checks_policy, proto_manifold, copy_bounds, forms,
    )
    _append_material_name_checks(values, per_checks, origins)
    out: dict[str, dict] = {}
    all_ok = True
    for name, checks in per_checks.items():
        ok = all(c["ok"] for c in checks)
        all_ok = all_ok and ok
        out[name] = {"ok": ok}
        if sites and name in sites:
            out[name].update(sites[name])
        out[name]["checks"] = checks
    report: dict = {"ok": all_ok, "outputs": out}
    if absent:
        report["absent"] = sorted(absent)
    asset_entry = _check_asset_grounded(values, per_checks, asset_checks, forms)
    if asset_entry is not None:
        report["asset_checks"] = [asset_entry]
        report["ok"] = report["ok"] and asset_entry["ok"]
    guarded = vocab.builtin_entries() + list(asserts or [])
    entries = check_asserts(
        values, guarded, proto_manifold, ref_embeds=ref_embeds, groups=groups,
        copy_bounds=copy_bounds, absent=absent or (), excused=excused,
        empty=empty, parents=parents,
    )
    report["asserts"] = entries
    report["ok"] = report["ok"] and all(e["ok"] for e in entries)
    if budgets:
        budget_entries = check_budgets(values, budgets, tree)
        report["budgets"] = budget_entries
        report["ok"] = report["ok"] and all(e["ok"] for e in budget_entries)
    if params:
        report["params"] = [dict(e) for e in params]
        report["ok"] = report["ok"] and all(e["ok"] for e in params)
    warnings = list(warnings or []) + assert_warnings(entries)
    if warnings:
        report["warnings"] = warnings
    return report


def _actionable(entry: dict) -> bool:
    """A green entry the reader still has to read: it carries one of the
    honesty keys (``HONESTY_KEYS``)."""
    return any(k in entry for k in HONESTY_KEYS)


def append_ref_asserts(report: dict, bundles: list[dict]) -> dict:
    """Extend a validate report with sub-asset assert entries (DESIGN
    4.6): each bundle (``Evaluation.ref_asserts()``) runs the built-in
    overlap guard and its own asserts in the sub-asset's namespace, once
    per (asset, override identity) — the guard covers the kit's outputs
    as the consumer's overrides shaped them, consumed or not, with the
    kit's own embeds (and those of the kits it references) ceded.
    Entries are stamped with ``asset`` — and ``overrides`` when present,
    since two identities of one file share assert ids — and gate ``ok``
    like root asserts: asserts are never waivable, and consuming an asset
    through ``asset_ref`` must not launder its asserts away.

    Legibility at consumer scale: a bundle's green entries that carry
    nothing to act on fold into one ``ref_assets`` row per (asset,
    identity) — ``asserts_total`` / ``asserts_ok`` — while failing
    entries and green ones naming an ``unchecked`` scope, a ``ceded``
    pair set, or a ``stronger`` mode stay as entries in ``asserts``. A referenced kit
    repeated under many identities costs one row per identity, not one
    line per assert. A kept entry draws no warning row here (DESIGN
    5.2): the row names an edit site, and the consumer has none.

    A bundle's knob range entries (``params``, DESIGN 6) gate the same
    way: a referenced asset's knob outside its declared range is a
    failing, stamped entry in the consumer's ``params``, and its green
    knobs fold into the row as ``params_total`` / ``params_ok``.
    """
    for b in bundles:
        guarded = vocab.builtin_entries() + list(b["asserts"])
        entries = check_asserts(
            b["values"], guarded, ref_embeds=b.get("ref_embeds"),
            groups=b.get("groups"), absent=b.get("absent") or (),
            excused=b.get("excused") or (), empty=b.get("empty") or (),
            parents=b.get("parents"),
        )
        stamp = {"asset": b["asset"]}
        if "overrides" in b:
            stamp["overrides"] = b["overrides"]
        kept = []
        for e in entries:
            e.update(stamp)
            if not e["ok"] or _actionable(e):
                kept.append(e)
        report.setdefault("asserts", []).extend(kept)
        row = dict(stamp)
        row["asserts_total"] = len(entries)
        row["asserts_ok"] = sum(1 for e in entries if e["ok"])
        knobs = b.get("params") or []
        if knobs:
            row["params_total"] = len(knobs)
            row["params_ok"] = sum(1 for e in knobs if e["ok"])
            red = [{**e, **stamp} for e in knobs if not e["ok"]]
            if red:
                report.setdefault("params", []).extend(red)
        report.setdefault("ref_assets", []).append(row)
        report["ok"] = (
            report["ok"] and all(e["ok"] for e in entries)
            and all(e["ok"] for e in knobs)
        )
    return report


def add_by_site(report: dict) -> dict:
    """The ``by_site`` rollup (DESIGN 6): failing entries counted by
    the recipe line that made them, for the lines two or more share,
    the most first. One wrong expression in a loop then reads as one
    row with a count. Where the entries of a line were reached through
    more than one call, the row counts them by the calls on the way: a
    line every caller fails at is the line to fix, and a line one
    caller fails at leads to that call. Beside the entries, never in
    their place."""
    rows: dict[str, dict] = {}

    def count(entry: dict) -> None:
        site = entry.get("site")
        if site is None:
            return
        row = rows.setdefault(site, {"count": 0, "via": {}})
        row["count"] += 1
        chain = tuple(entry.get("via") or ())
        row["via"][chain] = row["via"].get(chain, 0) + 1

    for out in report["outputs"].values():
        if not out["ok"]:
            count(out)
    for section in ("asserts", "params"):
        for entry in report.get(section) or []:
            if not entry["ok"]:
                count(entry)
    shared = []
    for site, row in sorted(rows.items(), key=lambda kv: (-kv[1]["count"], kv[0])):
        if row["count"] < 2:
            continue
        out: dict = {"site": site, "count": row["count"]}
        if len(row["via"]) > 1:
            out["via"] = [
                {"via": list(chain), "count": n}
                for chain, n in sorted(row["via"].items(), key=lambda kv: (-kv[1], kv[0]))
            ]
        shared.append(out)
    if shared:
        report["by_site"] = shared
    return report


def _tally(tally: dict, key: str, value) -> None:
    """Count one green entry's honesty key (DESIGN 6): the entry, and
    under each name of the key what the entry holds there."""
    row = tally.setdefault(key, {"entries": 0})
    row["entries"] += 1
    if isinstance(value, dict):
        for name, held in value.items():
            n = len(held) if isinstance(held, (list, dict)) else 1
            row[name] = row.get(name, 0) + n
    else:
        row[str(value)] = row.get(str(value), 0) + 1


GATING_SECTIONS = ("asset_checks", "asserts", "budgets", "params")


def _advisory(check: dict) -> bool:
    return not check["ok"] and check.get("level") == "warn"


def advisory_rows(report: dict) -> list[dict]:
    """The advisory checks of a report as ``warnings`` rows (DESIGN 6):
    one row per check and fix, naming the ``outputs`` it failed on, so
    a profile's note on every untextured output is one row. The check
    is named under ``warning``, as every row of the list names its
    kind."""
    rows: dict[str, dict] = {}
    for name, out in report["outputs"].items():
        for check in out["checks"]:
            if _advisory(check):
                said = {k: v for k, v in check.items() if k not in ("ok", "check", "level")}
                row = rows.setdefault(
                    json.dumps([check["check"], said], sort_keys=True),
                    {"warning": check["check"], "level": "warn", "outputs": [], **said},
                )
                row["outputs"].append(name)
    return list(rows.values())


def _shaped(report: dict, rows: bool) -> dict:
    """A report with its counts and rollups (DESIGN 6), the green rows
    kept (``rows``) or left to the counts. Both forms come from this one
    pass, so every key the default form carries is in the full one with
    the same value, and a key this pass does not know passes through
    both.

    ``outputs_ok`` counts outputs whose gating ``ok`` is true — the same
    ``ok`` shown per output, so the numbers never contradict the
    entries. Without the rows an output is kept only if a gating check
    of it fails, and then keeps only those checks, under its own keys.
    A gating list keeps its failing entries. An advisory check
    (``level: "warn"``) gates nothing and carries a fix, so both forms
    state it among ``warnings`` (``advisory_rows``).

    The honesty machinery is counted in both forms: a green entry that
    carries an honesty key (``HONESTY_KEYS``) is counted under that key,
    with what it holds counted by name, whether the report is green or
    red. A waived check is green, so the waivers are counted by check
    under ``waived``. A report that says less still says that something
    was not checked, and how much.
    """
    kept: dict[str, dict] = {}
    ok_count = 0
    rollups: dict[str, dict] = {}
    waived: dict[str, int] = {}

    def roll_up(entry: dict) -> None:
        for key in HONESTY_KEYS:
            if key in entry:
                _tally(rollups, key, entry[key])
        if entry.get("waived"):
            waived[entry["check"]] = waived.get(entry["check"], 0) + 1

    for name, entry in report["outputs"].items():
        ok_count += bool(entry["ok"])
        bad = [c for c in entry["checks"] if not c["ok"] and not _advisory(c)]
        if bad:
            kept[name] = {**entry, "checks": bad}
        for c in entry["checks"]:
            if c["ok"]:
                roll_up(c)
    out: dict = {
        "ok": report["ok"],
        "outputs_total": len(report["outputs"]),
        "outputs_ok": ok_count,
    }
    if rows:
        out["outputs"] = report["outputs"]
    elif kept:
        out["outputs"] = kept
    for section in GATING_SECTIONS:
        if section in report:
            failed = [e for e in report[section] if not e["ok"]]
            out[f"{section}_total"] = len(report[section])
            out[f"{section}_ok"] = len(report[section]) - len(failed)
            if rows:
                out[section] = report[section]
            elif failed:
                out[section] = failed
    # The knobs that hold an accepted value, by name (DESIGN 6): a
    # default the agent edits moves nothing while one stands, and the
    # green entry that says so is among the ones counted away.
    accepted = [
        e["param"] for e in report.get("params") or []
        if e.get("from") == "accepted" and "asset" not in e
    ]
    if accepted:
        out["params_accepted"] = accepted
    for section in ("asset_checks", "asserts"):
        for e in report.get(section) or []:
            if e["ok"]:
                roll_up(e)
    for key in HONESTY_KEYS:
        if key in rollups:
            out[key] = rollups[key]
    if waived:
        out["waived"] = waived
    for key, value in report.items():
        if key not in out and key != "outputs" and key not in GATING_SECTIONS:
            out[key] = value
    advisory = advisory_rows(report)
    if advisory:
        out["warnings"] = out.get("warnings", []) + advisory
    return out


def compact(report: dict) -> dict:
    """A report in its default form (DESIGN 6): counts and failures."""
    return _shaped(report, rows=False)


def with_totals(report: dict) -> dict:
    """A report in its full form (DESIGN 6): every row, under the
    counts and rollups of the default form."""
    return _shaped(report, rows=True)
