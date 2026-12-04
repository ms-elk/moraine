"""The operator registry's contract (DESIGN 3, 4.4, 4.5): what every
registered operator declares, checked against its source.
"""

import ast
import importlib
import importlib.metadata
import inspect
import re
from pathlib import Path

from conftest import package_sources
from moraine3d import ops
from moraine3d.core import mesh as mesh_mod
from moraine3d.ops import common as common_mod


def _op_sources() -> dict[str, str]:
    return {
        name: Path(ops.get(name).__file__).read_text(encoding="utf-8")
        for name in ops.names()
    }


def test_registry_contract():
    """ops/__init__.py module contract: every op declares PARAMS
    (frozenset), an int OP_IMPL_VERSION >= 1, INPUT_ARITY as (min, max)
    with max None = unbounded, a documented ATTRIBUTE_POLICY, a callable
    evaluate, and well-formed optional tier metadata — SEED_PARAMS a
    frozenset within PARAMS, UNIFORM_PARAMS a dict from PARAMS members
    into the UNIFORM_CHANNELS vocabulary (DESIGN 7.2: a channel outside
    the viewer's mapping would silently render as a dead knob)."""
    for name in ops.names():
        mod = ops.get(name)
        assert isinstance(mod.PARAMS, frozenset), name
        assert isinstance(mod.OP_IMPL_VERSION, int) and mod.OP_IMPL_VERSION >= 1, name
        lo, hi = mod.INPUT_ARITY
        assert isinstance(lo, int) and lo >= 0, name
        assert hi is None or (isinstance(hi, int) and hi >= lo), name
        assert mod.ATTRIBUTE_POLICY in ("preserved", "dropped"), name
        # This closed value set is also the interaction-tier classifier's
        # consumed-op guard (engine.tiers, DESIGN 7.2): a third,
        # material-consuming policy value must teach the classifier
        # before it can pass here.
        assert getattr(mod, "MATERIAL_POLICY", "preserved") in ("preserved", "dropped"), name
        seed_params = getattr(mod, "SEED_PARAMS", frozenset())
        assert isinstance(seed_params, frozenset) and seed_params <= mod.PARAMS, name
        uniform = getattr(mod, "UNIFORM_PARAMS", {})
        assert isinstance(uniform, dict) and set(uniform) <= mod.PARAMS, name
        assert set(uniform.values()) <= ops.UNIFORM_CHANNELS, name
        assert isinstance(mod.KERNELS, tuple), name
        assert len(set(mod.KERNELS)) == len(mod.KERNELS), name
        assert callable(mod.evaluate), name


def test_seed_params_cover_every_seed_param():
    """DESIGN 7.2: a param named ``seed`` selects an unordered stochastic
    stream, so an op declaring one must claim it in SEED_PARAMS —
    otherwise the knob would classify as an orderable slider (the wrong
    control, and its declared range an accidental cache-budget
    declaration)."""
    for name in ops.names():
        mod = ops.get(name)
        if "seed" in mod.PARAMS:
            assert "seed" in getattr(mod, "SEED_PARAMS", frozenset()), name


def test_node_salted_streams_declare_uses_node_id():
    """DESIGN 4.4/4.5 and rand.py: an op that derives streams with the
    node id (stream_u64 / uniform) declares USES_NODE_ID so the node id
    joins its cache key — and only such ops do (the evaluator reads the
    flag with a default of False, so a missing flag would silently share
    one record between two identical-param nodes)."""
    for name, src in _op_sources().items():
        salted = "stream_u64" in src or "uniform(" in src
        assert salted == bool(getattr(ops.get(name), "USES_NODE_ID", False)), name


KERNEL_MODULES = (
    "core.mating", "core.predicates", "core.rand", "core.mesh", "core.profile",
)


KERNEL_DISTS = ("manifold3d", "trimesh")


# Kernel modules whose functions are traced to the kernels they call -
# a distribution, or another kernel module's function - so an op
# declares one only where a function it uses reaches it. `core.mesh` is
# not traced this way: it imports trimesh for its value classes, and
# KERNEL_HELPERS names what counts.
TRACED_KERNEL_MODULES = ("core.profile",)


def _kernel_imports(tree: ast.AST) -> tuple[set[str], set[str], dict[str, str]]:
    """The kernels a module's imports reach, the sibling ``ops`` modules
    it imports, and the local names bound to kernel functions (so a
    helper module's functions can be traced to the kernels they call).
    A dataclass or exception class imported from a kernel module is not
    a dependency; ``core.mesh`` counts only its declared helpers."""
    kernels: set[str] = set()
    siblings: set[str] = set()
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                if top in KERNEL_DISTS:
                    kernels.add(top)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 2 and node.module == "core":
                for a in node.names:
                    if f"core.{a.name}" in KERNEL_MODULES:
                        kernels.add(f"core.{a.name}")
            elif node.level == 2 and node.module in KERNEL_MODULES:
                mod = importlib.import_module(f"moraine3d.{node.module}")
                for a in node.names:
                    counts = inspect.isfunction(getattr(mod, a.name))
                    if node.module == "core.mesh":
                        counts = a.name in mesh_mod.KERNEL_HELPERS
                    if counts:
                        kernels.add(node.module)
                        bound[a.asname or a.name] = node.module
            elif node.level == 1:
                if node.module is None:
                    siblings.update(a.name for a in node.names)
                else:
                    siblings.add(node.module.split(".")[0])
    return kernels, siblings, bound


def _common_kernels() -> dict[str, set[str]]:
    """Per function of ``ops/common.py``: the kernels it calls."""
    tree = ast.parse(Path(common_mod.__file__).read_text(encoding="utf-8"))
    _, _, bound = _kernel_imports(tree)
    out: dict[str, set[str]] = {}
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef):
            out[fn.name] = {
                bound[n.id] for n in ast.walk(fn)
                if isinstance(n, ast.Name) and n.id in bound
            }
    return out


def _traced_kernels(module: str) -> dict[str, set[str]]:
    """Per function of a traced kernel module: the kernels it calls -
    a distribution, or a function it imports from a sibling kernel
    module - directly or through another function of the module."""
    path = Path(importlib.import_module(f"moraine3d.{module}").__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bound = {dist: dist for dist in KERNEL_DISTS}
    for node in tree.body:
        sibling = f"core.{node.module}" if isinstance(node, ast.ImportFrom) else None
        if sibling in KERNEL_MODULES and node.level == 1:
            for a in node.names:
                if sibling != "core.mesh" or a.name in mesh_mod.KERNEL_HELPERS:
                    bound[a.asname or a.name] = sibling
    fns = {fn.name: fn for fn in tree.body if isinstance(fn, ast.FunctionDef)}
    names = {
        name: {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        for name, fn in fns.items()
    }
    out = {name: {bound[n] for n in used if n in bound} for name, used in names.items()}
    changed = True
    while changed:
        changed = False
        for name, used in names.items():
            for callee in used & set(fns):
                if not out[callee] <= out[name]:
                    out[name] |= out[callee]
                    changed = True
    return out


def test_kernels_declaration_matches_imports():
    """DESIGN 4.5: an op's KERNELS declaration equals the kernels its
    module imports, in both directions — a distribution (manifold3d,
    trimesh) or a shared in-package kernel module, reached directly,
    through the ``common`` helpers it calls, through a sibling op it
    imports, or through the kernel-module functions it calls — so a
    consumed kernel cannot go undeclared and a declared
    one cannot be stale; every declared in-package kernel carries an
    int KERNEL_VERSION and every declared distribution is installed.
    numpy is never declared (its arithmetic is bit-tolerant, DESIGN 4.4)."""
    common = _common_kernels()
    traced = {m.split(".")[1]: _traced_kernels(m) for m in TRACED_KERNEL_MODULES}
    direct: dict[str, set[str]] = {}
    edges: dict[str, set[str]] = {}
    for name in ops.names():
        tree = ast.parse(Path(ops.get(name).__file__).read_text(encoding="utf-8"))
        kernels, siblings, _ = _kernel_imports(tree)
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id in traced
            ):
                kernels |= traced[n.value.id].get(n.attr, set())
            elif (
                isinstance(n, ast.ImportFrom)
                and n.level == 2
                and n.module in TRACED_KERNEL_MODULES
            ):
                for a in n.names:
                    kernels |= traced[n.module.split(".")[1]].get(a.name, set())
        if "common" in siblings:
            for n in ast.walk(tree):
                if (
                    isinstance(n, ast.Attribute)
                    and isinstance(n.value, ast.Name)
                    and n.value.id == "common"
                ):
                    kernels |= common.get(n.attr, set())
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module == "common":
                for a in n.names:
                    kernels |= common.get(a.name, set())
        direct[name] = kernels
        edges[name] = {s for s in siblings if s in ops.names()}
    reached = {name: set(k) for name, k in direct.items()}
    changed = True
    while changed:
        changed = False
        for name, sibs in edges.items():
            for s in sibs:
                if not reached[s] <= reached[name]:
                    reached[name] |= reached[s]
                    changed = True
    for name in ops.names():
        declared = ops.get(name).KERNELS
        assert set(declared) == reached[name], (name, declared, sorted(reached[name]))
        assert "numpy" not in declared, name
        for k in declared:
            if "." in k:
                assert k in KERNEL_MODULES, (name, k)
                version = importlib.import_module(f"moraine3d.{k}").KERNEL_VERSION
                assert isinstance(version, int) and version >= 1, (name, k)
            else:
                assert k in KERNEL_DISTS, (name, k)
                assert importlib.metadata.version(k)
    assert mesh_mod.KERNEL_HELPERS <= {
        n for n, v in vars(mesh_mod).items() if inspect.isfunction(v)
    }


def test_stochastic_ops_take_explicit_seed():
    """DESIGN 4.4: no global RNG — every op that draws on rand.py takes
    an explicit ``seed`` param, and nothing under src/moraine3d imports
    numpy's or Python's global random state (vendored code excluded)."""
    for name, src in _op_sources().items():
        if re.search(r"^\s*from \.\.core import rand|^\s*from \.\.core\.rand import", src, re.M):
            assert "seed" in ops.get(name).PARAMS, name
    for py in package_sources():
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("random", "numpy.random"), py
            elif isinstance(node, ast.ImportFrom):
                assert node.module not in ("random", "numpy.random"), py
                if node.module == "numpy":
                    assert all(a.name != "random" for a in node.names), py
        assert "np.random" not in py.read_text(encoding="utf-8"), py


def test_tessellation_ceilings_within_shared_budget():
    """DESIGN 5: per-dimension tessellation ceilings are absurdity
    guards, and the shared cell budget bounds their product - grid and
    sphere satisfy it structurally (their maximum product equals it),
    so raising a per-op ceiling must confront the budget here; revolve
    and sweep, whose hard joints duplicate rings past it, enforce it at
    runtime."""
    from moraine3d.ops import common, grid, revolve, sphere

    assert common.TESSELLATION_CELLS_MAX == 4096 * 4096
    assert grid.SEGMENTS_MAX * grid.SEGMENTS_MAX <= common.TESSELLATION_CELLS_MAX
    assert sphere.SEGMENTS_MAX * sphere.SEGMENTS_MAX <= common.TESSELLATION_CELLS_MAX
    # box's three face pairs multiply past the budget at max segments -
    # the runtime check (test_box) is the guard, as for revolve.
    from moraine3d.ops import box

    assert 2 * 3 * box.SEGMENTS_MAX * box.SEGMENTS_MAX > common.TESSELLATION_CELLS_MAX
    # revolve's worst-case ring count (every interior joint hard, both
    # ends capped) exceeds the budget at max segments - the runtime
    # check is reachable, not dead code.
    worst_rings = revolve.PROFILE_MAX - 2 + (revolve.PROFILE_MAX - 2) + 2
    assert worst_rings * revolve.SEGMENTS_MAX > common.TESSELLATION_CELLS_MAX
    # sweep's does too: every path joint and every profile joint hard.
    from moraine3d.ops import sweep

    assert (2 * sweep.PATH_MAX - 2) * 2 * sweep.PROFILE_MAX > common.TESSELLATION_CELLS_MAX


def test_operators_doc_headings_match_registry():
    """The shipped reference is the agent-facing contract (DESIGN 5, 10):
    every registered op has a heading ``<name> (op_impl_version N)`` in
    one of its files and N is the module's OP_IMPL_VERSION — no silent
    drift in either direction."""
    from moraine3d.app.reference import REFERENCE_FILES, reference_text

    text = "\n".join(reference_text(name) for name in REFERENCE_FILES)
    found = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"^#{2,3} ([a-z_]+) \(op_impl_version (\d+)\)", text, re.M)
    }
    assert set(found) == set(ops.names())
    for name, version in found.items():
        assert version == ops.get(name).OP_IMPL_VERSION, name
