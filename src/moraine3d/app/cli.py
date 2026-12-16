"""CLI (DESIGN 6). All stdout is terse machine-readable JSON.

Commands: init, build, eval, stats, validate, query, export, serve,
screenshot, docs, sessions, pins list|add|clear, mcp,
cache stats|clear|evict.

Every invocation but ``serve`` (whose server writes its own events) and
``mcp`` (whose tool calls each record their own) appends one
``command`` event to the session log (DESIGN 6) from ``main``'s tail;
handlers contribute the asset revision and a compact outcome through
``session.annotate*``.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

from .. import dist_version
from ..cache import store as cache_mod
from ..core import asset as asset_mod
from ..core import sources as sources_mod
from ..core import workspace as workspace_mod
from ..core.paths import is_redirect
from ..errors import MoraineError
from . import client
from . import export_paths
from . import reference
from . import session
from .channel import DEFAULT_PORT, VIEWS

# What the command wrote to stdout: the session log's ``out_bytes`` (the
# agent-read volume — a token-cost proxy) and the error code, taken from
# the one printed object. Reset per main() call. ``quiet`` keeps the
# object off stdout for an in-process caller that relays it itself (the
# MCP server, whose stdout is the transport); the accounting is unchanged.
_out: dict = {"bytes": 0, "last": None, "quiet": False}


def _print(obj: dict) -> None:
    # allow_nan=False: the output contract is standard JSON; a NaN reaching
    # here is an upstream validation bug, not something to serialize.
    line = json.dumps(obj, separators=(",", ":"), allow_nan=False)
    _out["bytes"] += len(line.encode("utf-8")) + 1
    _out["last"] = obj
    if not _out["quiet"]:
        print(line)


def _print_text(text: str) -> None:
    """A page of the shipped reference as it is written (DESIGN 6):
    prose is read, not parsed, so it is printed without the JSON
    around it. The reference is ASCII, which every console prints."""
    _out["bytes"] += len(text.encode("utf-8")) + 1
    _out["last"] = {"text": text}
    if not _out["quiet"]:
        print(text)


def _open(target: Path, **kw):
    """The target, opened (DESIGN 6): a recipe is built with its
    closure, an IR handed over by path is read as given."""
    from ..recipe import target as target_mod

    return target_mod.open_target(target, **kw)


def _evaluation(opened, **kw):
    from ..engine.evaluator import Evaluation

    return Evaluation(opened.asset, **opened.inputs, **kw)


def _note_asset(opened, ev, *, partial: bool = False, **summary) -> None:
    """Annotate the session-log event with the revision a handler
    evaluated: the project (by name), the root framing its content hash
    (the enclosing workspace root, else the project directory — the
    same framing the server uses), and the hash itself, over every
    recipe file that contributed. ``partial`` marks a subgraph
    evaluation."""
    sc = opened.asset
    project_dir = asset_mod.project_root(sc.path)
    root = opened.root
    session.annotate(root=str(root))
    try:
        asset_hash = opened.revision_hash(ev.asset_files)
    except OSError:
        # A contributing file went unreadable between evaluation and
        # stamping (editor save window): record the revision hash-less
        # rather than name a file set that never existed on disk.
        asset_hash = None
    session.annotate_project(
        project_dir.name,
        asset_hash=asset_hash,
        partial=True if partial else None,
        summary=summary or None,
    )


def _resolve_target(path_arg) -> Path | workspace_mod.Workspace:
    """Workspace-aware resolution (stats, validate, export, serve): a workspace
    directory returns its discovery; anything else resolves as a
    single asset (DESIGN 6)."""
    p = Path(path_arg)
    if p.is_dir() and workspace_mod.is_workspace(p):
        return workspace_mod.discover(p)
    asset = sources_mod.resolve(path_arg)
    # Annotate the resolved project now, before anything evaluates: a
    # command that fails mid-evaluation must still leave an attributed
    # session-log event, or per-project error accounting would depend
    # on which entry point (CLI vs serve) ran the failing evaluation.
    project_dir = asset_mod.project_root(asset.resolve())
    session.annotate(root=str(workspace_mod.enclosing_root(project_dir)))
    session.annotate_project(project_dir.name)
    return asset


def _addressed_project(path_arg: str | None) -> tuple[str | None, Path | None]:
    """The project a server-channel command speaks for (DESIGN 6) and
    the root a server for it serves: the roster name of ``path_arg``'s
    project, or None to mean "whatever the server displays". None is
    taken only when the argument was omitted and the working directory
    holds no asset — an explicit target that resolves to nothing is
    the ordinary asset_not_found error, never a silent fall-through to
    the displayed project. A workspace root as the working directory
    names the root with no project."""
    try:
        asset = sources_mod.resolve(path_arg or ".")
    except MoraineError:
        if path_arg is not None:
            raise
        # No project here, but a workspace root still says whose
        # server the command means.
        here = Path.cwd()
        return None, here.resolve() if workspace_mod.is_workspace(here) else None
    # The unresolved path: the roster keys projects by the directory
    # name under the workspace root, which resolve() can escape through
    # a junction (the server's _bind_asset keeps the same rule).
    project = asset_mod.project_root(asset)
    return project.name, workspace_mod.enclosing_root(project)


def _no_projects_error(ws: workspace_mod.Workspace) -> MoraineError:
    return MoraineError(
        "empty_workspace",
        f"no projects under workspace '{ws.root}'; a project is a "
        "child directory holding one root asset (<name>.star) - write the "
        "first one, then run this again",
    )


def _resolve_asset(path_arg) -> Path:
    """Single-asset resolution (eval, query): a workspace
    target is an actionable error, never a fall-through to the bare
    asset_not_found (DESIGN 6: these commands take one project per
    invocation; serve routes workspaces through _resolve_target)."""
    target = _resolve_target(path_arg)
    if isinstance(target, workspace_mod.Workspace):
        if not target.projects:
            raise _no_projects_error(target)
        raise MoraineError(
            "workspace_target",
            f"'{target.root}' is a workspace; this command takes one "
            "project - pass one of its project directories",
            projects=list(target.projects),
        )
    return target


def _sweep(ws: workspace_mod.Workspace, per_project) -> tuple[dict, list[str]]:
    """Run a per-project report function over every discovered project.

    ``per_project(asset_path) -> (report, ok)``. A ``MoraineError`` from
    one project lands in that project's slot as ``{"error": ...}`` and
    never escapes to main()'s handler, so siblings still run; any other
    exception is a bug and propagates (the same contract as a
    single-project run). ``failed`` lists projects that would have
    exited 1 standalone (error or ok=False). The cache session write
    counter accumulates across the whole sweep, so the single
    post-command _housekeep() check stays correct.
    """
    if not ws.projects:
        raise _no_projects_error(ws)
    session.annotate(root=str(ws.root.resolve()), sweep=True)
    projects: dict[str, dict] = {}
    failed: list[str] = []
    for name in ws.projects:
        try:
            report, ok = per_project(ws.resolve_asset(name))
        except MoraineError as e:
            projects[name] = {"error": e.to_dict()}
            failed.append(name)
            session.annotate_project(name, ok=False, code=e.code)
            continue
        projects[name] = report
        session.annotate_project(name, ok=ok)
        if not ok:
            failed.append(name)
    return projects, failed


def _sweep_rollup(ws: workspace_mod.Workspace, roll: dict, probe: client.ServeProbe) -> dict:
    """The keys every sweep's ``workspace`` section carries beyond its
    own aggregate (DESIGN 6): ``not_swept`` — the assets below the
    project level the sweep did not reach, always present so an empty
    list is the positive statement — and ``serve`` when a server for
    this root answers."""
    roll["not_swept"] = workspace_mod.unswept_assets(ws)
    return _with_serve(roll, probe)


def _with_serve(report: dict, probe: client.ServeProbe) -> dict:
    status = probe.result()
    if status is not None:
        report["serve"] = status
    return report


def _stamped(report: dict) -> dict:
    """Every evaluated report names the tool that produced it (DESIGN 6):
    ``moraine_version`` leads the object, the same key the export
    manifest and the screenshot report carry, so a report can never be
    mistaken for another install's answer."""
    return {"moraine_version": dist_version(), **report}


def _target_root(target) -> Path:
    """The root a server for this target would serve (the sweep root, or
    the project's enclosing root) — what the status probe matches."""
    if isinstance(target, workspace_mod.Workspace):
        return target.root
    return workspace_mod.enclosing_root(asset_mod.project_root(target))


def _absent(ev, only: str | None = None) -> dict:
    """The report's ``absent`` (DESIGN 4.1, 6): the outputs the asset
    does not have, which the report's ``outputs`` leave out. No key
    where there are none."""
    absent = ev.absent(only)
    return {"absent": absent} if absent else {}


def _cmd_eval(args) -> int:
    from ..engine.stats import asset_rollup

    opened = _open(_resolve_asset(args.project))
    sc = opened.asset
    # only=... evaluates just that output's subgraph — other outputs are
    # neither computed nor able to fail the command.
    ev = _evaluation(opened, recompute=args.recompute)
    results = ev.results(only=args.output)
    profile = ev.profile()
    report = {"outputs": results, **_absent(ev, args.output), "profile": profile}
    summary: dict = {}
    if args.recompute:
        # The determinism check (DESIGN 4.4): a mismatch is exit 1 with
        # the report intact - the verdict and its evidence are the output.
        report["recompute"] = ev.recompute_report()
        summary["recompute_mismatched"] = report["recompute"].get("mismatched_total", 0)
    # The session summary carries the same counts as stats (DESIGN 6);
    # under --output they cover the evaluated subgraph, flagged partial.
    asset = asset_rollup(
        {n: r["stats"] for n, r in results.items()}, len(sc.nodes), sc.parents,
    )
    _note_asset(
        opened, ev, partial=args.output is not None,
        outputs=len(results), nodes=len(sc.nodes),
        tris=asset["tris"], instances=asset["instances"],
        hits=profile["hits"], misses=profile["misses"], eval_ms=profile["ms"],
        **summary,
    )
    _print(_stamped(report))
    return 1 if summary.get("recompute_mismatched") else 0


def _workspace_rollup(projects: dict[str, dict], failed: list[str]) -> dict:
    """Workspace-level aggregate for the stats sweep (DESIGN 6): a plain
    sum over each successful project's asset rollup. ``bounds`` is
    deliberately absent — projects share no coordinate space, so a union
    AABB would be a meaningless number. ``failed`` is always present so
    the shape stays stable for parsers. Cross-project-referenced
    geometry counts once per consuming project, deliberately (DESIGN 6):
    every project's exports are self-contained, so the sum reads as
    shipped-per-project content, not a dedup'd source count.
    """
    roll: dict = {"projects": len(projects), "failed": failed,
                  "outputs": 0, "parts": 0, "nodes": 0, "instances": 0,
                  "verts": 0, "tris": 0}
    for report in projects.values():
        asset = report.get("asset")
        if asset is None:
            continue
        for key in ("outputs", "parts", "nodes", "instances", "verts", "tris"):
            roll[key] += asset[key]
    return roll


def _stats_report(asset_path: Path) -> dict:
    from ..core import placement
    from ..engine.stats import asset_rollup

    opened = _open(asset_path)
    sc = opened.asset
    # records(), not results(): stats come from cache metadata and must
    # not pay for GLB materialization (DESIGN 8.2 tiering).
    ev = _evaluation(opened)
    absent = _absent(ev)
    stats = {
        name: rec.stats for name, rec in ev.records().items()
        if name not in absent.get("absent", ())
    }
    asset = asset_rollup(stats, len(sc.nodes), sc.parents)
    sites = ev.output_sites()
    # The placements of an output parents hold (DESIGN 6): the asset's
    # counts take it once for each.
    held = (
        placement.held_paths(placement.Tree(sc.parents, stats).nodes())
        if sc.parents else {}
    )
    stats = {
        name: {
            **sites.get(name, {}), **s,
            **({"placements": held[name]} if name in held else {}),
        }
        for name, s in stats.items()
    }
    budget = (sc.budgets or {}).get("materials")
    if budget is not None and "materials" in asset:
        # Headroom readable from stats: the declared cap beside the count.
        asset["materials"]["budget"] = budget
    profile = ev.profile()
    _note_asset(
        opened, ev, outputs=asset["outputs"], nodes=asset["nodes"],
        tris=asset["tris"], instances=asset["instances"],
        hits=profile["hits"], misses=profile["misses"], eval_ms=profile["ms"],
    )
    return {
        "asset": asset,
        "outputs": stats,
        **absent,
        "profile": profile,
    }


def _cmd_stats(args) -> int:
    client.check_port(args.port)  # before any evaluation: a bad flag costs nothing
    target = _resolve_target(args.project)
    probe = client.ServeProbe(args.port, _target_root(target))
    if isinstance(target, workspace_mod.Workspace):
        projects, failed = _sweep(target, lambda p: (_stats_report(p), True))
        roll = _sweep_rollup(target, _workspace_rollup(projects, failed), probe)
        _print({"projects": projects, "workspace": _stamped(roll)})
        return 0 if not failed else 1
    _print(_stamped(_with_serve(_stats_report(target), probe)))
    return 0


def _given_params(items: list[str] | None) -> dict[str, str]:
    """``--param ID=VALUE`` by id, each VALUE as it was typed (DESIGN
    6). An id given twice is refused: one report judges one value."""
    given: dict[str, str] = {}
    for item in items or []:
        pid, sep, raw = item.partition("=")
        if not sep or not pid:
            raise MoraineError(
                "bad_param_flag",
                f"--param takes ID=VALUE, got '{item}'; example: "
                f"--param width=2.4 --param size=[1,2,3]",
            )
        if pid in given:
            raise MoraineError(
                "bad_param_flag",
                f"--param names '{pid}' twice ({given[pid]} and {raw}); one "
                f"report judges one value, so run validate once per value",
                param=pid,
            )
        given[pid] = raw
    return given


def _offered_values(asset_path: Path, given: dict[str, str]) -> dict:
    """The typed values ``--param`` offers: a string knob takes VALUE
    as typed, so a value that reads as a number needs no quoting, and
    every other knob takes it as JSON. The kinds are the declarations'
    of the asset as its files state it, each shown by the recipe's
    default (an accepted value is the human's, not the declaration)."""
    declared = {
        d["id"]: d.get("default", d["value"])
        for d in _open(asset_path, write=False).asset.params or []
    }
    offered: dict = {}
    for pid, raw in given.items():
        if isinstance(declared.get(pid), str):
            offered[pid] = raw
            continue
        try:
            offered[pid] = json.loads(raw)
        except json.JSONDecodeError:
            if pid in declared:
                raise MoraineError(
                    "bad_param_flag",
                    f"--param {pid}={raw}: the value is not JSON, and "
                    f"'{pid}' is declared with the default {json.dumps(declared[pid])}; "
                    f"example: {pid}={json.dumps(declared[pid], separators=(',', ':'))}",
                    param=pid,
                ) from None
            offered[pid] = raw  # an undeclared id: the build names it
    return offered


def _validate_report(
    asset_path: Path, profile, full, given: dict | None = None,
    swept: bool = False,
) -> tuple[dict, bool]:
    from ..engine import validation
    from ..verify.validate import add_by_site, compact, with_totals

    if given:
        if asset_mod.is_ir_file(asset_path):
            raise MoraineError(
                "param_needs_recipe",
                f"--param offers values to a recipe's knobs, and "
                f"'{asset_path.name}' is an IR, evaluated as it is; name "
                f"the project or its asset file",
            )
        # Built as a consumer's offer is (DESIGN 4.6): in memory, over
        # the accepted values, with nothing written, and evaluated into
        # the preview bucket, so a sweep evicts no record of the file
        # state (DESIGN 4.5).
        given = _offered_values(asset_path, given)
        opened = _open(
            asset_path, offered=given, write=False, ranged_offers=False,
        )
    else:
        opened = _open(asset_path)
    ev = _evaluation(opened, preview=bool(given))
    report, values = validation.report(opened.asset, ev)
    if opened.build is not None and opened.build.warnings:
        report["warnings"] = report.get("warnings", []) + opened.build.warnings
    if (
        not swept and opened.build is not None
        and opened.build.swept.readers is not None
    ):
        # The projects that reference this one (DESIGN 6): its own
        # checks do not run theirs, so the report says who to check.
        # A sweep runs them, and says nothing.
        report["consumers"] = opened.build.swept.readers
    if profile is not None:
        from ..engine.export import profile_checks

        report = profile_checks(
            profile, values, report, parents=opened.asset.parents,
        )
    ok = report["ok"]
    # A report under offered values judges no revision of the files.
    _note_asset(opened, ev, partial=bool(given), **_validate_summary(report))
    add_by_site(report)
    report = with_totals(report) if full else compact(report)
    if given:
        report["params_given"] = given
    return report, ok


def _validate_summary(report: dict) -> dict:
    """The session log's compact verify outcome (DESIGN 6): which gating
    checks, asserts, budgets, and knob ranges went red — read from the full report,
    before the default form reshapes it. Warn-level checks are advisory:
    they stay out of ``failed_checks`` and count among ``warnings`` as
    the rows the report states them in."""
    from ..verify.validate import advisory_rows

    outputs = report.get("outputs") or {}
    failed_checks: list[str] = []
    failed_outputs = 0
    for out in outputs.values():
        red = [
            c["check"] for c in out.get("checks", [])
            if not c.get("ok") and c.get("level") != "warn"
        ]
        if red:
            failed_outputs += 1
        failed_checks.extend(c for c in red if c not in failed_checks)
    failed_checks.extend(
        c["check"] for c in report.get("asset_checks") or []
        if not c.get("ok") and c["check"] not in failed_checks
    )
    return {
        "outputs": len(outputs),
        "failed_outputs": failed_outputs,
        "failed_checks": failed_checks,
        "asserts_failed": sum(1 for a in report.get("asserts") or [] if not a.get("ok")),
        "budgets_failed": sum(1 for b in report.get("budgets") or [] if not b.get("ok")),
        "params_failed": sum(1 for p in report.get("params") or [] if not p.get("ok")),
        "warnings": len(report.get("warnings") or []) + len(advisory_rows(report)),
    }


def _cmd_validate(args) -> int:
    client.check_port(args.port)  # before any evaluation: a bad flag costs nothing
    target = _resolve_target(args.project)
    given = _given_params(args.param)
    if given and isinstance(target, workspace_mod.Workspace):
        raise MoraineError(
            "param_needs_project",
            "--param offers values to one project's knobs; name the "
            "project, not the workspace root",
        )
    probe = client.ServeProbe(args.port, _target_root(target))
    if isinstance(target, workspace_mod.Workspace):
        projects, failed = _sweep(
            target,
            lambda p: _validate_report(p, args.profile, args.full, swept=True),
        )
        roll = _sweep_rollup(
            target,
            {"ok": not failed, "projects": len(projects), "failed": failed},
            probe,
        )
        _print({"projects": projects, "workspace": _stamped(roll)})
        return 0 if not failed else 1
    report, ok = _validate_report(target, args.profile, args.full, given)
    _print(_stamped(_with_serve(report, probe)))
    return 0 if ok else 1


def _cmd_query(args) -> int:
    from ..core import predicates

    select = None
    if args.select is not None:
        try:
            select = json.loads(args.select)
        except json.JSONDecodeError as e:
            raise MoraineError(
                "bad_predicate",
                f"--select must be valid JSON ({e}); "
                f'example: {{"normal_y": {{"gt": 0.9}}}}',
            )
        predicates.validate_predicate(select, where="--select")
    elif args.tag is None:
        raise MoraineError(
            "bad_predicate",
            "query needs --select '<predicate JSON>', --tag <name>, or both "
            "(the tag's faces the predicate matches)",
        )
    opened = _open(_resolve_asset(args.project))
    ev = _evaluation(opened)
    absent = _absent(ev, args.output)
    records = {
        name: rec for name, rec in ev.records(only=args.output).items()
        if name not in absent.get("absent", ())
    }
    _note_asset(opened, ev, partial=args.output is not None, outputs=len(records))
    sites = ev.output_sites()
    rows = {
        name: predicates.output_query(rec.value(), select, args.tag, args.instance)
        for name, rec in records.items()
    }
    lacking = [r for r in rows.values() if "tags" in r]
    if args.tag is not None and lacking and len(lacking) == sum(
        "skipped" not in r or "tags" in r for r in rows.values()
    ):
        # No output carries the tag: a name mistyped, or a tag a rebuild
        # dropped, is an error and not a report of skipped rows.
        carried = sorted({t for r in lacking for t in r["tags"]})
        raise MoraineError(
            "unknown_tag",
            f"no output carries a tag '{args.tag}'; the outputs' tags: "
            f"{carried if carried else 'none (a tag node goes after the last topology rebuild)'}",
            tags=carried,
        )
    for row in rows.values():
        row.pop("tags", None)
    _print(_stamped({
        "outputs": {
            name: {**sites.get(name, {}), **row} for name, row in rows.items()
        },
        **absent,
    }))
    return 0


def _note_build(result) -> None:
    """Annotate the session-log event with the revision a build read:
    the project, the root, and the content hash over every recipe file
    that contributed (DESIGN 6)."""
    project_dir = asset_mod.project_root(result.target.recipe)
    session.annotate(root=str(result.root))
    try:
        asset_hash = asset_mod.content_hash(
            result.sources, result.root, read=result.contents,
        )
    except OSError:
        asset_hash = None
    session.annotate_project(
        project_dir.name, asset_hash=asset_hash,
        summary={**result.target.counts, "assets": len(result.assets),
                 "written": len(result.written), "build_ms": result.ms},
    )


def _cmd_build(args) -> int:
    """Build the target's recipe and its reference closure into IR
    under each project's ``build/`` (DESIGN 4.8, 6)."""
    from ..recipe import build as build_mod

    recipe = _resolve_asset(args.project)
    if asset_mod.is_ir_file(recipe):
        raise MoraineError(
            "not_an_asset",
            f"'{recipe.name}' is an IR, what a build writes; name the "
            "project or its asset file",
            file=recipe.name,
        )
    result = build_mod.build(recipe, write=False)
    # Read before the build writes: the base of the diff is the IR on
    # disk before this build (DESIGN 6).
    changed = _build_diff(result, args.diff) if args.diff is not None else None
    if args.check:
        build_mod.look(result)
    else:
        build_mod.write_out(result)
    _note_build(result)
    report = result.report(wrote=not args.check)
    if args.check:
        report["check"] = build_mod.compare(result)
        report["ok"] = "fix" not in report["check"]
    if changed is not None:
        report["diff"] = changed
    _print(_stamped(report))
    return 0 if report["ok"] else 1


def _build_diff(result, base: str) -> dict:
    """``build --diff``'s report (DESIGN 6): the graph change from the
    IR on disk before the build, or from the IR file or the ``build/``
    directory ``base`` names."""
    from ..engine import diff as diff_mod

    target = result.target.ir_path
    base_target = None
    if base:
        given = Path(base)
        if given.is_dir():
            home = asset_mod.project_root(result.target.recipe) / asset_mod.BUILD_DIR
            base_target = given.resolve() / target.relative_to(home)
        else:
            base_target = given.resolve()
        if not base_target.is_file() or not asset_mod.is_ir_file(base_target):
            raise MoraineError(
                "diff_base_not_found",
                f"--diff names '{base}', which holds no IR of "
                f"'{target.name}' to compare against; name an IR file, or "
                f"the build/ directory of the project as another revision "
                f"built it",
                path=base,
            )
    diffs = diff_mod.closure_diff(
        target, {p: b.asset for p, b in result.assets.items()},
        diff_mod.from_disk, base_target,
    )
    if diffs[target].uncompared:
        raise MoraineError(
            "diff_base_not_found",
            f"--diff names '{base}', whose IR of '{target.name}' could not "
            f"be read as one this build wrote; build that revision again "
            f"with this install and name its build/",
            path=base,
        )

    def shown(path: Path) -> str:
        try:
            return path.relative_to(result.root).as_posix()
        except ValueError:
            return path.as_posix()

    return diff_mod.report(diffs, shown, base or "disk")


def _export_file_key(out_dir: Path, stem: str) -> str:
    """The file an export replaces, as a volume that folds names would
    name it (DESIGN 6): the directory with its links resolved, the file
    name as given, since the write replaces a link standing there and
    does not follow it, and the whole compared without case and without
    the difference between a composed character and its parts. Whether
    this volume folds either is not asked: on one that does not, two
    names apart by that alone are refused all the same."""
    import os
    import unicodedata

    path = os.path.join(os.path.realpath(out_dir), f"{stem}.glb")
    decomposed = unicodedata.normalize("NFD", path).casefold()
    return unicodedata.normalize("NFD", decomposed)


def _export_report(asset_path: Path, args) -> tuple[dict, bool]:
    from ..engine.export import export_asset

    opened = _open(asset_path)
    sc = opened.asset
    project_dir = asset_mod.project_root(asset_path)
    out_dir = export_paths.out_dir(args.out, project_dir)
    # A sub-asset sharing its stem with the project's root asset would
    # write the root's <stem>.glb + manifest pair - a silent overwrite,
    # since every out dir is shared per project. The two names are
    # compared as the files a sweep's projects write are.
    if (
        asset_path.resolve().parent.name.lower() == asset_mod.SUBASSETS_DIR
        and sources_mod.asset_files(project_dir)
    ):
        root_asset = sources_mod.resolve(project_dir)
        if (
            _export_file_key(out_dir, root_asset.resolve().stem)
            == _export_file_key(out_dir, asset_path.resolve().stem)
        ):
            raise MoraineError(
                "export_stem_collision",
                f"sub-asset '{asset_path.name}' shares its stem with the "
                f"project's root asset, so its export would overwrite "
                f"'{root_asset.stem}.glb' - rename the sub-asset file",
            )
    ev = _evaluation(opened, recompute=args.recompute)
    result = export_asset(
        sc, profile=args.profile, out_dir=out_dir,
        bake_instances=args.bake_instances, evaluation=ev,
    )
    if opened.build is not None and opened.build.warnings:
        # An export is no quieter than the validate it gates on:
        # what the build warned of, the export's report carries.
        carrier = result if result["ok"] else result["validation"]
        carrier["warnings"] = carrier.get("warnings", []) + opened.build.warnings
    summary: dict = {}
    if "recompute" in result:
        summary["recompute_mismatched"] = result["recompute"].get("mismatched_total", 0)
    _note_asset(
        opened, ev, profile=args.profile, ok=result["ok"],
        outputs=len(result.get("outputs") or {}), **summary,
    )
    return result, result["ok"]


def _refuse_shared_export_paths(ws: workspace_mod.Workspace, out: str) -> None:
    """A sweep writes one GLB per project (DESIGN 6): two projects whose
    files would land on one path are refused before anything is
    evaluated, since the later would overwrite the earlier unseen. A
    path one project could not write to is compared like any other:
    telling the two apart means reading the path as each platform does,
    and a wrong answer there lets an overwrite through."""
    writers: dict[str, list[str]] = {}
    for name in ws.projects:
        try:
            asset = ws.resolve_asset(name)
            out_dir = export_paths.out_dir(out, asset_mod.project_root(asset))
            # The export names its files after the recipe the build
            # read, which for a linked recipe is the link's target.
            stem = asset.resolve().stem
        except (MoraineError, OSError, RuntimeError):
            continue  # the sweep reports this project's own error
        writers.setdefault(_export_file_key(out_dir, stem), []).append(name)
    shared = [names for names in writers.values() if len(names) > 1]
    if shared:
        raise MoraineError(
            "export_stem_collision",
            f"projects {' and '.join(repr(n) for n in shared[0])} would write "
            f"the same GLB under -o '{out}'; give each project its own "
            f"directory (a relative -o resolves against each project) or "
            f"rename one root asset",
            projects=shared[0],
        )


def _cmd_export(args) -> int:
    target = _resolve_target(args.project)
    if not isinstance(target, workspace_mod.Workspace):
        result, ok = _export_report(target, args)
        _print(result)
        return 0 if ok else 1
    if not target.projects:
        raise _no_projects_error(target)
    _refuse_shared_export_paths(target, args.out)
    projects, failed = _sweep(target, lambda p: _export_report(p, args))
    roll: dict = {"ok": not failed, "projects": len(projects), "failed": failed}
    if args.recompute:
        # What the sweep proved (DESIGN 6): the verdicts, summed, that of
        # a project whose write failed after it among them.
        verdicts = [
            r.get("recompute")
            or r.get("error", {}).get("detail", {}).get("recompute")
            for r in projects.values()
        ]
        verdicts = [v for v in verdicts if v]
        roll["recompute"] = {
            key: sum(v.get(key, 0) for v in verdicts)
            for key in ("nodes", "matched", "unrecorded", "mismatched_total")
            if key != "mismatched_total" or any(key in v for v in verdicts)
        }
    roll["not_swept"] = workspace_mod.unswept_assets(target)
    _print({"projects": projects, "workspace": _stamped(roll)})
    return 0 if not failed else 1


def _cmd_pins_list(args) -> int:
    report = client.pins_request(args.port, "GET", _addressed_project(args.project))
    _print(report)
    # Root-less like `screenshot`; a pin leaves no event of its own
    # (DESIGN 6), so the summary is the only trace of the command.
    session.annotate(
        summary={"pins": len(report.get("pins") or []), "port": args.port}
    )
    return 0


def _cmd_pins_add(args) -> int:
    body: dict = {"output": args.output}
    if args.select is not None:
        try:
            body["predicate"] = json.loads(args.select)
        except json.JSONDecodeError as e:
            raise MoraineError(
                "bad_predicate",
                f"--select must be valid JSON ({e}); "
                f'example: {{"normal_y": {{"gt": 0.9}}}}',
            )
    if args.face is not None:
        body["face"] = args.face
    if args.instance is not None:
        body["instance"] = args.instance
    if args.placement is not None:
        body["placement"] = args.placement
    report = client.pins_request(
        args.port, "POST", _addressed_project(args.project), body=body,
    )
    _print(report)
    session.annotate(summary={"pins": report.get("pins"), "port": args.port})
    return 0


def _cmd_pins_clear(args) -> int:
    query = f"?id={args.id}" if args.id is not None else ""
    report = client.pins_request(
        args.port, "DELETE", _addressed_project(args.project), query=query,
    )
    _print(report)
    session.annotate(
        summary={"cleared": report.get("cleared"), "port": args.port}
    )
    return 0


def _cmd_serve(args) -> int:
    from .server import run

    client.check_port(args.port)
    try:
        target = _resolve_target(args.project)
        workspace = None
        project = None
        if isinstance(target, workspace_mod.Workspace):
            if not target.projects:
                raise _no_projects_error(target)
            # Initial asset = first project. An ambiguous or missing
            # first asset fails as terse CLI JSON here, before the
            # server starts; an asset whose *content* is broken still
            # serves — the picker is the recovery path (DESIGN 7.2).
            workspace = target
            project = target.projects[0]
            target = workspace.resolve_asset(project)
        root = _target_root(workspace or target).resolve()
        try:
            run(target, port=args.port, workspace=workspace, project=project,
                open_browser=not args.no_open)
        except MoraineError as e:
            if e.code != "port_in_use":
                raise
            raise _port_owner_error(args.port, root, e) from None
    finally:
        # serve settles eviction through its own debounced background
        # check; disarm the session counter on every exit path —
        # resolution errors included — so the CLI tail never runs a
        # synchronous full-cache scan at serve shutdown.
        cache_mod.take_wrote()
    return 0


def _port_owner_error(port: int, root: Path, taken: MoraineError) -> MoraineError:
    """``port_in_use`` naming whose server holds the port (DESIGN 6):
    this root's is the one to use, another root's is not, and a
    listener that does not answer the status contract leaves the
    bind's own message."""
    status = client.status(port)
    if status is None:
        return taken
    if status["root"] == root:
        return MoraineError(
            "port_in_use",
            f"a 'moraine serve' of this root already runs on port {port}: "
            f"use it, or pass --port <other> for a second server",
            root=str(root),
        )
    return MoraineError(
        "port_in_use",
        f"port {port} is held by the 'moraine serve' of another root "
        f"('{status['root']}'), which knows none of this root's projects; "
        f"pass --port <other> here, and the same --port to screenshot, "
        f"pins, validate, and stats",
        other_root=str(status["root"]),
    )


def _cmd_screenshot(args) -> int:
    client.check_port(args.port)
    try:
        w, h = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        raise MoraineError("bad_size", "size must look like 512x512")
    for key in ("azimuth", "elevation", "distance"):
        v = getattr(args, key)
        if v is not None and not math.isfinite(v):
            # Fast local check; camera.resolve is the authority.
            raise MoraineError("bad_camera", f"{key} must be a finite number")
    if args.view is not None and (args.azimuth is not None or args.elevation is not None):
        # Fast local check; the server's camera.resolve is the authority
        # on the contract (DESIGN 7.2).
        raise MoraineError(
            "camera_conflict",
            "view and azimuth/elevation are exclusive; drop --view to "
            "place the camera freely",
        )
    body: dict = {"size": [w, h]}
    project, root = _addressed_project(args.project)
    if project is not None:
        body["project"] = project
    given = _given_params(args.param)
    if given:
        if project is None:
            raise MoraineError(
                "param_needs_project",
                "--param offers values to one project's knobs; name the "
                "project, or run from its directory",
            )
        body["params"] = _offered_values(sources_mod.resolve(args.project or "."), given)
    for key in ("view", "azimuth", "elevation", "distance"):
        v = getattr(args, key)
        if v is not None:
            body[key] = v
    if args.target is not None:
        try:
            target = [float(v) for v in args.target.split(",")]
        except ValueError:
            raise MoraineError("bad_camera", "target must look like 0,0.5,0")
        if len(target) != 3 or not all(math.isfinite(v) for v in target):
            raise MoraineError("bad_camera", "target must look like 0,0.5,0")
        body["target"] = target
    raw = client.screenshot_request(args.port, body, root)
    try:
        envelope = json.loads(raw.decode("utf-8"))
        meta = envelope["meta"]
        png = base64.b64decode(envelope["png"], validate=True)
    except (ValueError, KeyError, TypeError):
        # Not the {meta, png} envelope: a 200 from a pre-upgrade server
        # (raw PNG body). The version-skew answer, like the viewer-side
        # protocol echo: name the fix, never write a corrupt file.
        raise MoraineError(
            "stale_server",
            f"the server on port {args.port} did not answer with the "
            f"expected JSON envelope; it likely predates this CLI - "
            f"restart 'moraine serve'",
        )
    out = Path(args.out)
    if is_redirect(out):
        # A link would carry the write into whatever tree it names.
        raise MoraineError(
            "write_refused",
            f"'{out}' is a symlink or junction; pass -o a regular file path",
        )
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(png)
    except OSError as e:
        raise MoraineError(
            "write_failed",
            f"cannot write '{out}' ({e.__class__.__name__}); pass -o <file "
            f"path in a writable directory>",
        ) from e
    # Relay the server's provenance record whole — hand-picking fields
    # here would silently drop any meta the server adds later.
    _print({"screenshot": str(out), **meta, "bytes": len(png), "port": args.port})
    # Root-less and project-less by construction: the CLI cannot know
    # which root the answering server serves, so naming meta's project
    # here would let a foreign server's shot open rounds in another
    # workspace's report. The server's own ``screenshot`` event owns the
    # render's provenance and all per-project accounting; this event
    # contributes ambient command counts and ``out_bytes`` only.
    session.annotate(
        summary={
            **({"view": meta["view"]} if "view" in meta else {}),
            "size": [w, h], "bytes": len(png), "port": args.port,
        },
    )
    return 0


def _sync_file(dest: Path, src: bytes) -> str:
    """Factory-owned file sync (the guide): overwritten to the
    installed version when they differ, reported as
    created/updated/current, never merged (DESIGN 4.2). A link in the
    write path is refused: the workspace's content must not be able to
    redirect a factory write outside the tree."""
    _refuse_redirect(dest)
    _refuse_redirect(dest.parent)
    if not dest.exists():
        state = "created"
    elif dest.read_bytes() != src:
        state = "updated"
    else:
        return "current"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(src)
    return state


def _refuse_redirect(path: Path) -> None:
    if is_redirect(path):
        raise MoraineError(
            "init_refused",
            f"'{path}' is a symlink or junction; init writes only regular "
            f"files - remove the link and re-run",
        )


def _cmd_init(args) -> int:
    """Scaffold a workspace from the shipped templates (DESIGN 4.2, 6).
    Ownership is per file: AGENTS.md is human-owned —
    created once, never overwritten. The authoring guide
    (`.moraine/guide.md`) is factory-owned — re-synced to the
    installed version on every init, reported, never merged. Harness
    instruction files are the human's, never scaffolded.
    The same run is the journal retirement pass (DESIGN 4.7): every
    journal is read (never written) and the workaround entries whose
    stamp is not the installed version are listed for re-verification.
    """
    from importlib import resources

    from ..core import journal as journal_mod

    target = Path(args.dir)
    if workspace_mod.is_project(target):
        # Scaffolding here would create the workspace/project layout
        # conflict (DESIGN 4.2) — refuse before writing anything.
        raise MoraineError(
            "workspace_asset_conflict",
            f"'{target}' holds a top-level asset file, so init would make it "
            "read as both a workspace root and a project; move the asset "
            "into a child project directory and re-run init",
        )
    created: list[str] = []
    skipped: list[str] = []
    # Filesystem failures (target is an existing file, a file named
    # .moraine, an unwritable directory) must surface as the CLI's terse
    # JSON errors, not tracebacks — same contract as cache_unwritable.
    try:
        template = resources.files("moraine3d") / "templates"
        target.mkdir(parents=True, exist_ok=True)
        for entry in sorted(template.iterdir(), key=lambda e: e.name):
            if not entry.is_file():
                continue
            dest = target / entry.name
            if dest.exists():
                skipped.append(entry.name)
                continue
            # A broken link does not exist() yet still redirects the write.
            _refuse_redirect(dest)
            dest.write_bytes(entry.read_bytes())
            created.append(entry.name)
        guide_state = _sync_file(
            target / workspace_mod.MORAINE_DIR / "guide.md",
            (resources.files("moraine3d") / "docs" / "guide.md").read_bytes(),
        )
    except OSError as e:
        raise MoraineError(
            "init_failed",
            f"cannot scaffold '{target}' ({e.__class__.__name__}: {e}); "
            "the target must be a writable directory (and '.moraine' must "
            "not be a file)",
        ) from e
    installed = dist_version()
    # The pass is advisory: an unreadable journal is reported on stderr
    # and skipped inside scan; a failure of the pass itself (workspace
    # discovery) must not turn a successful scaffold into a failure —
    # report it on stderr and keep the JSON contract whole.
    try:
        review, counts = journal_mod.scan(target, installed)
    except MoraineError as e:
        print(f"journal scan skipped: {e}", file=sys.stderr)
        review, counts = [], {"scanned": 0, "entries": 0, "unstamped": 0,
                              "dangling": 0, "skipped": 0,
                              "unstamped_by_journal": {}}
    _print({"initialized": str(target), "created": created,
            "skipped": skipped, "guide": guide_state,
            "version": installed,
            "journal_review": review, "journals": counts})
    return 0


def _cmd_docs(args) -> int:
    """The shipped reference (DESIGN 6): the listing and an error are
    JSON, a section is its own text."""
    out = reference.answer(args.section, _command_help)
    if isinstance(out, dict):
        _print(out)
    else:
        _print_text(out)
    return 0


def _command_help(name: str) -> str | None:
    """A command's own help, or None for no such command."""
    command = _command_parsers().get(name)
    return None if command is None else command.format_help().rstrip()


def _command_parsers() -> dict[str, argparse.ArgumentParser]:
    """Each command's parser, by the command's name."""
    for action in build_parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _cmd_cache_stats(args) -> int:
    _print(cache_mod.stats())
    return 0


def _cmd_cache_clear(args) -> int:
    _print(cache_mod.clear())
    return 0


def _cmd_cache_evict(args) -> int:
    _print(cache_mod.evict())
    return 0


def _cmd_mcp(args) -> int:
    from .mcp import Server

    return Server(invoke).serve_stdio()


def invoke(argv: list[str], *, via: str) -> tuple[int, dict]:
    """Run one command in-process for another entry point (the MCP
    server, DESIGN 8.4): the same parser, handler, output contract and
    session-log ``command`` event as a shell invocation, marked ``via``
    (DESIGN 6) - but the printed object (a reference page: ``{"text":
    ...}``) is returned, not written, and
    anything else a handler prints is diverted to stderr, because the
    caller's stdout may be a transport. A usage error is an error object
    too (``bad_arguments``), never argparse's process exit."""
    session.reset()
    _out["bytes"], _out["last"], _out["quiet"] = 0, None, True
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            try:
                args = _parse_quietly(argv)
            except (_UsageError, SystemExit) as e:
                # SystemExit: a value spelled like '--help' reached
                # argparse's own exit; its text went to stderr.
                detail = e.message if isinstance(e, _UsageError) else "usage error"
                _print({"error": {
                    "code": "bad_arguments",
                    "message": f"{detail}; see the command's arguments",
                }})
                return 1, _out["last"]
            code = _run(args)
        _record_command(args, code, t0, via=via)
        _housekeep()
        return code, _out["last"] or {}
    finally:
        _out["quiet"] = False


class _UsageError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class _QuietParser(argparse.ArgumentParser):
    """The parser without its process exit on a usage error."""

    def error(self, message):
        raise _UsageError(message)


def _parse_quietly(argv: list[str]):
    parser = build_parser()
    parser.__class__ = _QuietParser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                sub.__class__ = _QuietParser
    return parser.parse_args(argv)


def _cmd_sessions(args) -> int:
    """Summary report over the session log (DESIGN 6): sessions and
    per-project rounds under a root, names only."""
    root = Path(args.path).resolve()
    if not root.is_dir():
        raise MoraineError(
            "no_such_directory",
            f"'{args.path}' is not a directory; pass a workspace root, a "
            "project directory, or a directory above them",
        )
    if args.gap <= 0:
        raise MoraineError("bad_gap", f"--gap must be positive minutes, got {args.gap}")
    if not args.all and args.last < 1:
        raise MoraineError("bad_last", f"--last must be at least 1, got {args.last}")
    # A workspace member's events are framed by the workspace root, so
    # its project directory narrows the workspace's sessions to that
    # project rather than selecting by path (which would find nothing).
    project = None
    if workspace_mod.is_project(root):
        enclosing = workspace_mod.enclosing_root(root)
        if enclosing != root:
            project = root.name
            root = enclosing
    d = session.log_dir()
    if args.all:
        events = session.read_events(d) if d is not None else []
        report = session.summarize(
            events, root, gap_minutes=args.gap, last=None, project=project,
        )
        if not report["sessions"]:
            report = None
    else:
        report = session.latest_report(
            root, gap_minutes=args.gap, last=args.last, project=project,
        )
    if report is None:
        where = f"log dir '{d}'" if d is not None else f"logging is off ({session.LOG_DIR_ENV} is empty)"
        raise MoraineError(
            "no_sessions",
            f"no session events under '{root}' ({where}); run moraine "
            "commands on a project there first, or pass a directory above it",
        )
    _print(report)
    return 0


def _housekeep() -> None:
    """Post-growth eviction check (DESIGN 4.5): runs after the command's
    output is flushed, only when this session wrote cache bytes and a cap
    is active. Housekeeping must never change the command's stdout or
    exit code — failures go to stderr as one line."""
    try:
        cache_mod.maybe_evict()
    except Exception as e:
        # Broad on purpose: whatever housekeeping raises, the command's
        # result already went to stdout and its exit code must stand.
        print(f"cache eviction skipped: {e}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="moraine")
    # Same terse-JSON contract as every command (DESIGN 2 P2); the version
    # is the stamp journals carry (DESIGN 4.7), so it must be the first
    # flag that works.
    parser.add_argument(
        "--version",
        action="version",
        version=json.dumps({"version": dist_version()}, separators=(",", ":")),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    project_help = "project directory holding one root asset (<name>.star), or an asset file path (default: cwd)"
    sweep_help = project_help + "; a workspace root sweeps every project into one report"
    server_port_help = ("port of the running serve process (default: "
                        "%(default)s); must match its --port")

    p = sub.add_parser("init",
                       help="scaffold a workspace: AGENTS.md created once, "
                            "guide synced to the installed version")
    p.add_argument("dir", nargs="?", default=".",
                   help="target workspace directory (default: cwd)")
    p.set_defaults(fn=_cmd_init)

    p = sub.add_parser("build",
                       help="build a recipe and its reference closure into "
                            "IR under each project's build/")
    p.add_argument("project", nargs="?", default=".", help=project_help)
    p.add_argument("--diff", nargs="?", const="", default=None, metavar="PATH",
                   help="report the graph change since the last build: "
                        "nodes and asserts added, removed, and changed, and "
                        "the outputs made dirty; PATH names the IR file or "
                        "the build/ directory to compare against instead of "
                        "the IR on disk")
    p.add_argument("--check", action="store_true",
                   help="build to memory and compare with the IR on disk, "
                        "byte for byte; writes nothing, and a difference "
                        "exits 1")
    p.set_defaults(fn=_cmd_build)

    recompute_help = ("recompute every node ignoring cached results and compare "
                      "result hashes with the records on disk (the determinism "
                      "check); the cache is never cleared or overwritten, and a "
                      "mismatch exits 1")
    p = sub.add_parser("eval", help="evaluate asset, populate cache")
    p.add_argument("--recompute", action="store_true", help=recompute_help)
    p.add_argument("project", nargs="?", default=".", help=project_help)
    p.add_argument("--output", default=None,
                   help="evaluate only the subgraph of one named output; "
                        "the report is then flagged partial")
    p.set_defaults(fn=_cmd_eval)

    # Every runtime string in the package stays pure ASCII, help strings
    # included: argparse writes help raw to stdout, and a legacy-codepage
    # Windows console (e.g. cp932) hard-crashes on anything wider; JSON
    # output is escaped (json.dumps), but its consumers re-print the text
    # on the same console. Pinned by test_every_help_page_is_ascii
    # (tests/test_cli.py) and test_runtime_strings_are_ascii
    # (tests/test_package_text.py).
    status_port_help = ("port of a running serve process whose file-watch "
                        "liveness the report carries under 'serve' (default: "
                        "%(default)s); no server on the port, no key")
    p = sub.add_parser("stats", help="tri/vert counts, bounds - compact JSON")
    p.add_argument("project", nargs="?", default=".", help=sweep_help)
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=status_port_help)
    p.set_defaults(fn=_cmd_stats)

    p = sub.add_parser(
        "validate", help="deterministic geometry checks - compact JSON",
        epilog="What it judges: 'moraine docs checks' (the built-in checks, "
               "--param) and 'moraine docs \"Asset assertions\"'.",
    )
    p.add_argument("project", nargs="?", default=".", help=sweep_help)
    # No argparse choices: export.PROFILES is the roster's single source,
    # and its unknown_profile error already lists it — a hardcoded copy
    # here silently strands any profile added there.
    p.add_argument("--profile", default=None,
                   help="also run export-profile checks")
    p.add_argument("--full", action="store_true",
                   help="also list the asset's green entries (of a referenced "
                        "asset's, those carrying unchecked, ceded or stronger; "
                        "its others stay counted under ref_assets); by default "
                        "the report is counts and the failing entries")
    p.add_argument("--param", action="append", metavar="ID=VALUE",
                   help="judge the asset under this value of a declared knob, "
                        "over an accepted one, writing no file (repeatable; "
                        "VALUE is JSON, e.g. 2.4 or [1,2,3], and for a string "
                        "knob the text itself); one project only")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=status_port_help)
    p.set_defaults(fn=_cmd_validate)

    p = sub.add_parser(
        "query",
        help="read-only face-predicate query over evaluated outputs - compact JSON "
        "(same vocabulary as the tag op)",
    )
    p.add_argument("project", nargs="?", default=".", help=project_help)
    p.add_argument(
        "--select", default=None,
        help='face predicate JSON, e.g. {"normal_y": {"gt": 0.9}}',
    )
    p.add_argument("--tag", default=None, metavar="NAME",
                   help="the faces a tag caught, by its name; with --select, "
                        "those of them the predicate matches")
    p.add_argument("--instance", type=int, default=None, metavar="I",
                   help="read copy I of an instanced output where it stands "
                        "in the world (default: the prototype, local frame)")
    p.add_argument("--output", default=None, help="restrict to one named output")
    p.set_defaults(fn=_cmd_query)

    p = sub.add_parser(
        "export",
        help="write glTF (GLB) + manifest for an export profile; "
        "requires a green validate (waivers included)",
    )
    p.add_argument("project", nargs="?", default=".",
                   help=project_help + "; a workspace root exports every "
                        "project, each gated by its own validate")
    # Roster deliberately not copied into help (as for validate --profile):
    # the unknown_profile error is its single source of truth.
    p.add_argument("--profile", default="gltf",
                   help="export profile (default: gltf)")
    p.add_argument("-o", "--out", default=export_paths.OUT_DEFAULT,
                   help="output directory; a relative path resolves "
                        "against the project (default: exports)")
    p.add_argument("--bake-instances", action="store_true",
                   help="project instanced outputs to plain meshes at the "
                        "export edge (compatibility path for importers "
                        "without EXT_mesh_gpu_instancing); default keeps "
                        "instancing")
    p.add_argument("--recompute", action="store_true", help=recompute_help)
    p.set_defaults(fn=_cmd_export)

    p = sub.add_parser("serve",
                       help="HTTP+WS server + viewer, watches asset files; "
                            "a workspace root serves all projects with a "
                            "viewer picker")
    p.add_argument("project", nargs="?", default=".",
                   help=project_help + "; a workspace root serves all its "
                        "projects (switch in the viewer)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT,
                   help="listen port (default: %(default)s); commands that "
                        "talk to this server pass the same --port")
    p.add_argument("--no-open", action="store_true",
                   help="do not open the viewer in a browser (by default it "
                        "opens once serving, unless a viewer tab is already "
                        "connected)")
    p.set_defaults(fn=_cmd_serve)

    p = sub.add_parser("screenshot",
                       help="render a project's current file state via the running server")
    p.add_argument("project", nargs="?", default=None,
                   help="project to shoot (default: the current directory's; "
                        "outside any project, the one the viewer displays)")
    p.add_argument("--view", default=None, choices=list(VIEWS),
                   help="named view preset (default: iso); exclusive with --azimuth/--elevation")
    p.add_argument("--azimuth", type=float, default=None,
                   help="free camera: degrees, 0 looks from +Z (front), 90 from +X (right)")
    p.add_argument("--elevation", type=float, default=None,
                   help="free camera: degrees above horizontal, -90..90 (90 = top)")
    p.add_argument("--distance", type=float, default=None,
                   help="camera distance in meters (default: auto-fit); combines with any view")
    p.add_argument("--target", default=None,
                   help="look-at point as X,Y,Z meters (default: asset bounds center); write --target=X,Y,Z when X is negative")
    p.add_argument("--size", default="512x512",
                   help="pixels as WIDTHxHEIGHT, e.g. 900x900 (default 512x512)")
    p.add_argument("-o", "--out", default="shot.png")
    p.add_argument("--param", action="append", metavar="ID=VALUE",
                   help="shoot the asset under this value of a declared knob, "
                        "over an accepted one, writing no file and moving no "
                        "viewer (repeatable; VALUE as for validate --param)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=server_port_help)
    p.set_defaults(fn=_cmd_screenshot)

    p = sub.add_parser("docs",
                       help="the shipped reference: the listing is compact JSON, "
                            "a section prints as text")
    p.add_argument("section", nargs="?", default=None,
                   help="section name, e.g. 'place' (omit to list sections); "
                        "'examples' lists the shipped example assets, "
                        "'examples/<name>' prints one")
    p.set_defaults(fn=_cmd_docs)

    p = sub.add_parser(
        "mcp",
        help="MCP server over stdio: the read/verify commands "
             "(stats, validate, query, export, screenshot, "
             "docs) as tools; configure a client with "
             "command 'moraine', args ['mcp']",
        # This help page is the MCP contract's in-workspace carrier
        # (DESIGN 8.4; the guide says nothing about MCP by design).
        description=(
            "MCP server over stdio (newline-delimited JSON-RPC, tools only).\n"
            "Tools: stats, validate, query, export, screenshot, docs - each is\n"
            "the CLI command of the same name run in-process: the command's\n"
            "arguments as a JSON object, the same compact report as text;\n"
            "screenshot also returns the PNG as image content. Use whichever\n"
            "surface the harness gives you, not both. Assets are still edited\n"
            "as files."
        ),
        epilog=(
            "Configure a client with the installed command and the argument mcp:\n"
            "  claude mcp add moraine -- moraine mcp\n"
            '  {"mcpServers": {"moraine": {"command": "moraine", "args": ["mcp"]}}}'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.set_defaults(fn=_cmd_mcp)

    p = sub.add_parser("sessions",
                       help="session-log summary: sessions, rounds, command counts "
                            "under a directory - compact JSON")
    p.add_argument("path", nargs="?", default=".",
                   help="workspace root, project directory, or a directory above "
                        "them (default: cwd)")
    p.add_argument("--gap", type=float, default=session.DEFAULT_GAP_MINUTES,
                   help="idle minutes that end a session (default: %(default)s)")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--last", type=int, default=1,
                       help="report the N most recent sessions (default: 1)")
    group.add_argument("--all", action="store_true", help="report every session")
    p.set_defaults(fn=_cmd_sessions)

    addressed_help = ("project the pins belong to (default: the current "
                      "directory's); refused unless the viewer displays it")
    p = sub.add_parser("pins",
                       help="deixis pins on the running server: read the "
                            "human's, place the agent's - compact JSON")
    pps = p.add_subparsers(dest="pins_command", required=True)
    pp = pps.add_parser("list",
                        help="the project's pins with the current revision hash "
                             "(empty unless the viewer displays it)")
    pp.add_argument("project", nargs="?", default=None, help=addressed_help)
    pp.add_argument("--port", type=int, default=DEFAULT_PORT, help=server_port_help)
    pp.set_defaults(fn=_cmd_pins_list)
    pp = pps.add_parser("add", help="place a pin by face predicate or face index")
    pp.add_argument("project", nargs="?", default=None, help=addressed_help)
    pp.add_argument("--output", required=True,
                    help="output name the pin points into")
    sel = pp.add_mutually_exclusive_group(required=True)
    sel.add_argument("--select", default=None,
                     help='face predicate JSON, e.g. {"normal_y": {"gt": 0.9}}; '
                          "the pin lands on the matched faces' centroid")
    sel.add_argument("--face", type=int, default=None,
                     help="face index on the output")
    pp.add_argument("--instance", type=int, default=None,
                    help="copy index where the output is instanced")
    pp.add_argument("--placement", default=None, metavar="PATH",
                    help="the placement's path (wheel_fl/tire) where parents "
                         "hold the output more than once")
    pp.add_argument("--port", type=int, default=DEFAULT_PORT, help=server_port_help)
    pp.set_defaults(fn=_cmd_pins_add)
    pp = pps.add_parser("clear", help="remove one pin (--id) or all")
    pp.add_argument("project", nargs="?", default=None, help=addressed_help)
    pp.add_argument("--id", type=int, default=None,
                    help="pin id to remove (omit to clear all)")
    pp.add_argument("--port", type=int, default=DEFAULT_PORT, help=server_port_help)
    pp.set_defaults(fn=_cmd_pins_clear)

    p = sub.add_parser("cache",
                       help="evaluation cache maintenance - compact JSON")
    pcs = p.add_subparsers(dest="cache_command", required=True)
    pc = pcs.add_parser("stats", help="cache size, file and key counts, cap")
    pc.set_defaults(fn=_cmd_cache_stats)
    pc = pcs.add_parser("clear", help="delete all cache records (everything re-derives)")
    pc.set_defaults(fn=_cmd_cache_clear)
    pc = pcs.add_parser("evict", help="run LRU eviction down to the size cap now")
    pc.set_defaults(fn=_cmd_cache_evict)
    # Help says how a command is called and the reference what it
    # reports (DESIGN 6), so the help of a command with a section names
    # the section.
    for name in reference.DOCUMENTED_COMMANDS:
        p = sub.choices[name]
        pointer = f"What it reports and how it is used: 'moraine docs {name}'."
        p.epilog = f"{p.epilog}\n\n{pointer}" if p.epilog else pointer
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    session.reset()
    _out["bytes"], _out["last"] = 0, None
    t0 = time.perf_counter()
    code = _run(args)
    # After output is flushed, and on error paths too (bytes may have been
    # written before the failure). serve disarms the counter on return
    # (its debounced check owns eviction), so its exit stays instant.
    try:
        sys.stdout.flush()
    except OSError:
        pass  # reader closed the pipe early; the command's work is done
    if args.command not in ("serve", "mcp"):
        # serve's record is its server's own events (start, reloads,
        # stop); a command event stamped at its shutdown would misplace
        # hours of wall time. mcp records one event per tool call for
        # the same reason. Everything else: one event, every exit path.
        _record_command(args, code, t0)
    _housekeep()
    return code


def _run(args) -> int:
    """One parsed command to its exit code, under the output contract:
    every failure is one printed error object and code 1, never a
    traceback on stdout (DESIGN 2 P2). Shared by main() and the MCP
    server, which relays the printed object instead of stdout."""
    try:
        code = args.fn(args)
    except MoraineError as e:
        _print({"error": e.to_dict()})
        code = 1
    except MemoryError:
        # A huge count/segments/resolution exhausted memory inside a
        # kernel: still the terse-JSON contract and exit 1, never a raw
        # numpy traceback that exits 0.
        _print({"error": {
            "code": "out_of_memory",
            "message": "evaluation ran out of memory; reduce "
                       "counts/segments/resolution in the asset",
        }})
        code = 1
    except Exception as e:
        # Last resort: any other exception is a Moraine bug. The JSON
        # contract and exit code still hold; the traceback goes to stderr
        # so the report is not lost.
        traceback.print_exc()
        _print({"error": {
            "code": "internal_error",
            "message": f"{type(e).__name__}: {e}; this is a Moraine bug "
                       f"- report it with the asset",
        }})
        code = 1
    return code


def _record_command(args, code: int, t0: float, **extra) -> None:
    cmd = args.command
    if cmd == "cache":
        cmd = f"cache.{args.cache_command}"
    elif cmd == "pins":
        cmd = f"pins.{args.pins_command}"
    last = _out["last"] or {}
    err = last.get("error") if isinstance(last.get("error"), dict) else None
    notes = session.take_annotations()
    projects = notes.pop("projects", None)
    sweep = notes.pop("sweep", False)
    if projects and not sweep and len(projects) == 1:
        # One project evaluated: flatten to the single-project shape.
        (name, fields), = projects.items()
        notes.update({"project": name, **fields})
    elif projects:
        notes["projects"] = projects
    session.record(
        "command", cmd=cmd, ok=code == 0,
        code=err.get("code") if err else None,
        ms=round((time.perf_counter() - t0) * 1000, 1),
        out_bytes=_out["bytes"], **extra, **notes,
    )


if __name__ == "__main__":
    sys.exit(main())
