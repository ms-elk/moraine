"""Where an export lands (DESIGN 6): one derivation for the command
that writes and for a surface that checks the write before it runs."""

from __future__ import annotations

from pathlib import Path

from ..core import asset as asset_mod
from ..core import sources as sources_mod
from ..core import workspace as workspace_mod
from ..errors import MoraineError

OUT_DEFAULT = "exports"


def out_dir(out: str, project_dir: Path) -> Path:
    """Where an export of this project lands (DESIGN 6). A relative -o
    anchors to the project, not the shell cwd: an export is a project
    artifact, so the guide's `-o exports/` idiom lands inside the
    project from any invocation directory. screenshot -o stays
    cwd-relative by design - a screenshot is a session artifact."""
    path = Path(out)
    if not path.is_absolute():
        # Windows drive-relative ('D:exports') and rooted ('\\exports')
        # spellings are not absolute, yet joining would discard the
        # project anchor - refuse rather than write somewhere silent.
        if path.drive or path.root:
            raise MoraineError(
                "bad_out_dir",
                f"-o '{out}' is drive-relative or rooted; pass a "
                "plain relative path (resolved against the project) or "
                "a fully absolute path",
            )
        # Joined and left as given: the filesystem reads the path when
        # the export writes, so one it refuses is refused.
        path = project_dir / path
    return path


def destinations(path_arg: str, out: str) -> list[Path]:
    """Every directory an export of this target writes into, found as
    the command finds them: the project owning each exported asset - a
    linked recipe's being its target's - with ``out`` read against it.
    A workspace root gives one per member, and a member the sweep fails
    on its own error writes nothing and gives none. A target the
    command refuses whole raises that refusal."""
    p = Path(path_arg)
    if p.is_dir() and workspace_mod.is_workspace(p):
        ws = workspace_mod.discover(p)
        assets = []
        for name in ws.projects:
            try:
                assets.append(ws.resolve_asset(name))
            except (MoraineError, OSError, RuntimeError):
                continue
    else:
        assets = [sources_mod.resolve(path_arg)]
    return [out_dir(out, asset_mod.project_root(asset)) for asset in assets]
