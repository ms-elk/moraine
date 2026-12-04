"""The shipped reference as ``moraine docs`` answers from it (DESIGN 6):
asset format, op contracts, checks, assertions, CLI, journal, one file
per topic and sliced by section, with the shipped examples beside it.
"""

from __future__ import annotations

import re

from ..core import sources as sources_mod
from ..errors import MoraineError

# The shipped reference, one file per topic, in reading order (DESIGN
# 6): `moraine docs` lists them, a section name resolves across them.
REFERENCE_FILES = (
    "recipe.md", "asset.md", "ops.md", "textures.md", "checks.md",
    "assertions.md", "cli.md", "journal.md", "examples.md",
)
# The commands the reference holds a section for (cli.md).
DOCUMENTED_COMMANDS = (
    "build", "query", "screenshot", "export", "pins", "mcp", "cache", "sessions",
)
# The one section no file holds: the `mo` namespace, generated from
# the registries (recipe/api.py) so it cannot lag the build.
API_DOC = "api"
API_TITLE = "api (the `mo` namespace, generated from the registries)"


def reference_text(name: str) -> str:
    from importlib import resources

    return (resources.files("moraine3d") / "docs" / "reference" / name).read_text(
        encoding="utf-8"
    )


# A reference section cites its example as `examples/<name>`; the
# recipe lives in the package under docs/examples/<name>/<name>.star,
# and the section's reply names it for `moraine docs examples/<name>`.
EXAMPLE_CITATION = re.compile(r"`examples/([A-Za-z0-9_]+)`")


def example_assets() -> list[str]:
    """Shipped example asset files as `examples/...` paths, sorted (a
    requirements file is printed beside its asset, not listed)."""
    from importlib import resources

    base = resources.files("moraine3d") / "docs" / "examples"
    out = []
    for project in base.iterdir():
        if not project.is_dir():
            continue
        for f in project.iterdir():
            if sources_mod.is_asset_file(f.name):
                out.append(f"examples/{project.name}/{f.name}")
        subs = project / "subassets"
        if subs.is_dir():
            out.extend(
                f"examples/{project.name}/subassets/{f.name}"
                for f in subs.iterdir() if sources_mod.is_asset_file(f.name)
            )
    return sorted(out)


def example_text(path: str) -> str:
    """The text of a shipped asset by its `examples/...` path."""
    from importlib import resources

    rel = path.split("/")[1:]
    return (resources.files("moraine3d") / "docs" / "examples").joinpath(*rel).read_text(
        encoding="utf-8"
    )


def _example_exists(path: str) -> bool:
    from importlib import resources

    rel = path.split("/")[1:]
    return (resources.files("moraine3d") / "docs" / "examples").joinpath(*rel).is_file()


def _cited_examples(text: str) -> list[str]:
    """The shipped examples a section cites, as the `examples/<name>`
    a reader asks for, in citation order, once each."""
    shipped = set(example_assets())
    return [
        f"examples/{name}"
        for name in dict.fromkeys(EXAMPLE_CITATION.findall(text))
        if f"examples/{name}/{name}{sources_mod.RECIPE_EXT}" in shipped
    ]


def _cited_requirements(cited: list[str]) -> list[str]:
    """The requirements files the cited examples hold, as the
    `examples/<name>/requirements` a reader asks for: an example's
    human-owned asserts are in that file, not in the root recipe the
    citation prints."""
    return [
        f"{example}/requirements" for example in cited
        if _example_exists(
            f"{example}/{example.split('/')[1]}{sources_mod.REQUIREMENTS_EXT}"
        )
    ]


def example(query: str) -> str:
    """The answer to `moraine docs examples/<name>` / `examples/<name>/subassets/<sub>`
    / `examples/<name>/requirements` (the human's file beside the
    root asset)."""
    shipped = example_assets()
    q = query.rstrip("/")
    ext = sources_mod.RECIPE_EXT
    if q.endswith(ext):
        q = q[: -len(ext)]
    parts = q.split("/")
    candidates = [f"{q}/{parts[-1]}{ext}", f"{q}{ext}"] if len(parts) >= 2 else []
    hit = next((c for c in candidates if c in shipped), None)
    if (
        len(parts) == 3 and parts[-1] == "requirements"
        and f"examples/{parts[1]}/{parts[1]}{ext}" in shipped
    ):
        # The human's file beside a shipped root: the one path the
        # listing does not name, resolved under the project it names.
        req = f"examples/{parts[1]}/{parts[1]}{sources_mod.REQUIREMENTS_EXT}"
        if not _example_exists(req):
            raise MoraineError(
                "unknown_example",
                f"'{parts[1]}' ships no requirements file; 'moraine docs "
                f"examples/{parts[1]}' prints its root asset",
                example=parts[1],
            )
        hit = req
    if hit is None:
        names = sorted({p.split("/")[1] for p in shipped})
        near = [n for n in names if parts[-1].lower() in n.lower()] if len(parts) >= 2 else []
        hint = f"; did you mean: {', '.join(near)}" if near else ""
        raise MoraineError(
            "unknown_example",
            f"no shipped example '{query}'{hint}; 'moraine docs examples' lists "
            f"them, 'moraine docs examples/<name>' prints one",
            examples=names, **({"did_you_mean": near} if near else {}),
        )
    return example_text(hit).rstrip()


def answer(section: str | None, command_help) -> dict | str:
    """What ``moraine docs [SECTION]`` answers (DESIGN 6): the listing,
    or a file's sections, as an object, and a section as its own text,
    one heading's worth, with the sections under it and the examples it
    cites named for the next call. ``command_help`` gives a command's
    own help by the command's name, or None for no such command."""
    docs, headings = _headings()
    names = [
        re.split(r"[\s(]", t, maxsplit=1)[0].rstrip(",:") for _, _, _, t in headings
    ]
    if not section:
        return _listing(headings)
    if section.lower().startswith("examples/"):
        return example(section)
    q = section.lower()
    if q in REFERENCE_FILES:
        # The index's `doc` is a file, not a section: answer with what
        # it holds, so the next call names one.
        return {
            "doc": q,
            "sections": [t for f, _, _, t in headings if f == q],
            "usage": "moraine docs <section>; a file name lists its sections",
        }
    if q == API_DOC or q == API_TITLE.lower():
        from ..recipe import api

        return api.text()
    hit = _resolve(q, headings, names)
    if hit is not None:
        return _section(docs, headings, names, hit)
    # A command the reference holds no section for answers with its own
    # help (DESIGN 6): the flags are stated once, in the parser.
    found = command_help(q)
    if found is not None:
        return found
    raise _unknown_section(section, headings, names)


def _headings() -> tuple[dict[str, list[str]], list[tuple[str, int, int, str]]]:
    """The reference's lines by file, and its section headings as
    (file, line index, level, title)."""
    from ..core.journal import unfenced_lines

    docs: dict[str, list[str]] = {name: reference_text(name).splitlines() for name in REFERENCE_FILES}
    headings: list[tuple[str, int, int, str]] = []
    # A `#` line inside a fenced example (a journal layout, an asset
    # file) is content, not a section boundary.
    for name, lines in docs.items():
        for i, line in unfenced_lines(lines):
            m = re.match(r"^(#{2,3}) (.+)$", line)
            if m:
                headings.append((name, i, len(m.group(1)), m.group(2).strip()))
    return docs, headings


def _listing(headings: list) -> dict:
    listing = [
        {"doc": name, "sections": [t for f, _, _, t in headings if f == name]}
        for name in REFERENCE_FILES
    ]
    # The generated listing of the `mo` namespace sits beside the
    # recipe's own file: what exists, then what each name means.
    listing.insert(1, {"doc": API_DOC, "sections": [API_TITLE]})
    return {
        "docs": listing,
        "usage": "moraine docs <section> prints that section alone, as "
                 "text, and names the sections under it and the examples "
                 "it cites; <section> is the title's first "
                 "whitespace-delimited token or the full title (e.g. "
                 "'moraine docs place', 'moraine docs mated', 'moraine "
                 "docs checker_texture'); 'moraine docs api' lists every "
                 "builtin with its arguments; 'moraine docs examples' "
                 "lists the shipped assets, 'moraine docs "
                 "examples/<name>' prints one",
    }


def _resolve(q: str, headings: list, names: list[str]) -> int | None:
    """The heading a lowercased query names, by its index."""
    # Exact first-token or full-title match first; else a case-insensitive
    # full-title prefix that covers at least the first token (the guide
    # names sections like "Asset assertions" whose heading carries a
    # trailing qualifier; a partial token like `checker` stays a near miss).
    exact = [
        n for n, (_f, _i, _l, title) in enumerate(headings)
        if names[n].lower() == q or title.lower() == q
    ]
    prefix = [
        n for n, (_f, _i, _l, title) in enumerate(headings)
        if title.lower().startswith(q) and q.startswith(names[n].lower())
    ]
    hit = exact[:1] or (prefix if len(prefix) == 1 else [])
    return hit[0] if hit else None


def _section(docs: dict, headings: list, names: list[str], n: int) -> str:
    """The text of heading ``n``, up to the next heading, and the lines
    that name where to read on."""
    doc, i, level, _title = headings[n]
    lines = docs[doc]
    end = len(lines)
    under: list[str] = []
    for f, j, lvl, t in headings[n + 1:]:
        if f != doc:
            break  # a section never crosses its file
        if end == len(lines):
            end = j  # the section's own text stops at the next heading
        if lvl <= level:
            break
        under.append(t.split(" (")[0])
    text = "\n".join(lines[i:end]).rstrip()
    tail = _tail(names[n], text, under)
    return text + ("\n\n" + "\n".join(tail) if tail else "")


def _tail(name: str, text: str, under: list[str]) -> list[str]:
    """What follows a section's text: its number params, the sections
    under it, and the examples it cites."""
    tail = []
    held = _number_types(name)
    if held:
        # The number type each param holds (DESIGN 4.8), from the
        # declarations the build reads, so it cannot lag them.
        tail.append("numbers: " + ", ".join(f"{p} {k}" for p, k in held.items()))
    if under:
        tail.append("sections: " + ", ".join(under) + "  (moraine docs <section>)")
    cited = _cited_examples(text)
    if cited:
        tail.append("examples: " + ", ".join(cited) + "  (moraine docs examples/<name>)")
    # An operator's use is in the recipe: a requirements file
    # calls none (DESIGN 4.8), so its section names none.
    beside = [] if _operator_source(name) else _cited_requirements(cited)
    if beside:
        tail.append(
            "requirements: " + ", ".join(beside)
            + "  (moraine docs examples/<name>/requirements)"
        )
    return tail


def _unknown_section(section: str, headings: list, names: list[str]) -> MoraineError:
    # The start of a word in a section name or title is the common miss
    # (`checker` for `checker_texture`, `assertions` for `Asset
    # assertions`): name the candidates instead of sending the reader back
    # to the full listing — the first token when it carries the query,
    # else the full title (both resolve as a section argument). Inside a
    # word the query is another word's letters (`init` in `definitions`).
    starts = re.compile(r"(?<![a-z0-9])" + re.escape(section.lower()))
    near = sorted({
        names[n] if starts.search(names[n].lower()) else title
        for n, (_f, _i, _l, title) in enumerate(headings)
        if starts.search(names[n].lower()) or starts.search(title.lower())
    })
    hint = f"; did you mean: {', '.join(near)}" if near else ""
    return MoraineError(
        "unknown_section",
        f"no section '{section}' in the shipped reference{hint}; "
        f"run 'moraine docs' to list sections",
        **({"did_you_mean": near} if near else {}),
    )


def _operator_source(section: str):
    """The source file of the operator a section documents, or None
    for any other section."""
    from importlib import resources

    # By the directory's own spelling: a path lookup would match
    # another case on a case-insensitive filesystem.
    name = f"{section}.py"
    return next(
        (f for f in (resources.files("moraine3d") / "ops").iterdir() if f.name == name),
        None,
    )


def _number_types(section: str) -> dict:
    """The number params of the operator a section documents, each
    with its type; empty for any other section. The declaration is
    read from the operator's source, where it is a literal: importing
    the module would load its kernels to print one line."""
    import ast

    from ..core import numbers

    source = _operator_source(section)
    if source is None:
        return {}
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "PARAM_KINDS" for t in targets):
            held = {
                key.value: getattr(numbers, kind.attr)
                for key, kind in zip(node.value.keys, node.value.values)
            }
            return {p: k for p, k in held.items() if k != numbers.OTHER}
    return {}
