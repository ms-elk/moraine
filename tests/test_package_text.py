"""The package's text as shipped: ASCII runtime strings and LF files."""

import ast

from conftest import package_sources, SRC_ROOT


def test_runtime_strings_are_ascii():
    """Runtime strings - anything a print or raise can hand a console -
    stay pure ASCII: a legacy-codepage Windows console (e.g. cp932)
    crashes naive piping consumers on anything wider, and error text is
    the agent's working material (DESIGN 2 P2). Docstrings never reach a
    console and are exempt (comments are invisible to ast); input-parsing
    literals that must carry wide characters are allowlisted by exact
    value - never messages. Help pages get the same rule end to end in
    tests/test_cli.py::test_every_help_page_is_ascii."""
    from moraine3d.core.journal import POINTER_RE

    allowed = {POINTER_RE.pattern}
    offenders = []
    for py in package_sources():
        tree = ast.parse(py.read_text(encoding="utf-8"))
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = node.body
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    docstrings.add(id(body[0].value))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and node.value not in allowed
                and not node.value.isascii()
            ):
                offenders.append(f"{py.relative_to(py.parents[3])}:{node.lineno}")
    assert not offenders, "non-ASCII runtime strings:\n" + "\n".join(offenders)


def test_packaged_text_files_are_lf():
    """The wheel's text payload — the source, the agent guide and
    reference, the workspace templates, and the example assets — is LF
    on every platform: `moraine init` copies the guide and templates
    verbatim (DESIGN 6), and an example asset's bytes are compared to
    its canonical text as written (DESIGN 4.1), so a carriage return in
    the package would ship a noncanonical asset and a CRLF workspace."""
    files = list(package_sources())
    files += sorted((SRC_ROOT / "templates").iterdir())
    files += sorted((SRC_ROOT / "docs").rglob("*.md"))
    files += sorted((SRC_ROOT / "docs" / "examples").rglob("*.star"))
    assert len(files) > 100
    crlf = [str(p.relative_to(root)) for p in files if b"\r" in p.read_bytes()]
    assert crlf == []
