"""Online components must not be able to reach reference solutions (proposal §7.3)."""

import ast
from pathlib import Path

import diagfid

ONLINE = ("pinn", "repair", "diagnostics", "heads", "evolution")
FORBIDDEN_MODULES = ("diagfid.reference", "diagfid.experiments")
FORBIDDEN_NAMES = {"exact_solution"}


def _imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from ((a.name, None) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield from ((node.module, a.name) for a in node.names)


def test_online_components_never_import_references():
    root = Path(diagfid.__file__).parent
    files = [f for pkg in ONLINE for f in sorted((root / pkg).rglob("*.py"))]
    files += sorted((root / "pdes").glob("base.py"))
    for f in files:
        for module, name in _imports(f):
            where = f.relative_to(root)
            assert not module.startswith(FORBIDDEN_MODULES), f"{where} imports {module}"
            assert name not in FORBIDDEN_NAMES, f"{where} imports {module}.{name}"
