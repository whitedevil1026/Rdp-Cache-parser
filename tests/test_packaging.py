"""
Packaging smoke tests.

Confirms:
  - pyproject.toml uses a real, importable build backend
  - The package metadata and modules required by entry points exist
  - Top-level modules referenced by [project.scripts] are present

These do NOT actually invoke ``pip wheel`` (too slow for unit tests); a real
wheel build is the user's CI gate.  We instead verify the static contract.
"""
import os
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).parent.parent


def _load_pyproject() -> dict:
    """Load pyproject.toml regardless of Python version.

    Uses stdlib tomllib on 3.11+, falls back to tomli, and as a last resort
    falls back to a tiny regex shim (sufficient for the keys we test).
    """
    path = PROJECT_ROOT / "pyproject.toml"
    if sys.version_info >= (3, 11):
        import tomllib
        with open(path, "rb") as f:
            return tomllib.load(f)
    try:
        import tomli
        with open(path, "rb") as f:
            return tomli.load(f)
    except ImportError:
        return _regex_load_pyproject(path)


def _regex_load_pyproject(path) -> dict:
    """Minimal regex-based pyproject reader, used only when neither
    tomllib (3.11+) nor tomli is available.  Extracts only the fields
    these tests need."""
    import re
    text = path.read_text(encoding="utf-8")

    def _str(key: str) -> str | None:
        m = re.search(rf'^\s*{re.escape(key)}\s*=\s*"([^"]*)"', text, re.M)
        return m.group(1) if m else None

    def _list(key: str) -> list[str]:
        m = re.search(rf"^\s*{re.escape(key)}\s*=\s*\[([^\]]*)\]", text, re.M | re.S)
        if not m:
            return []
        items = re.findall(r'"([^"]+)"', m.group(1))
        return items

    def _table_strs(table_path: str) -> dict[str, str]:
        """Extract string entries from a table like [project.scripts]."""
        m = re.search(
            rf"^\[{re.escape(table_path)}\]\s*\n(.*?)(?=^\[|\Z)",
            text, re.M | re.S,
        )
        if not m:
            return {}
        body = m.group(1)
        return dict(re.findall(r'^\s*([A-Za-z0-9_\-]+)\s*=\s*"([^"]*)"', body, re.M))

    return {
        "build-system": {
            "build-backend": _str("build-backend") or "",
            "requires": _list("requires"),
        },
        "project": {"scripts": _table_strs("project.scripts")},
        "tool": {
            "setuptools": {"py-modules": _list("py-modules")},
        },
    }


class TestPyprojectBackend:

    def test_build_backend_is_modern_setuptools(self):
        cfg = _load_pyproject()
        backend = cfg["build-system"]["build-backend"]
        # Must be the modern setuptools entry point — the legacy backend
        # path used to be 'setuptools.backends.legacy:build' which fails
        # to import on current setuptools versions.
        assert backend == "setuptools.build_meta", (
            f"Expected 'setuptools.build_meta', got '{backend}'. "
            "The legacy backend cannot build wheels on modern setuptools."
        )

    def test_build_requires_setuptools_and_wheel(self):
        cfg = _load_pyproject()
        requires = cfg["build-system"]["requires"]
        joined = " ".join(requires).lower()
        assert "setuptools" in joined
        assert "wheel" in joined


class TestEntryPointModules:
    """Every script entry point must reference an importable module."""

    def test_main_module_exists(self):
        assert (PROJECT_ROOT / "main.py").is_file()

    def test_cli_module_exists(self):
        assert (PROJECT_ROOT / "cli.py").is_file()

    def test_scripts_reference_existing_modules(self):
        cfg = _load_pyproject()
        scripts = cfg.get("project", {}).get("scripts", {})
        # Each value looks like "<module>:<function>"
        for entry, target in scripts.items():
            module = target.split(":", 1)[0]
            top = module.split(".", 1)[0]
            candidate_pkg = PROJECT_ROOT / top
            candidate_mod = PROJECT_ROOT / f"{top}.py"
            assert candidate_pkg.exists() or candidate_mod.exists(), (
                f"Script '{entry}' references missing module '{module}'"
            )

    def test_setuptools_includes_top_level_py_modules(self):
        """main.py and cli.py must be packaged so wheel install exposes
        the console scripts they back."""
        cfg = _load_pyproject()
        st = cfg.get("tool", {}).get("setuptools", {})
        py_modules = set(st.get("py-modules", []))
        scripts = cfg.get("project", {}).get("scripts", {})
        for target in scripts.values():
            module = target.split(":", 1)[0]
            # If it's a top-level .py file, it must be in py-modules
            if (PROJECT_ROOT / f"{module}.py").is_file() and "." not in module:
                assert module in py_modules, (
                    f"Top-level module '{module}.py' is referenced by an "
                    f"entry point but missing from [tool.setuptools].py-modules"
                )


class TestImportability:
    """Sanity-check that all packages declared in find.include actually import."""

    @pytest.mark.parametrize(
        "module",
        ["parsers.bin_parser", "parsers.bmc_parser", "models.tile",
         "analysis.smart_reconstruct", "analysis.edge_matcher",
         "exporters.image_export", "exporters.audit_log",
         "gui.pipeline_helpers"],
    )
    def test_module_imports_clean(self, module):
        __import__(module)
