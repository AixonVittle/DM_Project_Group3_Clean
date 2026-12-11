"""Compile all public repository Python sources without writing bytecode."""

from __future__ import annotations

import unittest
from pathlib import Path


def repository_code_roots() -> list[Path]:
    """Return the distributed code roots in the public repository mirror."""
    experiments = Path(__file__).resolve().parents[2]
    repository = experiments.parent
    roots = [
        repository / "03_preprocessing_code",
        experiments / "evaluation_code",
        experiments / "rq1_code",
        experiments / "rq2_code",
        experiments / "rq3_code",
    ]
    missing = [path for path in roots if not path.is_dir()]
    if missing:
        raise RuntimeError(f"Missing repository code roots: {missing}")
    return roots


class SourceSyntaxTests(unittest.TestCase):
    """Ensure every distributed Python module is syntactically valid."""

    def test_all_python_sources_compile(self) -> None:
        roots = repository_code_roots()
        sources = sorted(
            {
                path
                for root in roots
                for path in root.rglob("*.py")
            }
        )
        self.assertGreater(len(sources), 10)
        for path in sources:
            with self.subTest(path=path.name):
                source = path.read_text(encoding="utf-8")
                compile(source, str(path), "exec")


if __name__ == "__main__":
    unittest.main()
