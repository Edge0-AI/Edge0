"""Tests for serve/server.py's config_exe: the path a config's "exe" names.  A model folder's model.json says
"exe": "strata" and its start.sh puts the engine's build directory on PATH; the engine is not in the model folder,
so the bare name is found on PATH.  A relative path, or a file of that name in cwd, keeps the config's cwd.
Fake files in a temp dir - nothing is built or run.

    python -m unittest tools.test_config_exe
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import server as S  # noqa: E402


def touch_exe(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("#!/bin/sh\n")
    p.chmod(0o755)
    return p


class ConfigExe(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.model = self.tmp / "model"
        self.model.mkdir()
        self.engine = touch_exe(self.tmp / "build" / "strata")

    def on_path(self, *dirs):
        return mock.patch.dict(os.environ, {"PATH": os.pathsep.join(str(d) for d in dirs)})

    def test_bare_name_found_on_path(self):
        with self.on_path(self.engine.parent):
            self.assertEqual(S.config_exe("strata", str(self.model)), str(self.engine))

    def test_file_in_cwd_wins_over_path(self):
        local = touch_exe(self.model / "strata")
        with self.on_path(self.engine.parent):
            self.assertEqual(S.config_exe("strata", str(self.model)), str(local))

    def test_relative_path_stays_relative_to_cwd(self):
        with self.on_path(self.engine.parent):
            self.assertEqual(S.config_exe("engine/strata", str(self.model)), str(self.model / "engine" / "strata"))

    def test_bare_name_nowhere_keeps_the_cwd_path(self):
        with self.on_path(self.tmp / "empty"):
            self.assertEqual(S.config_exe("strata", str(self.model)), str(self.model / "strata"))

    def test_absolute_path_unchanged(self):
        self.assertEqual(S.config_exe(str(self.engine), str(self.model)), str(self.engine))


if __name__ == "__main__":
    unittest.main()
