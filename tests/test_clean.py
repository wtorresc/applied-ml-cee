"""Exercise make clean in a disposable checkout with real Git ignore rules."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CleanTest(unittest.TestCase):
    """A source checkout includes both published results and throwaway files."""

    def setUp(self) -> None:
        """Stage the build rules and an example publication in a fresh index."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.lectures = root / "lectures"
        self.build = self.lectures / "build"
        self.fig = self.build / "fig" / "cee_l25_agents"
        self.fig.mkdir(parents=True)
        shutil.copy(ROOT / ".gitignore", root)
        shutil.copy(ROOT / "lectures" / "Makefile", self.lectures)
        self.published = [
            self.build / "cee_l25_agents.pdf",
            self.build / "cee_l25_agents.pptx",
            self.fig / "numbers.json",
            self.fig / "transcripts.jsonl",
            self.fig / "tracked.png",
        ]
        for path in self.published:
            path.write_text("published")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "add", "-f", "."], cwd=root, check=True)

    def test_clean(self) -> None:
        """Preserve even modified tracked files and newly exported decks."""
        self.published[0].write_text("uncommitted edits")
        new_deck = self.build / "cee_l99_new.pdf"
        new_deck.touch()
        scratch = [self.fig / ".stamp", self.fig / "plot.png", self.build / "fonts.conf"]
        for path in scratch:
            path.touch()
        for _ in range(2):
            subprocess.run(["make", "clean"], cwd=self.lectures, check=True, capture_output=True)
        self.assertEqual(self.published[0].read_text(), "uncommitted edits")
        self.assertTrue(all(path.exists() for path in [*self.published, new_deck]))
        self.assertFalse(any(path.exists() for path in scratch))

    def test_refuse_custom_build(self) -> None:
        """The cleanup target never accepts an arbitrary deletion path."""
        result = subprocess.run(
            ["make", "clean", "BUILD=."], cwd=self.lectures, check=False, capture_output=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(all(path.exists() for path in self.published))
