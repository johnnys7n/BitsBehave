"""Offline preview integrity checks."""

import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PreviewTests(unittest.TestCase):
    def test_local_links(self):
        for page in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")]:
            for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf8")):
                if link.startswith(("https://", "#")):
                    continue
                path = (page.parent / link.split("#")[0]).resolve()
                self.assertTrue(path.is_relative_to(ROOT) and path.exists(), (page.name, link))

    def test_figures(self):
        for name in ("findings", "h1", "h3"):
            doc = ET.parse(ROOT / f"docs/figures/{name}.svg")
            self.assertIsNotNone(doc.find("{http://www.w3.org/2000/svg}title"))
