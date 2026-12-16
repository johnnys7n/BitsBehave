"""Offline preview integrity checks."""

import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIGURES = DOCS / "figures"
PAGES = [*ROOT.glob("*.md"), *DOCS.rglob("*.md")]


class PreviewTests(unittest.TestCase):
    def test_local_links(self):
        for page in PAGES:
            for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf8")):
                if link.startswith("https://"):
                    continue
                target, _, anchor = link.partition("#")
                path = (page.parent / target).resolve() if target else page
                self.assertTrue(path.is_relative_to(ROOT) and path.exists(), (page.name, link))
                if anchor:
                    headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf8"), re.MULTILINE)
                    slugs = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings]
                    self.assertIn(anchor, slugs, (page.name, link))

    def test_preview_scope(self):
        status = (DOCS / "research.md").read_text(encoding="utf8")
        self.assertIn("paper", status.lower())
        self.assertNotRegex(status, r"[\d|]")
        for path in [*PAGES, FIGURES / "render.py", *FIGURES.glob("*.svg")]:
            with self.subTest(path=path.name):
                source = path.read_text(encoding="utf8")
                self.assertNotRegex(source, r"\b[Hh][1-4]\b")
                # Catch rows of empirical estimates or intervals, including generator literals.
                self.assertNotRegex(source, r"\b0\.\d{4,}.*\b0\.\d{4,}")

    def test_figures(self):
        names = {"behavior", "probes", "paired-example"}
        self.assertEqual({p.stem for p in FIGURES.glob("*.svg")}, names)
        readme = (ROOT / "README.md").read_text(encoding="utf8")
        for name in names:
            self.assertIn(f"(docs/figures/{name}.svg)", readme)
            doc = ET.parse(FIGURES / f"{name}.svg")
            title = doc.findtext("{http://www.w3.org/2000/svg}title")
            self.assertTrue(title)
            if name == "paired-example":
                self.assertIn("synthetic", title.lower())
