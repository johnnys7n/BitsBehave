"""Versioned run manifests. Only rank zero publishes completed files."""

import csv
import hashlib
import json
import platform
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import BUILDS
from .effect_figures import effect_summary
from .records import digest


def environment():
    packages = {}
    for name in (
        "torch",
        "transformers",
        "datasets",
        "accelerate",
        "bitsandbytes",
        "gptqmodel",
        "optimum",
        "numpy",
        "tokenicer",
        "sentencepiece",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return {"python": platform.python_version(), "packages": packages, "protocol_version": "0.3.0"}


def encoded(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def fingerprint(data):
    return hashlib.sha256(encoded(data).encode()).hexdigest()


@contextmanager
def atomic(path, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="wb" if binary else "w", encoding=None if binary else "utf8", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def save(path, data):
    with atomic(path) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def report(directory, summary, tables, title, notes):
    folder = directory / "reports"
    markdown = [f"# {title}", "", notes, ""]
    for line in effect_summary(folder / "figures", tables):
        markdown.extend([line, ""])
    for name, rows in tables.items():
        if not rows:
            continue
        fields = list(rows[0])
        with atomic(folder / f"{name}.csv") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            markdown.extend(
                [
                    f"## {name.replace('_', ' ').title()}",
                    "",
                    f"[CSV]({name}.csv)",
                    "",
                    *(
                        [f"<details><summary>Show all {len(rows)} rows</summary>", ""]
                        if len(rows) > 60
                        else []
                    ),
                    "| " + " | ".join(fields) + " |",
                    "|" + "---|" * len(fields),
                ]
            )
            for row in rows:
                values = [encoded(row[k]) if isinstance(row[k], (dict, list)) else row[k] for k in fields]
                writer.writerow(values)
                markdown.append(
                    "| "
                    + " | ".join(
                        "—"
                        if v is None
                        else f"{v:.5g}"
                        if isinstance(v, float)
                        else str(v).replace("|", "&#124;")
                        for v in values
                    )
                    + " |"
                )
            if len(rows) > 60:
                markdown.extend(["", "</details>"])
            markdown.append("")
    with atomic(folder / "summary.md") as f:
        f.write("\n".join(markdown))
    save(folder / "summary.json", summary)


def expected(plan):
    conditions = plan["conditions"]
    if (
        len(set(conditions)) != len(conditions)
        or "bf16" not in conditions
        or not set(conditions) & set(BUILDS[1:])
    ):
        raise ValueError("Invalid build list")
    if plan["kind"] == "scores" and set(conditions) <= set(BUILDS + ("bf16_repeat",)):
        return {"records/outcomes.jsonl"}
    if plan["kind"] == "behavior" and set(conditions) <= set(BUILDS + ("bf16_repeat",)):
        return {
            "records/prompts.jsonl",
            "records/judgments.jsonl",
            *(f"records/{k}.jsonl" for k in conditions),
        }
    if plan["kind"] == "probes" and set(conditions) <= set(BUILDS):
        return {
            name
            for split in ("train", "test")
            for name in [f"records/{split}.jsonl", *(f"activations/{k}_{split}.npy" for k in conditions)]
        }
    raise ValueError("Unknown protocol or condition")


def verify(directory, kind=None, *, partial=False, records_only=False):
    path = directory / ("progress.json" if partial else "manifest.json")
    manifest = read(path)
    if manifest.get("format_version") != 3 or (kind and manifest["plan"]["kind"] != kind):
        raise ValueError("Wrong run type or version")
    plan = manifest["plan"]
    if plan["kind"] == "probes":
        classes = plan.get("classes")
        if (
            not isinstance(classes, list)
            or len(classes) != 2
            or any(not isinstance(v, str) or not v for v in classes)
            or classes[0] == classes[1]
        ):
            raise ValueError("Invalid probe classes")
    else:
        from ..suites import validate_suite

        validate_suite(plan)
    required = expected(plan)
    files = manifest["sha256"]
    if set(files) - required or (not partial and required != set(files)):
        raise ValueError("Unexpected or missing artifact")
    for name, value in files.items():
        if records_only and not name.startswith("records/"):
            continue
        if digest(directory / name) != value:
            raise ValueError(f"Digest mismatch for {name}")
    return manifest


class Run:
    """On resume, ignore incomplete files and verify every completed stage."""

    def __init__(self, output, plan, workers, resume):
        self.path = Path(output)
        self.workers = workers
        self.primary = workers.rank == 0
        plan = {**plan, **environment(), "workers": workers.size}
        self.names = expected(plan)
        if self.primary:
            if resume:
                if (self.path / "manifest.json").exists():
                    raise ValueError("Already complete. Use offline reporting.")
                progress = verify(self.path, partial=True)
                if progress["plan"] != plan:
                    raise ValueError("Cannot resume with a different plan, sample or environment")
            else:
                self.path.mkdir(parents=True, exist_ok=False)
                for folder in ("records", "activations"):
                    (self.path / folder).mkdir()
                save(self.path / "progress.json", dict(format_version=3, plan=plan, sha256={}, loads={}))
        workers.wait()
        self.state = read(self.path / "progress.json")
        if self.state["plan"] != plan:
            raise ValueError("Workers disagree on plan")
        workers.wait()

    def done(self, name):
        return name in self.state["sha256"]

    @contextmanager
    def stage(self, name):
        if name not in self.names or self.done(name):
            raise ValueError("Unexpected run stage")
        path = self.path / name
        pending = path.with_suffix(".partial")
        yield pending
        self.workers.wait()
        if self.primary:
            pending.replace(path)
            self.state["sha256"][name] = digest(path)
            save(self.path / "progress.json", self.state)
        self.workers.wait()
        self.state = read(self.path / "progress.json")
        self.workers.wait()

    def finish(self):
        if set(self.state["sha256"]) != self.names:
            raise ValueError("Incomplete run")
        if self.primary:
            (self.path / "progress.json").replace(self.path / "manifest.json")
            return self.state
