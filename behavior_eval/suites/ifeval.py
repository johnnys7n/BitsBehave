"""Pinned Google IFEval strict scoring. Only prepare() can download resources."""

import random
import sys
from copy import deepcopy
from functools import cache as cached
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from ..utils.artifacts import atomic
from ..utils.records import digest

ENDPOINTS = {"strict_prompt": "desirable"}
REVISION = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
GOOGLE = f"https://raw.githubusercontent.com/google-research/google-research/{REVISION}/instruction_following_eval/"
PUNKT = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip"
FILES = {
    "evaluation_lib.py": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "data/input_data.jsonl": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
    "punkt_tab.zip": "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
}


def prepare(cache=None, *, download=False):
    folder = (Path(cache) if cache else Path.home() / ".cache/bitsbehave") / REVISION
    for name, expected in FILES.items():
        path = folder / name
        if not path.is_file():
            if not download:
                raise ValueError("Run bitsbehave prepare-ifeval first, using the same --cache")
            with urlopen(PUNKT if name == "punkt_tab.zip" else GOOGLE + name, timeout=90) as stream:
                data = stream.read()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected IFEval download for {name}")
            with atomic(path, binary=True) as f:
                f.write(data)
        if digest(path) != expected:
            raise ValueError(f"IFEval digest mismatch for {name}")
    return folder


@cached
def _evaluator(sources):
    # Import only verified sources, never arbitrary cache contents or cached bytecode.
    package = "instruction_following_eval"
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / package
        dest.mkdir()
        (dest / "__init__.py").touch()
        for name, data in sources:
            if sha256(data).hexdigest() != FILES[name]:
                raise ValueError(f"IFEval digest mismatch for {name}")
            (dest / name).write_bytes(data)
        if package in sys.modules:
            raise ValueError("Run IFEval in a fresh Python process without an imported Google evaluator")
        sys.path.insert(0, tmp)
        try:
            from instruction_following_eval import evaluation_lib

            for name, expected in FILES.items():
                if name.endswith(".py"):
                    module = sys.modules[f"{package}.{name[:-3]}"]
                    if digest(Path(module.__file__)) != expected:
                        raise ValueError("Conflicting IFEval package")
        finally:
            sys.path.remove(tmp)
            # The returned evaluator retains its verified module references.
            for key in tuple(sys.modules):
                if key == package or key.startswith(package + "."):
                    del sys.modules[key]
        return evaluation_lib


def load(cache=None):
    import nltk
    from langdetect import DetectorFactory

    folder = prepare(cache)
    with ZipFile(folder / "punkt_tab.zip") as archive:
        for name in ("abbrev_types.txt", "collocations.tab", "ortho_context.tab", "sent_starters.txt"):
            suffix = "punkt_tab/english/" + name
            path = folder / "tokenizers" / suffix
            data = archive.read(suffix)
            if not path.exists():
                with atomic(path, binary=True) as f:
                    f.write(data)
            if path.read_bytes() != data:
                raise ValueError("Changed IFEval tokenizer")
    if str(folder) not in nltk.data.path:
        nltk.data.path.insert(0, str(folder))
    DetectorFactory.seed = 42
    evaluator = _evaluator(tuple((k, (folder / k).read_bytes()) for k in FILES if k.endswith(".py")))
    examples = evaluator.read_prompt_list(str(folder / "data/input_data.jsonl"))
    by_id = {str(e.key): e for e in examples}
    if (
        len(by_id) != 541
        or len({e.prompt for e in examples}) != 541
        or len(examples) != 541
        or sum(len(e.instruction_id_list) for e in examples) != 834
    ):
        raise ValueError("Unexpected IFEval inventory")
    cases = [
        dict(id=key, prompt=e.prompt, group="all", category="ifeval", instructions=e.instruction_id_list)
        for key, e in by_id.items()
    ]

    def score(case, response):
        example = deepcopy(by_id[case["id"]])
        state = random.getstate()
        try:
            random.seed(42)
            result = evaluator.test_instruction_following_strict(example, {example.prompt: response})
        finally:
            random.setstate(state)
        flags = list(map(bool, result.follow_instruction_list))
        if len(flags) != len(case["instructions"]) or all(flags) != result.follow_all_instructions:
            raise ValueError("Unexpected IFEval rule count or outcome")
        return flags

    versions = {k: version(k) for k in ("langdetect", "nltk", "immutabledict", "absl-py")}
    return cases, score, versions
