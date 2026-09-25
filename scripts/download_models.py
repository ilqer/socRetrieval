"""Download the Hugging Face models the study uses into the local Hugging Face cache, once.

The run scripts in scripts/windows run with HF_HUB_OFFLINE set, so every model has to be in the
cache before they start. The models are read from:

- the sweep plans in config/sweeps: `embedding_model`, `rerank_model` and `generator_model`;
- config/protocol.toml: the default embedding and rerank models, used when a plan names none;
- the scripts in scripts/windows: the `--tokenizer-model` values they pass, directly or as a
  quoted argument of a step call (mode_e.ps1 hands each Oracle-Step its tokeniser).

Embedding and rerank models are fetched whole. A generator is served by Ollama, so only its
tokeniser files are fetched. Where a repository has safetensors weights, its .bin copies are left
out, as are ONNX, OpenVINO, TensorFlow and Flax files, which nothing here loads.

    python scripts/download_models.py           fetch every model and print where it is
    python scripts/download_models.py --list    print the models and where each is named
    python scripts/download_models.py --check   exit 1 unless every model is already in the cache
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAN_FOLDER = REPO_ROOT / "config" / "sweeps"
PROTOCOL_FILE = REPO_ROOT / "config" / "protocol.toml"
SCRIPT_FOLDER = REPO_ROOT / "scripts" / "windows"

WHOLE_MODEL_KEYS = ("embedding_model", "rerank_model")
TOKENISER_KEYS = ("generator_model",)
PROTOCOL_MODEL_TABLES = (("dense", "embedding_model"), ("rerank", "model"))

HUGGING_FACE_ID = r"[A-Za-z0-9][\w.-]*/[\w.-]+"
TOKENISER_FLAG = re.compile(rf"--tokenizer-model\s+({HUGGING_FACE_ID})")
QUOTED_ID = re.compile(rf"'({HUGGING_FACE_ID})'")
STEP_CALL = re.compile(r"\s*[\w-]+-Step\s")

TOKENISER_FILES = ["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken"]
WEIGHT_INDEX_FILES = ["*.safetensors.index.json", "*.bin.index.json"]
UNUSED_FILES = [
    "onnx/*",
    "openvino/*",
    "*.onnx",
    "*.onnx_data",
    "*.h5",
    "*.msgpack",
    "*.ot",
    "imgs/*",
    "*.jpg",
    "*.png",
]
BIN_WEIGHTS = ["pytorch_model*.bin"]


@dataclass
class Model:
    repo_id: str
    whole: bool
    named_in: set[str] = field(default_factory=set)

    @property
    def kind(self) -> str:
        return "whole model" if self.whole else "tokeniser only"


class ModelList:
    def __init__(self) -> None:
        self._by_id: dict[str, Model] = {}

    def add(self, repo_id: str, *, whole: bool, named_in: str) -> None:
        model = self._by_id.setdefault(repo_id, Model(repo_id, whole=whole))
        model.whole = model.whole or whole
        model.named_in.add(named_in)

    def find_by_name(self, name: str) -> str | None:
        """The full id whose part after the owner is `name`, as protocol.toml names models."""
        for repo_id in self._by_id:
            if repo_id.split("/", 1)[1] == name:
                return repo_id
        return None

    def sorted(self) -> list[Model]:
        return [self._by_id[repo_id] for repo_id in sorted(self._by_id)]


def _string_values(node: object, key: str = "") -> list[tuple[str, str]]:
    if isinstance(node, dict):
        return [pair for k, value in node.items() for pair in _string_values(value, k)]
    if isinstance(node, list):
        return [pair for value in node for pair in _string_values(value, key)]
    if isinstance(node, str):
        return [(key, node)]
    return []


def _relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _read_plans(models: ModelList) -> None:
    for plan in sorted(PLAN_FOLDER.glob("*.toml")):
        document = tomllib.loads(plan.read_text(encoding="utf-8"))
        for key, value in _string_values(document):
            if key in WHOLE_MODEL_KEYS:
                models.add(value, whole=True, named_in=_relative(plan))
            elif key in TOKENISER_KEYS:
                models.add(value, whole=False, named_in=_relative(plan))


def _read_protocol(models: ModelList) -> list[str]:
    """Adds the protocol's default models; returns the names no plan gives a full id for."""
    document = tomllib.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    unresolved = []
    for section, table in PROTOCOL_MODEL_TABLES:
        name = str(document[section][table]["value"])
        repo_id = name if "/" in name else models.find_by_name(name)
        if repo_id is None:
            unresolved.append(f"{section}.{table} = {name}")
            continue
        models.add(repo_id, whole=True, named_in=_relative(PROTOCOL_FILE))
    return unresolved


def _read_scripts(models: ModelList) -> None:
    repo_folders = {path.name for path in REPO_ROOT.iterdir() if path.is_dir()}
    for script in sorted(SCRIPT_FOLDER.glob("*.ps1")):
        text = script.read_text(encoding="utf-8")
        step_calls = "\n".join(line for line in text.splitlines() if STEP_CALL.match(line))
        found = TOKENISER_FLAG.findall(text) + QUOTED_ID.findall(step_calls)
        for repo_id in found:
            if repo_id.split("/", 1)[0] not in repo_folders:
                models.add(repo_id, whole=False, named_in=_relative(script))


def collect_models() -> tuple[list[Model], list[str]]:
    models = ModelList()
    _read_plans(models)
    unresolved = _read_protocol(models)
    _read_scripts(models)
    return models.sorted(), unresolved


def _patterns(model: Model, repo_files: list[str]) -> tuple[list[str] | None, list[str]]:
    """The files to fetch, as snapshot_download's allow and ignore patterns."""
    if not model.whole:
        return TOKENISER_FILES, WEIGHT_INDEX_FILES
    ignored = list(UNUSED_FILES)
    if any(name.endswith(".safetensors") for name in repo_files):
        ignored += BIN_WEIGHTS
    return None, ignored


def _cached_folder(model: Model) -> Path | None:
    """The cached snapshot folder, if it holds what loading the model reads."""
    from huggingface_hub import try_to_load_from_cache  # noqa: PLC0415

    tokeniser = try_to_load_from_cache(model.repo_id, "tokenizer_config.json")
    if not isinstance(tokeniser, str):
        return None
    folder = Path(tokeniser).parent
    if not (folder / "config.json").is_file():
        return None
    if model.whole and not (any(folder.glob("*.safetensors")) or any(folder.glob("*.bin"))):
        return None
    return folder


def download(models: list[Model]) -> int:
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415

    api = HfApi()
    for model in models:
        repo_files = api.list_repo_files(model.repo_id) if model.whole else []
        allowed, ignored = _patterns(model, repo_files)
        folder = snapshot_download(model.repo_id, allow_patterns=allowed, ignore_patterns=ignored)
        print(f"fetched {model.repo_id} ({model.kind}) -> {folder}")
    return 0


def check(models: list[Model]) -> int:
    missing = [model for model in models if _cached_folder(model) is None]
    for model in missing:
        print(f"missing {model.repo_id} ({model.kind})")
    if not missing:
        print(f"all {len(models)} models are in the Hugging Face cache")
    return 1 if missing else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="print the models, download nothing")
    mode.add_argument("--check", action="store_true", help="exit 1 unless every model is cached")
    arguments = parser.parse_args()

    models, unresolved = collect_models()
    for name in unresolved:
        print(f"note: protocol.toml names {name}, which no plan gives a full id for; not fetched")
    if arguments.list:
        for model in models:
            print(f"{model.repo_id}  ({model.kind}; {', '.join(sorted(model.named_in))})")
        return 0
    if arguments.check:
        return check(models)
    return download(models)


if __name__ == "__main__":
    sys.exit(main())
