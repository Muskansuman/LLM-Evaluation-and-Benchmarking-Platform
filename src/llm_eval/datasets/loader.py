"""Dataset validation, immutable versioning and verified loading."""
from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from pydantic import ValidationError

from ..schemas import DatasetManifest, Example
from ..utils import read_jsonl, sha256_file


@dataclass
class ValidationReport:
    path: str
    num_rows: int = 0
    num_valid: int = 0
    errors: list[str] = field(default_factory=list)
    duplicate_ids: list[str] = field(default_factory=list)
    split_counts: dict[str, int] = field(default_factory=dict)
    task_counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors and not self.duplicate_ids

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "ok": self.ok,
            "num_rows": self.num_rows,
            "num_valid": self.num_valid,
            "errors": self.errors[:50],
            "num_errors": len(self.errors),
            "duplicate_ids": self.duplicate_ids[:50],
            "split_counts": self.split_counts,
            "task_counts": self.task_counts,
        }


def validate_file(path: str | Path) -> ValidationReport:
    """Validate every row against the Example schema and check ID uniqueness."""
    rep = ValidationReport(path=str(path))
    seen: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    tasks: Counter[str] = Counter()
    try:
        rows = list(read_jsonl(path))
    except (ValueError, UnicodeDecodeError) as exc:
        rep.errors.append(str(exc))
        return rep
    for i, row in enumerate(rows, 1):
        rep.num_rows += 1
        try:
            ex = Example.model_validate(row)
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(p) for p in first["loc"]) or "<row>"
            rep.errors.append(f"row {i} ({row.get('example_id', '?')}): {loc}: {first['msg']}")
            continue
        rep.num_valid += 1
        seen[ex.example_id] += 1
        splits[ex.split] += 1
        tasks[ex.task] += 1
    rep.duplicate_ids = sorted(k for k, v in seen.items() if v > 1)
    rep.split_counts = dict(sorted(splits.items()))
    rep.task_counts = dict(sorted(tasks.items()))
    return rep


def dataset_dir(root: str | Path, name: str, version: str) -> Path:
    return Path(root) / name / version


def publish_version(
    src_file: str | Path,
    root: str | Path,
    name: str,
    version: str,
    generator: dict | None = None,
    notes: str = "",
    parent_version: str | None = None,
) -> DatasetManifest:
    """Freeze a validated JSONL file as an immutable dataset version.

    Refuses to overwrite an existing version: a new version id is required for any change.
    """
    rep = validate_file(src_file)
    if not rep.ok:
        raise ValueError(f"dataset failed validation: {rep.errors[:3]} dup={rep.duplicate_ids[:3]}")
    target = dataset_dir(root, name, version)
    if (target / "manifest.json").exists():
        raise FileExistsError(f"{name}@{version} already exists; versions are immutable")
    for ex in read_jsonl(src_file):
        if ex["dataset_version"] != f"{name}@{version}":
            raise ValueError(
                f"{ex['example_id']}: dataset_version {ex['dataset_version']!r} != {name}@{version}"
            )
    target.mkdir(parents=True, exist_ok=False)
    dest = target / "examples.jsonl"
    dest.write_bytes(Path(src_file).read_bytes())
    dest.chmod(0o444)
    manifest = DatasetManifest(
        name=name,
        version=version,
        file="examples.jsonl",
        sha256=sha256_file(dest),
        num_examples=rep.num_valid,
        split_counts=rep.split_counts,
        task_counts=rep.task_counts,
        created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        generator=generator or {},
        notes=notes,
        parent_version=parent_version,
    )
    (target / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return manifest


class DatasetIntegrityError(RuntimeError):
    pass


def load_manifest(root: str | Path, name: str, version: str) -> DatasetManifest:
    path = dataset_dir(root, name, version) / "manifest.json"
    return DatasetManifest.model_validate_json(path.read_text())


def load_dataset(
    root: str | Path,
    name: str,
    version: str,
    splits: Iterable[str] | None = None,
    tasks: Iterable[str] | None = None,
) -> tuple[list[Example], DatasetManifest]:
    """Load a dataset version after verifying its content hash against the manifest."""
    manifest = load_manifest(root, name, version)
    path = dataset_dir(root, name, version) / manifest.file
    actual = sha256_file(path)
    if actual != manifest.sha256:
        raise DatasetIntegrityError(
            f"{name}@{version} content hash {actual[:12]} != manifest {manifest.sha256[:12]}; "
            "dataset versions are immutable - publish a new version instead"
        )
    splits = set(splits or [])
    tasks = set(tasks or [])
    out = []
    for row in read_jsonl(path):
        ex = Example.model_validate(row)
        if splits and ex.split not in splits:
            continue
        if tasks and ex.task not in tasks:
            continue
        out.append(ex)
    return out, manifest


def save_manifest_json(manifest: DatasetManifest) -> str:
    return json.dumps(manifest.model_dump(), indent=2)
