"""Load and integrity-check immutable deployment artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ArtifactError(RuntimeError):
    """Raised when a required artifact is absent, invalid, or altered."""


@dataclass(frozen=True)
class ArtifactBundle:
    directory: Path
    project: dict[str, Any]
    decoding: dict[str, Any]
    training: dict[str, Any]
    metrics: dict[str, Any]
    vocabulary: tuple[str, ...]
    token_to_id: dict[str, int]


def _load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Could not load artifact: {path.name}") from exc


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact_manifest(directory: Path) -> list[str]:
    """Verify every file recorded in the bundle manifest and return filenames."""
    directory = Path(directory)
    manifest_path = directory / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise ArtifactError("artifact_manifest.json is missing")
    manifest = _load_json(manifest_path)
    entries = manifest.get("artifacts", [])
    if manifest.get("artifact_count") != len(entries):
        raise ArtifactError("Artifact manifest count is inconsistent")

    verified: list[str] = []
    for entry in entries:
        relative = Path(entry["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ArtifactError("Artifact manifest contains an unsafe path")
        path = directory / relative
        if not path.is_file():
            raise ArtifactError(f"Required artifact is missing: {relative}")
        if path.stat().st_size != int(entry["size_bytes"]):
            raise ArtifactError(f"Artifact size mismatch: {relative}")
        if sha256_file(path) != str(entry["sha256"]).lower():
            raise ArtifactError(f"Artifact hash mismatch: {relative}")
        verified.append(relative.as_posix())
    return verified


def load_artifact_bundle(directory: Path, verify: bool = True) -> ArtifactBundle:
    directory = Path(directory).resolve()
    if verify:
        verify_artifact_manifest(directory)

    project = _load_json(directory / "config.json")
    decoding = _load_json(directory / "decoding_config.json")
    training = _load_json(directory / "training_config.json")
    metrics = _load_json(directory / "metrics.json")
    vocabulary_raw = _load_json(directory / "vocabulary.json")
    if not isinstance(vocabulary_raw, list):
        raise ArtifactError("vocabulary.json must contain a list")
    vocabulary = tuple(str(token) for token in vocabulary_raw)
    expected_size = int(project["actual_vocabulary_size"])
    if len(vocabulary) != expected_size:
        raise ArtifactError("Saved vocabulary size does not match config.json")
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    for key, expected_token in (("start_token_id", project["start_token"]), ("end_token_id", project["end_token"])):
        token_id = int(decoding[key])
        if not 0 <= token_id < len(vocabulary) or vocabulary[token_id] != expected_token:
            raise ArtifactError(f"Saved {key} does not match the vocabulary")

    return ArtifactBundle(
        directory=directory,
        project=project,
        decoding=decoding,
        training=training,
        metrics=metrics,
        vocabulary=vocabulary,
        token_to_id=token_to_id,
    )
