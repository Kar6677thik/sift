"""Filesystem artifact store: every derived artifact lives under ``<root>/<kind>/<digest>/``.

The digest is the SHA-256 of the artifact's files (names and contents), so identical outputs get
identical ids and a changed byte changes the id. ``manifest.json`` records the inputs (parent
artifact digests, config, seed, commit) that produced it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sift.domain.errors import ArtifactError

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

MANIFEST = "manifest.json"
DIGEST_CHARS = 16
_CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    """SHA-256 of one file, streamed."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _files(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != MANIFEST
    }


def _digest(files: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for name, sha in sorted(files.items()):
        h.update(f"{name}\0{sha}\n".encode())
    return h.hexdigest()[:DIGEST_CHARS]


class FileArtifactStore:
    """Content-addressed artifacts on a local filesystem."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def path(self, kind: str, digest: str) -> Path:
        """Directory of an existing artifact; raises if it is missing."""
        p = self._root / kind / digest
        if not (p / MANIFEST).is_file():
            msg = f"artifact {kind}/{digest} not found under {self._root}"
            raise ArtifactError(msg)
        return p

    def manifest(self, kind: str, digest: str) -> dict[str, Any]:
        """The manifest of an artifact; ``ArtifactError`` if it is unreadable or malformed."""
        path = self.path(kind, digest) / MANIFEST
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            msg = f"artifact {kind}/{digest} has an unreadable manifest"
            raise ArtifactError(msg) from exc
        if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
            msg = f"artifact {kind}/{digest} has a malformed manifest"
            raise ArtifactError(msg)
        return data

    def verify(self, kind: str, digest: str) -> None:
        """Re-hash the files and raise ``ArtifactError`` on any mismatch."""
        files = _files(self.path(kind, digest))
        if files != self.manifest(kind, digest)["files"] or _digest(files) != digest:
            msg = f"artifact {kind}/{digest} does not match its manifest"
            raise ArtifactError(msg)

    def _intact(self, kind: str, digest: str) -> bool:
        try:
            self.verify(kind, digest)
        except (ArtifactError, OSError):  # manifest problems arrive as ArtifactError
            return False
        return True

    @contextmanager
    def create(self, kind: str, inputs: Mapping[str, Any]) -> Iterator[_Pending]:
        """Write files into ``pending.dir``; on success they are hashed and moved into place."""
        self._root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f".{kind}-", dir=self._root))
        pending = _Pending(work)
        try:
            yield pending
            files = _nonempty(kind, _files(work))
            digest = _digest(files)
            manifest = {
                "kind": kind,
                "digest": digest,
                "created": datetime.now(UTC).isoformat(),
                "inputs": dict(inputs),
                "files": files,
            }
            (work / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
            final = self._root / kind / digest
            if final.exists() and self._intact(kind, digest):  # identical content stored
                shutil.rmtree(work)
            elif final.exists():  # a damaged copy of the same content: replace it
                broken = final.with_name(f".{digest}.broken-{work.name}")
                final.rename(broken)
                work.replace(final)
                shutil.rmtree(broken, ignore_errors=True)
            else:
                final.parent.mkdir(parents=True, exist_ok=True)
                work.replace(final)
            pending.digest = digest
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise


def _nonempty(kind: str, files: dict[str, str]) -> dict[str, str]:
    if not files:
        msg = f"artifact {kind} produced no files"
        raise ArtifactError(msg)
    return files


class _Pending:
    """Handle for an artifact being written."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.digest = ""
