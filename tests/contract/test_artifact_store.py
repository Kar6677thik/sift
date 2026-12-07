from pathlib import Path

import pytest

from sift.adapters.artifact_store import FileArtifactStore
from sift.domain.errors import ArtifactError


def test_same_content_same_digest(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path)
    digests = []
    for seed in (1, 2):
        with store.create("data", {"seed": seed}) as art:
            (art.dir / "a.txt").write_text("hello")
        digests.append(art.digest)
    assert digests[0] == digests[1]
    store.verify("data", digests[0])
    assert store.manifest("data", digests[0])["files"].keys() == {"a.txt"}


def test_tampering_detected(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path)
    with store.create("data", {}) as art:
        (art.dir / "a.txt").write_text("hello")
    (store.path("data", art.digest) / "a.txt").write_text("HELLO")
    with pytest.raises(ArtifactError):
        store.verify("data", art.digest)


def test_failed_build_leaves_nothing(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path)

    def fail() -> None:
        with store.create("data", {}) as art:
            (art.dir / "a.txt").write_text("x")
            raise RuntimeError

    with pytest.raises(RuntimeError):
        fail()
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ArtifactError), store.create("data", {}):
        pass
    with pytest.raises(ArtifactError):
        store.path("data", "nope")


@pytest.mark.parametrize("damage", ["{trunc", "null", "[]", '{"files": null}'])
def test_recreating_identical_content_repairs_a_damaged_copy(tmp_path: Path, damage: str) -> None:
    store = FileArtifactStore(tmp_path)
    with store.create("data", {}) as art:
        (art.dir / "a.txt").write_text("hello")
    (store.path("data", art.digest) / "manifest.json").write_text(damage)
    with pytest.raises(ArtifactError):
        store.verify("data", art.digest)
    with store.create("data", {}) as again:
        (again.dir / "a.txt").write_text("hello")
    assert again.digest == art.digest
    store.verify("data", art.digest)
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == [art.digest]
