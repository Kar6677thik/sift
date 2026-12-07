"""Publish the committed tree to Kaggle and start the runner kernel on a T4.

Usage::

    uv run python deploy/kaggle/push.py --jobs "retrieval experiments/m1-baselines.yaml"

1. ``git archive`` of HEAD (committed files only) becomes the private dataset
   ``<user>/sift-src``, with a marker file ``commit-<sha>.txt``.
2. Wait until Kaggle lists that version (a kernel pushed earlier can mount a stale version).
3. ``deploy/kaggle/runner/run.py`` is rendered with the commit and job list and pushed as the
   private script kernel ``<user>/sift-runner`` (GPU T4, internet on). The runner refuses to
   start if the mounted marker names a different commit or the unpacked tree's digest differs
   from the one computed here from the archive.

Refuses to run with uncommitted changes, so every result traces to a commit (ADR-0002), and
tags that commit as ``run/<sha7>`` on the remote so it outlives its feature branch.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import IO

ROOT = Path(__file__).resolve().parents[2]
KAGGLE = ["kaggle"]
MAX_RUNTIME_S = 11 * 3600  # Kaggle sessions stop at 12 h
DATASET_READY_TIMEOUT_S = 20 * 60
DATASET_POLL_S = 20
NEXT_PAGE = "Next Page Token = "
GIT_NET_S = 60  # every git call that talks to origin


def pin_commit(commit: str) -> None:
    """Tag and push ``run/<sha7>`` so the exact source stays reachable after squash-merges.

    Result manifests record this commit; a feature branch's commits disappear once it is
    squash-merged and deleted, the tag does not. An existing tag (local or on origin) is reused
    only when it resolves to this exact commit; a tag that names another commit (a stale tag or
    a 7-character prefix collision) stops the run and is left for its owner to resolve.
    """
    tag = f"run/{commit[:7]}"
    listed = git("ls-remote", "--tags", "origin", f"refs/tags/{tag}*", timeout=GIT_NET_S)
    refs = dict(reversed(line.split("	")) for line in listed.splitlines() if line.strip())
    # an annotated tag lists its object and the peeled commit (``^{}``); a lightweight one only
    remote_target = refs.get(f"refs/tags/{tag}^{{}}", refs.get(f"refs/tags/{tag}"))
    ref = f"refs/tags/{tag}"  # fully qualified, so a same-named branch never matches
    local = git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False).strip()
    if local and local != commit:
        msg = f"local tag {tag} points to {local}, not {commit}"
        raise SystemExit(msg)
    if remote_target is not None:
        if remote_target != commit:
            msg = f"tag {tag} on origin points to {remote_target}, not {commit}"
            raise SystemExit(msg)
        if not local:  # a local tag for the same commit may be another tag object: keep it
            git("fetch", "origin", f"{ref}:{ref}", "--no-tags", timeout=GIT_NET_S)
        return  # origin already pins the commit
    if not local:
        git("tag", "-a", tag, commit, "-m", f"Source of a Kaggle run at {commit[:7]}")
    git("push", "origin", ref, timeout=GIT_NET_S)  # the local tag stays for a later retry


def git(*args: str, timeout: float | None = None, check: bool = True) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=check, capture_output=True, text=True,
            timeout=timeout,
        ).stdout  # fmt: skip
    except subprocess.TimeoutExpired as exc:
        msg = f"git {' '.join(args)} timed out after {timeout:.0f} s"
        raise SystemExit(msg) from exc


def kaggle(*args: str) -> str:
    done = subprocess.run([*KAGGLE, *args], check=False, capture_output=True, text=True)
    if done.returncode != 0:
        msg = f"kaggle {' '.join(args)} failed: {done.stdout}{done.stderr}"
        raise SystemExit(msg)
    return done.stdout


def dataset_files(user: str) -> set[str]:
    names: set[str] = set()
    token = ""
    while True:
        page = ["--page-token", token] if token else []
        out = kaggle("datasets", "files", f"{user}/sift-src", "--page-size", "200", *page)
        token = ""
        for line in out.splitlines():
            if line.startswith(NEXT_PAGE):
                token = line.removeprefix(NEXT_PAGE).strip()
            elif line.strip() and not line.startswith(("name ", "---")):
                names.add(line.split()[0])
        if not token:
            return names


def file_sha256(stream: IO[bytes]) -> bytes:
    """Streaming sha256 of one file (never holds the whole file in memory)."""
    h = hashlib.sha256()
    while chunk := stream.read(1 << 20):
        h.update(chunk)
    return h.digest()


def tree_digest(files: list[tuple[str, bytes]]) -> str:
    """sha256 over (path, sha256(content)) of every regular file, in path order.

    Identical in ``push.py`` and ``runner/run.py`` (the runner cannot import Sift before it is
    installed), so the runner can verify exactly what was published. Symlinks are excluded on
    both sides.
    """
    h = hashlib.sha256()
    for rel, digest in sorted(files):
        h.update(rel.encode() + b"\0" + digest)
    return h.hexdigest()


def archive_digest(tarball: Path) -> str:
    """Tree digest of the regular files in a ``git archive`` tarball."""
    with tarfile.open(tarball) as tar:
        files = []
        for m in tar.getmembers():
            f = tar.extractfile(m) if m.isfile() else None
            if f is not None:
                files.append((m.name, file_sha256(f)))
    return tree_digest(files)


def publish_source(user: str, commit: str, work: Path) -> str:
    data = work / "dataset"
    data.mkdir()
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(data / "sift-src.tar.gz"), commit],
        cwd=ROOT, check=True,
    )  # fmt: skip
    meta = {"title": "sift-src", "id": f"{user}/sift-src", "licenses": [{"name": "other"}]}
    (data / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    digest = archive_digest(data / "sift-src.tar.gz")
    (data / f"commit-{commit}.txt").write_text(f"{commit}\n", encoding="utf-8")
    exists = subprocess.run(
        [*KAGGLE, "datasets", "status", f"{user}/sift-src"], check=False, capture_output=True
    ).returncode == 0  # fmt: skip
    if exists:
        kaggle("datasets", "version", "-p", str(data), "-m", f"commit {commit}")
    else:
        kaggle("datasets", "create", "-p", str(data))  # private unless --public
    marker = f"commit-{commit}.txt"
    deadline = time.monotonic() + DATASET_READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if marker in dataset_files(user):
            print(f"dataset version for {commit[:7]} is ready")
            return digest
        time.sleep(DATASET_POLL_S)
    msg = f"dataset version for {commit} not listed after {DATASET_READY_TIMEOUT_S}s"
    raise SystemExit(msg)


def push_runner(user: str, *, slug: str, commit: str, digest: str, jobs: list[str],
                work: Path,
                gpu: bool) -> None:  # fmt: skip
    kernel = work / "kernel"
    kernel.mkdir()
    source = (ROOT / "deploy" / "kaggle" / "runner" / "run.py").read_text(encoding="utf-8")
    source = source.replace("JOBS: list[str] = []", f"JOBS: list[str] = {jobs!r}")
    source = source.replace('COMMIT = ""', f'COMMIT = "{commit}"')
    source = source.replace('SOURCE_DIGEST = ""', f'SOURCE_DIGEST = "{digest}"')
    (kernel / "run.py").write_text(source, encoding="utf-8")
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": True,
        "dataset_sources": [f"{user}/sift-src"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kernel / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    accel = ["--accelerator", "NvidiaTeslaT4"] if gpu else []
    print(kaggle("kernels", "push", "-p", str(kernel), *accel, "-t", str(MAX_RUNTIME_S)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default="karthiksurkanti")
    parser.add_argument("--jobs", nargs="+", required=True, help="sift CLI invocations")
    parser.add_argument("--cpu", action="store_true", help="CPU-only session")
    parser.add_argument("--slug", default="sift-runner", help="kernel name (one run per slug)")
    args = parser.parse_args()
    if git("status", "--porcelain").strip():
        msg = "commit your changes first: results must trace to a commit"
        raise SystemExit(msg)
    commit = git("rev-parse", "HEAD").strip()
    pin_commit(commit)
    work = Path(tempfile.mkdtemp(prefix="sift-kaggle-"))
    try:
        digest = publish_source(args.user, commit, work)
        push_runner(
            args.user,
            slug=args.slug,
            commit=commit,
            digest=digest,
            jobs=args.jobs,
            work=work,
            gpu=not args.cpu,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
