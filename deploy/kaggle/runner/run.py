"""Kaggle runner: unpack Sift at a pinned commit, install the locked env, run jobs.

Pushed by ``deploy/kaggle/push.py``, which fills in ``JOBS`` and ``COMMIT``. Each job is a
``sift`` CLI invocation (``{dataset}`` is replaced by the prepared dataset digest) or a
``python ...`` command run from the source root. Everything the run produces lands in
``/kaggle/working`` (raw results with manifests, runner log).
"""

import collections
import hashlib
import os
import random
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import IO

JOBS: list[str] = []  # filled in by push.py
COMMIT = ""  # filled in by push.py
SOURCE_DIGEST = ""  # filled in by push.py: tree digest of the published archive
UV = "uv==0.13.7"
TORCH_INDEX = "https://download.pytorch.org/whl/cu132"
INPUT = Path("/kaggle/input")
WORK = Path("/tmp/sift")
VENV = Path("/tmp/venv")
OUT = Path("/kaggle/working")
LOG = OUT / "runner.log"
TAIL_LINES = 2000  # output lines kept in memory per stream (the log has everything)
DIGEST_LEN = 16
HEX = set("0123456789abcdef")
MAX_SOURCE_BYTES = 64 * 1024 * 1024  # the source tree is ~1 MB; refuse anything absurd
ESCI_COMMIT = "7916cdf6ab75a462e77f20ab40428a10923998d5"
ESCI = {
    "shopping_queries_dataset_examples.parquet":
        "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
    "shopping_queries_dataset_products.parquet":
        "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
}  # fmt: skip


def log(message: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {message}"
    print(line, flush=True)
    append_log(line + "\n")


def append_log(text: str) -> None:
    """Best effort: a full output disk must not abort the remaining jobs."""
    try:
        with LOG.open("a") as fh:
            fh.write(text)
    except OSError as exc:
        print(f"log write failed: {exc!r}", file=sys.stderr, flush=True)


def sh(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None,
       check: bool = True) -> subprocess.CompletedProcess[str]:  # fmt: skip
    """Run ``cmd``, streaming its output into the log line by line.

    Streaming (not capture-then-write) means a kernel stopped by Kaggle's time limit still
    leaves the progress it made in ``runner.log``.
    """
    log("$ " + " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, bufsize=1,
                            encoding="utf-8", errors="replace")  # fmt: skip
    out: collections.deque[str] = collections.deque(maxlen=TAIL_LINES)
    err: collections.deque[str] = collections.deque(maxlen=TAIL_LINES)
    readers = [threading.Thread(target=_pump, args=(proc.stdout, out)),
               threading.Thread(target=_pump, args=(proc.stderr, err))]  # fmt: skip
    for t in readers:
        t.start()
    returncode = proc.wait()
    for t in readers:
        t.join()
    done = subprocess.CompletedProcess(cmd, returncode, "".join(out), "".join(err))
    append_log("\n")
    if check and done.returncode != 0:
        log(f"FAILED ({done.returncode}): {done.stderr[-3000:]}")
        raise SystemExit(done.returncode)
    return done


def _pump(pipe: "IO[str] | None", tail: "collections.deque[str]") -> None:
    """Copy one pipe into the log as lines arrive, keeping the last lines for the caller."""
    if pipe is None:
        return
    for line in pipe:
        append_log(line)
        tail.append(line)


def check_source() -> Path:
    """The directory holding the expected commit marker; the payload must come from it."""
    found = sorted(INPUT.rglob(f"commit-{COMMIT}.txt"))
    if len(found) != 1:
        markers = sorted(p.name for p in INPUT.rglob("commit-*.txt"))
        log(f"source dataset is {markers or 'unmarked'}, expected one commit-{COMMIT}.txt")
        raise SystemExit(1)
    return found[0].parent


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


def verify_source() -> None:
    files = []
    for p in sorted(WORK.rglob("*")):
        if p.is_file() and not p.is_symlink():
            with p.open("rb") as f:
                files.append((p.relative_to(WORK).as_posix(), file_sha256(f)))
    got = tree_digest(files)
    if got != SOURCE_DIGEST:
        log(f"source tree digest {got} does not match the published {SOURCE_DIGEST}")
        raise SystemExit(1)


def _too_big(paths: list[Path]) -> None:
    total = sum(p.stat().st_size for p in paths if p.is_file() and not p.is_symlink())
    if total > MAX_SOURCE_BYTES:
        log(f"source payload is {total} bytes, over the {MAX_SOURCE_BYTES} budget")
        raise SystemExit(1)


def unpack_source(base: Path) -> None:
    shutil.rmtree(WORK, ignore_errors=True)  # a fresh tree, even on a repeat run
    tarballs = sorted(base.rglob("sift-src.tar.gz"))
    if tarballs:
        _too_big(tarballs[:1])
        with tarfile.open(tarballs[0]) as tar:
            members = tar.getmembers()
            if any(m.issym() or m.islnk() for m in members):
                log("source archive contains links; refusing (the published tree has none)")
                raise SystemExit(1)
            if sum(m.size for m in members) > MAX_SOURCE_BYTES:
                log("source archive expands past the size budget")
                raise SystemExit(1)
            tar.extractall(WORK, filter="data")
        return
    roots = sorted(
        lock.parent for lock in base.rglob("uv.lock") if (lock.parent / "src/sift").is_dir()
    )
    if not roots:
        log(f"no Sift source under {INPUT}")
        raise SystemExit(1)
    tree = list(roots[0].rglob("*"))
    if any(p.is_symlink() for p in tree):
        log("source tree contains symlinks; refusing (the published tree has none)")
        raise SystemExit(1)
    _too_big(tree)
    shutil.copytree(roots[0], WORK, dirs_exist_ok=True)


def install() -> str:
    """Locked runtime deps in a fresh venv; torch from the CUDA index at the locked version."""
    sh(["pip", "install", "-q", UV])
    sh(["uv", "venv", "-q", "-p", "3.12", str(VENV)])
    py = str(VENV / "bin" / "python")
    req = WORK / "requirements.txt"
    sh(["uv", "export", "--frozen", "--no-dev", "--group", "analysis", "--no-hashes",
        "--no-emit-project", "--format", "requirements-txt", "-o", str(req)], cwd=WORK)  # fmt: skip
    lines = req.read_text().splitlines()
    torch = next(x.split(";")[0].strip() for x in lines if x.startswith("torch=="))
    torch = torch.split("+")[0]
    rest = [x for x in lines if not x.startswith("torch==")]
    req.write_text("\n".join(rest) + "\n")
    sh(["uv", "pip", "install", "-q", "-p", py, torch, "--index-url", TORCH_INDEX])
    sh(["uv", "pip", "install", "-q", "-p", py, "--no-deps", "-r", str(req)])
    sh(["uv", "pip", "install", "-q", "-p", py, "--no-deps", "-e", str(WORK)])
    sh([py, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"])
    return py


FETCH_DEADLINE_S = int(os.environ.get("SIFT_FETCH_DEADLINE_S", "2400"))
FETCH_ATTEMPTS = 6
FETCH_BACKOFF_S = 10.0


def download(url: str, dest: Path) -> None:
    """Bounded, jittered retries under one deadline for all attempts (a GET is idempotent).

    HTTP/1.1 avoids GitHub's intermittent HTTP/2 resets; a stall (<10 KB/s for 60 s) aborts an
    attempt, while a slow but moving download may use the remaining time. Later attempts resume
    the partial file (``-C -``); the caller still verifies the sha256.
    """
    dest.unlink(missing_ok=True)
    deadline = time.monotonic() + FETCH_DEADLINE_S
    for attempt in range(FETCH_ATTEMPTS):
        left = int(deadline - time.monotonic())
        if left <= 0:
            break
        r = sh(["curl", "-sSfL", "--http1.1", "-C", "-", "--speed-limit", "10240", "--speed-time", "60",
                "--max-time", str(left), "-o", str(dest), url], check=False)  # fmt: skip
        if r.returncode == 0:
            return
        pause = FETCH_BACKOFF_S * 2**attempt * random.uniform(0.5, 1.5)  # noqa: S311 - jitter
        log(f"download attempt {attempt + 1} failed ({r.returncode}), retrying in {pause:.0f}s")
        time.sleep(max(0.0, min(pause, deadline - time.monotonic())))
    log(f"download failed within {FETCH_DEADLINE_S}s: {url}")
    raise SystemExit(1)


def fetch_esci(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, sha in ESCI.items():
        url = ("https://github.com/amazon-science/esci-data/raw/"
               f"{ESCI_COMMIT}/shopping_queries_dataset/{name}")  # fmt: skip
        download(url, raw / name)
        digest = hashlib.sha256((raw / name).read_bytes()).hexdigest()
        if digest != sha:
            log(f"{name}: sha256 {digest}, expected {sha}")
            raise SystemExit(1)
    log("ESCI files verified")


def record_job(job: str, returncode: int) -> None:
    """Per-job status beside the results: a result dir counts only if its job exited 0.

    Snapshots are taken after failed jobs too, so a manifest without data can appear.
    """
    try:
        with (OUT / "jobs.tsv").open("a") as fh:
            fh.write(f"{returncode}\t{job}\n")
    except OSError as exc:
        log(f"recording job status failed: {exc!r}")


def save_results() -> bool:
    """Copy WORK/results into OUT via a staging dir; a failed copy leaves the last good one.

    Never raises: a broken output disk must not stop the remaining jobs.
    """
    staging, final, old = OUT / "results.staging", OUT / "results", OUT / "results.old"
    try:
        restore_results(final, old)  # an earlier swap may have stopped half-way
        shutil.rmtree(staging, ignore_errors=True)
        shutil.copytree(WORK / "results", staging)
        if final.exists():  # only then is ``old`` redundant
            shutil.rmtree(old, ignore_errors=True)
            final.rename(old)
        staging.rename(final)
    except OSError as exc:
        log(f"copying results failed, keeping the previous copy: {exc!r}")
        try:
            restore_results(final, old)
        except OSError as again:
            log(f"restoring the previous results failed, it stays in {old}: {again!r}")
        return False
    shutil.rmtree(old, ignore_errors=True)
    return True


def restore_results(final: Path, old: Path) -> None:
    """Put the last good copy back when a swap left only ``results.old``."""
    if not final.exists() and old.exists():
        old.rename(final)


def main() -> None:
    LOG.write_text("")
    (OUT / "jobs.tsv").write_text("")
    unpack_source(check_source())
    verify_source()
    py = install()
    env = os.environ | {
        "SIFT_COMMIT": COMMIT,
        "SIFT_HOST_LABEL": "kaggle",
        "SIFT_ARTIFACTS_DIR": "/tmp/artifacts",
        "SIFT_LOG_JSON": "true",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    raw = Path("/tmp/data/esci")
    fetch_esci(raw)
    sift = str(VENV / "bin" / "sift")
    done = sh([sift, "prepare", "--raw-dir", str(raw)], cwd=WORK, env=env)
    digests = [w for w in done.stdout.split() if len(w) == DIGEST_LEN and set(w) <= HEX]
    if not digests:
        log("prepare printed no dataset digest")
        raise SystemExit(1)
    dataset = digests[-1]
    log(f"dataset {dataset}")
    failures = 0
    for job in JOBS:
        args = shlex.split(job.replace("{dataset}", dataset))
        cmd = [py, *args[1:]] if args[0] == "python" else [sift, *args]
        if args[0] != "python" and args[0] in {"retrieval", "train", "ann", "serving",
                                               "compress", "e2e"}:  # fmt: skip
            cmd += ["--results", str(WORK / "results")]
        t0 = time.time()
        r = sh(cmd, cwd=WORK, env=env, check=False)
        failures += r.returncode != 0
        log(f"job {job!r} exit {r.returncode} in {time.time() - t0:.0f}s")
        record_job(job, r.returncode)
        if (WORK / "results").is_dir():  # after every job: a later timeout keeps earlier results
            failures += not save_results()
    log(f"done, {failures} failed job(s)")
    if failures:
        raise SystemExit(1)  # results are already copied; the kernel status must still show it


if __name__ == "__main__":
    main()
