"""Kaggle runner: unpack Sift at a pinned commit, install the locked env, run jobs.

Pushed by ``deploy/kaggle/push.py``, which fills in ``JOBS`` and ``COMMIT``. Each job is a
``sift`` CLI invocation (``{dataset}`` is replaced by the prepared dataset digest) or a
``python ...`` command run from the source root. Everything the run produces lands in
``/kaggle/working`` (raw results with manifests, runner log).
"""

import hashlib
import os
import shlex
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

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
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def sh(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None,
       check: bool = True) -> subprocess.CompletedProcess[str]:  # fmt: skip
    log("$ " + " ".join(cmd))
    done = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    with LOG.open("a") as fh:
        fh.write(done.stdout[-20000:] + done.stderr[-20000:] + "\n")
    if check and done.returncode != 0:
        log(f"FAILED ({done.returncode}): {done.stderr[-3000:]}")
        raise SystemExit(done.returncode)
    return done


def check_source() -> Path:
    """The directory holding the expected commit marker; the payload must come from it."""
    found = sorted(INPUT.rglob(f"commit-{COMMIT}.txt"))
    if len(found) != 1:
        markers = sorted(p.name for p in INPUT.rglob("commit-*.txt"))
        log(f"source dataset is {markers or 'unmarked'}, expected one commit-{COMMIT}.txt")
        raise SystemExit(1)
    return found[0].parent


def tree_digest(files: list[tuple[str, bytes]]) -> str:
    """sha256 over (path, sha256(content)) of every file, in path order.

    Identical in ``push.py`` and ``runner/run.py`` (the runner cannot import Sift before it is
    installed), so the runner can verify exactly what was published.
    """
    h = hashlib.sha256()
    for rel, data in sorted(files):
        h.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()


def verify_source() -> None:
    files = [
        (p.relative_to(WORK).as_posix(), p.read_bytes()) for p in WORK.rglob("*") if p.is_file()
    ]
    got = tree_digest(files)
    if got != SOURCE_DIGEST:
        log(f"source tree digest {got} does not match the published {SOURCE_DIGEST}")
        raise SystemExit(1)


def unpack_source(base: Path) -> None:
    tarballs = sorted(base.rglob("sift-src.tar.gz"))
    if tarballs:
        with tarfile.open(tarballs[0]) as tar:
            tar.extractall(WORK, filter="data")
        return
    roots = sorted(
        lock.parent for lock in base.rglob("uv.lock") if (lock.parent / "src/sift").is_dir()
    )
    if not roots:
        log(f"no Sift source under {INPUT}")
        raise SystemExit(1)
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


def fetch_esci(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, sha in ESCI.items():
        url = ("https://github.com/amazon-science/esci-data/raw/"
               f"{ESCI_COMMIT}/shopping_queries_dataset/{name}")  # fmt: skip
        sh(["curl", "-sSfL", "-o", str(raw / name), url])
        digest = hashlib.sha256((raw / name).read_bytes()).hexdigest()
        if digest != sha:
            log(f"{name}: sha256 {digest}, expected {sha}")
            raise SystemExit(1)
    log("ESCI files verified")


def main() -> None:
    LOG.write_text("")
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
    dataset = done.stdout.strip().splitlines()[-1]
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
    if (WORK / "results").is_dir():
        shutil.copytree(WORK / "results", OUT / "results", dirs_exist_ok=True)
    log(f"done, {failures} failed job(s)")
    if failures:
        raise SystemExit(1)  # results are already copied; the kernel status must still show it


if __name__ == "__main__":
    main()
