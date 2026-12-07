SHELL := bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

UV ?= uv
IMAGE ?= sift:dev
AUDIT_REQS := .audit-requirements.txt
KAGGLE_USER ?= karthiksurkanti

.PHONY: reproduce help setup sync fmt lint type test check audit build up bench clean

help: ## List every target with its description
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: sync ## One-time: sync the env and install git hooks (pre-commit + commit-msg)
	$(UV) run --frozen pre-commit install --install-hooks
	install -m 0755 scripts/hooks/commit-msg "$$(git rev-parse --git-path hooks)/commit-msg"

sync: ## Install the locked environment (runtime, dev and analysis groups)
	$(UV) sync --locked --all-groups

fmt: ## Auto-format and apply safe lint fixes
	$(UV) run --frozen ruff format .
	$(UV) run --frozen ruff check --fix .

lint: ## Lint and check formatting (no changes)
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .

type: ## Strict type-check
	$(UV) run --frozen mypy

test: ## Unit and contract tests with the coverage gate (asyncio debug on)
	PYTHONASYNCIODEBUG=1 $(UV) run --frozen pytest -m "not integration" --cov --cov-report=term-missing

check: lint type test ## Everything CI's check job runs: lint, types, tests

audit: ## Scan locked dependencies for known vulnerabilities
	$(UV) export --frozen --all-groups --no-emit-project --no-hashes --format requirements-txt -o $(AUDIT_REQS) >/dev/null
	@# PyTorch's CPU wheels carry a +cpu local tag that PyPI's advisory DB does not know; audit the
	@# upstream release the wheel is built from.
	sed -i 's/^\(torch==[0-9.]*\)+cpu/\1/' $(AUDIT_REQS)
	$(UV) run --frozen pip-audit --strict --disable-pip --no-deps -r $(AUDIT_REQS)
	rm -f $(AUDIT_REQS)

build: ## Build the container image (IMAGE=sift:dev)
	docker build -t $(IMAGE) .

up: ## Serve /search locally in demo mode (hashing encoder, no model downloads) on :8000
	SIFT_DEMO=true SIFT_PORT=8000 $(UV) run --frozen sift serve

bench: ## Publish HEAD to Kaggle and start every benchmark kernel (GPU T4 + CPU; needs the Kaggle CLI)
	$(UV) run --frozen python deploy/kaggle/push.py --user $(KAGGLE_USER) --slug sift-bench-retrieval \
	  --jobs "retrieval experiments/m1-baselines.yaml --dataset {dataset}" "ann experiments/m2-ann.yaml --dataset {dataset}"
	$(UV) run --frozen python deploy/kaggle/push.py --user $(KAGGLE_USER) --slug sift-bench-train \
	  --jobs "train experiments/m2-negatives.yaml --dataset {dataset}"
	$(UV) run --frozen python deploy/kaggle/push.py --user $(KAGGLE_USER) --slug sift-bench-serving \
	  --jobs "serving experiments/m3-serving-minilm-gpu.yaml --dataset {dataset}" \
	  "serving experiments/m3-serving-qwen-gpu.yaml --dataset {dataset}" \
	  "serving experiments/m5-compression-gpu.yaml --dataset {dataset}" \
	  "e2e experiments/m6-e2e-gpu.yaml --dataset {dataset}"
	$(UV) run --frozen python deploy/kaggle/push.py --user $(KAGGLE_USER) --slug sift-bench-cpu --cpu \
	  --jobs "serving experiments/m4-serving-cpu.yaml --dataset {dataset}" \
	  "serving experiments/m4-serving-qwen-cpu.yaml --dataset {dataset}"

reproduce: ## Regenerate every results table and plot from the committed raw data in results/
	$(UV) run --frozen --group analysis python -m analysis.reproduce

clean: ## Remove caches and scratch output
	rm -rf .mypy_cache .ruff_cache .pytest_cache .coverage htmlcov tmp
