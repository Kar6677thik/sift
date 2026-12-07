SHELL := bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

UV ?= uv
IMAGE ?= sift:dev
AUDIT_REQS := .audit-requirements.txt
KAGGLE_USER ?= karthiksurkanti

.PHONY: help setup sync fmt lint type test check audit build clean reproduce kaggle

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
	sed -i -E 's/^(torch==[0-9.]+)\+cpu//' $(AUDIT_REQS)
	$(UV) run --frozen pip-audit --strict --disable-pip --no-deps -r $(AUDIT_REQS)
	rm -f $(AUDIT_REQS)

build: ## Build the container image (IMAGE=sift:dev)
	docker build -t $(IMAGE) .

clean: ## Remove caches and scratch output
	rm -rf .mypy_cache .ruff_cache .pytest_cache .coverage htmlcov tmp
