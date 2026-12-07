# ADR-0005: Kustomize manifests, image by digest, kind smoke test in CI

- Status: accepted
- Date: 2026-12-07

## Context

The brief asks for a Kubernetes deployment with Grafana dashboards. Megatron (the planned k3s
host) is unavailable (ADR-0002), and no paid cluster is in scope. The manifests still have to be
exercised, not just written, and CLAUDE.md requires images referenced by digest, probes,
requests/limits, a PodDisruptionBudget and default-deny NetworkPolicy.

## Decision

- `deploy/k8s/base` holds the Deployment, Service, PDB and NetworkPolicies. The checked-in
  `overlays/demo` sets only the `sift-config` ConfigMap and still names the image `sift`: it is
  not deployable on its own. A deployment always adds a parent overlay with an `images:` entry
  that pins the digest. `deploy/k8s/smoke.sh` generates that overlay from the image it just
  pushed, and an operator does the same with their registry's digest.
  The base image name is the placeholder `unpinned.invalid/sift` (a reserved domain that never
  resolves), so a tree applied without that overlay fails to pull rather than running whatever
  image a node has cached under a plain name.
- The only overlay that is tested is `overlays/demo` (`SIFT_DEMO=true`: hashing encoder over the
  bundled 40-item catalogue, no model downloads). CI builds the image, pushes it to a local
  registry so a real digest exists, deploys it to kind, and checks:
  - rollout;
  - a `/search` call from a labelled client in the service namespace returns results;
  - an unlabelled client in a separate, policy-free namespace runs and times out connecting
    (curl exit 28).

  The second probe runs outside `sift` so that only the search pods' ingress policy can stop it.
  A pod that never starts, a DNS failure or an HTTP error fails the test instead of passing it.
  The check covers that one ingress rule and the client egress rule. It does not cover the
  monitoring-namespace exception or DNS egress.
- The namespace enforces the `restricted` Pod Security Standard: non-root UID 10001, read-only
  root filesystem (only `/tmp` is writable, an `emptyDir`), all capabilities dropped,
  `RuntimeDefault` seccomp.
- Egress: the search pods get DNS only. Labelled client pods in the namespace also get HTTP
  to the search pods, because default-deny covers their egress too.
- Ingress from the `monitoring` namespace is allowed on the HTTP port for scraping `/metrics`.
  NetworkPolicy cannot filter by path, so a workload in that namespace can also call `/search`
  and `/rerank`. A production overlay should serve metrics on a separate port and narrow this
  rule to it.
- A production overlay is expected to mount the artifact store (dataset, index, model weights)
  read-only from a volume rather than download at start-up. That overlay is not part of this
  repo because nothing here can test it.
- Grafana: one dashboard (`deploy/grafana/sift-search.json`) over the service's own Prometheus
  metrics: RED per endpoint, per-stage latency, degraded-response rate, and USE (CPU, RSS, GC)
  from the process/GC collectors.

## Alternatives

- Helm chart: more moving parts for one service with two variants; kustomize is built into
  kubectl.
- Pushing to a public registry (GHCR) to get a digest: works, but publishes an image on every CI
  run; a throwaway local registry gives the same by-digest path with nothing published.
- Testing the full model-backed service in kind: needs model downloads and > 2 GB images in CI;
  the full service is to be load-tested on Kaggle instead (the M6 end-to-end experiment,
  `experiments/m6-e2e-gpu.yaml`; its results note says whether that run has happened).

## Consequences

- The deployed demo proves the manifests, probes, security context and network policy, not
  search quality or latency; those numbers come only from the Kaggle runs.
- The production overlay (volumes, GPU node selector, replica count) is a documented gap.
