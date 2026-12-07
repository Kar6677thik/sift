# ADR-0005: Kustomize manifests, image by digest, kind smoke test in CI

- Status: accepted
- Date: 2026-12-07

## Context

The brief asks for a Kubernetes deployment with Grafana dashboards. Megatron (the planned k3s
host) is unavailable (ADR-0002), and no paid cluster is in scope. The manifests still have to be
exercised, not just written, and CLAUDE.md requires images referenced by digest, probes,
requests/limits, a PodDisruptionBudget and default-deny NetworkPolicy.

## Decision

- `deploy/k8s/base` holds the Deployment, Service, PDB and NetworkPolicies; overlays set the
  image (always by digest, through kustomize `images:`) and the `sift-config` ConfigMap.
- The only overlay that is tested is `overlays/demo` (`SIFT_DEMO=true`: hashing encoder over the
  bundled 40-item catalogue, no model downloads). CI builds the image, pushes it to a local
  registry so a real digest exists, deploys it to kind, and checks rollout, a `/search` call
  from an allowed client, and that an unlabelled pod is blocked by NetworkPolicy.
- The namespace enforces the `restricted` Pod Security Standard: non-root UID 10001, read-only
  root filesystem (only `/tmp` is writable, an `emptyDir`), all capabilities dropped,
  `RuntimeDefault` seccomp.
- Egress: the search pods get DNS only. Labelled client pods in the namespace also get HTTP
  to the search pods, because default-deny covers their egress too. A production overlay is expected to mount the artifact store (dataset,
  index, model weights) read-only from a volume rather than download at start-up; that overlay is
  not part of this repo because nothing here can test it.
- Grafana: one dashboard (`deploy/grafana/sift-search.json`) over the service's own Prometheus
  metrics: RED per endpoint, per-stage latency, degraded-response rate, and USE (CPU, RSS, GC)
  from the process/GC collectors.

## Alternatives

- Helm chart: more moving parts for one service with two variants; kustomize is built into
  kubectl.
- Pushing to a public registry (GHCR) to get a digest: works, but publishes an image on every CI
  run; a throwaway local registry gives the same by-digest path with nothing published.
- Testing the full model-backed service in kind: needs model downloads and > 2 GB images in CI;
  the full service is load-tested on Kaggle instead (M6 end-to-end experiment).

## Consequences

- The deployed demo proves the manifests, probes, security context and network policy, not
  search quality or latency; those numbers come only from the Kaggle runs.
- The production overlay (volumes, GPU node selector, replica count) is a documented gap.
