#!/usr/bin/env bash
# kind smoke test of the demo overlay, run in CI after the image build.
# The image goes through a local registry so the Deployment references it by digest, exactly
# as a production overlay would. Checks: rollout, /search through the Service from an allowed
# client pod, and that the default-deny NetworkPolicy blocks an unlabelled pod.
set -euo pipefail

IMAGE=${1:?usage: smoke.sh <local image tag>}
KIND=${KIND:-kind}
REG_NAME=kind-registry
REG_PORT=5001
REGISTRY_IMAGE=registry:3@sha256:29172d09b5bc18e830ee72cb587f969766f6305b479daacab52575e1bbc27469
CURL_IMAGE=curlimages/curl:8.23.0@sha256:3fb7e13e5d179a845c97d78204f3f1064d1907037f26a3ebf91710571151fd93
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

docker run -d --restart=always -p "127.0.0.1:${REG_PORT}:5000" --name "$REG_NAME" "$REGISTRY_IMAGE"
cat > "$WORK/kind.yaml" <<YAML
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
containerdConfigPatches:
  - |-
    [plugins."io.containerd.grpc.v1.cri".registry]
      config_path = "/etc/containerd/certs.d"
YAML
"$KIND" create cluster --name sift --config "$WORK/kind.yaml" --wait 120s
for node in $("$KIND" get nodes --name sift); do
  docker exec "$node" mkdir -p "/etc/containerd/certs.d/localhost:${REG_PORT}"
  printf '[host."http://%s:5000"]\n' "$REG_NAME" |
    docker exec -i "$node" cp /dev/stdin "/etc/containerd/certs.d/localhost:${REG_PORT}/hosts.toml"
done
docker network connect kind "$REG_NAME"

docker tag "$IMAGE" "localhost:${REG_PORT}/sift:smoke"
docker push "localhost:${REG_PORT}/sift:smoke"
DIGEST=$(docker inspect --format '{{index .RepoDigests 0}}' "localhost:${REG_PORT}/sift:smoke" | cut -d@ -f2)
echo "deploying localhost:${REG_PORT}/sift@${DIGEST}"

mkdir -p "$WORK/overlay"
cp -r deploy "$WORK/deploy"
cat > "$WORK/overlay/kustomization.yaml" <<YAML
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources:
  - ../deploy/k8s/overlays/demo
images:
  - name: unpinned.invalid/sift
    newName: localhost:${REG_PORT}/sift
    digest: ${DIGEST}
YAML
kubectl apply -k "$WORK/overlay"
kubectl -n sift rollout status deploy/sift-search --timeout=180s
kubectl -n sift get pods -o wide

client() {  # client <namespace> <name> <labels-json> <url> -> prints curl's exit code, or "none"
  local ns=$1 name=$2 labels=$3 url=$4
  kubectl -n "$ns" run "$name" --image="$CURL_IMAGE" --restart=Never --overrides="$(cat <<JSON
{"metadata": {"labels": $labels},
 "spec": {"securityContext": {"runAsNonRoot": true, "runAsUser": 100,
                              "seccompProfile": {"type": "RuntimeDefault"}},
          "containers": [{"name": "$name", "image": "$CURL_IMAGE",
            "command": ["curl", "-sS", "--fail", "--connect-timeout", "5", "$url"],
            "securityContext": {"allowPrivilegeEscalation": false,
                                "capabilities": {"drop": ["ALL"]}}}]}}
JSON
)" >/dev/null
  kubectl -n "$ns" wait --for=jsonpath='{.status.phase}'=Succeeded "pod/$name" --timeout=60s >/dev/null 2>&1 ||
    kubectl -n "$ns" wait --for=jsonpath='{.status.phase}'=Failed "pod/$name" --timeout=5s >/dev/null 2>&1 || true
  kubectl -n "$ns" logs "$name" >&2 || true
  local code
  code=$(kubectl -n "$ns" get pod "$name" \
    -o jsonpath='{.status.containerStatuses[0].state.terminated.exitCode}')
  echo "${code:-none}"
}

QUERY="search?q=red%20running%20shoes&k=3"
echo "--- allowed client (labelled, in the service namespace)"
code=$(client sift allowed '{"sift.io/client": "true"}' "http://sift-search/$QUERY")
if [ "$code" != 0 ]; then
  echo "allowed client failed: curl exit $code" >&2
  exit 1
fi
kubectl -n sift logs allowed | grep -q '"results"'
# The blocked probe runs in a namespace without policies, so only the search pods' ingress policy
# can stop it (in `sift` itself default-deny egress would block it first and prove nothing).
# It targets the Service's ClusterIP, so there is no name lookup, and curl has only a connect
# timeout (no --max-time; the pod wait bounds a hung response): curl 28 can only be the TCP
# connect timing out. A pod that never started or an HTTP error (22) does not show that the
# policy blocked anything.
echo "--- unlabelled client from another namespace (must time out at the ingress policy)"
kubectl create namespace sift-probe >/dev/null
ip=$(kubectl -n sift get svc sift-search -o jsonpath='{.spec.clusterIP}')
code=$(client sift-probe blocked '{}' "http://$ip/$QUERY")
if [ "$code" != 28 ]; then
  echo "expected the unlabelled client to time out (curl 28), got: $code" >&2
  exit 1
fi
# Positive control from the same source and destination: label the probe namespace (the
# ingress rule admits namespaces labelled sift.io/client) and the same request must now succeed,
# so the timeout above was the policy and not a route that fails from that namespace.
echo "--- same probe after labelling its namespace (must succeed)"
kubectl label namespace sift-probe sift.io/client=true >/dev/null
code=$(client sift-probe admitted '{}' "http://$ip/$QUERY")
if [ "$code" != 0 ]; then
  echo "probe namespace still cannot reach the service once admitted: curl exit $code" >&2
  exit 1
fi
echo "kind smoke passed"
