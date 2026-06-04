#!/usr/bin/env bash
# Manage the on-demand qwen2.5-3b Ollama pod on the lab GPU node (v00).
# Non-persistent by design: `down` frees the V100 for other lab members; `up`
# re-imports the model from the GGUF cached on qcl (no internet download needed).
#
#   ollama_ctl.sh up      # create pod on GPU + load qwen2.5-3b
#   ollama_ctl.sh down    # delete pod, free the GPU
#   ollama_ctl.sh status  # show pod + ollama ps
#
# After `up`, open the tunnel from Windows:
#   ssh -i C:/Users/zrqrc/.ssh/qclab_zhang -L 11434:127.0.0.1:18434 \
#       zhang@130.54.50.100 "kubectl port-forward pod/zhang-ollama -n ns-general 18434:11434"
set -euo pipefail
NS=ns-general
POD=zhang-ollama
GGUF="$HOME/qwen2.5-3b-q4km.gguf"

up() {
  if kubectl get pod "$POD" -n "$NS" >/dev/null 2>&1; then
    echo "pod already exists:"; kubectl get pod "$POD" -n "$NS"; return 0
  fi
  [ -f "$GGUF" ] || { echo "ERROR: GGUF not found at $GGUF"; exit 1; }
  cat <<'YAML' | kubectl apply -f -
apiVersion: v1
kind: Pod
metadata:
  name: zhang-ollama
  namespace: ns-general
  labels: { app: zhang-ollama }
spec:
  restartPolicy: Never
  containers:
  - name: ollama
    image: ollama/ollama:latest
    env:
    - { name: OLLAMA_HOST, value: "0.0.0.0:11434" }
    - { name: OLLAMA_KEEP_ALIVE, value: "24h" }
    ports: [ { containerPort: 11434 } ]
    resources:
      requests: { cpu: "2", memory: "4Gi", nvidia.com/gpu: "1" }
      limits:   { cpu: "8", memory: "16Gi", nvidia.com/gpu: "1" }
    volumeMounts:
    - { name: models, mountPath: /root/.ollama }
  volumes:
  - name: models
    emptyDir: { sizeLimit: 30Gi }
YAML
  echo "waiting for pod ready..."
  kubectl wait --for=condition=ready pod/"$POD" -n "$NS" --timeout=180s
  echo "streaming model into pod..."
  cat "$GGUF" | kubectl exec -i "$POD" -n "$NS" -- sh -c 'cat > /root/m.gguf'
  kubectl exec "$POD" -n "$NS" -- sh -c \
    'printf "FROM /root/m.gguf\n" > /root/Modelfile && ollama create qwen2.5-3b -f /root/Modelfile' >/dev/null
  kubectl exec "$POD" -n "$NS" -- ollama list
  echo "UP. Open the SSH tunnel from Windows to use it."
}

down() {
  kubectl delete pod "$POD" -n "$NS" --ignore-not-found
  echo "DOWN. GPU freed."
}

case "${1:-status}" in
  up)     up ;;
  down)   down ;;
  status) kubectl get pod "$POD" -n "$NS" -o wide 2>&1 || true
          kubectl exec "$POD" -n "$NS" -- ollama ps 2>/dev/null || true ;;
  *) echo "usage: $0 up|down|status"; exit 1 ;;
esac
