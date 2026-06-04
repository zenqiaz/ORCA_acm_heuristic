#!/usr/bin/env bash
# Stage ORCA from the droplet into the zhang-orca pod's hostPath (/data/orca).
# Streams droplet -> qcl -> pod (server-to-server). Excludes *_mpi* (serial only).
set -euo pipefail
DROPLET=root@188.166.232.163
KEY="$HOME/.ssh/droplet1_tmp"
SRC=/root/ORCA
DIR=orca_6_1_1_linux_x86-64_shared_openmpi418_nodmrg
NS=ns-general
POD=zhang-orca

[ -f "$KEY" ] || { echo "ERROR: $KEY not found (upload droplet key first)"; exit 1; }

echo "streaming ORCA (excluding *_mpi*) droplet -> pod ..."
ssh -i "$KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 "$DROPLET" \
    "tar -C $SRC -cf - --exclude='*_mpi*' $DIR" \
  | kubectl exec -i "$POD" -n "$NS" -- tar -C /data/orca -xf -

echo "=== verify ==="
kubectl exec "$POD" -n "$NS" -- sh -c \
  "ls -l /data/orca/$DIR/orca && echo --- && du -sh /data/orca/$DIR"
echo "STAGED"
