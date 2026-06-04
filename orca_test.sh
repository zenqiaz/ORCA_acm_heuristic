#!/usr/bin/env bash
# Probe ORCA in the zhang-orca pod: check libs, run a serial H2O single point.
set -uo pipefail
NS=ns-general
POD=zhang-orca
D=/data/orca/orca_6_1_1_linux_x86-64_shared_openmpi418_nodmrg

echo "=== missing shared libs (orca driver) ==="
kubectl exec "$POD" -n "$NS" -- bash -c "ldd $D/orca 2>&1 | grep -i 'not found' || echo none-missing"

echo "=== write H2O input into pod ==="
cat > /tmp/h2o.inp <<'INP'
! B3LYP def2-SVP
* xyz 0 1
O   0.000000   0.000000   0.000000
H   0.757000   0.586000   0.000000
H  -0.757000   0.586000   0.000000
*
INP
cat /tmp/h2o.inp | kubectl exec -i "$POD" -n "$NS" -- bash -c 'cat > /data/scratch/h2o.inp'

echo "=== run orca (serial) ==="
kubectl exec "$POD" -n "$NS" -- bash -c \
  "cd /data/scratch && export PATH=$D:\$PATH && $D/orca h2o.inp > h2o.out 2>&1; echo exit=\$?; echo '--- tail ---'; tail -15 h2o.out; echo '--- ENERGY ---'; grep 'FINAL SINGLE POINT ENERGY' h2o.out || echo NO_ENERGY"
