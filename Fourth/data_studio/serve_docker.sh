#!/usr/bin/env bash
# Run on the eight-GPU host. Reuses the existing container and never restarts it.
set -euo pipefail
container="${STUDIO_CONTAINER:-Subtitle_yb}"
port="${STUDIO_PORT:-8877}"
workers="${STUDIO_WORKERS:-32}"
fourth="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
case "${1:-first}" in
  first|first_export|final|auto) source_args=(--source "${1:-first}") ;;
  /*.jsonl) source_args=(--jsonl "$1") ;;
  *) echo "用法：bash data_studio/serve_docker.sh first|first_export|final|/绝对路径/timestamped.jsonl" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
if ! [[ $port =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
  echo "STUDIO_PORT 无效" >&2
  exit 2
fi

network=$(docker inspect -f '{{.HostConfig.NetworkMode}}' "$container")
bind=127.0.0.1
forward=127.0.0.1
if [[ $network != host ]]; then
  forward=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{if .IPAddress}}{{println .IPAddress}}{{end}}{{end}}' "$container")
  forward=${forward%%$'\n'*}
  if [[ -z $forward ]]; then
    echo "未找到可供宿主机转发的容器 IPv4 地址。请在宿主机直接运行 data_studio/run.py。" >&2
    exit 1
  fi
  bind=0.0.0.0
fi
docker exec "$container" test -f "$fourth/data_studio/run.py" || {
  echo "容器中无法读取 $fourth/data_studio/run.py，请检查挂载或在宿主机运行。" >&2
  exit 1
}
ver=$(docker exec "$container" python3 -c 'import sys; assert sys.version_info >= (3,10), "需要 Python 3.10+"; print("%s.%s"%sys.version_info[:2])')
libs="$fourth/datasets/1224/data_studio_cache/py-$ver"
options=(-w "$fourth" -e "STUDIO_LIBS=$libs" -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1)
# Preserve any site-specific PYTHONPATH. Install missing dependencies locally, never into the training environment.
docker exec -i "${options[@]}" "$container" python3 - <<'PY'
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys

target = os.environ["STUDIO_LIBS"]
sys.path.insert(0, target)
requirements = Path("data_studio/requirements.txt").read_text().splitlines()
missing = [r for r in requirements if r and not r.startswith("#") and not find_spec(r.split(">")[0])]
if missing:
    print("仅在网页专用目录补齐依赖", missing, target, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--target", target, *missing], check=True)
PY
tty=()
if [[ -t 0 && -t 1 ]]; then tty=(-it); fi
echo "[连接] 在本地电脑另开终端，将末尾的服务器地址换成日常 SSH 地址"
echo "ssh -N -L $port:$forward:$port root@八卡服务器IP"
exec docker exec "${tty[@]}" "${options[@]}" -e STUDIO_TUNNEL=1 "$container" sh -c '
  export PYTHONPATH="$STUDIO_LIBS${PYTHONPATH:+:$PYTHONPATH}"
  exec python3 -u data_studio/run.py "$@"
' studio "${source_args[@]}" --host "$bind" --port "$port" --workers "$workers" "$@"
