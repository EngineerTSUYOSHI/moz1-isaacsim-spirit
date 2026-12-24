#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# AWS EC2 (g6.4xlarge / g6e.4xlarge 等) で NVIDIA Isaac Sim コンテナを起動する
# ==============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_IMAGE="${ISAAC_IMAGE:-nvcr.io/nvidia/isaac-sim:5.1.0}"

mkdir -p \
    "${HOME}/docker/isaac-sim/cache/kit" \
    "${HOME}/docker/isaac-sim/cache/ov" \
    "${HOME}/docker/isaac-sim/cache/pip" \
    "${HOME}/docker/isaac-sim/cache/glcache" \
    "${HOME}/docker/isaac-sim/cache/computecache" \
    "${HOME}/docker/isaac-sim/logs" \
    "${HOME}/docker/isaac-sim/data" \
    "${HOME}/docker/isaac-sim/documents"

echo "🚀 Isaac Sim コンテナを起動します: ${ISAAC_IMAGE}"
echo "   リポジトリはコンテナ内の /workspace にマウントされます。"
echo ""

docker run --name isaac-sim-moz1 --entrypoint bash -it --rm --gpus all \
    -e "ACCEPT_EULA=Y" \
    -e "PRIVACY_CONSENT=Y" \
    --network=host \
    -v "${HOME}/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw" \
    -v "${HOME}/docker/isaac-sim/cache/ov:/root/.cache/ov:rw" \
    -v "${HOME}/docker/isaac-sim/cache/pip:/root/.cache/pip:rw" \
    -v "${HOME}/docker/isaac-sim/cache/glcache:/root/.cache/nvidia/GLCache:rw" \
    -v "${HOME}/docker/isaac-sim/cache/computecache:/root/.nv/ComputeCache:rw" \
    -v "${HOME}/docker/isaac-sim/logs:/root/.nvidia-omniverse/logs:rw" \
    -v "${HOME}/docker/isaac-sim/data:/root/.local/share/ov/data:rw" \
    -v "${HOME}/docker/isaac-sim/documents:/root/Documents:rw" \
    -v "${REPO_ROOT}:/workspace:rw" \
    -w /workspace \
    "${ISAAC_IMAGE}"
