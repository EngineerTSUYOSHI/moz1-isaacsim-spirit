#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Spirit v1.8 用の Python 環境 (.venv-spirit) を作り、モデル重みをダウンロードする
# ==============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPIRIT_DIR="${REPO_ROOT}/external/spirit-v1.8"
VENV_DIR="${REPO_ROOT}/.venv-spirit"
CKPT_DIR="${REPO_ROOT}/checkpoints/Spirit-v1.8-Moz1"

if [ ! -d "${SPIRIT_DIR}" ]; then
    echo "先に bash scripts/00_setup_assets.sh を実行してください。"
    exit 1
fi

echo "[1/4] Python 仮想環境を作成: ${VENV_DIR}"
if [ ! -d "${VENV_DIR}" ]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv "${VENV_DIR}" --seed
    else
        python3 -m venv "${VENV_DIR}"
    fi
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip

echo "[2/4] PyTorch (CUDA) と Spirit v1.8 の依存パッケージをインストール中..."
# Spirit v1.8 要件: torch>=2.8,<2.9 torchvision>=0.23,<0.24
python -m pip install "torch>=2.8,<2.9" "torchvision>=0.23,<0.24"
python -m pip install -e "${SPIRIT_DIR}"
python -m pip install "huggingface_hub>=0.25"

echo "[3/4] FlashAttention 2 (任意・高速化) のインストールを試行中..."
python -m pip install packaging setuptools wheel ninja
if ! python -m pip install flash-attn==2.8.3 --no-build-isolation; then
    echo "  ※ flash-attn のビルドに失敗しましたが、標準のアテンションでも動作します。"
fi

echo "[4/4] Hugging Face から Spirit-v1.8-Moz1 (約10GB) をダウンロード中..."
mkdir -p "${CKPT_DIR}"
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Spirit-AI-robotics/Spirit-v1.8-Moz1",
    local_dir="${CKPT_DIR}",
)
print("✅ モデルダウンロード完了: ${CKPT_DIR}")
PY

echo ""
echo "✅ Spirit v1.8 環境のセットアップが完了しました！"
echo "次のコマンドで単体テストできます:"
echo "  source .venv-spirit/bin/activate && python scripts/02_test_spirit_v18.py"
