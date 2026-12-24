#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Step 0: Moz1 の 3D モデル (USD) と Spirit v1.8 のコードを取得するスクリプト
# ==============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL_DIR="${REPO_ROOT}/external"
mkdir -p "${EXTERNAL_DIR}"

echo "[1/2] fiveages-sim/robot_usds (Moz1 USD) を取得中..."
if [ ! -d "${EXTERNAL_DIR}/robot_usds" ]; then
    # Git LFS があれば有効化（USD/メッシュが大きい場合に必要）
    if command -v git-lfs >/dev/null 2>&1; then
        git lfs install
    else
        echo "  ※ git-lfs が見つかりません。もし USD が空の場合は 'sudo apt-get install -y git-lfs' 後に再実行してください。"
    fi
    git clone --depth 1 https://github.com/fiveages-sim/robot_usds.git "${EXTERNAL_DIR}/robot_usds"
else
    echo "  すでに取得済みです: ${EXTERNAL_DIR}/robot_usds"
fi

echo "[2/2] Spirit-AI-Tech/spirit-v1.8 を取得中..."
if [ ! -d "${EXTERNAL_DIR}/spirit-v1.8" ]; then
    git clone --depth 1 https://github.com/Spirit-AI-Tech/spirit-v1.8.git "${EXTERNAL_DIR}/spirit-v1.8"
else
    echo "  すでに取得済みです: ${EXTERNAL_DIR}/spirit-v1.8"
fi

MOZ1_USDA="${EXTERNAL_DIR}/robot_usds/humanoid/Spirit AI/MOZ1/MOZ1.usda"
if [ -f "${MOZ1_USDA}" ]; then
    echo ""
    echo "✅ 準備完了！"
    echo "   Moz1 USD : ${MOZ1_USDA}"
    echo "   Spirit   : ${EXTERNAL_DIR}/spirit-v1.8"
else
    echo "⚠️  MOZ1.usda が見つかりませんでした。リポジトリ構成を確認してください。"
    exit 1
fi
