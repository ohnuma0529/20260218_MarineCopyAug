#!/bin/bash
# ======================================
# 2段階合成データ拡張 環境構築スクリプト
# ======================================
# 使い方: bash setup.sh
# ======================================

set -e

VENV_DIR=".venv"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== 2段階合成データ拡張 環境構築 ==="
echo ""

# --- 1. Python仮想環境の作成 ---
if [ -d "$VENV_DIR" ]; then
    echo "[INFO] 既存の仮想環境を検出: $VENV_DIR"
    echo "[INFO] 再作成する場合は $VENV_DIR を削除してから再実行してください"
else
    echo "[1/3] Python仮想環境を作成中..."
    python3 -m venv "$VENV_DIR"
    echo "      完了: $VENV_DIR"
fi

# --- 2. venv のアクティベート ---
source "$VENV_DIR/bin/activate"
echo "[INFO] 仮想環境をアクティベートしました"

# --- 3. pip のアップグレード ---
echo "[2/3] pip をアップグレード中..."
pip install --upgrade pip -q

# --- 4. PyTorch のインストール ---
echo "[3/3] PyTorch と依存パッケージをインストール中..."

# CUDA の利用可能性を確認
if command -v nvidia-smi &> /dev/null && nvidia-smi &> /dev/null; then
    echo "      CUDA が検出されました。GPU版 PyTorch をインストールします。"
    # CUDA 12.1 対応版（環境に合わせて変更してください）
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 -q
else
    echo "      CUDA が見つかりません。CPU版 PyTorch をインストールします。"
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu -q
fi

# --- 5. その他の依存パッケージ ---
pip install -r "$SCRIPT_DIR/requirements.txt" -q

echo ""
echo "=== 環境構築完了 ==="
echo ""
echo "使い方:"
echo "  source $VENV_DIR/bin/activate"
echo "  python generate.py --config config.yaml"
echo ""
