# moz1-isaacsim-spirit

**Spirit AI のロボット「Moz1」を NVIDIA Isaac Sim 上で動かし、AI モデル「Spirit v1.8」と繋ぐための動作確認用リポジトリです。**

AWS EC2（`g6.4xlarge` / `g6e.4xlarge` など NVIDIA GPU 付き Ubuntu マシン）で、上から順番にコピペするだけで動作確認できるようにしてあります。

## 全体イメージ

1. **人形（Moz1 の 3D データ）**: [fiveages-sim/robot_usds](https://github.com/fiveages-sim/robot_usds) に含まれる `MOZ1.usda` を使用
2. **頭脳（AI モデル）**: [Spirit-AI-Tech/spirit-v1.8](https://github.com/Spirit-AI-Tech/spirit-v1.8) + [Spirit-AI-robotics/Spirit-v1.8-Moz1](https://huggingface.co/Spirit-AI-robotics/Spirit-v1.8-Moz1)（無料・Apache-2.0）
3. **つなぎ（このリポジトリ）**: Isaac Sim と Spirit v1.8 を別々の Python 環境で動かし、ローカル HTTP で連携

---

## 事前準備（EC2 側）

- OS: Ubuntu 22.04 / 24.04
- GPU: NVIDIA L4 / L40S 等（`nvidia-smi` が通ること）
- Docker + NVIDIA Container Toolkit が入っていること（`docker run --rm --gpus all ubuntu nvidia-smi` が通れば OK）
- Git LFS が入っていると安心です:
  ```bash
  sudo apt-get update && sudo apt-get install -y git-lfs
  ```

---

## Step 0: このリポジトリと Moz1・Spirit のコードを取得

```bash
git clone https://github.com/EngineerTSUYOSHI/moz1-isaacsim-spirit.git
cd moz1-isaacsim-spirit
bash scripts/00_setup_assets.sh
```

`✅ 準備完了！` と表示されれば OK です。

---

## Step 1: Isaac Sim で Moz1 だけ動かしてみる（まずは AI なし）

### 1-A. Docker で Isaac Sim を起動する
```bash
bash docker/run_isaac_docker.sh
```
※ 初回は NVIDIA Isaac Sim のイメージ（十数 GB）をダウンロードするため数分かかります。  
※ すでにホストに Isaac Sim が直接入っている場合は Docker を使わず、直接 `/path/to/isaac-sim/python.sh` で下のコマンドを実行して OK です。

### 1-B. コンテナ内で Moz1 の読み込み＆動作テスト（画面なし・最速確認）
コンテナの中（`/workspace`）に入ったら、以下を実行します：

```bash
/isaac-sim/python.sh scripts/01_launch_moz1_isaac.py \
  --headless \
  --steps 120 \
  --save-snapshot outputs/moz1_snapshot.png
```

成功すると：
- コンソールに **Moz1 の関節一覧** が表示されます
- `outputs/moz1_snapshot.png` に **Moz1 が立っている画像** が保存されます（手元に `scp` 等で落とせば見た目も確認できます）

### 1-C. ブラウザからリアルタイム画面を見たい場合（任意）
```bash
/isaac-sim/python.sh scripts/01_launch_moz1_isaac.py --livestream --steps 0
```
EC2 のセキュリティグループで WebRTC 用ポート（`8211`, `49100` 等）を自分の IP に許可するか、Amazon DCV / SSH ポートフォワーディングで接続して確認できます。

---

## Step 2: Spirit v1.8（AI の頭脳）単体の動作確認

**EC2 のホスト側（Docker の外）のターミナル**で実行します：

```bash
cd ~/moz1-isaacsim-spirit   # クローンした場所に合わせてください
bash scripts/01_setup_spirit_env.sh
```

完了したら、ダミー画像で AI がアクションを返せるかテストします：

```bash
source .venv-spirit/bin/activate
python scripts/02_test_spirit_v18.py
```

`✅ 推論成功！` と 20 次元のアクション配列が表示されれば、AI 本体の準備は完了です！

---

## Step 3: Isaac Sim（Moz1）と Spirit v1.8 を繋いでみる

ターミナルを **2 つ** 使います。

### ターミナル 1（ホスト側）：AI 推論サーバーを起動
```bash
cd ~/moz1-isaacsim-spirit
source .venv-spirit/bin/activate
python scripts/03_run_spirit_server.py --port 8000
```

### ターミナル 2（Isaac Sim コンテナ内）：Moz1 クライアントを実行
```bash
/isaac-sim/python.sh scripts/04_run_isaac_moz1_client.py \
  --headless \
  --server http://127.0.0.1:8000 \
  --task "pick up the cup on the table" \
  --cycles 5
```

`[Cycle 1/5] latency=...ms, actions.shape=...` のように表示されれば、**Isaac Sim の映像 → Spirit v1.8 で推論 → アクション受信** の疎通確認は完了です！

---

## 次のステップ（疎通確認ができたら）
- `scripts/04_run_isaac_moz1_client.py` に IK（逆運動学）を組み込み、AI が出力する 20 次元の手先・胴体目標（`eef_vec`）で Moz1 の両腕とグリッパーを実際に制御する
- `fiveages-sim/fiveages-env-usds` のキッチン／テーブル環境を読み込んで、コップ等の物体を置いてタスクを試す
