#!/usr/bin/env bash
# 预先准备物体识别用的模型权重（否则第一次点"识别物体"时才下载，要等很久）。
# 用法：bash server/scripts/predownload_models.sh [laptop|server]
#   SAM 3：权重 sam3.pt 在 Hugging Face 上需要同意许可，脚本只检查文件是否已放好（见 docs/setup/02-server-lab.md 第 3.5 步）。
#   Qwen3-VL（laptop：4B，约 9 GB；server：8B，约 17 GB）：在物体识别子环境 server/vision 里下载。
set -euo pipefail

SERVER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SERVER_DIR"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/recon3d}"
export UV_LINK_MODE=copy
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || { echo "未找到 uv，请先运行：bash server/scripts/install.sh" >&2; exit 1; }

PROFILE="${1:-laptop}"
case "$PROFILE" in
  laptop|server) ;;
  *) echo "档位只能是 laptop 或 server，收到：$PROFILE" >&2; exit 1 ;;
esac

read -r SAM3_CKPT VLM < <(uv run --no-sync python -c "from recon3d.config import PROFILES; p = PROFILES['$PROFILE']; print(p.objects_sam3_checkpoint, p.objects_vlm)")
echo "档位：$PROFILE    权重缓存目录：${HF_HOME:-$HOME/.cache/huggingface}"
if [ -f "$SAM3_CKPT" ]; then
  echo "SAM 3 权重已就绪：$SAM3_CKPT"
else
  echo "提示：SAM 3 权重不存在：$SAM3_CKPT"
  echo "      请到 https://huggingface.co/facebook/sam3 同意许可后下载 sam3.pt，放到上述路径（或设 RECON3D_SAM3_CKPT）。"
fi
echo "下载 $VLM …"
(cd vision && UV_PROJECT_ENVIRONMENT= uv run --no-sync python - "$VLM" <<'PY'
import sys

from huggingface_hub import snapshot_download

path = snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges*", "vocab*", "*.py"])
print(f"  -> {path}", flush=True)
PY
)
if [ -f "$SAM3_CKPT" ]; then
  echo "[成功] 模型权重已就绪。"
else
  echo "[部分完成] Qwen3-VL 已就绪，SAM 3 权重还需手动放置。"
fi
