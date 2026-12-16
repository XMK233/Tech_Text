#!/usr/bin/env bash
# 一键启动 / 重启「PPT 正文+备注 → ChatTTS 按需语音」HTTP 服务（默认 8866）。
#
# 用法：
#   ./run.sh                        # 一键重启：先停掉旧的 8866 实例，再启动
#   ./run.sh --no-kill              # 不清端口，直接前台启动
#   PORT=9000 ./run.sh              # 换端口
#   PPTX=/path/to/other.pptx ./run.sh
#   CACHE_MAX_MB=800 ./run.sh       # 语音缓存上限(MB)
#   ./run.sh --device cpu           # 其余参数透传给 app.py
#
# 访问：
#   本机：  http://localhost:8866/
#   远程直连：http://<本机IP>:8866/     (本机 IP 见启动日志)
#   或 SSH 隧道：ssh -L 8866:127.0.0.1:8866 <用户>@<本机IP>  然后开 http://localhost:8866/
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"

# 优先用装了 ChatTTS 的 conda 环境；也可用 PY=/path/to/python 覆盖
PY="${PY:-/home/xiuminke/miniconda3/bin/python}"
[ -x "$PY" ] || PY="python"

# 未显式指定 PPTX 时由 app.py 决定：上次页面所选的 pptx，其次内置默认
PPTX="${PPTX:-}"
PORT="${PORT:-8866}"
CACHE_MAX_MB="${CACHE_MAX_MB:-500}"

# 本地权重，不走 HuggingFace 下载；保险起见仍设国内镜像
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# 是否先停掉占用本端口的旧实例（默认是；用 --no-kill 关闭）
DO_KILL=1
ARGS=()
for a in "$@"; do
  if [ "$a" = "--no-kill" ]; then DO_KILL=0; else ARGS+=("$a"); fi
done

if [ "$DO_KILL" = "1" ]; then
  OLD="$(pgrep -f "app.py .*--port ${PORT}" || true)"
  if [ -n "$OLD" ]; then
    echo "[run] 停止旧的 8866 实例: $OLD"
    kill $OLD 2>/dev/null || true
    sleep 2
    kill -9 $OLD 2>/dev/null || true
  fi
fi

echo "[run] 启动服务 端口=${PORT} 缓存上限=${CACHE_MAX_MB}MB"
echo "[run] python = $PY"
PPTX_ARG=()
if [ -n "$PPTX" ]; then
  PPTX_ARG=(--pptx "$PPTX")
  echo "[run] PPTX = $PPTX"
fi
exec "$PY" "$HERE/app.py" --port "$PORT" --cache-max-mb "$CACHE_MAX_MB" "${PPTX_ARG[@]}" "${ARGS[@]}"
