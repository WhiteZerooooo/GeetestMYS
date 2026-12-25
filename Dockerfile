FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# nodejs: PyExecJS 执行 main.js 生成九宫格 w 参数所需
RUN apt-get update \
 && apt-get install -y --no-install-recommends nodejs ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# 用 python -m 调用，避免 pip/playwright 脚本不在 PATH 导致的 exit 127
# --with-deps 会把 Chromium 运行所需的系统库一并装上
RUN python -m pip install -r requirements.txt \
 && python -m playwright install --with-deps chromium \
 && rm -rf /var/lib/apt/lists/*

COPY . .

ENV PORT=8001
EXPOSE 8001

CMD ["python", "server.py"]
