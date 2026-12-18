# StudyFlow - Hugging Face Spaces (Docker SDK)
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

# 安裝系統相依：中文字型（PDF 匯出與顯示）、OpenCV/ONNX（RapidOCR）所需函式庫
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-noto-cjk \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 建立非 root 使用者（Hugging Face Spaces 建議 uid 1000）
RUN useradd -m -u 1000 user
WORKDIR /app

# 先安裝 Python 套件以善用 Docker layer cache
COPY --chown=user:user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# 複製應用程式原始碼（敏感檔與本機資料由 .dockerignore 排除）
COPY --chown=user:user app.py /app/app.py
COPY --chown=user:user src /app/src

# 建立執行期資料目錄並確保權限歸屬 user
RUN mkdir -p /app/data && chown -R user:user /app

USER user

EXPOSE 7860

# 使用既有的 create_fastapi_app() 工廠函式啟動 FastAPI + Gradio + 內嵌 Web Push Worker
CMD ["uvicorn", "app:create_fastapi_app", "--factory", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips=*"]
