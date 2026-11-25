FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TTS_ENGINE=edge \
    EDGE_TTS_VOICE=zh-CN-XiaoxiaoNeural

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        fonts-noto-cjk \
        fontconfig \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt edge-tts

COPY config.py main.py web_server.py ./
COPY pipeline ./pipeline
COPY tools ./tools
COPY prompts ./prompts
COPY web ./web
COPY luts ./luts
COPY music ./music

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/output \
    && chown -R appuser:appuser /app/output

USER appuser

EXPOSE 8765
VOLUME ["/app/output"]

CMD ["python", "web_server.py", "--host", "0.0.0.0", "--port", "8765"]
