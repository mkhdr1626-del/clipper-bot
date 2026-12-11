FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    WORK_DIR=/tmp/jobs \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        fonts-dejavu-core \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY clipper.py bot.py app.py ./

# The two music beds are CC0 freesound previews; fetched at build time so the
# repo stays text-only. If the CDN is ever down the build still succeeds with a
# generated tone, which is ugly but keeps the bot working.
RUN mkdir -p /app/music \
    && (curl -fsSL --retry 3 -m 120 -o /app/music/611305_2282212-hq.mp3 \
        https://cdn.freesound.org/previews/611/611305_2282212-hq.mp3 || true) \
    && (curl -fsSL --retry 3 -m 120 -o /app/music/594223_2282212-hq.mp3 \
        https://cdn.freesound.org/previews/594/594223_2282212-hq.mp3 || true) \
    && if [ ! -s /app/music/611305_2282212-hq.mp3 ]; then \
         ffmpeg -f lavfi -i "sine=frequency=110:duration=40" -c:a libmp3lame -b:a 128k \
           /app/music/fallback.mp3; \
       fi

# Render's free plan only offers web services, so bot.py serves /healthz on
# $PORT while it listens on Telegram. app.py (the upload page) stays in the
# image as a fallback: swap the CMD to gunicorn if we ever need it.
EXPOSE 10000
CMD ["python3", "bot.py"]
