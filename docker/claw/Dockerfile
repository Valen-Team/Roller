# The prepare scripts supply a small, per-benchmark build context. No tasks,
# credentials, hidden rubrics, agent answers or task-specific graders go here.
ARG OPENCLAW_IMAGE=ghcr.io/openclaw/openclaw:2026.11.10
FROM ${OPENCLAW_IMAGE} AS clawprobench
USER root
ENV VIRTUAL_ENV=/opt/roller/venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}" PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/bin/python3 -m venv "$VIRTUAL_ENV" \
    && "$VIRTUAL_ENV/bin/pip" install --no-cache-dir 'PyYAML>=6,<7' \
    && printf '%s\n' 'export PATH="/opt/roller/venv/bin:$PATH"' > /etc/profile.d/roller-python.sh \
    && /bin/bash -lc 'python3 -c "import sys, yaml; assert sys.version_info >= (3, 11)"'

FROM clawprobench AS clawbench
RUN apt-get update && apt-get install -y --no-install-recommends chromium fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir fastapi uvicorn websocket-client websockets fpdf2
COPY clawbench/ /opt/roller/clawbench/

FROM clawprobench AS claw-eval
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/roller/browsers
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg poppler-utils fonts-noto-cjk \
    && python3 -m pip install --no-cache-dir 'pydantic>=2' 'openai>=1' 'httpx>=0.27' \
        fastapi uvicorn pypdf trafilatura requests Pillow pdf2image opencv-python-headless \
        playwright 'mcp>=1.20,<2' \
    && python3 -m playwright install --with-deps chromium --only-shell \
    && rm -rf /var/lib/apt/lists/*
COPY claw-eval/ /opt/roller/claw-eval/
