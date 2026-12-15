FROM ghcr.io/astral-sh/uv:0.12.17 AS uv
FROM python:3.12.14-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project --link-mode=copy
COPY alembic.ini ./
COPY migrations migrations
COPY conf conf
COPY nimbus nimbus
USER 10001:10001
