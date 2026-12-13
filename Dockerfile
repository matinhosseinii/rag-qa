FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

FROM base AS dependencies
ARG INSTALL_OCR=false
RUN python -m venv /opt/venv
COPY pyproject.toml ./
# Read the runtime dependency constraints directly from the project metadata.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c 'import os, tomllib; p=tomllib.load(open("pyproject.toml", "rb"))["project"]; print(*(p["dependencies"] + (p["optional-dependencies"]["ocr"] if os.environ["INSTALL_OCR"] == "true" else [])), sep="\n")' > /tmp/requirements.txt \
    && python -m pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

FROM base AS wheel
RUN python -m venv /opt/build-venv
COPY pyproject.toml ./
# Keep build requirements out of the runtime environment.
RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/build-venv/bin/python -c 'import tomllib; print(*tomllib.load(open("pyproject.toml", "rb"))["build-system"]["requires"], sep="\n")' > /tmp/build-requirements.txt \
    && /opt/build-venv/bin/python -m pip install -r /tmp/build-requirements.txt
COPY README.md ./
COPY src ./src
RUN /opt/build-venv/bin/python -m pip wheel --no-deps --no-build-isolation --no-index --wheel-dir /wheels .

FROM dependencies AS runtime
COPY --from=wheel /wheels/ /tmp/wheels/
RUN python -m pip install --no-deps --no-index /tmp/wheels/*.whl \
    && rm -r /tmp/wheels
COPY alembic.ini ./
COPY migrations ./migrations

RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

CMD ["rag-api"]

