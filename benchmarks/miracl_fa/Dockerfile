FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/app
WORKDIR /app
# Benchmark-only image. No production wheel, migrations, configuration or secrets.
RUN pip install --no-cache-dir \
    qdrant-client==1.12.1 numpy==2.5.5 httpx==0.29.0 \
    pydantic==2.14.4 pydantic-settings==2.16.4 sqlalchemy==2.1.10
COPY src/rag/__init__.py src/rag/config.py src/rag/embedding.py src/rag/lexical.py /app/src/rag/
COPY benchmarks/__init__.py /app/benchmarks/__init__.py
COPY benchmarks/miracl_fa/ /app/benchmarks/miracl_fa/
RUN useradd --uid 10001 --create-home benchmark
USER 10001:10001
ENTRYPOINT ["python"]
CMD ["-m", "benchmarks.miracl_fa.index", "status"]
