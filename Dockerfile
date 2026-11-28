FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
RUN apt-get update && apt-get install -y --no-install-recommends git fonts-liberation \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY data_pipeline data_pipeline
COPY theory theory
COPY models models
COPY experiments experiments
COPY figures figures
COPY tests tests
COPY conftest.py ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu ".[test]"
# full pipeline: download real data -> Gate 0 -> 5-seed benchmark -> summary -> figures
CMD ["sh", "-c", "pytest -q && python -m data_pipeline.download_ngsim && python -m data_pipeline.alignment && python -m experiments.gate0 && python -m experiments.run_benchmark && python -m experiments.summarize && python -m figures.make_all"]
