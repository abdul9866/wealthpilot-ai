FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ ./configs/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY benchmarks/ ./benchmarks/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md ./

RUN pip install --no-cache-dir --no-build-isolation --no-deps -e .

CMD ["python", "scripts/run_all.py", "--config", "configs/default_simulation.yaml"]
