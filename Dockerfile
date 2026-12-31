FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY configs ./configs
COPY sql ./sql
COPY knowledge_base ./knowledge_base
COPY src ./src
COPY tests ./tests

RUN pip install --no-cache-dir -e ".[dev]"

CMD ["python", "-m", "risklab.cli", "run-all", "--config", "configs/pipeline.yaml"]
