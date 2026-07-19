FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY constraints.txt requirements.txt ./
RUN python -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.9.1+cpu" \
    && python -m pip install -c constraints.txt -r requirements.txt

# Application changes do not invalidate the large dependency layer above.
COPY pyproject.toml README.md ./
COPY app ./app
COPY alembic.ini ./
COPY alembic ./alembic
COPY ui ./ui

# Install only the local packages; runtime dependencies are already cached above.
# This keeps `app` and `ui` importable when Streamlit executes a file by path.
RUN python -m pip install --no-deps .

COPY scripts ./scripts
COPY eval_data ./eval_data
COPY docs ./docs

EXPOSE 8000 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
