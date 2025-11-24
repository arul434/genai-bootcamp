## Parent image
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim


## Essential environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

## Work directory inside the docker container
WORKDIR /app

## Installing system dependancies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml .
COPY uv.lock .
RUN uv sync --frozen --no-dev

## Copying ur all contents from local to app
COPY . .

## Run setup.py

# Used PORTS
EXPOSE 8501

# Run the app using the pre-built virtual environment
CMD [".venv/bin/python3", "-m", "streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]