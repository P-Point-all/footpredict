# Dockerfile.app
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-dev --no-install-project || uv pip install --system -r pyproject.toml

# Copy strictly what the APP needs
COPY app.py ./
COPY src/__init__.py src/utils.py ./src/

EXPOSE 8501

# Run Streamlit server (replace app.py with src/app.py if app.py is inside src/)
CMD ["uv", "run", "--no-sync", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]