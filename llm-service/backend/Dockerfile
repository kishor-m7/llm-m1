FROM python:3.13-slim

WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv

# Install dependencies from the locked project configuration
COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-dev --no-install-project

# Make the virtual environment available
ENV PATH="/app/.venv/bin:$PATH"

# Copy application code, data and prebuilt vector database
COPY . .

EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
