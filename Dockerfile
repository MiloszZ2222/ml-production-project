FROM python:3.13-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY example_house.json ./example_house.json

RUN pip install --no-cache-dir .

# Create a non-root application user
RUN useradd --create-home --uid 10001 appuser

# Run the application as non-root
USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
