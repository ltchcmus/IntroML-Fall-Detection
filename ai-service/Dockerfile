FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir \
            --index-url https://download.pytorch.org/whl/cpu \
            --extra-index-url https://pypi.org/simple \
            "torch==2.3.0+cpu" "torchvision==0.18.0+cpu" \
        && pip install --no-cache-dir -r requirements.txt \
        && pip uninstall -y opencv-python \
        && pip install --no-cache-dir --no-deps --force-reinstall \
            "opencv-python-headless>=4.10.0"

COPY src ./src
RUN mkdir -p models

ENV PYTHONPATH=/app/src

EXPOSE 8000

CMD ["uvicorn", "fall_detection_ai.main:app", "--host", "0.0.0.0", "--port", "8000"]
