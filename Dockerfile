# CPU-only image for the synthetic demo. It runs on synthetic data that the image generates;
# no MIMIC data is copied in or read. Build and run from the checkout root:
#
#   docker build -t icu-demo .
#   docker run --rm -v "$PWD/results:/app/results" icu-demo
#
# The report lands on the host in results/demo_run (see docs/guides/demo.md).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU torch from the PyTorch index first, then the pinned demo dependencies (torch is already met).
COPY requirements-demo.txt ./
RUN pip install --timeout 300 --retries 10 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch==2.15.0+cpu \
 && pip install --timeout 300 --retries 10 -r requirements-demo.txt

COPY . .

# Generate the synthetic tree, then run the demo profile. Results go to /app/results, which is
# the mounted directory.
CMD ["sh", "-c", "python tools/make_synthetic_mimic.py --out data/demo && python -m pipeline run --profile demo --run-dir results/demo_run"]
