# One image for every machine: it uses an NVIDIA GPU when the container is
# started with "--gpus all" and the CPU otherwise. The package versions are the
# ones that produced the published results.
FROM python:3.14-slim

WORKDIR /workspace

RUN python -m pip install --no-cache-dir numpy==2.6.0 scipy==1.18.1 scikit-learn==1.10.0 matplotlib==3.11.2 Pillow==13.0.0 joblib==1.6.0 pytest \
    && if [ "$(uname -m)" = "x86_64" ]; then \
         python -m pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2; \
       else \
         python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch==2.16.0+cpu torchvision==0.29.2+cpu; \
       fi

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
RUN python -m pip install --no-cache-dir --no-deps -e .

ENV PYTHONUNBUFFERED=1
VOLUME ["/workspace/data", "/workspace/weights", "/workspace/experiments"]
ENTRYPOINT ["python", "-W", "ignore", "scripts/run_experiments.py"]
