FROM --platform=linux/amd64 python:3.11-slim

WORKDIR /workspace
COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir 'numpy<2' scikit-learn Pillow matplotlib gdown \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
       torch==2.2.2 torchvision==0.17.2 \
    && python -m pip install --no-cache-dir --no-deps -e .

ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "domain_shift.experiments.classification", "--help"]
