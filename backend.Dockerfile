FROM --platform=linux/amd64 python:3.11-slim
WORKDIR /workspace
COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir 'numpy<2' scikit-learn Pillow matplotlib fastapi 'uvicorn[standard]' 'pydantic>=2.6' \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 torchvision==0.17.2 \
    && pip install --no-cache-dir --no-deps -e .
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/src
EXPOSE 8000
CMD ["python", "scripts/run_platform.py"]
