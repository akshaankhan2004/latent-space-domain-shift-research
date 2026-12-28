# Interactive Platform Architecture

## Scope of this milestone

The platform is a Docker-only localhost interface to the existing research
package. The first slice implements:

- Research Overview with the reproduced saved-weight baseline.
- Corruption Lab for single CIFAR-10 image inference.
- Metric Laboratory for the generated artificial-noise results.
- Experiment Runner history for JSONL results already produced by the CLI.

The interface does not reimplement model architectures, preprocessing,
corruptions, feature extraction, or metrics. `domain_shift.platform.api` is a
thin FastAPI orchestration and serialization layer over the existing modules.

## Data flow

```text
React/Vite UI
    |
    | HTTP /api/models, /api/datasets, /api/predict, /api/results/*
    v
FastAPI adapter (src/domain_shift/platform/api.py)
    |
    +--> domain_shift.data.cifar
    +--> domain_shift.models.loading
    +--> domain_shift.features.extract
    +--> domain_shift.metrics
    v
Mounted data, checkpoints, and results
```

`--device auto` uses CUDA when available, then Apple MPS, then CPU through the
existing `choose_device` helper. The supplied Docker image is CPU-only and is
therefore intended for reproducible local evaluation rather than native MPS.

## Services

`docker-compose.yml` currently contains a frontend and backend. Redis, Celery,
and PostgreSQL are intentionally not added to this first slice: no background
job, multi-user metadata store, or long-running experiment API has been
implemented yet. Adding those services before the computational boundaries are
stable would increase operational complexity without adding scientific value.

The backend can be extended with a job abstraction later. Expensive operations
should be moved to a worker only after their request schema and result format
are fixed; the current single-image endpoint is deliberately synchronous.

## API surface

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Runtime/device health |
| `GET /api/models` | Registered checkpoint metadata |
| `GET /api/datasets` | Dataset availability |
| `GET /api/metrics` | Metrics available in the research package |
| `GET /api/results/classification` | Read generated JSONL results |
| `POST /api/predict` | Single-image clean/artificial-noise prediction |
| `GET /docs` | FastAPI OpenAPI documentation |

## Checkpoint distribution

Weights are not copied into either Docker image. The current Compose setup uses
the checkpoint already preserved under `./original_source`. For a clean clone,
mount downloaded weights under `./checkpoints` and set
`DOMAIN_SHIFT_CHECKPOINT`; the optional
`DOMAIN_SHIFT_CHECKPOINT_URL` is surfaced in the model registry so a future
GitHub release can provide the download link without embedding large binaries
in Git.

## Planned milestones

1. Add CIFAR-10-C image selection and batch inference using the existing
   `CIFAR10CDataset`.
2. Add calibration/evaluation schemas around the existing performance
   estimators, with explicit label-leakage boundaries.
3. Add cached embedding extraction and latent-space exploration.
4. Add regression/UTKFace views and background jobs for bounded experiments.
5. Add export endpoints, experiment persistence, and only then evaluate whether
   Celery/Redis/PostgreSQL are justified.

These are not presented as executable features until their research-package
implementations and verification tests exist.
