# PLAN.md: Real-Time Video Analytics Pipeline

> Brief for the Antigravity agent. Read this whole file first. Work phase by phase. Do not skip ahead. After each phase, stop, summarize what you did, run the checks listed, and wait for my approval before starting the next phase.

## 1. Project goal

Build **`visionflow`**: a real-time computer vision pipeline that turns a camera or video feed into decisions. It must:

1. Ingest video from a file, webcam, or RTSP stream.
2. Detect people (and optionally vehicles) with a YOLO model.
3. Track objects across frames with ByteTrack (persistent IDs).
4. Compute analytics: **line-crossing count (in/out)**, **zone intrusion alerts**, **dwell time per zone**.
5. Serve the annotated stream and live metrics through a **FastAPI** service.
6. Be **optimized (ONNX, optional quantization)**, **benchmarked**, and **Dockerized**.
7. Be documented honestly, including what did not work.

This is a portfolio project for an ML Engineer (Computer Vision) internship. The goals that matter most are: clean reusable Python, measured results, reproducibility, and clear communication.

## 2. Tech stack (pin versions in `requirements.txt`; verify current docs before using any API)

- Python 3.11, PyTorch, Ultralytics (YOLO), OpenCV, `supervision` (tracking, zones, annotators), NumPy
- FastAPI + Uvicorn (serving), Pydantic (config and schemas)
- ONNX + ONNX Runtime (optimization)
- pytest, ruff, pre-commit
- Docker, GitHub Actions (lint and tests)
- Note: Ultralytics is AGPL-3.0. Mention the license implication in the README.

## 3. Working rules for the agent

- Use small, focused modules. No giant scripts or notebooks as the main code. Use type hints and docstrings.
- Make **small commits with meaningful messages** (conventional commits: `feat:`, `fix:`, `docs:`, `test:`, `perf:`).
- Never hardcode paths or thresholds. Everything configurable goes through `configs/default.yaml` and a Pydantic config model.
- Do not invent library APIs. If unsure, check the installed package's docs or source, and tell me what you verified.
- Never fabricate benchmark numbers. All numbers in the README must come from scripts in `benchmarks/` that I can rerun.
- Keep a running `docs/LOG.md` with experiments, including failures and fixes.
- Ask me before adding any dependency not listed above.

## 4. Target repo structure

```
visionflow/
├── README.md
├── PLAN.md
├── pyproject.toml
├── requirements.txt
├── requirements.lock.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .pre-commit-config.yaml
├── .github/workflows/ci.yml
├── configs/
│   └── default.yaml
├── src/visionflow/
│   ├── __init__.py
│   ├── config.py            # Pydantic settings, YAML loader
│   ├── io/
│   │   ├── source.py        # VideoSource: file / webcam / RTSP, threaded reader
│   │   └── sink.py          # video writer, frame encoder (JPEG)
│   ├── detect/
│   │   ├── base.py          # Detector interface
│   │   ├── yolo_torch.py    # Ultralytics backend
│   │   └── yolo_onnx.py     # ONNX Runtime backend
│   ├── track/
│   │   └── tracker.py       # ByteTrack wrapper
│   ├── analytics/
│   │   ├── line_counter.py
│   │   ├── zones.py         # intrusion + dwell time
│   │   └── events.py        # Event dataclasses, alert dedup/cooldown
│   ├── pipeline.py          # wires everything, per-stage timing
│   ├── viz.py               # annotators, HUD (FPS, counts)
│   ├── cli.py               # `python -m visionflow.cli run ...`
│   └── api/
│       ├── app.py           # FastAPI app
│       └── schemas.py
├── scripts/
│   ├── export_onnx.py
│   ├── pick_coordinates.py
│   └── download_sample_video.md   # instructions only, no large files in git
├── benchmarks/
│   ├── bench_fps.py
│   └── bench_counting_accuracy.py
├── tests/
├── data/                    # gitignored; sample videos and ground-truth CSVs
└── docs/
    ├── LOG.md
    ├── ARCHITECTURE.md
    └── RESULTS.md
```

## 5. Phases

### Phase 0: Setup
**Tasks**
- Create repo skeleton above, virtual env, `pyproject.toml`, ruff config, pre-commit, `.gitignore` (ignore `data/`, `*.pt`, `*.onnx`, `runs/`).
- Add a minimal CI workflow: ruff + pytest.
- Add a sample-video instructions file.

**Done when:** `ruff check .` and `pytest` both run (even with one placeholder test) and CI config is valid.
