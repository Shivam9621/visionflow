# Development Log (`docs/LOG.md`)

This document tracks technical decisions, architecture rationale, experiments, benchmark observations, and failure analyses throughout the development of `visionflow`.

---

## Phase 0: Project Setup & Environment Baseline

- **Date:** 2026-11-26
- **Python Version:** 3.11.x (selected to ensure rock-solid wheel compatibility across PyTorch, OpenCV, ONNX Runtime, and Supervision).
- **Git & Repository Initialization:**
  - Initialized repository at `C:\dev\visionflow`.
  - Configured `.gitignore` to strictly exclude virtual environments, media files (`*.mp4`, `data/`), model weights (`*.pt`, `*.onnx`), cache directories, and temporary test artifacts.
- **Hardware & PyTorch Runtime Decision:**
  - System hardware check: NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM) detected (Driver 592.82, CUDA 13.1).
  - PyTorch installation decision: Installed standard PyPI official distribution (`torch==2.15.0+cpu` wheel).
  - Rationale:
    1. Maximizes strict reproducibility between local development, GitHub Actions CI (Ubuntu CPU runner), and multi-stage Docker builds.
    2. Avoids relying on external wheel repositories or non-standard `--index-url` flags in `requirements.txt`.
    3. Lightweight YOLO11n models run at low latency on modern CPUs, establishing an honest, direct baseline against ONNX Runtime CPU before testing hardware-specific acceleration.
- **Tooling & Environment Observations:**
  - Ruff configured for linting and code formatting (`line-length = 100`, `target-version = "py311"`).
  - Pre-commit configured with standard hygiene hooks + ruff.
  - Windows Application Control (`WinError 4551`) observation: When pre-commit isolates environments into `~/.cache/pre-commit`, ephemeral `.exe` wrappers created for secondary python hooks (`check-yaml`, `check-merge-conflict`) trigger Windows AppLocker / WDAC file execution policies. Meanwhile, tools run directly through `.venv\Scripts` (`ruff`, `pytest`) execute without policy friction.
  - Pytest configured with `pythonpath = ["src"]`.
  - GitHub Actions CI workflow added for automated lint and unit test checks on push / PR.
