---
title: PhaseSight Optical Vibration API
emoji: 📡
colorFrom: cyan
colorTo: blue
sdk: docker
app_port: 7860
license: mit
short_description: Sub-pixel optical vibration & abstain-first fault screening API
---

# PhaseSight Backend Space (FastAPI + SoftVotingEnsemble)

This Hugging Face Docker Space hosts the PhaseSight optical tracking, statistical baseline, local `SoftVotingEnsemble` (`RBF-SVM` + `ShallowLightGBM`) diagnostics, and quarantined Laplacian motion-magnification API on port `7860`.

- **Health Endpoint:** `GET /api/v1/health`
- **API Docs (Swagger UI):** `GET /docs`
- **1-Click Guided Demos:** `POST /api/v1/runs/analyze-demo-preset`
- **Quarantined Mode-Shape Visualizer:** `POST /api/v1/diagnostics/magnify`
