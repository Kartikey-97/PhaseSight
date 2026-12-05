# PhaseSight Project State

## Active Milestone
**PhaseSight V2 Horizon A Completed (Milestones M0–M5 ✅) — Horizon B Reference Hardware Trials Pending**

## Completed Milestones
### V1 Baseline Foundation (Phases 1–7)
- Phase 1: Core Signal & Tracking Pipeline (COMPLETED ✅)
- Phase 2: Local Operator Workbench MVP (COMPLETED ✅)
- Phase 3: Statistical Baseline Engine (COMPLETED ✅)
- Phase 4: Local Persistence Layer (COMPLETED ✅)
- Phase 5: Workbench History & Asset Integration (COMPLETED ✅)
- Phase 6: Live Webcam Stream & Dropped Frame Handling (COMPLETED ✅)
- Phase 7: Final Validation & Demonstration Package (COMPLETED ✅)

### V2 Sparse Virtual Sensor Mesh, Planar Calibration & Metrology (M0–M5)
- Milestone M0: Core V2 Data Contracts (`phasesight/virtual_sensors/models.py`) & Per-Acquisition Frequency Envelope (`phasesight/capture.py`) (COMPLETED ✅)
- Milestone M1: Structure-Tensor Selector, Fixed-Reference IC-GN 2D & Directional 1D DIC, Streaming `VirtualSensorMeshTracker`, and M1 Decode+Track Benchmark (`tools/benchmarks/bench_virtual_mesh.py`) (COMPLETED ✅)
- Milestone M2: Intrinsics & Planar Homography Calibration, Exact Local Jacobians `J_geom(u0)` (`phasesight/calibration/`), Multi-Anchor Ego-Motion Compensation, and Parallax Gating (`phasesight/ego_motion/`) (COMPLETED ✅)
- Milestone M3: Hermitian CSD / Coherence / ODS / MAC / Basic FDD (`phasesight/modal/`), Spatial Baselines (`phasesight/baseline.py`), Analytical JCGM Type A/B Uncertainty & Hard `MeasurementValidity` Gate (`phasesight/metrology/`), and V2 Matrix (`phasesight/validation.py`) (COMPLETED ✅)
- Milestone M4A: Layer 1 Spatial Physics Rules + Gated Two-Layer Fusion (`phasesight/diagnostics/`), Additive SQLite/NPZ v2 Storage (`phasesight/storage.py`), CLI v2 (`phasesight/cli.py`), and FastAPI V2 Calibration/Mesh Endpoints (`backend/routes/calibrations.py`, `backend/routes/mesh.py`, `backend/ws.py`) (COMPLETED ✅)
- Milestone M4B: Next.js V2 Multi-Sensor Workstation UI (`CalibrationWizard`, `V2MeshInspectWorkspace`, `MeshRoiCanvasSection`, `SpatialOdsView`, `MeshChannelTable`, `TwoLayerDiagnosticSection`, `UncertaintyBadge`, `V2MeshHistorySection`, `test_v2_mesh_ui_e2e.py`) (COMPLETED ✅)
- Milestone M5: Real Optical Footage Stress-Test (`tools/benchmarks/benchmark_v2_real_optical.py`), `1D_DIRECTIONAL` projection & `max_iters=25` DIC fixes, `231 passed` test suite, Next.js build & Playwright E2E, and Claims Reconciliation (COMPLETED ✅)

## Next Up (Horizon B — Deferred)
- Empirical contact reference sensor coverage trials (ADXL355/IEPE, `>= 30` independent runs) to empirically validate `MODEL_ESTIMATED_UNVALIDATED` uncertainty intervals
- Live multi-sensor RTSP/webcam streaming above `M=16`
- Encoder-synchronized stroboscopic PT-ETS and optical-domain multi-point ML retraining
