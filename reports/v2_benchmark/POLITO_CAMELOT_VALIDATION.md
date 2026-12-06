# PoliTo CAMELOT 3-Storey Multi-Accelerometer Validation Report

- **Generated (UTC):** `2026-12-06T08:09:33.687218+00:00`
- **Status:** `BLOCKED_DATASET_DOWNLOAD`
- **Zenodo Source:** `https://zenodo.org/records/10412857` (`DOI 10.5281/zenodo.10412857`, License `CC-BY-4.0`, Paper `DOI 10.3390/data10040045`)

## 1. Download & Access Disclosure (Zero Fabricated Metrics)

Direct retrieval of the compressed experiment archive `FOLDERS.zip` (`3,869,532,383` bytes) from Zenodo record `10412857` was blocked during execution:

- **HTTP Sequence Observed:** `HTTP 504 Gateway Time-out on FOLDERS.zip byte-range requests (>=3.8 GB / 179 MB seeks) followed by HTTP 403 Forbidden from Zenodo ('Access to this resource has been restricted due to unusual traffic from your network', Reference d40a7f771fefa71635f2c2806d184e34).`
- **Sanctioned Local Disk Space:** `52.62 GiB` free under `.`; `data/polito_camelot/` already excluded in `.gitignore`.
- **Compliance Decision:** In accordance with network access-control rules and zero-fabrication requirements, automated retries were halted upon receiving HTTP `403 Forbidden`, and no synthetic or estimated PoliTo validation numbers are reported.

## 2. Verified Documentation & Archive Manifest Retrieved Prior to Block

The following files were verified directly on disk under `data/polito_camelot/` and via Zenodo's ZIP central directory:

- `data/polito_camelot/readme.txt` (`32 B`): `The sampling frequency is 200 Hz`.
- `data/polito_camelot/Dataset Description.pdf` (`161,071 B`): 3-storey aluminum frame benchmark (`0.9 m` tall; floor elevations `Z = 0.3, 0.6, 0.9 m`; plan `X in {0.06, 0.435} m`, `Y in {0.0475, 0.4225} m`), Canon `EOS 1100D` `.MOV` video clips recorded in Y direction (`B_camera_videos_Ydir/`), synchronized with PCB/EEDLab multi-floor accelerometers (`Points 1..6` on Floors 1–3 + base reference `Points 7..8` + instrumented hammer, 15 header rows + data rows from Row 16).
- `data/polito_camelot/aluminum.pdf` (`83,574 B`): Metra extrusion aluminium alloy `EN AW-6060` datasheet (`rho = 2.70 g/cm^3`, `E = 69,000 N/mm^2`).
- **Complete `FOLDERS.zip` Archive Inventory:** `29` non-directory signal/video files indexed (covering `A_Environmental`, `B_Environmental_mass`, `C_Impulsive`, `D_Roving_hammer`, and `G_Base`).

### Target Validation Subset Ready for `tools/benchmarks/validate_polito_camelot.py`

| Archive Entry | Compressed Size | Role |
| :--- | ---: | :--- |
| `FOLDERS/C_Impulsive/A_signals/Impulsive_Y_2022_01_19.xlsx` | `5.71 MB` | Y-dir reference signal / video |
| `FOLDERS/C_Impulsive/B_camera_videos_Ydir/1_IMP_WO_Y_MVI_1977_MUTE.MOV` | `209.90 MB` | Y-dir reference signal / video |
| `FOLDERS/C_Impulsive/B_camera_videos_Ydir/2_IMP_B10_Y_MVI_1978_MUTE.MOV` | `211.26 MB` | Y-dir reference signal / video |
| `FOLDERS/C_Impulsive/B_camera_videos_Ydir/6_IMP_B10B11_Y_MVI_1979_MUTE.MOV` | `213.65 MB` | Y-dir reference signal / video |

## 3. Reproducible Execution Once Dataset Is Placed Locally

Download `FOLDERS.zip` via browser from `https://zenodo.org/records/10412857` (or `14903332`), extract `FOLDERS/C_Impulsive/` into `data/polito_camelot/FOLDERS/`, and run:

```bash
.venv/bin/python tools/benchmarks/validate_polito_camelot.py \
  --dataset-dir data/polito_camelot/FOLDERS
```

The runner parses the 200 Hz multi-floor `.xlsx` header schema (`[0.3, 0.6, 0.9] m`), tracks virtual sensors on Floors 1–3 plus rigid base anchor (`analyse_video_mesh`), runs `compute_csd_matrix`, `compute_basic_fdd` (`experimental_candidate_only=True`), `extract_ods`, and reports direct **Optical-vs-Hardware-Accelerometer `MAC`** across all three floors.
