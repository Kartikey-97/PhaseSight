/**
 * Browser-side V2 audit bundle helpers, ZIP extraction, Welch PSD computation,
 * and mesh progress WebSocket helper (zero extra dependencies).
 */

import { API_BASE, WS_BASE } from "./config";
import { clientAuthHeaders } from "./clientSession";
import type { MeshProgressEventV2, SpectralMetrics } from "./types";

export interface ParsedMeshDisplacements {
  timestamps_s: number[];
  channels: Record<
    string,
    {
      rawDxPx: number[];
      rawDyPx: number[];
      egoDxPx: number[];
      egoDyPx: number[];
      dispDxMm?: number[];
      dispDyMm?: number[];
    }
  >;
}

/**
 * Trigger a browser download for GET /api/runs/mesh/{run_id}/export-bundle.
 */
export async function downloadMeshAuditBundle(runId: string): Promise<void> {
  const res = await fetch(
    `${API_BASE}/api/runs/mesh/${encodeURIComponent(runId)}/export-bundle`,
    { headers: clientAuthHeaders() },
  );
  if (!res.ok) {
    let detail = `Failed to download audit bundle (HTTP ${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === "string") detail = data.detail;
    } catch {
      // Ignore parse failures
    }
    throw new Error(detail);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${runId}_audit_bundle.zip`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  // Delay revoking ObjectURL so Safari/Firefox never abort the active download stream
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

/**
 * Upload multipart frame file + candidate ROIs directly to POST /api/mesh/preview-texture.
 */
export async function previewMeshTextureWithFile(
  file: Blob,
  sensors: Array<{ sensor_id: string; bbox_xywh: [number, number, number, number] }>,
  frameIndex = 0,
): Promise<import("./types").TexturePreviewResponseV2> {
  const form = new FormData();
  form.append("file", file);
  form.append("frame_index", String(frameIndex));
  form.append("sensors", JSON.stringify(sensors));
  const res = await fetch(`${API_BASE}/api/mesh/preview-texture`, {
    method: "POST",
    headers: clientAuthHeaders(),
    body: form,
  });
  if (!res.ok) {
    let detail = `Texture preview failed (HTTP ${res.status})`;
    try {
      const err = await res.json();
      if (typeof err?.detail === "string") detail = err.detail;
    } catch {
      // Ignore JSON error
    }
    throw new Error(detail);
  }
  return res.json();
}

/**
 * Connect to /ws/v1/mesh/{run_id}/progress and stream live progress updates.
 * Returns a cleanup callback to close the socket cleanly.
 */
export function connectMeshProgressSocket(
  runId: string,
  onEvent: (event: MeshProgressEventV2) => void,
): () => void {
  if (typeof window === "undefined" || typeof WebSocket === "undefined") {
    return () => {};
  }
  let closed = false;
  let ws: WebSocket | null = null;
  try {
    ws = new WebSocket(`${WS_BASE}/ws/v1/mesh/${encodeURIComponent(runId)}/progress`);
    ws.onmessage = (msg) => {
      if (closed) return;
      try {
        const parsed = JSON.parse(msg.data) as MeshProgressEventV2;
        onEvent(parsed);
      } catch {
        // Ignore malformed frame
      }
    };
    ws.onerror = () => {
      // Non-fatal: REST call completion finalizes run
    };
  } catch {
    return () => {};
  }
  return () => {
    closed = true;
    try {
      ws?.close();
    } catch {
      // Ignore close failures
    }
  };
}

/**
 * Extract a UTF-8 text entry from a standard ZIP archive using Web DecompressionStream.
 */
async function extractZipTextEntry(
  zipBuffer: ArrayBuffer,
  entryName: string,
): Promise<string | null> {
  const view = new DataView(zipBuffer);
  const bytes = new Uint8Array(zipBuffer);
  const decoder = new TextDecoder("utf-8");

  // Locate End of Central Directory (PK\x05\x06) scanning backwards from tail
  let eocdOffset = -1;
  const minOffset = Math.max(0, bytes.length - 65557);
  for (let i = bytes.length - 22; i >= minOffset; i--) {
    if (
      bytes[i] === 0x50 &&
      bytes[i + 1] === 0x4b &&
      bytes[i + 2] === 0x05 &&
      bytes[i + 3] === 0x06
    ) {
      eocdOffset = i;
      break;
    }
  }
  if (eocdOffset < 0) return null;

  const entryCount = view.getUint16(eocdOffset + 10, true);
  let cdOffset = view.getUint32(eocdOffset + 16, true);

  for (let idx = 0; idx < entryCount; idx++) {
    if (
      cdOffset + 46 > bytes.length ||
      bytes[cdOffset] !== 0x50 ||
      bytes[cdOffset + 1] !== 0x4b ||
      bytes[cdOffset + 2] !== 0x01 ||
      bytes[cdOffset + 3] !== 0x02
    ) {
      break;
    }
    const method = view.getUint16(cdOffset + 10, true);
    const compressedSize = view.getUint32(cdOffset + 20, true);
    const fnameLen = view.getUint16(cdOffset + 28, true);
    const extraLen = view.getUint16(cdOffset + 30, true);
    const commentLen = view.getUint16(cdOffset + 32, true);
    const localHeaderOffset = view.getUint32(cdOffset + 42, true);
    const name = decoder.decode(bytes.subarray(cdOffset + 46, cdOffset + 46 + fnameLen));

    cdOffset += 46 + fnameLen + extraLen + commentLen;
    if (name !== entryName) continue;

    if (
      localHeaderOffset + 30 > bytes.length ||
      bytes[localHeaderOffset] !== 0x50 ||
      bytes[localHeaderOffset + 1] !== 0x4b
    ) {
      return null;
    }
    const localFnameLen = view.getUint16(localHeaderOffset + 26, true);
    const localExtraLen = view.getUint16(localHeaderOffset + 28, true);
    const dataStart = localHeaderOffset + 30 + localFnameLen + localExtraLen;
    const slice = bytes.subarray(dataStart, dataStart + compressedSize);

    if (method === 0) {
      return decoder.decode(slice);
    }
    if (method === 8 && typeof DecompressionStream !== "undefined") {
      const ds = new DecompressionStream("deflate-raw");
      const decompressed = await new Response(
        new Blob([slice]).stream().pipeThrough(ds),
      ).text();
      return decompressed;
    }
    return null;
  }
  return null;
}

/**
 * Fetch and parse displacements.csv from a V2 mesh run's audit ZIP bundle.
 */
export async function fetchMeshDisplacementsFromBundle(
  runId: string,
): Promise<ParsedMeshDisplacements | null> {
  const res = await fetch(
    `${API_BASE}/api/runs/mesh/${encodeURIComponent(runId)}/export-bundle`,
    { headers: clientAuthHeaders() },
  );
  if (!res.ok) return null;
  const buf = await res.arrayBuffer();
  const csvText = await extractZipTextEntry(buf, "displacements.csv");
  if (!csvText) return null;

  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) return null;
  const headers = lines[0].split(",").map((h) => h.trim());
  const tsCol = headers.indexOf("timestamp_s");
  if (tsCol < 0) return null;

  const timestamps_s: number[] = [];
  const channels: ParsedMeshDisplacements["channels"] = {};

  interface ColRef {
    colIdx: number;
    sensorId: string;
    field: "rawDxPx" | "rawDyPx" | "egoDxPx" | "egoDyPx" | "dispDxMm" | "dispDyMm";
  }
  const refs: ColRef[] = [];
  const suffixMap: Array<[string, ColRef["field"]]> = [
    ["_ego_comp_dx_px", "egoDxPx"],
    ["_ego_comp_dy_px", "egoDyPx"],
    ["_disp_dx_mm", "dispDxMm"],
    ["_disp_dy_mm", "dispDyMm"],
    ["_raw_dx_px", "rawDxPx"],
    ["_raw_dy_px", "rawDyPx"],
  ];

  headers.forEach((h, idx) => {
    for (const [suffix, field] of suffixMap) {
      if (h.endsWith(suffix)) {
        const sid = h.slice(0, -suffix.length);
        if (!channels[sid]) {
          channels[sid] = {
            rawDxPx: [],
            rawDyPx: [],
            egoDxPx: [],
            egoDyPx: [],
          };
        }
        if (field === "dispDxMm" && !channels[sid].dispDxMm) channels[sid].dispDxMm = [];
        if (field === "dispDyMm" && !channels[sid].dispDyMm) channels[sid].dispDyMm = [];
        refs.push({ colIdx: idx, sensorId: sid, field });
        break;
      }
    }
  });

  for (let r = 1; r < lines.length; r++) {
    const parts = lines[r].split(",");
    if (parts.length < headers.length) continue;
    const tVal = Number(parts[tsCol]);
    if (!Number.isFinite(tVal)) continue;
    timestamps_s.push(tVal);
    for (const ref of refs) {
      const val = Number(parts[ref.colIdx]);
      const targetArr = channels[ref.sensorId][ref.field];
      if (targetArr) {
        targetArr.push(Number.isFinite(val) ? val : 0);
      }
    }
  }

  return { timestamps_s, channels };
}

/**
 * In-place radix-2 Cooley-Tukey FFT on power-of-2 real/imag arrays.
 */
function fftInPlace(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const angleStep = (-2 * Math.PI) / size;
    for (let i = 0; i < n; i += size) {
      for (let k = 0; k < half; k++) {
        const theta = angleStep * k;
        const wr = Math.cos(theta);
        const wi = Math.sin(theta);
        const idx = i + k + half;
        const pr = wr * re[idx] - wi * im[idx];
        const pi = wr * im[idx] + wi * re[idx];
        re[idx] = re[i + k] - pr;
        im[idx] = im[i + k] - pi;
        re[i + k] += pr;
        im[i + k] += pi;
      }
    }
  }
}

/**
 * Compute mean-averaged Hanning Welch PSD (matching V2 backend scaling convention)
 * from a sampled waveform so SpectrumPlot displays real PSD & supports peak clicks.
 */
export function computeWelchSpectralMetrics(
  values: number[],
  fps: number,
  nperseg = 256,
  axisSummary?: import("./types").SensorAxisSummaryV2 | null,
): SpectralMetrics | null {
  if (!values || values.length < 16 || !Number.isFinite(fps) || fps <= 0) {
    return null;
  }
  const clean = values.map((v) => (Number.isFinite(v) ? v : 0));
  const rawSeg = Math.min(nperseg, clean.length);
  let segLen = 16;
  while ((segLen << 1) <= rawSeg) segLen <<= 1;

  const hop = Math.max(1, Math.floor(segLen / 2));
  const hann = new Float64Array(segLen);
  let winSqSum = 0;
  for (let i = 0; i < segLen; i++) {
    const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (segLen - 1)));
    hann[i] = w;
    winSqSum += w * w;
  }

  const nBins = segLen / 2 + 1;
  const accum = new Float64Array(nBins);
  let nSeg = 0;

  for (let start = 0; start + segLen <= clean.length; start += hop) {
    let mean = 0;
    for (let i = 0; i < segLen; i++) mean += clean[start + i];
    mean /= segLen;

    const re = new Float64Array(segLen);
    const im = new Float64Array(segLen);
    for (let i = 0; i < segLen; i++) {
      re[i] = (clean[start + i] - mean) * hann[i];
    }
    fftInPlace(re, im);

    const scale = 1 / (fps * winSqSum);
    for (let k = 0; k < nBins; k++) {
      const mag2 = re[k] * re[k] + im[k] * im[k];
      const factor = k === 0 || k === nBins - 1 ? 1 : 2;
      accum[k] += mag2 * scale * factor;
    }
    nSeg++;
  }

  if (nSeg === 0) return null;
  const frequencies: number[] = [];
  const psd: number[] = [];
  let maxVal = -Infinity;
  let maxFreq = 0;
  for (let k = 0; k < nBins; k++) {
    const f = (k * fps) / segLen;
    const p = accum[k] / nSeg;
    frequencies.push(f);
    psd.push(p);
    if (k > 0 && p > maxVal) {
      maxVal = p;
      maxFreq = f;
    }
  }

  let rms = 0;
  let globalMean = 0;
  for (const v of clean) globalMean += v;
  globalMean /= clean.length;
  for (const v of clean) rms += (v - globalMean) ** 2;
  rms = Math.sqrt(rms / clean.length);

  return {
    rms_displacement_px: axisSummary?.rms_displacement_px ?? rms,
    dominant_frequency_hz: axisSummary?.dominant_frequency_hz ?? maxFreq,
    second_harmonic_ratio: 0,
    peak_to_median_db: axisSummary?.peak_to_median_db ?? 0,
    signal_quality: (axisSummary?.signal_quality as SpectralMetrics["signal_quality"]) || "VALID",
    frequencies,
    psd,
    nyquist_hz: fps / 2,
    usable_max_hz: fps * 0.42,
  };
}

export function buildFocusedChannelTelemetry(
  parsedBundle: ParsedMeshDisplacements | null,
  focusedSummary: import("./types").MeshSensorSummaryEntryV2 | null,
  fpsUsed: number,
  nperseg = 256,
): {
  samples: Array<{ t: number; rel_dx_px: number; rel_dy_px: number }>;
  xMetrics: SpectralMetrics | null;
  yMetrics: SpectralMetrics | null;
} {
  if (!parsedBundle || !focusedSummary) {
    return { samples: [], xMetrics: null, yMetrics: null };
  }
  const ch = parsedBundle.channels[focusedSummary.spec.sensor_id];
  if (!ch) {
    return { samples: [], xMetrics: null, yMetrics: null };
  }
  const dxArr = ch.egoDxPx.length > 0 ? ch.egoDxPx : ch.rawDxPx;
  const dyArr = ch.egoDyPx.length > 0 ? ch.egoDyPx : ch.rawDyPx;
  const samples = parsedBundle.timestamps_s.map((t, idx) => ({
    t,
    rel_dx_px: dxArr[idx] ?? 0,
    rel_dy_px: dyArr[idx] ?? 0,
  }));
  return {
    samples,
    xMetrics: computeWelchSpectralMetrics(dxArr, fpsUsed, nperseg, focusedSummary.x_axis),
    yMetrics: computeWelchSpectralMetrics(dyArr, fpsUsed, nperseg, focusedSummary.y_axis),
  };
}

/**
 * Compute a local sliding-window Hanning FFT centered on playback frame `centerIdx`
 * so the Spectrum dock dynamically responds to what is happening at the video's current timestamp.
 */
export function computeWindowedFftSpectrum(
  values: number[],
  centerIdx: number,
  fps: number,
  targetWinLen = 64,
): { frequencies: number[]; psd: number[]; dominantFreqHz: number } | null {
  if (!values || values.length < 16 || !Number.isFinite(fps) || fps <= 0) {
    return null;
  }
  const nTotal = values.length;
  const maxPow2 = Math.min(targetWinLen, nTotal);
  let segLen = 16;
  while ((segLen << 1) <= maxPow2) segLen <<= 1;

  const clampedCenter = Math.max(0, Math.min(nTotal - 1, Math.round(centerIdx)));
  const half = Math.floor(segLen / 2);
  let start = clampedCenter - half;
  if (start < 0) start = 0;
  if (start + segLen > nTotal) start = Math.max(0, nTotal - segLen);
  if (start + segLen > nTotal) return null;

  const re = new Float64Array(segLen);
  const im = new Float64Array(segLen);
  let mean = 0;
  for (let i = 0; i < segLen; i++) {
    const v = values[start + i];
    mean += Number.isFinite(v) ? v : 0;
  }
  mean /= segLen;

  let winSqSum = 0;
  for (let i = 0; i < segLen; i++) {
    const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (segLen - 1)));
    const v = values[start + i];
    re[i] = ((Number.isFinite(v) ? v : 0) - mean) * w;
    winSqSum += w * w;
  }
  fftInPlace(re, im);

  const nBins = segLen / 2 + 1;
  const scale = 1 / (fps * Math.max(winSqSum, 1e-12));
  const frequencies: number[] = [];
  const psd: number[] = [];
  let maxVal = -Infinity;
  let dominantFreqHz = 0;
  for (let k = 0; k < nBins; k++) {
    const f = (k * fps) / segLen;
    const factor = k === 0 || k === nBins - 1 ? 1 : 2;
    const p = (re[k] * re[k] + im[k] * im[k]) * scale * factor;
    frequencies.push(f);
    psd.push(p);
    if (k > 0 && f <= fps * 0.42 && p > maxVal) {
      maxVal = p;
      dominantFreqHz = f;
    }
  }
  return { frequencies, psd, dominantFreqHz };
}
