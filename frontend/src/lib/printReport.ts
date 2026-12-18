import type {
  BaselineAssessment,
  DiagnosticResult,
  ScaleCalibration,
  SpectralMetrics,
} from "./types";
import { CALIBRATION_DISCLOSURE, formatPeakVelocity, formatPhysicalRms } from "./calibration";

export interface PrintableReportInput {
  runId?: string | null;
  sessionId?: string | null;
  assetId?: string | null;
  sourceType?: string | null;
  mode?: string | null;
  timestamp?: string | null;
  durationS?: number | null;
  framesAnalysed?: number | null;
  measuredFps?: number | null;
  timebaseSource?: string | null;
  timingStatus?: string | null;
  jitterRatio?: number | null;
  droppedFrames?: number | null;
  xMetrics?: SpectralMetrics | null;
  yMetrics?: SpectralMetrics | null;
  baselineAssessment?: BaselineAssessment | null;
  scaleCalibration?: ScaleCalibration | null;
  diagnosticResult?: DiagnosticResult | null;
}

function escapeHtml(val: unknown): string {
  const s = val == null ? "" : String(val);
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtNum(val: number | null | undefined, digits: number, suffix = ""): string {
  if (val == null || !Number.isFinite(Number(val))) return "--";
  return `${Number(val).toFixed(digits)}${suffix}`;
}

function fmtSignedDb(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(Number(val))) return "--";
  const n = Number(val);
  return `${n >= 0 ? "+" : ""}${n.toFixed(1)} dB`;
}

interface RawTimingNode {
  timebase_source?: string | null;
  status?: string | null;
  jitter_ratio?: number | null;
  dropped_frames?: number | null;
  dropped_frames_count?: number | null;
}

interface RawReportNode {
  run_id?: string | null;
  session_id?: string | null;
  asset_id?: string | null;
  source_type?: string | null;
  mode?: string | null;
  session_mode?: string | null;
  timestamp?: string | null;
  created_at?: string | null;
  timestamp_utc?: string | null;
  duration_s?: number | null;
  frames_analysed?: number | null;
  measured_fps?: number | null;
  fps?: number | null;
  fps_used?: number | null;
  timebase_source?: string | null;
  timestamp_source?: string | null;
  temporal_stability?: RawTimingNode | null;
  x_metrics?: SpectralMetrics | null;
  y_metrics?: SpectralMetrics | null;
  x_axis?: SpectralMetrics | null;
  y_axis?: SpectralMetrics | null;
  scale_calibration?: ScaleCalibration | null;
  diagnostic_result?: DiagnosticResult | null;
  diagnostic?: DiagnosticResult | null;
  baseline_assessment?: BaselineAssessment | null;
  report?: RawReportNode | null;
  summary?: RawReportNode | null;
}

export function normalizePrintableInput(
  raw: RawReportNode | Record<string, unknown> | null | undefined,
  diagnostic?: DiagnosticResult | null,
): PrintableReportInput {
  const rawNode = (raw ?? {}) as RawReportNode;
  const rep = rawNode.report || rawNode;
  const summ = rep.summary || rawNode.summary || rep;
  const timing = rep.temporal_stability ?? summ.temporal_stability ?? null;
  const xMetrics: SpectralMetrics | null =
    rep.x_metrics ?? rawNode.x_metrics ?? summ.x_axis ?? null;
  const yMetrics: SpectralMetrics | null =
    rep.y_metrics ?? rawNode.y_metrics ?? summ.y_axis ?? null;
  const scaleCalibration: ScaleCalibration | null =
    rep.scale_calibration ??
    rawNode.scale_calibration ??
    summ.scale_calibration ??
    null;
  const diagnosticResult: DiagnosticResult | null =
    diagnostic ??
    rep.diagnostic_result ??
    rawNode.diagnostic_result ??
    rawNode.diagnostic ??
    rep.diagnostic ??
    summ.diagnostic ??
    null;

  return {
    runId: rawNode.run_id ?? rep.run_id ?? null,
    sessionId: rawNode.session_id ?? rep.session_id ?? summ.session_id ?? null,
    assetId: rep.asset_id ?? rawNode.asset_id ?? null,
    sourceType: rep.source_type ?? summ.source_type ?? null,
    mode: rep.mode ?? rawNode.mode ?? (summ.session_mode === "continuous_monitoring" ? "LIVE" : "BATCH"),
    timestamp: rep.timestamp ?? rep.created_at ?? summ.timestamp_utc ?? new Date().toISOString(),
    durationS: rep.duration_s ?? summ.duration_s ?? null,
    framesAnalysed: rep.frames_analysed ?? summ.frames_analysed ?? null,
    measuredFps: rep.measured_fps ?? rep.fps ?? summ.measured_fps ?? summ.fps_used ?? null,
    timebaseSource:
      rep.timebase_source ??
      rep.timestamp_source ??
      timing?.timebase_source ??
      summ.timebase_source ??
      null,
    timingStatus: timing?.status ?? null,
    jitterRatio: timing?.jitter_ratio ?? null,
    droppedFrames: timing?.dropped_frames ?? timing?.dropped_frames_count ?? null,
    xMetrics,
    yMetrics,
    baselineAssessment:
      rep.baseline_assessment ?? rawNode.baseline_assessment ?? summ.baseline_assessment ?? null,
    scaleCalibration,
    diagnosticResult,
  };
}

function buildAxisRows(
  label: string,
  metrics: SpectralMetrics | null | undefined,
  scale: ScaleCalibration | null | undefined,
): string {
  const quality = metrics?.signal_quality || "NO SIGNAL";
  const badgeClass =
    quality === "VALID"
      ? "badge-valid"
      : quality === "CONTAMINATED"
      ? "badge-bad"
      : "badge-warn";
  const physRms = formatPhysicalRms(metrics, scale);
  const peakVel = formatPeakVelocity(metrics, scale);

  return `
    <tr>
      <td><strong>${escapeHtml(label)}</strong></td>
      <td><span class="badge ${badgeClass}">${escapeHtml(quality)}</span></td>
      <td class="num">${fmtNum(metrics?.dominant_frequency_hz, 2, " Hz")}</td>
      <td class="num">${fmtNum(metrics?.rms_displacement_px, 4, " px")}</td>
      <td class="num">${fmtNum(metrics?.peak_to_median_db, 1, " dB")}</td>
      <td class="num">${
        metrics?.second_harmonic_ratio != null
          ? `${(metrics.second_harmonic_ratio * 100).toFixed(1)}%`
          : "None"
      }</td>
      ${
        scale
          ? `<td class="num">${escapeHtml(physRms || "--")}</td>
             <td class="num">${escapeHtml(peakVel || "--")}</td>`
          : ""
      }
    </tr>
  `;
}

function buildBaselineSection(baseline: BaselineAssessment | null | undefined): string {
  if (!baseline) return "";
  const status = (baseline.overall_status || baseline.status || "UNASSESSED").toUpperCase();
  const statusClass =
    status === "NORMAL" ? "badge-valid" : status === "REVIEW" ? "badge-bad" : "badge-warn";
  const triggered =
    baseline.triggered_features || baseline.trigger_features || [];

  const devRows = baseline.deviations
    ? Object.values(baseline.deviations)
        .map(
          (dev) => `
        <tr>
          <td>${escapeHtml(dev.axis?.toUpperCase() || "")}</td>
          <td>${escapeHtml(dev.feature_name)}</td>
          <td class="num">${fmtNum(dev.current_value, 4)}</td>
          <td class="num">${fmtNum(dev.baseline_median, 4)}</td>
          <td class="num">${fmtNum(dev.baseline_mad, 4)}</td>
          <td class="num">${fmtNum(dev.z_robust, 2)}</td>
          <td>${dev.is_trigger ? '<span class="badge badge-bad">TRIGGER</span>' : "OK"}</td>
        </tr>
      `,
        )
        .join("")
    : "";

  return `
    <section>
      <h2>Baseline Statistical Screening (Robust Modified Z-Score)</h2>
      <div class="meta-grid">
        <div class="kv"><span>Baseline Verdict</span><strong class="badge ${statusClass}">${escapeHtml(status)}</strong></div>
        <div class="kv"><span>Max |Z| Score</span><strong>${fmtNum(baseline.max_z_score, 2)}</strong></div>
        <div class="kv"><span>Baseline ID</span><strong>${escapeHtml(baseline.baseline_id || "--")}</strong></div>
        <div class="kv"><span>Triggered Features</span><strong>${escapeHtml(
          triggered.length > 0 ? triggered.join(", ") : "None",
        )}</strong></div>
      </div>
      ${
        devRows
          ? `<table>
              <thead>
                <tr>
                  <th>Axis</th>
                  <th>Feature</th>
                  <th class="num">Current</th>
                  <th class="num">Baseline Median</th>
                  <th class="num">MAD</th>
                  <th class="num">Z-Score</th>
                  <th>Gate</th>
                </tr>
              </thead>
              <tbody>${devRows}</tbody>
            </table>`
          : ""
      }
    </section>
  `;
}

function buildDiagnosticSection(diagnostic: DiagnosticResult | null | undefined): string {
  if (!diagnostic) return "";
  const status = String(diagnostic.status || "UNKNOWN");
  const statusClass =
    status === "WITHIN_BASELINE"
      ? "badge-valid"
      : status === "CANDIDATE_MECHANISMS"
      ? "badge-info"
      : status === "MEASUREMENT_REJECTED" || status === "UNKNOWN_FAULT_PATTERN"
      ? "badge-bad"
      : "badge-warn";

  const phys = diagnostic.physical_evidence || {};
  const mod = diagnostic.model_evidence || ({} as DiagnosticResult["model_evidence"]);
  const cands = Array.isArray(mod.candidate_mechanisms) ? mod.candidate_mechanisms : [];

  const candRows = cands
    .map(
      (cand, idx) => `
      <tr>
        <td>#${idx + 1}</td>
        <td><strong>${escapeHtml(cand.label || cand.mechanism)}</strong></td>
        <td class="num">${(Number(cand.probability || 0) * 100).toFixed(1)}%</td>
      </tr>
    `,
    )
    .join("");

  return `
    <section>
      <h2>Local AI Mechanism Screening (Baseline-Relative Order Ranking)</h2>
      <div class="meta-grid">
        <div class="kv"><span>Diagnostic Verdict</span><strong class="badge ${statusClass}">${escapeHtml(status)}</strong></div>
        <div class="kv"><span>Observability Tier</span><strong>${escapeHtml(phys.observability_tier || "--")}</strong></div>
        <div class="kv"><span>Axis / Anchor</span><strong>${escapeHtml(
          `${(phys.axis_used || "none").toString().toUpperCase()} · ${phys.anchor_status || "--"}`,
        )}</strong></div>
        <div class="kv"><span>Model Engine</span><strong>${escapeHtml(
          `${mod.model_architecture || "--"} (${fmtNum(mod.inference_ms, 2, " ms")})`,
        )}</strong></div>
      </div>

      <table>
        <thead>
          <tr>
            <th class="num">Δ1X</th>
            <th class="num">Δ2X</th>
            <th class="num">Δ3X</th>
            <th class="num">Δ4X</th>
            <th class="num">ΔHalf-Orders</th>
            <th class="num">ΔSub</th>
            <th class="num">ΔBroadband</th>
            <th class="num">1X Prominence</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="num">${escapeHtml(fmtSignedDb(phys.delta_1x_db))}</td>
            <td class="num">${escapeHtml(fmtSignedDb(phys.delta_2x_db))}</td>
            <td class="num">${escapeHtml(fmtSignedDb(phys.delta_3x_db))}</td>
            <td class="num">${escapeHtml(fmtSignedDb(phys.delta_4x_db))}</td>
            <td class="num">${escapeHtml(fmtSignedDb(phys.delta_half_orders_db))}</td>
            <td class="num">${escapeHtml(fmtSignedDb(phys.delta_sub_db))}</td>
            <td class="num">${escapeHtml(fmtSignedDb(phys.delta_broadband_db))}</td>
            <td class="num">${fmtNum(phys.prominence_1x_db, 1, " dB")}</td>
          </tr>
        </tbody>
      </table>

      ${
        candRows
          ? `<table>
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Candidate Mechanical Fault Mechanism</th>
                  <th class="num">Confidence</th>
                </tr>
              </thead>
              <tbody>${candRows}</tbody>
            </table>`
          : `<div class="disclosure" style="margin-top:8px;">
              <strong>Mechanism Ranking Abstained / Withheld:</strong> ${escapeHtml(mod.abstention_reason || status)}
            </div>`
      }

      ${
        diagnostic.recommended_inspection
          ? `<div class="disclosure" style="margin-top:8px;">
              <strong>Recommended Physical Inspection:</strong> ${escapeHtml(diagnostic.recommended_inspection)}
            </div>`
          : ""
      }
      ${
        mod.scope_disclosure
          ? `<div style="margin-top:6px;font-size:10.5px;color:#475569;">
              ${escapeHtml(mod.scope_disclosure)}
            </div>`
          : ""
      }
    </section>
  `;
}

export function openPrintableInspectionReport(
  rawReport: RawReportNode | Record<string, unknown> | null | undefined,
  diagnostic?: DiagnosticResult | null,
): boolean {
  if (typeof window === "undefined") return false;
  const data = normalizePrintableInput(rawReport, diagnostic);
  const fps = data.measuredFps != null && Number.isFinite(data.measuredFps) ? data.measuredFps : null;
  const nyquist = fps != null ? fps / 2 : null;
  const scale = data.scaleCalibration;
  const scaleDesc = scale
    ? `${scale.mm_per_px.toFixed(4)} mm/px (${scale.physical_mm} mm / ${scale.pixel_distance.toFixed(1)} px · ${scale.reference_label || "2-Point Fiducial"})`
    : "Uncalibrated (Native px only)";

  const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>PhaseSight Inspection Report — ${escapeHtml(data.runId || data.sessionId || "Run")}</title>
  <style>
    :root { color-scheme: light; }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 28px 34px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      color: #0f172a;
      background: #ffffff;
      line-height: 1.45;
      font-size: 12px;
    }
    .toolbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 10px 14px;
      margin-bottom: 18px;
      background: #f1f5f9;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
    }
    .btn-print {
      background: #0284c7;
      color: #ffffff;
      border: none;
      padding: 7px 14px;
      border-radius: 5px;
      font-weight: 600;
      font-size: 12px;
      cursor: pointer;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      border-bottom: 2px solid #0f172a;
      padding-bottom: 12px;
      margin-bottom: 18px;
    }
    header h1 {
      margin: 0;
      font-size: 19px;
      letter-spacing: -0.01em;
    }
    header .sub {
      margin-top: 3px;
      color: #475569;
      font-size: 11px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    header .stamp {
      text-align: right;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px;
      color: #334155;
    }
    section { margin-bottom: 18px; }
    h2 {
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #334155;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 4px;
      margin: 0 0 10px 0;
    }
    .meta-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin-bottom: 10px;
    }
    .kv {
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 5px;
      padding: 8px 10px;
    }
    .kv span {
      display: block;
      font-size: 10px;
      text-transform: uppercase;
      color: #64748b;
      margin-bottom: 2px;
    }
    .kv strong {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      color: #0f172a;
      word-break: break-word;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 11.5px;
      margin-top: 6px;
    }
    th, td {
      border: 1px solid #cbd5e1;
      padding: 6px 8px;
      text-align: left;
    }
    th {
      background: #f1f5f9;
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: #334155;
    }
    .num {
      text-align: right;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-variant-numeric: tabular-nums;
    }
    .badge {
      display: inline-block;
      padding: 1px 6px;
      border-radius: 3px;
      font-size: 10px;
      font-weight: 700;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .badge-valid { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .badge-info { background: #e0f2fe; color: #0369a1; border: 1px solid #7dd3fc; }
    .badge-warn { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
    .badge-bad { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .disclosure {
      background: #f8fafc;
      border-left: 3px solid #0284c7;
      border-top: 1px solid #e2e8f0;
      border-right: 1px solid #e2e8f0;
      border-bottom: 1px solid #e2e8f0;
      padding: 10px 12px;
      font-size: 11px;
      color: #334155;
    }
    @media print {
      body { padding: 12mm; }
      .no-print { display: none !important; }
      section { break-inside: avoid; }
    }
  </style>
</head>
<body>
  <div class="toolbar no-print">
    <span>PhaseSight Print-Ready Engineering Inspection Sheet</span>
    <button class="btn-print" onclick="window.print()">Print / Save as PDF</button>
  </div>

  <header>
    <div>
      <h1>PHASESIGHT OPTICAL VIBRATION INSPECTION REPORT</h1>
      <div class="sub">
        Run ID: ${escapeHtml(data.runId || "Unsaved")} ·
        Session: ${escapeHtml(data.sessionId || "--")} ·
        Asset: ${escapeHtml(data.assetId || "Unassigned")}
      </div>
    </div>
    <div class="stamp">
      <div><strong>Mode:</strong> ${escapeHtml(data.mode || "INSPECTION")} (${escapeHtml(data.sourceType || "--")})</div>
      <div><strong>Timestamp:</strong> ${escapeHtml(data.timestamp || "--")}</div>
    </div>
  </header>

  <section>
    <h2>Acquisition &amp; Temporal Integrity</h2>
    <div class="meta-grid">
      <div class="kv"><span>Measured FPS</span><strong>${fmtNum(fps, 2, " Hz")}</strong></div>
      <div class="kv"><span>Nyquist Limit (fs/2)</span><strong>${fmtNum(nyquist, 2, " Hz")}</strong></div>
      <div class="kv"><span>Duration / Frames</span><strong>${fmtNum(data.durationS, 2, " s")} · ${data.framesAnalysed != null ? escapeHtml(data.framesAnalysed.toLocaleString()) : "--"}</strong></div>
      <div class="kv"><span>Timebase Source</span><strong>${escapeHtml(data.timebaseSource || "measured")}</strong></div>
      <div class="kv"><span>Timing Gate</span><strong>${escapeHtml(data.timingStatus || "UNKNOWN")}</strong></div>
      <div class="kv"><span>Frame Jitter Ratio</span><strong>${data.jitterRatio != null ? `${(data.jitterRatio * 100).toFixed(2)}%` : "--"}</strong></div>
      <div class="kv"><span>Dropped Frames</span><strong>${data.droppedFrames != null ? escapeHtml(data.droppedFrames) : "--"}</strong></div>
      <div class="kv"><span>Physical Scale</span><strong>${escapeHtml(scaleDesc)}</strong></div>
    </div>
  </section>

  <section>
    <h2>Spectral &amp; Displacement Summary</h2>
    <table>
      <thead>
        <tr>
          <th>Axis</th>
          <th>Quality</th>
          <th class="num">Dominant Freq</th>
          <th class="num">RMS (px)</th>
          <th class="num">Peak / Median</th>
          <th class="num">2X Harmonic</th>
          ${
            scale
              ? `<th class="num">RMS (mm / µm)</th><th class="num">Peak Velocity (Est.)</th>`
              : ""
          }
        </tr>
      </thead>
      <tbody>
        ${buildAxisRows("X-Axis (Horizontal)", data.xMetrics, scale)}
        ${buildAxisRows("Y-Axis (Vertical)", data.yMetrics, scale)}
      </tbody>
    </table>
  </section>

  ${buildBaselineSection(data.baselineAssessment)}

  ${buildDiagnosticSection(data.diagnosticResult)}

  <section>
    <h2>Scientific Disclosure &amp; Measurement Scope</h2>
    <div class="disclosure">
      Displacements are computed in relative image pixels (px) via sub-pixel FFT phase correlation of a target ROI normalized against an independent static anchor ROI to suppress bulk camera vibration. Results are intended for optical screening and trend monitoring rather than certified absolute accelerometer compliance.
      ${
        scale
          ? ` Co-planar 2-point fiducial scale conversion is active (${escapeHtml(scaleDesc)}); ${escapeHtml(CALIBRATION_DISCLOSURE)}.`
          : ""
      }
    </div>
  </section>

  <script>
    window.addEventListener("load", function () {
      setTimeout(function () {
        try { window.print(); } catch (e) {}
      }, 250);
    });
  </script>
</body>
</html>`;

  const printWin = window.open("", "_blank");
  if (!printWin) return false;
  printWin.document.open();
  printWin.document.write(html);
  printWin.document.close();
  try {
    printWin.focus();
  } catch {
    // Ignore focus restriction in embedded webviews
  }
  return true;
}
