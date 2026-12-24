"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  CameraCalibrationV2,
  Preset,
  TransientAnalyzeResponseV3,
  TransientOdsSliceResponseV3,
  VirtualSensorSpecV2,
} from "@/lib/types";
import { api, getVideoStreamUrl } from "@/lib/api";
import { OSLO_LUT_256, sampleColormapLut } from "@/lib/colormaps";
import { VibeFieldCanvas, type ViewfinderOverlayMode } from "./VibeFieldCanvas";
import { Activity, ChevronDown, LayoutGrid, Loader2, Play, SlidersHorizontal, X } from "lucide-react";
import { InfoTip } from "./InfoTip";
import { formatCompactPresetLabel } from "@/lib/labels";

const CAMPBELL_PAD = { l: 48, r: 18, t: 28, b: 32 } as const;

interface RunupWorkspaceProps {
  presets: Preset[];
  selectedPresetId: string;
  onSelectPresetId: (id: string) => void;
  sensors: VirtualSensorSpecV2[];
  onSensorsChange?: (sensors: VirtualSensorSpecV2[]) => void;
  activeCalibration: CameraCalibrationV2 | null;
  transientResult: TransientAnalyzeResponseV3 | null;
  onTransientResultChange: (res: TransientAnalyzeResponseV3 | null) => void;
  sliceResult: TransientOdsSliceResponseV3 | null;
  onSliceResultChange: (slice: TransientOdsSliceResponseV3 | null) => void;
  previewImageBase64?: string | null;
  trustSlot?: React.ReactNode;
  theme?: "dark" | "light";
}

export const RunupWorkspace: React.FC<RunupWorkspaceProps> = ({
  presets,
  selectedPresetId,
  onSelectPresetId,
  sensors,
  onSensorsChange,
  activeCalibration,
  transientResult,
  onTransientResultChange,
  sliceResult,
  onSliceResultChange,
  previewImageBase64,
  trustSlot,
  theme = "dark",
}) => {
  const campbellWrapRef = useRef<HTMLDivElement | null>(null);
  const campbellCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const debounceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const [tachAssisted, setTachAssisted] = useState<boolean>(false);
  const [rpmStart, setRpmStart] = useState<string>("600");
  const [rpmEnd, setRpmEnd] = useState<string>("3000");
  const [nperseg, setNperseg] = useState<number>(256);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const settingsWrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!settingsOpen) return;
    const onDown = (e: MouseEvent) => {
      if (settingsWrapRef.current && !settingsWrapRef.current.contains(e.target as Node)) {
        setSettingsOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSettingsOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [settingsOpen]);
  const [fpsOverrideByPreset, setFpsOverrideByPreset] = useState<{
    presetId: string;
    val: string;
  } | null>(null);

  const sliceKey = sliceResult
    ? `${transientResult?.transient_id ?? ""}:${sliceResult.time_s.toFixed(3)}:${sliceResult.freq_hz.toFixed(2)}`
    : "";
  const [cursorOverride, setCursorOverride] = useState<{
    sliceKey: string;
    t: number;
    f: number;
  } | null>(null);
  const cursorTimeS =
    cursorOverride?.sliceKey === sliceKey
      ? cursorOverride.t
      : (sliceResult?.time_s ?? 0);
  const cursorFreqHz =
    cursorOverride?.sliceKey === sliceKey
      ? cursorOverride.f
      : (sliceResult?.freq_hz ?? 20);
  const setCursorTimeS = useCallback(
    (t: number) =>
      setCursorOverride((prev) => ({
        sliceKey,
        t,
        f: prev?.sliceKey === sliceKey ? prev.f : (sliceResult?.freq_hz ?? 20),
      })),
    [sliceKey, sliceResult?.freq_hz],
  );
  const setCursorFreqHz = useCallback(
    (f: number) =>
      setCursorOverride((prev) => ({
        sliceKey,
        t: prev?.sliceKey === sliceKey ? prev.t : (sliceResult?.time_s ?? 0),
        f,
      })),
    [sliceKey, sliceResult?.time_s],
  );
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const [busy, setBusy] = useState<boolean>(false);
  const [autoMeshing, setAutoMeshing] = useState<boolean>(false);
  const [sliceBusy, setSliceBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [vfOverlayMode, setVfOverlayMode] = useState<ViewfinderOverlayMode>("phase");
  const [phaseDeg, setPhaseDeg] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [magGain, setMagGain] = useState<number>(15);
  const [canvasSize, setCanvasSize] = useState<{ w: number; h: number }>({ w: 680, h: 380 });
  const [runupCustomSensors, setRunupCustomSensors] = useState<{
    presetId: string;
    sensors: VirtualSensorSpecV2[];
  } | null>(null);
  const [runupPreview, setRunupPreview] = useState<{
    presetId: string;
    b64: string;
    w: number;
    h: number;
  } | null>(null);
  const [seekReq, setSeekReq] = useState<{ seq: number; fraction: number } | null>(null);
  const seekSeqRef = useRef<number>(0);
  const campbellSeqRef = useRef<number>(0);
  const busyRef = useRef<boolean>(false);

  useEffect(() => {
    const el = campbellWrapRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) {
        if (e.contentRect.width > 20 && e.contentRect.height > 20) {
          setCanvasSize({
            w: Math.floor(e.contentRect.width),
            h: Math.floor(e.contentRect.height),
          });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Clean up debounced ODS slice timer on unmount so it never mutates parent state after tab switch
  useEffect(() => {
    return () => {
      if (debounceTimerRef.current) {
        clearTimeout(debounceTimerRef.current);
        debounceTimerRef.current = null;
      }
    };
  }, []);

  // Choose sensible default preset for transient analysis (4s runup if present)
  const effectivePresetId = selectedPresetId;

  const selectedPresetMeta = useMemo(
    () => presets.find((p) => p.preset_id === effectivePresetId),
    [presets, effectivePresetId],
  );
  const fpsOverride =
    fpsOverrideByPreset?.presetId === effectivePresetId
      ? fpsOverrideByPreset.val
      : String(selectedPresetMeta?.recommended_fps_override ?? 500);

  const effectiveRunupSensors = useMemo(() => {
    if (runupCustomSensors?.presetId === effectivePresetId && runupCustomSensors.sensors.length > 0) {
      return runupCustomSensors.sensors;
    }
    if (selectedPresetMeta?.default_sensors && selectedPresetMeta.default_sensors.length > 0) {
      return selectedPresetMeta.default_sensors;
    }
    return sensors;
  }, [runupCustomSensors, effectivePresetId, selectedPresetMeta, sensors]);

  const prevPresetIdRef = useRef<string>(effectivePresetId);
  useEffect(() => {
    campbellSeqRef.current += 1;
    busyRef.current = false;
    if (prevPresetIdRef.current !== effectivePresetId) {
      prevPresetIdRef.current = effectivePresetId;
      onTransientResultChange(null);
      onSliceResultChange(null);
    }
  }, [effectivePresetId, onTransientResultChange, onSliceResultChange]);

  useEffect(() => {
    if (!effectivePresetId) return;
    let cancelled = false;
    (async () => {
      try {
        const pv = await api.getPreview({ preset_id: effectivePresetId });
        if (!cancelled && pv.preview_image_base64) {
          setRunupPreview({
            presetId: effectivePresetId,
            b64: pv.preview_image_base64,
            w: pv.frame_width ?? pv.width ?? 1280,
            h: pv.frame_height ?? pv.height ?? 800,
          });
        }
      } catch {
        // Ignore transient preview errors while switching presets
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [effectivePresetId]);

  const sliceSeqRef = useRef<number>(0);

  const queryOdsSlice = useCallback(
    async (tS: number, fHz: number, tId?: string): Promise<TransientOdsSliceResponseV3 | null> => {
      const targetId = tId || transientResult?.transient_id;
      if (!targetId || fHz <= 0.1) return null;
      const mySliceSeq = ++sliceSeqRef.current;
      setSliceBusy(true);
      try {
        const res = await api.extractTransientOdsSlice({
          transient_id: targetId,
          time_s: Math.max(0, tS),
          freq_hz: Math.max(0.5, fHz),
          neighbor_time_bins: 4,
          min_coherence: 0.4,
        });
        if (sliceSeqRef.current !== mySliceSeq) return null;
        onSliceResultChange(res);
        return res;
      } catch {
        // Ignore transient edge bins gracefully
        return null;
      } finally {
        if (sliceSeqRef.current === mySliceSeq) {
          setSliceBusy(false);
        }
      }
    },
    [transientResult?.transient_id, onSliceResultChange],
  );

  const handleRunupAutoMesh = async () => {
    setAutoMeshing(true);
    setErrorMsg(null);
    try {
      const prop = await api.proposeAutoMesh({
        preset_id: effectivePresetId,
        max_targets: 5,
        max_anchors: 2,
        preview_frames: 15,
      });
      const committed: VirtualSensorSpecV2[] = [
        ...prop.targets.map((c) => c.spec),
        ...prop.anchors.map((c) => ({
          ...c.spec,
          plane_relation: "COPLANAR_VERIFIED" as const,
        })),
      ];
      if (committed.length === 0) {
        setErrorMsg("AutoMesh found no trackable sensors on selected run-up clip.");
        return;
      }
      setRunupCustomSensors({ presetId: effectivePresetId, sensors: committed });
      onSensorsChange?.(committed);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Run-up AutoMesh failed.");
    } finally {
      setAutoMeshing(false);
    }
  };

  const handleRunCampbell = async () => {
    if (busyRef.current) return;
    busyRef.current = true;
    const seq = ++campbellSeqRef.current;
    setBusy(true);
    setErrorMsg(null);
    setIsPlaying(false);
    try {
      let sensorsToUse = effectiveRunupSensors;
      if (sensorsToUse.length === 0) {
        const prop = await api.proposeAutoMesh({
          preset_id: effectivePresetId,
          max_targets: 5,
          max_anchors: 2,
          preview_frames: 15,
        });
        if (seq !== campbellSeqRef.current) return;
        sensorsToUse = [
          ...prop.targets.map((c) => c.spec),
          ...prop.anchors.map((c) => ({
            ...c.spec,
            plane_relation: "COPLANAR_VERIFIED" as const,
          })),
        ];
        if (sensorsToUse.length > 0) {
          setRunupCustomSensors({ presetId: effectivePresetId, sensors: sensorsToUse });
          onSensorsChange?.(sensorsToUse);
        }
      }
      if (sensorsToUse.length === 0) {
        setErrorMsg("At least one TARGET virtual sensor is needed (click AutoMesh first).");
        return;
      }
      const preset = presets.find((p) => p.preset_id === effectivePresetId);
      const fpsVal =
        fpsOverride.trim() !== "" && Number(fpsOverride) > 0
          ? Number(fpsOverride)
          : preset?.recommended_fps_override || undefined;

      const rpmEndTimeS =
        effectivePresetId === "rotor_4s_unb1"
          ? 4.0
          : transientResult?.stft.times_s?.length
            ? Math.max(1.0, transientResult.stft.times_s[transientResult.stft.times_s.length - 1] ?? 4.0)
            : 4.0;
      const rpmT = tachAssisted ? [0, rpmEndTimeS] : undefined;
      const rpmV = tachAssisted
        ? [Math.max(60, Number(rpmStart) || 600), Math.max(120, Number(rpmEnd) || 3000)]
        : undefined;

      const res = await api.analyzeTransient({
        preset_id: effectivePresetId,
        sensors: sensorsToUse,
        calibration_id: activeCalibration?.homography_px_to_mm
          ? activeCalibration.calibration_id
          : undefined,
        calibration: activeCalibration || undefined,
        fps_override: fpsVal,
        shutter_mode: "GLOBAL",
        nperseg,
        overlap_frac: 0.75,
        rpm_trace_t_s: rpmT,
        rpm_trace_rpm: rpmV,
      });
      if (seq !== campbellSeqRef.current) return;
      onTransientResultChange(res);

      // Snap cursor onto primary resonance crossing or peak ridge bin
      const cross = res.campbell.candidate_crossings[0];
      const midIdx = Math.floor((res.stft.times_s.length || 1) / 2);
      const initT = cross?.time_s ?? res.stft.times_s[midIdx] ?? 0;
      const initF = cross?.frequency_hz ?? res.stft.ridge_freqs_hz[midIdx] ?? 20;
      setCursorTimeS(initT);
      setCursorFreqHz(initF);
      const t0 = res.stft.times_s[0] ?? 0;
      const t1 = res.stft.times_s[res.stft.times_s.length - 1] ?? 4;
      const initFrac = Math.max(0, Math.min(1, (initT - t0) / Math.max(1e-6, t1 - t0)));
      seekSeqRef.current += 1;
      setSeekReq({ seq: seekSeqRef.current, fraction: initFrac });
      const slice = await queryOdsSlice(initT, initF, res.transient_id);
      if (
        slice?.vibefield &&
        (slice.vibefield.status === "OK" || slice.vibefield.status === "COLLINEAR_1D_SUPPORT")
      ) {
        setVfOverlayMode("phase");
      }
    } catch (err) {
      if (seq === campbellSeqRef.current) {
        setErrorMsg(err instanceof Error ? err.message : "Transient Campbell analysis failed.");
      }
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  };

  // Pre-build spectrogram ImageData in Crameri oslo
  const spectroImg = useMemo(() => {
    if (typeof document === "undefined" || !transientResult) return null;
    const mat = transientResult.stft.magnitude_spectrogram; // (F, K_t)
    const nF = mat.length;
    const nT = nF > 0 ? mat[0].length : 0;
    if (nF < 2 || nT < 2) return null;

    let maxLog = -12;
    let minLog = 12;
    for (let f = 0; f < nF; f++) {
      for (let t = 0; t < nT; t++) {
        const v = Math.log10(Math.max(1e-8, mat[f][t]));
        if (v > maxLog) maxLog = v;
        if (v < minLog) minLog = v;
      }
    }
    const span = Math.max(1.5, maxLog - Math.max(minLog, maxLog - 2.6));
    const lowFloor = maxLog - span;

    const off = document.createElement("canvas");
    off.width = nT;
    off.height = nF;
    const ctx = off.getContext("2d");
    if (!ctx) return null;
    const id = ctx.createImageData(nT, nF);
    for (let f = 0; f < nF; f++) {
      const py = nF - 1 - f; // low Hz at bottom, high Hz at top
      for (let t = 0; t < nT; t++) {
        const norm = Math.max(
          0,
          Math.min(1, (Math.log10(Math.max(1e-8, mat[f][t])) - lowFloor) / span),
        );
        const [r, g, b] = sampleColormapLut(OSLO_LUT_256, norm);
        const idx = (py * nT + t) * 4;
        id.data[idx] = r;
        id.data[idx + 1] = g;
        id.data[idx + 2] = b;
        id.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(id, 0, 0);
    return off;
  }, [transientResult]);

  const pad = CAMPBELL_PAD;
  const tMin = transientResult?.stft.times_s[0] ?? 0;
  const tMax =
    transientResult?.stft.times_s[transientResult.stft.times_s.length - 1] ?? 4;
  const fMin = 0;
  const fMax =
    transientResult?.stft.freqs_hz[transientResult.stft.freqs_hz.length - 1] ?? 100;

  useEffect(() => {
    const canvas = campbellCanvasRef.current;
    if (!canvas) return;
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    const { w, h } = canvasSize;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isLight = theme === "light";
    ctx.fillStyle = isLight ? "#F1F5F9" : "#0D0F14";
    ctx.fillRect(0, 0, w, h);

    const pw = Math.max(40, w - pad.l - pad.r);
    const ph = Math.max(40, h - pad.t - pad.b);

    const xOfT = (t: number) =>
      pad.l + ((t - tMin) / Math.max(1e-6, tMax - tMin)) * pw;
    const yOfF = (f: number) =>
      pad.t + (1 - (f - fMin) / Math.max(1e-6, fMax - fMin)) * ph;

    if (spectroImg) {
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(spectroImg, pad.l, pad.t, pw, ph);
      ctx.restore();
    } else if (isLight) {
      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(pad.l, pad.t, pw, ph);
    }

    // Axes & gridlines
    ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.14)" : "rgba(255,255,255,0.12)";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.font = "10.5px monospace";
    ctx.fillStyle = isLight ? "#475569" : "#B6C2D2";

    for (let k = 0; k <= 5; k++) {
      const f = fMin + ((fMax - fMin) * k) / 5;
      const y = yOfF(f);
      ctx.fillText(`${f.toFixed(0)}`, 6, y + 3);
      ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(255,255,255,0.08)";
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();

      const t = tMin + ((tMax - tMin) * k) / 5;
      const x = xOfT(t);
      ctx.fillText(`${t.toFixed(2)}s`, Math.max(pad.l, Math.min(w - 38, x - 12)), h - 10);
    }
    ctx.fillStyle = isLight ? "#334155" : "#CBD5E1";
    ctx.font = "600 10px sans-serif";
    ctx.fillText("Hz", 6, 12);

    if (transientResult) {
      const campbell = transientResult.campbell;

      // Structural dominant ridge trace
      if (campbell.ridge_freqs_hz.length > 1) {
        ctx.save();
        ctx.strokeStyle = "rgba(45, 212, 191, 0.88)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        campbell.times_s.forEach((t, idx) => {
          const f = campbell.ridge_freqs_hz[idx];
          const x = xOfT(t);
          const y = yOfF(f);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      }

      const drawOrderTag = (label: string, lx: number, ly: number) => {
        ctx.font = "600 10px monospace";
        const tw = ctx.measureText(label).width;
        const bx = Math.max(pad.l + 4, Math.min(pad.l + pw - tw - 10, lx));
        const by = Math.max(pad.t + 26, Math.min(pad.t + ph - 18, ly));
        ctx.fillStyle = "rgba(9, 9, 11, 0.82)";
        ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx, by, tw + 8, 15, 3);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#F8FAFC";
        ctx.fillText(label, bx + 4, by + 11);
      };

      // Dashed 1X..4X order rays (tachometer curves if supplied, or smooth monotonic ridge ramp in tach-free mode)
      if (campbell.order_curves.length > 0) {
        campbell.order_curves.forEach((ord) => {
          ctx.save();
          ctx.strokeStyle = "rgba(255,255,255,0.58)";
          ctx.setLineDash([4, 4]);
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ord.times_s.forEach((t, i) => {
            const x = xOfT(t);
            const y = yOfF(ord.order_freqs_hz[i]);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.stroke();
          ctx.setLineDash([]);
          const lastIdx = ord.times_s.length - 1;
          if (lastIdx >= 0 && ord.order_multiple <= 3) {
            drawOrderTag(
              `${ord.order_multiple}X`,
              xOfT(ord.times_s[lastIdx]) - 26,
              yOfF(ord.order_freqs_hz[lastIdx]) - 17,
            );
          }
          ctx.restore();
        });
      } else if (campbell.candidate_crossings.length > 0 || campbell.ridge_freqs_hz.length > 2) {
        const ridge = campbell.ridge_freqs_hz;
        const nEarly = Math.max(1, Math.floor(ridge.length * 0.15));
        const earlySlice = [...ridge.slice(0, nEarly)].sort((a, b) => a - b);
        const f1Start = Math.max(2, Math.min(fMax * 0.35, earlySlice[Math.floor(earlySlice.length / 2)] || 5));
        const primaryCross = campbell.candidate_crossings[0];
        let slope = 0;
        if (primaryCross && primaryCross.time_s > tMin + 0.25) {
          slope = Math.max(0.5, (primaryCross.frequency_hz - f1Start) / (primaryCross.time_s - tMin));
        } else {
          const midIdx = Math.min(ridge.length - 1, Math.floor(ridge.length * 0.65));
          const midT = campbell.times_s[midIdx] ?? tMax;
          const midF = ridge[midIdx] ?? f1Start;
          slope = Math.max(0.5, (midF - f1Start) / Math.max(0.5, midT - tMin));
        }
        [1, 2, 3].forEach((mult) => {
          const fStart = f1Start * mult;
          if (fStart > fMax) return;
          const fEndRaw = (f1Start + slope * (tMax - tMin)) * mult;
          const tEnd =
            fEndRaw > fMax && slope * mult > 1e-6
              ? tMin + (fMax - fStart) / (slope * mult)
              : tMax;
          const fEnd = Math.min(fMax, fEndRaw);
          ctx.save();
          ctx.strokeStyle = "rgba(255, 255, 255, 0.48)";
          ctx.setLineDash([4, 4]);
          ctx.lineWidth = 1.05;
          ctx.beginPath();
          ctx.moveTo(xOfT(tMin), yOfF(fStart));
          ctx.lineTo(xOfT(tEnd), yOfF(fEnd));
          ctx.stroke();
          ctx.setLineDash([]);
          drawOrderTag(`${mult}X`, xOfT(tEnd) - 26, yOfF(fEnd) + 4);
          ctx.restore();
        });
      }

      // Candidate resonance crossing markers + Critical speed callout on primary crossing
      campbell.candidate_crossings.forEach((cr, idx) => {
        const cx = xOfT(cr.time_s);
        const cy = yOfF(cr.frequency_hz);
        ctx.save();
        ctx.fillStyle = "#F59E0B";
        ctx.strokeStyle = "#0A0B0E";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(cx, cy, idx === 0 ? 5.5 : 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        if (idx === 0) {
          const critTxt = `Critical ~${cr.frequency_hz.toFixed(1)} Hz`;
          ctx.font = "600 10.5px sans-serif";
          const cw = ctx.measureText(critTxt).width + 12;
          const lx = Math.max(pad.l + 6, Math.min(pad.l + pw - cw - 6, cx + 10));
          const ly = Math.max(pad.t + 30, Math.min(pad.t + ph - 24, cy - 22));
          ctx.fillStyle = "rgba(9, 9, 11, 0.88)";
          ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(lx, ly, cw, 18, 4);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#FCD34D";
          ctx.fillText(critTxt, lx + 6, ly + 12.5);
        }
        ctx.restore();
      });

      // Draggable Brass Crosshair Cursor (t, f)
      const curX = Math.max(pad.l, Math.min(pad.l + pw, xOfT(cursorTimeS)));
      const curY = Math.max(pad.t, Math.min(pad.t + ph, yOfF(cursorFreqHz)));
      ctx.save();
      ctx.strokeStyle = "#F59E0B";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(curX, pad.t);
      ctx.lineTo(curX, pad.t + ph);
      ctx.moveTo(pad.l, curY);
      ctx.lineTo(pad.l + pw, curY);
      ctx.stroke();
      ctx.fillStyle = "#F59E0B";
      ctx.beginPath();
      ctx.arc(curX, curY, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }, [canvasSize, spectroImg, transientResult, cursorTimeS, cursorFreqHz, tMin, tMax, fMin, fMax, pad, theme]);

  const updateCursorFromPointer = (clientX: number, clientY: number) => {
    const canvas = campbellCanvasRef.current;
    if (!canvas || !transientResult) return;
    const rect = canvas.getBoundingClientRect();
    const pw = Math.max(40, canvasSize.w - pad.l - pad.r);
    const ph = Math.max(40, canvasSize.h - pad.t - pad.b);
    const nx = Math.max(0, Math.min(1, (clientX - rect.left - pad.l) / pw));
    const ny = Math.max(0, Math.min(1, (clientY - rect.top - pad.t) / ph));
    const t = tMin + nx * (tMax - tMin);
    const f = Math.max(0.5, fMin + (1 - ny) * (fMax - fMin));
    setCursorTimeS(t);
    setCursorFreqHz(f);
    seekSeqRef.current += 1;
    setSeekReq({ seq: seekSeqRef.current, fraction: nx });

    if (debounceTimerRef.current) clearTimeout(debounceTimerRef.current);
    debounceTimerRef.current = setTimeout(() => {
      queryOdsSlice(t, f);
    }, 55);
  };

  const activeMode = transientResult?.campbell.mode;

  return (
    <div
      data-testid="runup-workspace"
      className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden"
    >
      {/* LEFT STAGE (~56%): Synchronized STFT / Campbell Spectrogram */}
      <section className="lg:w-[56%] flex flex-col min-h-0 min-w-0 border-r border-[var(--border-hairline)] overflow-hidden">
        {/* Flat Unboxed Hairline Toolbar matching Inspect */}
        <div
          ref={settingsWrapRef}
          className="h-[46px] border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)] [html[data-theme=light]_&]:bg-[var(--bg-elevated)] px-3 flex items-center justify-between gap-2 shrink-0 relative z-20"
        >
          <div className="flex items-center gap-1.5 min-w-0">
            <select
              data-testid="select-runup-preset"
              value={effectivePresetId}
              onChange={(e) => {
                setIsPlaying(false);
                onSelectPresetId(e.target.value);
              }}
              className="h-8 font-sans text-[12.5px] font-medium pl-2.5 pr-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] text-[var(--text-primary)] max-w-[260px] truncate cursor-pointer transition-colors"
            >
              {presets.map((p) => (
                <option key={p.preset_id} value={p.preset_id} disabled={!p.exists} title={p.label}>
                  {formatCompactPresetLabel(p.label)}
                </option>
              ))}
            </select>

            <button
              type="button"
              data-testid="btn-runup-settings"
              aria-expanded={settingsOpen}
              onClick={() => setSettingsOpen((o) => !o)}
              className={`h-8 shrink-0 flex items-center gap-1.5 px-2.5 rounded-md border text-[12.5px] font-medium whitespace-nowrap cursor-pointer transition-colors ${
                settingsOpen
                  ? "border-[var(--accent-telemetry)]/55 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" />
              <span>Settings</span>
              <ChevronDown
                className={`w-3.5 h-3.5 opacity-75 shrink-0 transition-transform duration-150 ${
                  settingsOpen ? "rotate-180" : ""
                }`}
              />
            </button>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              data-testid="btn-runup-automesh"
              onClick={handleRunupAutoMesh}
              disabled={autoMeshing || busy}
              className="h-8 flex items-center gap-1.5 px-2.5 rounded-md text-[13px] font-medium cursor-pointer text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-50 transition-colors"
            >
              {autoMeshing ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <LayoutGrid className="w-3.5 h-3.5" />
              )}
              <span>{autoMeshing ? "Meshing..." : "AutoMesh"}</span>
            </button>
            <button
              type="button"
              data-testid="btn-run-campbell"
              onClick={handleRunCampbell}
              disabled={busy}
              className="btn-primary-cta h-8 flex items-center gap-1.5 px-3 rounded-md font-semibold text-[12.5px] cursor-pointer disabled:opacity-50 whitespace-nowrap"
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              <span>{busy ? "Computing STFT..." : "Compute Campbell"}</span>
            </button>
          </div>

          {settingsOpen && (
            <div
              data-testid="runup-settings-popover"
              className="solid-popover absolute left-3 top-full mt-1.5 w-[320px] rounded-xl p-3.5 z-[999] space-y-2.5 text-[13px]"
            >
              <div className="flex items-center justify-between font-semibold">
                <span>Campbell &amp; STFT Settings</span>
                <button
                  type="button"
                  onClick={() => setSettingsOpen(false)}
                  className="text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--text-secondary)]">Order Tracking</span>
                <button
                  type="button"
                  onClick={() => setTachAssisted((v) => !v)}
                  className={`px-2.5 py-1 rounded border text-xs font-sans font-medium cursor-pointer ${
                    tachAssisted
                      ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)] font-semibold"
                      : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]"
                  }`}
                >
                  {tachAssisted ? "Tachometer-Assisted" : "Tachometer-Free Ridge"}
                </button>
              </div>
              {tachAssisted && (
                <div className="flex items-center justify-between gap-2 font-mono text-xs">
                  <span className="font-sans text-[var(--text-secondary)]">RPM Sweep</span>
                  <div className="flex items-center gap-1">
                    <input
                      type="number"
                      value={rpmStart}
                      onChange={(e) => setRpmStart(e.target.value)}
                      className="w-16 px-1.5 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                      title="Start RPM"
                    />
                    <span>→</span>
                    <input
                      type="number"
                      value={rpmEnd}
                      onChange={(e) => setRpmEnd(e.target.value)}
                      className="w-16 px-1.5 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                      title="End RPM"
                    />
                  </div>
                </div>
              )}
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--text-secondary)]">Camera FPS</span>
                <input
                  type="number"
                  value={fpsOverride}
                  onChange={(e) =>
                    setFpsOverrideByPreset({ presetId: effectivePresetId, val: e.target.value })
                  }
                  className="w-20 px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] font-mono text-xs text-[var(--text-primary)]"
                />
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--text-secondary)]">STFT Window</span>
                <select
                  value={nperseg}
                  onChange={(e) => setNperseg(Number(e.target.value))}
                  className="font-mono text-xs px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                >
                  <option value={64}>N=64</option>
                  <option value={128}>N=128</option>
                  <option value={256}>N=256</option>
                </select>
              </div>
            </div>
          )}
        </div>

        <div className="p-2.5 flex-1 min-h-0 flex flex-col gap-2">
        {errorMsg && (
          <div className="px-3 py-1.5 rounded border border-red-500/40 bg-red-500/10 text-red-400 text-xs shrink-0">
            {errorMsg}
          </div>
        )}

        <div className="px-1 flex items-center justify-between gap-2 text-[12px] text-[var(--text-secondary)] shrink-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <span className="truncate">
              Diagonal rays = rising shaft harmonics · White hotspot = structural resonance crossing
            </span>
            <InfoTip
              title="Campbell Spectrogram"
              body="STFT time-frequency power map (darker blue = quiet floor; bright white = peak vibration). As shaft speed ramps up, 1X/2X/3X harmonics sweep diagonally and flare where they cross natural frequencies."
            />
          </div>
          <div className="hidden sm:inline-flex items-center gap-1.5 text-[10.5px] font-mono text-[var(--text-muted)] shrink-0">
            <span>Floor</span>
            <span
              aria-hidden="true"
              className="w-24 h-2 rounded-sm border border-[var(--border-hairline)]"
              style={{
                background:
                  "linear-gradient(to right, #0A1322, #1D4B7A, #5B8FC9, #F8FAFC)",
              }}
            />
            <span>Peak (dB)</span>
          </div>
        </div>

        {/* Campbell Diagram Viewfinder */}
        <div
          ref={campbellWrapRef}
          data-testid="campbell-canvas-container"
          className="viewfinder-surface recessed-well relative flex-1 min-h-0 rounded-lg overflow-hidden"
        >
          <canvas
            ref={campbellCanvasRef}
            className="w-full h-full block cursor-crosshair"
            onMouseDown={(e) => {
              setIsDragging(true);
              updateCursorFromPointer(e.clientX, e.clientY);
            }}
            onMouseMove={(e) => {
              if (isDragging) updateCursorFromPointer(e.clientX, e.clientY);
            }}
            onMouseUp={() => setIsDragging(false)}
            onMouseLeave={() => setIsDragging(false)}
          />

          <div className="pointer-events-none absolute top-2.5 left-12 right-3 flex items-center justify-between gap-2">
            <div
              data-testid="campbell-mode-disclosure"
              className={`pointer-events-auto inline-flex items-center gap-1.5 ${theme === "light" ? "glass-pill-light text-slate-800" : "glass-pill text-slate-100"} px-2.5 py-1 rounded text-[11.5px] font-sans font-medium`}
            >
              <span>
                {activeMode === "TACHOMETER_ASSISTED"
                  ? "Tachometer-Assisted Order Tracking"
                  : "Tachometer-Free Ridge Tracking"}
              </span>
              <InfoTip
                title="Ridge vs. Tachometer Mode"
                body="Estimates dominant frequency ridges directly from multi-sensor optical STFT without requiring an external tachometer pulse sensor."
              />
            </div>
            <div
              className={`${theme === "light" ? "glass-pill-light text-amber-800" : "glass-pill text-amber-300"} px-2.5 py-1 rounded text-[11.5px] font-mono tabular-nums shrink-0`}
            >
              t={cursorTimeS.toFixed(2)} s · f={cursorFreqHz.toFixed(1)} Hz · ~{Math.round(cursorFreqHz * 60)} RPM
              {sliceBusy ? " · slicing..." : ""}
            </div>
          </div>

          {!transientResult && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <div
                className={`${theme === "light" ? "glass-pill-light text-slate-700" : "glass-pill text-zinc-200"} px-4 py-2 rounded-lg text-[13px]`}
              >
                Click <strong>Compute Campbell</strong> to map non-stationary time-frequency ridges &amp; resonance crossings
              </div>
            </div>
          )}
        </div>
        </div>
      </section>

      {/* RIGHT STAGE (~44%): Header + Slice Readouts + Paired Time-Localized VibeField */}
      <aside className="lg:w-[44%] flex flex-col min-h-0 min-w-0 overflow-hidden">
        <div className="h-[46px] px-3 border-b border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] flex items-center justify-between gap-2 shrink-0">
          <span className="text-[12.5px] font-semibold text-[var(--text-primary)] whitespace-nowrap">
            Transient Mode Slice
          </span>
          {trustSlot}
        </div>
        <div className="flex-1 min-h-0 flex flex-col p-2.5 gap-2.5 overflow-hidden">
        {/* Slice Telemetry Header */}
        <div className="surface-card rounded-lg p-3 flex flex-col gap-1 shrink-0">
          <div className="flex items-center justify-between text-[12px] font-sans text-[var(--text-secondary)]">
            <span className="flex items-center gap-2 font-medium">
              Localized Transient Slice
              {transientResult && sliceResult && !busy && !sliceBusy && (
                <span
                  data-testid="campbell-result-ready"
                  className="px-2 py-0.5 rounded-full border border-[var(--accent-valid)]/35 bg-[var(--accent-valid-dim)] text-[var(--accent-valid)] text-[11px] font-semibold"
                >
                  Ready
                </span>
              )}
            </span>
            <span className="font-mono text-[12px] text-[var(--accent-telemetry)]">
              {transientResult ? `${transientResult.frames_analysed} frames @ ${transientResult.fps_used.toFixed(0)} FPS` : "Standby"}
            </span>
          </div>
          <div className="flex items-baseline justify-between font-mono tabular-nums gap-2">
            <span className="text-lg font-bold">
              {sliceResult
                ? `${Math.max(...sliceResult.ods.amplitudes, 0).toFixed(4)} ${
                    transientResult?.ods_units === "mm" ? "mm" : "px"
                  } @ ${sliceResult.freq_hz.toFixed(1)} Hz`
                : "--"}
            </span>
            <span className="text-xs text-[var(--text-secondary)] shrink-0">
              t = {cursorTimeS.toFixed(2)} s
            </span>
          </div>
          {sliceResult &&
            (!sliceResult.vibefield ||
              (sliceResult.vibefield.status !== "OK" &&
                sliceResult.vibefield.status !== "COLLINEAR_1D_SUPPORT")) && (
              <div
                data-testid="runup-low-coherence-badge"
                className="inline-flex items-center gap-1.5 self-start px-2 py-0.5 rounded bg-[var(--advisory-badge-bg)] border border-[var(--advisory-border)]/40 text-[11.5px] font-sans text-[var(--advisory-badge-text)]"
              >
                No coherent ODS at {sliceResult.freq_hz.toFixed(1)} Hz
              </div>
            )}
          {transientResult && (
            <div className="text-[12.5px] font-sans text-[var(--text-secondary)]">
              {activeMode === "TACHOMETER_ASSISTED"
                ? "Tachometer-assisted order tracking along programmed speed sweep."
                : "Tachometer-free STFT ridge tracking across transient speed sweep."}
            </div>
          )}
        </div>

        {/* Paired Instantaneous VibeField at Slice (t, f) */}
        <div className="flex-1 min-h-[200px] overflow-hidden">
          <VibeFieldCanvas
            previewImageBase64={
              runupPreview?.presetId === effectivePresetId ? runupPreview.b64 : previewImageBase64
            }
            videoStreamUrl={getVideoStreamUrl({ presetId: effectivePresetId })}
            analysisFps={Number(fpsOverride) || selectedPresetMeta?.recommended_fps_override || 250}
            frameCount={transientResult?.frames_analysed ?? null}
            seekRequest={seekReq}
            nativeWidth={
              transientResult?.frame_width ||
              (runupPreview?.presetId === effectivePresetId ? runupPreview.w : 1280)
            }
            nativeHeight={
              transientResult?.frame_height ||
              (runupPreview?.presetId === effectivePresetId ? runupPreview.h : 800)
            }
            sensors={effectiveRunupSensors}
            vibefield={sliceResult?.vibefield || null}
            ods={sliceResult?.ods || null}
            validity={transientResult?.measurement_validity || null}
            calibration={activeCalibration}
            odsUnits={transientResult?.ods_units ?? "px"}
            overlayMode={vfOverlayMode}
            onOverlayModeChange={setVfOverlayMode}
            phaseDeg={phaseDeg}
            onPhaseDegChange={setPhaseDeg}
            isPlaying={isPlaying}
            onTogglePlaying={() => setIsPlaying((p) => !p)}
            magGain={magGain}
            onMagGainChange={setMagGain}
            showTransport={true}
            theme={theme}
            emptyPrompt="Instantaneous Convex-Hull VibeField updates live as you drag across the spectrogram"
          />
        </div>

        {/* Resonance Crossings List */}
        <div className="surface-card rounded-lg p-2.5 h-[124px] shrink-0 flex flex-col overflow-hidden">
          <div className="flex items-center justify-between text-xs font-sans text-[var(--text-secondary)] pb-1 border-b border-[var(--border-hairline)]">
            <span className="flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
              <Activity className="w-3.5 h-3.5 text-[var(--accent-telemetry)]" />
              Candidate Resonance Crossings ({transientResult?.campbell.candidate_crossings.length ?? 0})
            </span>
            <span className="text-[11px] text-[var(--text-muted)]">Click to snap cursor</span>
          </div>

          <div className="flex-1 overflow-y-auto pt-1 space-y-1">
            {transientResult?.campbell.candidate_crossings.length ? (
              transientResult.campbell.candidate_crossings.map((cr, idx) => (
                <button
                  key={`${cr.time_s}-${idx}`}
                  type="button"
                  onClick={() => {
                    setCursorTimeS(cr.time_s);
                    setCursorFreqHz(cr.frequency_hz);
                    const frac = Math.max(
                      0,
                      Math.min(1, (cr.time_s - tMin) / Math.max(1e-6, tMax - tMin)),
                    );
                    seekSeqRef.current += 1;
                    setSeekReq({ seq: seekSeqRef.current, fraction: frac });
                    queryOdsSlice(cr.time_s, cr.frequency_hz);
                  }}
                  className="w-full text-left px-2.5 py-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/40 hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle-hover)] text-[11.5px] font-mono flex items-center justify-between gap-2 cursor-pointer transition-colors"
                >
                  <span>
                    <strong className="text-[var(--accent-degraded)]">{cr.frequency_hz.toFixed(1)} Hz</strong>{" "}
                    @ {cr.time_s.toFixed(2)}s
                    {cr.order_multiple ? ` (${cr.order_multiple}X)` : ""}
                  </span>
                  <span className="text-[var(--text-secondary)]">
                    +{cr.prominence_db.toFixed(1)} dB
                  </span>
                </button>
              ))
            ) : (
              <div className="h-full flex items-center justify-center text-[11px] text-[var(--text-muted)] gap-1.5">
                <Activity className="w-3.5 h-3.5" />
                <span>No crossings detected or awaiting STFT run</span>
              </div>
            )}
          </div>
        </div>
        </div>
      </aside>
    </div>
  );
};
