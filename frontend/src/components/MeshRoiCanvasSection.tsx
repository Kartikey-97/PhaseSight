"use client";

import React, { useMemo, useRef, useState } from "react";
import type {
  CameraCalibrationV2,
  PlaneRelationV2,
  SensorRoleV2,
  TexturePreviewItemV2,
  TrackerAlgoV2,
  VirtualSensorSpecV2,
} from "@/lib/types";
import {
  Compass,
  Crosshair,
  Move,
  Plus,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  AlertTriangle,
} from "lucide-react";

export interface MeshRoiCanvasSectionProps {
  previewImageBase64?: string | null;
  videoRef?: React.RefObject<HTMLVideoElement | null>;
  isCameraActive?: boolean;
  mjpegUrl?: string | null;
  nativeWidth: number;
  nativeHeight: number;
  meshSensors: VirtualSensorSpecV2[];
  activeMeshSensorId: string | null;
  onMeshSensorsChange: (sensors: VirtualSensorSpecV2[]) => void;
  onSelectMeshSensor: (sensorId: string | null) => void;
  textureScores?: Record<string, TexturePreviewItemV2>;
  texturePreviewLoading?: boolean;
  onOpenCalibrationWizard?: () => void;
  calibrationV2?: CameraCalibrationV2 | null;
  isStreaming?: boolean;
  assetId?: string | null;
  maxSensors?: number;
}

type MeshTool = "TARGET" | "STATIC_ANCHOR" | "ADJUST";

export const MeshRoiCanvasSection: React.FC<MeshRoiCanvasSectionProps> = ({
  previewImageBase64,
  videoRef,
  isCameraActive = false,
  mjpegUrl = null,
  nativeWidth,
  nativeHeight,
  meshSensors,
  activeMeshSensorId,
  onMeshSensorsChange,
  onSelectMeshSensor,
  textureScores = {},
  texturePreviewLoading = false,
  onOpenCalibrationWizard,
  calibrationV2,
  isStreaming = false,
  assetId,
  maxSensors,
}) => {
  const boxRef = useRef<HTMLDivElement>(null);
  const [tool, setTool] = useState<MeshTool>("ADJUST");
  const [dragState, setDragState] = useState<{
    kind: "move" | "draw";
    sensorId?: string;
    startX: number;
    startY: number;
    origBbox?: [number, number, number, number];
    role?: SensorRoleV2;
  } | null>(null);
  const [draftBox, setDraftBox] = useState<[number, number, number, number] | null>(null);

  const clientToNative = (clientX: number, clientY: number): [number, number] | null => {
    const el = boxRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = Math.max(0, Math.min(nativeWidth - 1, ((clientX - rect.left) / rect.width) * nativeWidth));
    const y = Math.max(0, Math.min(nativeHeight - 1, ((clientY - rect.top) / rect.height) * nativeHeight));
    return [x, y];
  };

  const makeNextSensorId = (role: SensorRoleV2): string => {
    const prefix = role === "TARGET" ? "T" : "A";
    let idx = 1;
    const existing = new Set(meshSensors.map((s) => s.sensor_id));
    while (existing.has(`${prefix}${idx}`)) idx++;
    return `${prefix}${idx}`;
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (isStreaming) return;
    const pt = clientToNative(e.clientX, e.clientY);
    if (!pt) return;
    const [nx, ny] = pt;

    if (tool === "TARGET" || tool === "STATIC_ANCHOR") {
      if (maxSensors && meshSensors.length >= maxSensors) {
        setTool("ADJUST");
        return;
      }
      setDragState({
        kind: "draw",
        startX: nx,
        startY: ny,
        role: tool,
      });
      setDraftBox([Math.round(nx), Math.round(ny), 24, 24]);
      return;
    }

    // Hit-test existing boxes (topmost first)
    for (let i = meshSensors.length - 1; i >= 0; i--) {
      const s = meshSensors[i];
      const [bx, by, bw, bh] = s.bbox_xywh;
      if (nx >= bx && nx <= bx + bw && ny >= by && ny <= by + bh) {
        onSelectMeshSensor(s.sensor_id);
        setDragState({
          kind: "move",
          sensorId: s.sensor_id,
          startX: nx,
          startY: ny,
          origBbox: [...s.bbox_xywh] as [number, number, number, number],
        });
        return;
      }
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!dragState || isStreaming) return;
    const pt = clientToNative(e.clientX, e.clientY);
    if (!pt) return;
    const [nx, ny] = pt;

    if (dragState.kind === "draw") {
      const x = Math.round(Math.min(dragState.startX, nx));
      const y = Math.round(Math.min(dragState.startY, ny));
      const w = Math.max(24, Math.round(Math.abs(nx - dragState.startX)));
      const h = Math.max(24, Math.round(Math.abs(ny - dragState.startY)));
      setDraftBox([
        Math.max(0, Math.min(nativeWidth - w, x)),
        Math.max(0, Math.min(nativeHeight - h, y)),
        w,
        h,
      ]);
      return;
    }

    if (dragState.kind === "move" && dragState.sensorId && dragState.origBbox) {
      const dx = Math.round(nx - dragState.startX);
      const dy = Math.round(ny - dragState.startY);
      const [ox, oy, ow, oh] = dragState.origBbox;
      const newX = Math.max(0, Math.min(nativeWidth - ow, ox + dx));
      const newY = Math.max(0, Math.min(nativeHeight - oh, oy + dy));
      onMeshSensorsChange(
        meshSensors.map((s) =>
          s.sensor_id === dragState.sensorId
            ? {
                ...s,
                bbox_xywh: [newX, newY, ow, oh],
                ref_center_px: [newX + ow / 2, newY + oh / 2],
              }
            : s,
        ),
      );
    }
  };

  const handleMouseUp = () => {
    if (dragState?.kind === "draw" && draftBox && dragState.role) {
      const [x, y, w, h] = draftBox;
      const clampedW = Math.max(32, Math.min(nativeWidth - x, w));
      const clampedH = Math.max(32, Math.min(nativeHeight - y, h));
      const role = dragState.role;
      const sid = makeNextSensorId(role);
      const created: VirtualSensorSpecV2 = {
        sensor_id: sid,
        label: role === "TARGET" ? `Target ${sid}` : `Anchor ${sid}`,
        role,
        asset_id: assetId || "default_asset",
        bbox_xywh: [x, y, clampedW, clampedH],
        ref_center_px: [x + clampedW / 2, y + clampedH / 2],
        tracker_algo: "AUTO",
        dof_mode: "2D_FULL",
        plane_relation: role === "TARGET" ? "COPLANAR_VERIFIED" : "UNKNOWN_DEPTH",
      };
      onMeshSensorsChange([...meshSensors, created]);
      onSelectMeshSensor(sid);
      setTool("ADJUST");
    }
    setDragState(null);
    setDraftBox(null);
  };

  const handleAddQuickSensor = (role: SensorRoleV2) => {
    if (isStreaming) return;
    if (maxSensors && meshSensors.length >= maxSensors) return;
    const size = nativeWidth < 400 || nativeHeight < 400 ? 48 : 80;
    const count = meshSensors.length;
    const colOffset = ((count * 90) % Math.max(120, nativeWidth - size - 20)) + 20;
    const cy = Math.max(16, Math.min(nativeHeight - size - 16, Math.round(nativeHeight * (role === "TARGET" ? 0.35 : 0.7))));
    const sid = makeNextSensorId(role);
    const spec: VirtualSensorSpecV2 = {
      sensor_id: sid,
      label: role === "TARGET" ? `Target ${sid}` : `Anchor ${sid}`,
      role,
      asset_id: assetId || "default_asset",
      bbox_xywh: [colOffset, cy, size, size],
      ref_center_px: [colOffset + size / 2, cy + size / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: role === "TARGET" ? "COPLANAR_VERIFIED" : "UNKNOWN_DEPTH",
    };
    onMeshSensorsChange([...meshSensors, spec]);
    onSelectMeshSensor(sid);
  };

  const counts = useMemo(() => {
    let ok2d = 0;
    let ok1d = 0;
    let rej = 0;
    for (const s of meshSensors) {
      const tex = textureScores[s.sensor_id];
      if (!tex) continue;
      if (tex.classification === "ICGN_2D") ok2d++;
      else if (tex.classification === "DIRECTIONAL_1D") ok1d++;
      else rej++;
    }
    return { ok2d, ok1d, rej };
  }, [meshSensors, textureScores]);

  return (
    <div className="flex flex-col gap-2.5" data-testid="mesh-roi-canvas-section">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-[#0D121A] border border-white/[0.08] rounded text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            data-testid="btn-mesh-draw-target"
            disabled={isStreaming}
            onClick={() => setTool("TARGET")}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded font-medium cursor-pointer border ${
              tool === "TARGET"
                ? "bg-sky-500/20 text-sky-300 border-sky-400"
                : "text-zinc-300 hover:bg-white/5 border-transparent"
            }`}
          >
            <Crosshair className="w-3.5 h-3.5" />
            Draw Target (Sky)
          </button>

          <button
            type="button"
            data-testid="btn-mesh-draw-anchor"
            disabled={isStreaming}
            onClick={() => setTool("STATIC_ANCHOR")}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded font-medium cursor-pointer border ${
              tool === "STATIC_ANCHOR"
                ? "bg-amber-500/20 text-amber-300 border-amber-400"
                : "text-zinc-300 hover:bg-white/5 border-transparent"
            }`}
          >
            <Crosshair className="w-3.5 h-3.5" />
            Draw Anchor (Amber)
          </button>

          <button
            type="button"
            disabled={isStreaming}
            onClick={() => setTool("ADJUST")}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded font-medium cursor-pointer border ${
              tool === "ADJUST"
                ? "bg-slate-700 text-white border-slate-500"
                : "text-zinc-400 hover:bg-white/5 border-transparent"
            }`}
          >
            <Move className="w-3.5 h-3.5" />
            Adjust
          </button>

          {onOpenCalibrationWizard && (
            <button
              type="button"
              data-testid="btn-open-calibration-wizard"
              disabled={isStreaming}
              onClick={onOpenCalibrationWizard}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded font-medium bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/30 cursor-pointer"
            >
              <Compass className="w-3.5 h-3.5" />
              {calibrationV2?.level === "PLANAR_CALIBRATED"
                ? `Calibrated (${calibrationV2.plane_label})`
                : calibrationV2?.level === "SCALAR_LEGACY"
                  ? "Scalar Scale"
                  : "Planar Calibration"}
            </button>
          )}
        </div>

        {/* Live Texture Summary Badges */}
        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
          {texturePreviewLoading && (
            <span className="text-sky-300">Scoring texture...</span>
          )}
          {counts.ok2d > 0 && (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-950/50 text-emerald-300 border border-emerald-700/60">
              <ShieldCheck className="w-3 h-3" /> {counts.ok2d} 2D
            </span>
          )}
          {counts.ok1d > 0 && (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-amber-950/50 text-amber-300 border border-amber-700/60">
              <AlertTriangle className="w-3 h-3" /> {counts.ok1d} 1D Aperture
            </span>
          )}
          {counts.rej > 0 && (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-rose-950/50 text-rose-300 border border-rose-700/60">
              <ShieldAlert className="w-3 h-3" /> {counts.rej} Rejected
            </span>
          )}
        </div>
      </div>

      {/* Interactive Video Frame + Structure Tensor SVG Overlay */}
      <div
        ref={boxRef}
        data-testid="mesh-interactive-stage"
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        style={{ aspectRatio: `${nativeWidth} / ${nativeHeight}` }}
        className="relative w-full bg-[#070A0F] border border-white/[0.1] rounded overflow-hidden select-none cursor-crosshair"
      >
        {videoRef && (
          <video
            ref={videoRef}
            muted
            playsInline
            autoPlay
            className={`absolute inset-0 w-full h-full object-contain pointer-events-none ${
              isCameraActive ? "block" : "hidden"
            }`}
          />
        )}

        {isStreaming && mjpegUrl ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={mjpegUrl}
            alt="Live V2 Mesh Stream"
            className="absolute inset-0 w-full h-full object-contain pointer-events-none"
          />
        ) : !isCameraActive && previewImageBase64 ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={
              previewImageBase64.startsWith("data:")
                ? previewImageBase64
                : `data:image/png;base64,${previewImageBase64}`
            }
            alt="Mesh Frame 0"
            className="absolute inset-0 w-full h-full object-contain pointer-events-none"
          />
        ) : !isCameraActive ? (
          <div className="absolute inset-0 flex items-center justify-center text-zinc-500 font-mono text-xs">
            NO VIDEO FRAME LOADED
          </div>
        ) : null}

        <svg
          viewBox={`0 0 ${nativeWidth} ${nativeHeight}`}
          className="absolute inset-0 w-full h-full pointer-events-none"
          aria-hidden="true"
        >
          <defs>
            <pattern
              id="mesh-rejected-hatch"
              width="12"
              height="12"
              patternTransform="rotate(45 0 0)"
              patternUnits="userSpaceOnUse"
            >
              <line x1="0" y1="0" x2="0" y2="12" stroke="#fb7185" strokeWidth="2.5" strokeOpacity="0.65" />
            </pattern>
          </defs>

          {meshSensors.map((s) => {
            const [x, y, w, h] = s.bbox_xywh;
            const cx = x + w / 2;
            const cy = y + h / 2;
            const tex = textureScores[s.sensor_id];
            const isActive = activeMeshSensorId === s.sensor_id;

            const isRej =
              tex?.classification === "REJECTED_LOW_TEXTURE" ||
              tex?.classification === "REJECTED_SATURATED";
            const is1D = tex?.classification === "DIRECTIONAL_1D";

            const strokeColor = isRej
              ? "#fb7185"
              : s.role === "TARGET"
                ? "#38bdf8"
                : "#f59e0b";

            const tagText = tex
              ? `${s.sensor_id} · ${
                  tex.classification === "ICGN_2D"
                    ? "ICGN_2D"
                    : tex.classification === "DIRECTIONAL_1D"
                      ? "1D (Aperture)"
                      : tex.classification
                }`
              : `${s.sensor_id} (${s.role === "TARGET" ? "TGT" : "ANC"})`;

            const crossLen = Math.max(8, Math.min(w, h) * 0.25);

            return (
              <g key={s.sensor_id} data-testid={`mesh-box-${s.sensor_id}`}>
                <rect
                  x={x}
                  y={y}
                  width={w}
                  height={h}
                  fill={isRej ? "url(#mesh-rejected-hatch)" : isActive ? "rgba(56,189,248,0.14)" : "rgba(0,0,0,0.18)"}
                  stroke={strokeColor}
                  strokeWidth={Math.max(1.5, nativeWidth / (isActive ? 320 : 480))}
                />

                {/* 2D Crosshair */}
                {(!tex || tex.classification === "ICGN_2D") && (
                  <g stroke="#34d399" strokeWidth={Math.max(1.2, nativeWidth / 520)}>
                    <line x1={cx - crossLen} y1={cy} x2={cx + crossLen} y2={cy} />
                    <line x1={cx} y1={cy - crossLen} x2={cx} y2={cy + crossLen} />
                  </g>
                )}

                {/* 1D Directional Eigenvector e1 Arrow */}
                {is1D && tex.e1 && (
                  <g stroke="#f59e0b" strokeWidth={Math.max(2, nativeWidth / 400)}>
                    <line
                      x1={cx - tex.e1[0] * crossLen}
                      y1={cy - tex.e1[1] * crossLen}
                      x2={cx + tex.e1[0] * crossLen}
                      y2={cy + tex.e1[1] * crossLen}
                    />
                  </g>
                )}

                {/* Label pill */}
                <rect
                  x={x}
                  y={y > 24 ? y - 20 : y + 2}
                  width={Math.max(80, tagText.length * Math.max(6.2, nativeWidth / 130))}
                  height={18}
                  fill="rgba(7, 10, 15, 0.88)"
                  stroke={strokeColor}
                  strokeWidth={Math.max(1, nativeWidth / 700)}
                />
                <text
                  x={x + 5}
                  y={(y > 24 ? y - 20 : y + 2) + 13}
                  fill={strokeColor}
                  fontSize={Math.max(10, nativeWidth / 70)}
                  fontFamily="var(--font-mono)"
                  fontWeight="bold"
                >
                  {tagText}
                </text>
              </g>
            );
          })}

          {draftBox && (
            <rect
              x={draftBox[0]}
              y={draftBox[1]}
              width={draftBox[2]}
              height={draftBox[3]}
              fill="rgba(56,189,248,0.16)"
              stroke="#38bdf8"
              strokeDasharray="4 3"
              strokeWidth={Math.max(1.5, nativeWidth / 420)}
            />
          )}
        </svg>
      </div>

      {/* Compact Virtual Sensor Roster Editor */}
      <div className="p-3 bg-[#0D121A] border border-white/[0.08] rounded flex flex-col gap-2 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-2">
          <span className="font-semibold text-zinc-200 font-mono">
            VIRTUAL SENSOR ROSTER ({meshSensors.length})
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              data-testid="btn-quick-add-target"
              disabled={isStreaming}
              onClick={() => handleAddQuickSensor("TARGET")}
              className="inline-flex items-center gap-1 px-2 py-1 rounded bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/30 text-sky-300 font-mono text-[11px] cursor-pointer"
            >
              <Plus className="w-3 h-3" /> +Target
            </button>
            <button
              type="button"
              data-testid="btn-quick-add-anchor"
              disabled={isStreaming}
              onClick={() => handleAddQuickSensor("STATIC_ANCHOR")}
              className="inline-flex items-center gap-1 px-2 py-1 rounded bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/30 text-amber-300 font-mono text-[11px] cursor-pointer"
            >
              <Plus className="w-3 h-3" /> +Anchor
            </button>
          </div>
        </div>

        <div className="flex flex-col gap-1.5 max-h-56 overflow-y-auto">
          {meshSensors.map((s) => {
            const tex = textureScores[s.sensor_id];
            const isSelected = activeMeshSensorId === s.sensor_id;
            return (
              <div
                key={s.sensor_id}
                data-testid={`mesh-roster-row-${s.sensor_id}`}
                onClick={() => onSelectMeshSensor(s.sensor_id)}
                className={`p-2 rounded border flex flex-wrap items-center gap-2 font-mono text-[11px] cursor-pointer ${
                  isSelected
                    ? "bg-[#131B26] border-sky-500/40"
                    : "bg-[#111317] border-white/[0.06] hover:border-white/[0.14]"
                }`}
              >
                <span
                  className={`px-1.5 py-0.5 rounded font-bold ${
                    s.role === "TARGET"
                      ? "bg-sky-500/15 text-sky-300"
                      : "bg-amber-500/15 text-amber-300"
                  }`}
                >
                  {s.sensor_id}
                </span>

                <input
                  type="text"
                  aria-label={`${s.sensor_id} label`}
                  value={s.label}
                  onChange={(e) =>
                    onMeshSensorsChange(
                      meshSensors.map((item) =>
                        item.sensor_id === s.sensor_id ? { ...item, label: e.target.value } : item,
                      ),
                    )
                  }
                  className="w-28 bg-[#09090b] border border-white/[0.08] rounded px-1.5 py-0.5 text-zinc-200 font-sans"
                />

                <select
                  aria-label={`${s.sensor_id} role`}
                  value={s.role}
                  onChange={(e) => {
                    const role = e.target.value as SensorRoleV2;
                    onMeshSensorsChange(
                      meshSensors.map((item) =>
                        item.sensor_id === s.sensor_id ? { ...item, role } : item,
                      ),
                    );
                  }}
                  className="bg-[#09090b] border border-white/[0.08] rounded px-1.5 py-0.5 text-zinc-200"
                >
                  <option value="TARGET">TARGET</option>
                  <option value="STATIC_ANCHOR">STATIC_ANCHOR</option>
                </select>

                <select
                  aria-label={`${s.sensor_id} plane relation`}
                  data-testid={`mesh-plane-select-${s.sensor_id}`}
                  value={s.plane_relation}
                  onChange={(e) => {
                    const pr = e.target.value as PlaneRelationV2;
                    onMeshSensorsChange(
                      meshSensors.map((item) =>
                        item.sensor_id === s.sensor_id
                          ? {
                              ...item,
                              plane_relation: pr,
                              depth_ratio_za_over_zt:
                                pr === "OFF_PLANE_KNOWN_DEPTH"
                                  ? (item.depth_ratio_za_over_zt ?? 1.0)
                                  : null,
                            }
                          : item,
                      ),
                    );
                  }}
                  className="bg-[#09090b] border border-white/[0.08] rounded px-1.5 py-0.5 text-zinc-200"
                >
                  <option value="COPLANAR_VERIFIED">COPLANAR_VERIFIED</option>
                  <option value="OFF_PLANE_KNOWN_DEPTH">OFF_PLANE_KNOWN_DEPTH</option>
                  <option value="UNKNOWN_DEPTH">UNKNOWN_DEPTH</option>
                </select>

                {s.plane_relation === "OFF_PLANE_KNOWN_DEPTH" && (
                  <input
                    type="number"
                    step="0.05"
                    min="0.1"
                    title="Za / Zt depth ratio"
                    aria-label={`${s.sensor_id} depth ratio`}
                    value={s.depth_ratio_za_over_zt ?? 1.0}
                    onChange={(e) =>
                      onMeshSensorsChange(
                        meshSensors.map((item) =>
                          item.sensor_id === s.sensor_id
                            ? {
                                ...item,
                                depth_ratio_za_over_zt: Number(e.target.value) || 1.0,
                              }
                            : item,
                        ),
                      )
                    }
                    className="w-16 bg-[#09090b] border border-amber-500/30 rounded px-1.5 py-0.5 text-amber-200"
                  />
                )}

                <select
                  aria-label={`${s.sensor_id} tracker algorithm`}
                  value={s.tracker_algo}
                  onChange={(e) => {
                    const algo = e.target.value as TrackerAlgoV2;
                    onMeshSensorsChange(
                      meshSensors.map((item) =>
                        item.sensor_id === s.sensor_id ? { ...item, tracker_algo: algo } : item,
                      ),
                    );
                  }}
                  className="bg-[#09090b] border border-white/[0.08] rounded px-1.5 py-0.5 text-zinc-300"
                >
                  <option value="AUTO">AUTO</option>
                  <option value="ICGN_2D">ICGN_2D</option>
                  <option value="DIRECTIONAL_1D">DIRECTIONAL_1D</option>
                  <option value="UPSAMPLED_ZNCC">UPSAMPLED_ZNCC</option>
                </select>

                {tex && (
                  <span
                    data-testid={`mesh-texture-badge-${s.sensor_id}`}
                    className={`px-1.5 py-0.5 rounded text-[10px] border ${
                      tex.classification === "ICGN_2D"
                        ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25"
                        : tex.classification === "DIRECTIONAL_1D"
                          ? "bg-amber-500/10 text-amber-300 border-amber-500/25"
                          : "bg-rose-500/10 text-rose-300 border-rose-500/25"
                    }`}
                  >
                    {tex.classification}
                  </span>
                )}

                {meshSensors.length > 1 && (
                  <button
                    type="button"
                    aria-label={`Remove sensor ${s.sensor_id}`}
                    onClick={(ev) => {
                      ev.stopPropagation();
                      const filtered = meshSensors.filter((item) => item.sensor_id !== s.sensor_id);
                      onMeshSensorsChange(filtered);
                      if (activeMeshSensorId === s.sensor_id) {
                        onSelectMeshSensor(filtered[0]?.sensor_id || null);
                      }
                    }}
                    className="ml-auto p-1 text-zinc-500 hover:text-rose-400 cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
