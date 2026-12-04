"use client";

import React, { useId } from "react";
import type {
  CalibrationLevelV2,
  MeshSensorSummaryEntryV2,
  UncertaintyBudgetV2,
} from "@/lib/types";
import { AlertTriangle, CheckCircle2, XCircle } from "lucide-react";

interface MeshChannelTableProps {
  sensors: MeshSensorSummaryEntryV2[];
  uncertaintyBudgets: Record<string, UncertaintyBudgetV2>;
  calibrationLevel?: CalibrationLevelV2 | null;
  selectedSensorId?: string | null;
  onSelectSensor?: (sensorId: string) => void;
}

export const MeshChannelTable: React.FC<MeshChannelTableProps> = ({
  sensors,
  uncertaintyBudgets,
  calibrationLevel,
  selectedSensorId,
  onSelectSensor,
}) => {
  const captionId = useId();
  const isCalibrated =
    calibrationLevel === "PLANAR_CALIBRATED" || calibrationLevel === "SCALAR_LEGACY";

  if (!sensors || sensors.length === 0) {
    return null;
  }

  return (
    <div className="bg-[#111317] border border-white/[0.08] rounded-xl p-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-2.5">
        <h3 id={captionId} className="text-xs font-semibold text-white">
          Virtual Sensor Mesh Channels ({sensors.length})
        </h3>
        <span className="text-[11px] text-zinc-400 font-mono">
          {isCalibrated
            ? "Calibrated physical units (mm / µm) + pixel backup"
            : "Unscaled pixel displacement units (px)"}
        </span>
      </div>

      <div
        tabIndex={0}
        role="region"
        aria-labelledby={captionId}
        className="overflow-x-auto max-w-full"
      >
        <table
          data-testid="mesh-channel-table"
          className="w-full text-left border-collapse font-mono text-[11px]"
        >
          <caption className="sr-only">
            Per-sensor DOF mode, tracking validity, peak frequency, RMS displacement, and expanded 95% uncertainty.
          </caption>
          <thead>
            <tr className="text-zinc-400 border-b border-white/[0.08] text-[10px] uppercase tracking-wider">
              <th scope="col" className="py-2 px-2.5 sticky left-0 bg-[#111317]">
                Sensor
              </th>
              <th scope="col" className="py-2 px-2.5">Role / Plane</th>
              <th scope="col" className="py-2 px-2.5">DOF &amp; Algo</th>
              <th scope="col" className="py-2 px-2.5">Valid Frames</th>
              <th scope="col" className="py-2 px-2.5">Peak Freq</th>
              <th scope="col" className="py-2 px-2.5">RMS Amp</th>
              <th scope="col" className="py-2 px-2.5">95% Uncertainty</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/[0.05]">
            {sensors.map((entry) => {
              const spec = entry.spec;
              const budget = uncertaintyBudgets?.[spec.sensor_id];
              const isSelected = selectedSensorId === spec.sensor_id;

              const primaryAxis =
                entry.x_axis &&
                (!entry.y_axis ||
                  entry.x_axis.rms_displacement_px >= entry.y_axis.rms_displacement_px)
                  ? entry.x_axis
                  : entry.y_axis;

              const dofRejected = spec.dof_mode === "REJECTED";
              const validPct = entry.valid_frame_fraction * 100;

              let uncDisplay = "--";
              if (budget) {
                if (budget.u_expanded_95_disp_mm != null && isCalibrated) {
                  uncDisplay = `±${budget.u_expanded_95_disp_mm.toFixed(4)} mm (k=${budget.k_factor.toFixed(2)})`;
                } else {
                  const uCombPx = Math.hypot(
                    budget.u_tracking_px,
                    budget.u_ego_residual_px,
                    budget.u_parallax_px,
                  );
                  uncDisplay = `±${(uCombPx * budget.k_factor).toFixed(4)} px (k=${budget.k_factor.toFixed(2)})`;
                }
              }

              return (
                <tr
                  key={spec.sensor_id}
                  data-testid={`mesh-channel-row-${spec.sensor_id}`}
                  onClick={() => onSelectSensor?.(spec.sensor_id)}
                  className={`transition ${
                    onSelectSensor ? "cursor-pointer hover:bg-white/[0.04]" : ""
                  } ${isSelected ? "bg-sky-500/[0.08]" : ""}`}
                >
                  <th
                    scope="row"
                    className="py-2 px-2.5 sticky left-0 bg-[#111317] font-semibold text-white whitespace-nowrap"
                  >
                    <div className="flex items-center gap-1.5">
                      <span>{spec.sensor_id}</span>
                      {entry.contaminated_anchor && (
                        <span className="px-1.5 py-0.5 rounded bg-rose-500/15 border border-rose-500/30 text-rose-300 text-[9px]">
                          CONTAMINATED
                        </span>
                      )}
                    </div>
                    <span className="block text-[10px] font-sans font-normal text-zinc-400">
                      {spec.label}
                    </span>
                  </th>

                  <td className="py-2 px-2.5 whitespace-nowrap">
                    <span
                      className={`inline-block px-1.5 py-0.5 rounded text-[10px] font-semibold border ${
                        spec.role === "TARGET"
                          ? "bg-sky-500/10 text-sky-300 border-sky-500/25"
                          : "bg-amber-500/10 text-amber-300 border-amber-500/25"
                      }`}
                    >
                      {spec.role}
                    </span>
                    <span className="block text-[10px] text-zinc-400 mt-0.5">
                      {spec.plane_relation}
                    </span>
                  </td>

                  <td className="py-2 px-2.5 whitespace-nowrap">
                    <div className="flex items-center gap-1">
                      {dofRejected ? (
                        <XCircle className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                      ) : spec.dof_mode === "1D_DIRECTIONAL" ? (
                        <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                      ) : (
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                      )}
                      <span
                        className={
                          dofRejected
                            ? "text-rose-300"
                            : spec.dof_mode === "1D_DIRECTIONAL"
                              ? "text-amber-300"
                              : "text-emerald-300"
                        }
                      >
                        {spec.dof_mode}
                      </span>
                    </div>
                    <span className="block text-[10px] text-zinc-400">
                      {entry.texture_score?.classification || spec.tracker_algo}
                    </span>
                    {entry.unobservable_axis_reason && (
                      <span className="block text-[9px] text-amber-400/90">
                        {entry.unobservable_axis_reason}
                      </span>
                    )}
                  </td>

                  <td className="py-2 px-2.5 whitespace-nowrap text-zinc-200 tabular-nums">
                    <div>{validPct.toFixed(0)}%</div>
                    <span className="text-[10px] text-zinc-500">
                      ZNCC {(entry.mean_valid_zncc ?? 0).toFixed(3)}
                    </span>
                  </td>

                  <td className="py-2 px-2.5 whitespace-nowrap text-white tabular-nums">
                    {primaryAxis?.dominant_frequency_hz != null
                      ? `${primaryAxis.dominant_frequency_hz.toFixed(2)} Hz`
                      : "--"}
                  </td>

                  <td className="py-2 px-2.5 whitespace-nowrap tabular-nums">
                    {primaryAxis ? (
                      <>
                        {isCalibrated && primaryAxis.rms_displacement_mm != null ? (
                          <div className="text-emerald-300 font-semibold">
                            {primaryAxis.rms_displacement_mm.toFixed(4)} mm
                            <span className="block text-[10px] text-zinc-400 font-normal">
                              {primaryAxis.rms_displacement_px.toFixed(4)} px
                            </span>
                          </div>
                        ) : (
                          <span className="text-zinc-200">
                            {primaryAxis.rms_displacement_px.toFixed(4)} px
                          </span>
                        )}
                      </>
                    ) : (
                      <span className="text-zinc-500">{entry.spectrum_status}</span>
                    )}
                  </td>

                  <td className="py-2 px-2.5 whitespace-nowrap text-zinc-300 tabular-nums">
                    {uncDisplay}
                    {budget && (
                      <span className="block text-[10px] text-zinc-500">
                        ν_eff={budget.dof_effective.toFixed(1)}
                      </span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
