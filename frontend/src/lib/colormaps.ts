/**
 * Perceptually uniform scientific colormaps and Okabe-Ito categorical palette.
 * - Crameri `vik`: symmetric diverging colormap (blue <-> neutral <-> vermilion)
 * - Crameri `oslo`: sequential luminance colormap (obsidian -> steel blue -> ice white)
 * - Okabe-Ito: colorblind-safe discrete channel traces (M <= 8)
 */

export type RgbTriple = readonly [number, number, number];

const VIK_STOPS: ReadonlyArray<readonly [number, RgbTriple]> = [
  [0.0, [0, 18, 97]],
  [0.1, [2, 48, 121]],
  [0.2, [15, 89, 146]],
  [0.3, [61, 134, 173]],
  [0.4, [131, 181, 203]],
  [0.48, [205, 224, 232]],
  [0.5, [235, 236, 235]],
  [0.52, [236, 221, 211]],
  [0.6, [221, 175, 147]],
  [0.7, [200, 122, 82]],
  [0.8, [173, 71, 33]],
  [0.9, [135, 32, 11]],
  [1.0, [89, 0, 7]],
];

const VIK_OPTICAL_GLOW_STOPS: ReadonlyArray<readonly [number, RgbTriple]> = [
  [0.0, [29, 78, 216]],     // -1.0 Deep Royal Blue (#1D4ED8)
  [0.28, [56, 189, 248]],   // -0.44 Luminous Sky Cyan (#38BDF8)
  [0.48, [186, 230, 253]],  // near 0- fade
  [0.5, [248, 250, 252]],   // 0.0 zero center (alpha=0)
  [0.52, [254, 215, 170]],  // near 0+ fade
  [0.72, [251, 146, 60]],   // +0.44 Vivid Orange (#FB923C)
  [1.0, [220, 38, 38]],     // +1.0 Crimson Vermilion (#DC2626)
];

const AMPLITUDE_OPTICAL_STOPS: ReadonlyArray<readonly [number, RgbTriple]> = [
  [0.0, [13, 148, 136]],    // Rest -> quiet structural teal (#0D9488, fades out at 0)
  [0.35, [20, 184, 166]],   // Moderate flexing teal (#14B8A6)
  [0.68, [34, 211, 238]],   // Elevated electric cyan (#22D3EE)
  [1.0, [245, 158, 11]],    // Peak hotspot warm amber (#F59E0B)
];

const OSLO_STOPS: ReadonlyArray<readonly [number, RgbTriple]> = [
  [0.0, [1, 1, 1]],
  [0.12, [13, 25, 42]],
  [0.25, [22, 49, 80]],
  [0.38, [31, 75, 120]],
  [0.5, [47, 102, 154]],
  [0.62, [77, 132, 180]],
  [0.75, [118, 164, 203]],
  [0.88, [179, 207, 228]],
  [1.0, [255, 255, 255]],
];

function buildLut256(stops: ReadonlyArray<readonly [number, RgbTriple]>): Uint8Array {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let hi = stops.length - 1;
    for (let k = 1; k < stops.length; k++) {
      if (t <= stops[k][0]) {
        hi = k;
        break;
      }
    }
    const lo = Math.max(0, hi - 1);
    const [t0, c0] = stops[lo];
    const [t1, c1] = stops[hi];
    const span = t1 - t0;
    const f = span > 1e-9 ? Math.max(0, Math.min(1, (t - t0) / span)) : 0;
    const base = i * 3;
    lut[base] = Math.round(c0[0] + (c1[0] - c0[0]) * f);
    lut[base + 1] = Math.round(c0[1] + (c1[1] - c0[1]) * f);
    lut[base + 2] = Math.round(c0[2] + (c1[2] - c0[2]) * f);
  }
  return lut;
}

export const VIK_LUT_256 = buildLut256(VIK_STOPS);
export const VIK_OPTICAL_GLOW_LUT_256 = buildLut256(VIK_OPTICAL_GLOW_STOPS);
export const AMPLITUDE_OPTICAL_LUT_256 = buildLut256(AMPLITUDE_OPTICAL_STOPS);
export const OSLO_LUT_256 = buildLut256(OSLO_STOPS);

export function sampleColormapLut(lut: Uint8Array, t01: number): RgbTriple {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t01) ? t01 : 0));
  const idx = Math.min(255, Math.max(0, Math.round(clamped * 255))) * 3;
  return [lut[idx], lut[idx + 1], lut[idx + 2]];
}

export function sampleVikCss(t01: number, alpha = 1): string {
  const [r, g, b] = sampleColormapLut(VIK_LUT_256, t01);
  return alpha >= 1 ? `rgb(${r}, ${g}, ${b})` : `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export function sampleOsloCss(t01: number, alpha = 1): string {
  const [r, g, b] = sampleColormapLut(OSLO_LUT_256, t01);
  return alpha >= 1 ? `rgb(${r}, ${g}, ${b})` : `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/** Okabe-Ito CVD-safe categorical palette ordered for crisp contrast on dark/light charts. */
export const OKABE_ITO_PALETTE: ReadonlyArray<string> = [
  "#56B4E9", // Sky blue
  "#E69F00", // Warm amber
  "#009E73", // Bluish green
  "#CC79A7", // Reddish purple
  "#0072B2", // Deep ocean blue
  "#D55E00", // Vermilion
  "#F0E442", // Yellow
  "#94A3B8", // Cool slate fallback
];

export const SEMANTIC_COLORS = {
  valid: "#10B981",
  degraded: "#F59E0B",
  anchor: "#F59E0B",
  rejected: "#64748B",
  faultDark: "#EF4444",
  faultLight: "#D6451D",
  telemetry: "#38BDF8",
} as const;
