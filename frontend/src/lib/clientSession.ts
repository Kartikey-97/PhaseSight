const STORAGE_KEY = "phasesight-client-id";
let cachedId: string | null = null;

function generateRandomId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `ps_${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`;
  }
  const rand = Math.random().toString(16).slice(2, 10) + Date.now().toString(16);
  return `ps_${rand.slice(0, 16)}`;
}

/**
 * Return a stable per-browser workspace isolation ID sent as X-PhaseSight-Client
 * (and ?client_id= for media/WebSocket URLs) so concurrent visitors never share runs,
 * uploads, calibrations, baselines, or live streams.
 */
export function getPhaseSightClientId(): string {
  if (cachedId) return cachedId;
  if (typeof window === "undefined") {
    return "ps_ssr";
  }
  try {
    const existing = window.localStorage.getItem(STORAGE_KEY);
    if (existing && /^[A-Za-z0-9_-]{6,64}$/.test(existing)) {
      cachedId = existing;
      return existing;
    }
    const fresh = generateRandomId();
    window.localStorage.setItem(STORAGE_KEY, fresh);
    cachedId = fresh;
    return fresh;
  } catch {
    cachedId = generateRandomId();
    return cachedId;
  }
}

export function clientAuthHeaders(): Record<string, string> {
  return { "X-PhaseSight-Client": getPhaseSightClientId() };
}
