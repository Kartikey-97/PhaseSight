const resolvedApiBase = (
  process.env.NEXT_PUBLIC_API_BASE ||
  process.env.NEXT_PUBLIC_API_BASE_URL ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export const API_BASE = resolvedApiBase;

export const WS_BASE = (
  process.env.NEXT_PUBLIC_WS_BASE ||
  resolvedApiBase.replace(/^https:/, "wss:").replace(/^http:/, "ws:")
).replace(/\/+$/, "");
