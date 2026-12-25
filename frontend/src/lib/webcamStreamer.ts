import { WS_BASE } from "./config";
import type { ROI } from "./types";

export interface WebcamInfo {
  deviceId: string;
  label: string;
  width: number;
  height: number;
  frameRate: number;
}

export class WebcamStreamer {
  private stream: MediaStream | null = null;
  private videoEl: HTMLVideoElement | null = null;
  private offscreenCanvas: HTMLCanvasElement;
  private offscreenCtx: CanvasRenderingContext2D;
  private isStreaming = false;
  private seq = 0;
  private recalibrateRequested = false;
  private animFrameId: number | null = null;
  private videoCallbackId: number | null = null;
  private targetRoi: ROI | null = null;
  private anchorRoi: ROI | null = null;
  private sessionId: string | null = null;

  // Single-pump & monotonic timestamp tracking
  private clockMode: "unresolved" | "mediaTime" | "performanceNow" = "unresolved";
  private probeMediaTime: number | null = null;
  private lastSentMediaTime = -1;
  private lastSentTimestamp = -1;
  private lastRvfTime = 0;
  private ws: WebSocket | null = null;
  private watchdogIntervalId: ReturnType<typeof setInterval> | null = null;

  public onStatsUpdate?: (stats: {
    fps: number;
    droppedFrames: number;
    bufferedAmount: number;
  }) => void;
  public onError?: (error: Error) => void;

  private frameCount = 0;
  private lastStatsTime = performance.now();
  private droppedFrames = 0;

  constructor() {
    this.offscreenCanvas = document.createElement("canvas");
    const ctx = this.offscreenCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("Could not create 2D canvas context");
    this.offscreenCtx = ctx;
  }

  async openCamera(deviceId?: string): Promise<MediaStream> {
    this.stopCamera();

    const constraints: MediaStreamConstraints = {
      audio: false,
      video: {
        deviceId: deviceId ? { exact: deviceId } : undefined,
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 60 },
      },
    };

    try {
      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
      return this.stream;
    } catch (err: unknown) {
      const errObj =
        typeof err === "object" && err !== null
          ? (err as { message?: string; name?: string })
          : {};
      let friendly = errObj.message || "Could not access camera";
      if (errObj.name === "NotAllowedError" || errObj.name === "PermissionDeniedError") {
        friendly = "Camera access denied. Please grant permission in browser settings.";
      } else if (errObj.name === "NotFoundError" || errObj.name === "DevicesNotFoundError") {
        friendly = "No camera found on this device.";
      } else if (errObj.name === "NotReadableError" || errObj.name === "TrackStartError") {
        friendly = "Camera is currently locked by another application.";
      }
      const wrapped = new Error(friendly);
      this.onError?.(wrapped);
      throw wrapped;
    }
  }

  attachVideoElement(video: HTMLVideoElement) {
    this.videoEl = video;
    if (this.stream) {
      video.srcObject = this.stream;
      video.play().catch(() => {});
    }
  }

  getTrackSettings(): WebcamInfo | null {
    if (!this.stream) return null;
    const track = this.stream.getVideoTracks()[0];
    if (!track) return null;
    const s = track.getSettings();
    return {
      deviceId: s.deviceId || "",
      label: track.label || "Default Camera",
      width: s.width || 1280,
      height: s.height || 720,
      frameRate: s.frameRate || 30,
    };
  }

  startStreaming(sessionId: string, targetRoi: ROI, anchorRoi: ROI) {
    if (!this.stream || !this.videoEl) {
      throw new Error("Camera not initialized");
    }

    this.sessionId = sessionId;
    this.targetRoi = targetRoi;
    this.anchorRoi = anchorRoi;
    this.seq = 0;
    this.droppedFrames = 0;
    this.frameCount = 0;
    this.lastStatsTime = performance.now();
    this.clockMode = "unresolved";
    this.probeMediaTime = null;
    this.lastSentMediaTime = -1;
    this.lastSentTimestamp = -1;
    this.lastRvfTime = performance.now();

    const wsUrl = `${WS_BASE}/ws/v1/sessions/${sessionId}/ingest`;
    this.ws = new WebSocket(wsUrl);
    this.ws.binaryType = "arraybuffer";

    this.ws.onopen = () => {
      this.isStreaming = true;
      this.scheduleNextFrame();
    };

    this.ws.onerror = () => {
      this.onError?.(new Error("Webcam WebSocket error"));
    };

    this.ws.onclose = () => {
      this.isStreaming = false;
      this.clearWatchdog();
    };
  }

  updateROIs(targetRoi: ROI, anchorRoi: ROI) {
    this.targetRoi = targetRoi;
    this.anchorRoi = anchorRoi;
  }

  triggerNextFrameRecalibrate() {
    this.recalibrateRequested = true;
  }

  private clearWatchdog() {
    if (this.watchdogIntervalId !== null) {
      clearInterval(this.watchdogIntervalId);
      this.watchdogIntervalId = null;
    }
  }

  private scheduleNextFrame() {
    if (!this.isStreaming || !this.videoEl) return;

    if (typeof this.videoEl.requestVideoFrameCallback === "function") {
      this.videoCallbackId = this.videoEl.requestVideoFrameCallback(
        (now: DOMHighResTimeStamp, metadata: VideoFrameCallbackMetadata) => {
          this.videoCallbackId = null;
          this.lastRvfTime = performance.now();
          this.handleFrameDelivery(now, metadata);
          if (this.isStreaming) {
            this.scheduleNextFrame();
          }
        }
      );

      // Single active pump: only trigger fallback if requestVideoFrameCallback hasn't fired for >500ms
      if (!this.watchdogIntervalId) {
        this.watchdogIntervalId = setInterval(() => {
          if (!this.isStreaming) {
            this.clearWatchdog();
            return;
          }
          if (performance.now() - this.lastRvfTime > 500) {
            this.handleFrameDelivery(performance.now(), null);
          }
        }, 200);
      }
    } else {
      this.animFrameId = requestAnimationFrame((now: number) => {
        this.animFrameId = null;
        this.handleFrameDelivery(now, null);
        if (this.isStreaming) {
          this.scheduleNextFrame();
        }
      });
    }
  }

  private handleFrameDelivery(now: number, metadata?: VideoFrameCallbackMetadata | null) {
    if (!this.isStreaming || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;

    let timestamp: number;

    if (this.clockMode === "unresolved") {
      const mt = metadata?.mediaTime;
      if (typeof mt === "number" && Number.isFinite(mt)) {
        if (this.probeMediaTime === null) {
          // Hold 1 frame to verify whether metadata.mediaTime advances monotonically or stays frozen at 0
          this.probeMediaTime = mt;
          return;
        }
        if (mt > this.probeMediaTime + 1e-6) {
          this.clockMode = "mediaTime";
          this.lastSentMediaTime = this.probeMediaTime;
        } else {
          this.clockMode = "performanceNow";
        }
      } else {
        this.clockMode = "performanceNow";
      }
    }

    if (this.clockMode === "mediaTime") {
      const mt = metadata?.mediaTime;
      // Deduplicate identical metadata.mediaTime (skip if mediaTime <= lastSentMediaTime + 1e-6)
      if (typeof mt !== "number" || !Number.isFinite(mt) || mt <= this.lastSentMediaTime + 1e-6) {
        return;
      }
      this.lastSentMediaTime = mt;
      timestamp = mt;
    } else {
      // performanceNow clock mode (monotonically advancing)
      const t = now / 1000.0;
      if (t <= this.lastSentTimestamp) {
        timestamp = this.lastSentTimestamp + 1e-4;
      } else {
        timestamp = t;
      }
    }

    this.lastSentTimestamp = timestamp;
    this.processFrame(timestamp);
  }

  private processFrame(mediaTime: number) {
    if (!this.isStreaming || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    if (!this.videoEl || !this.targetRoi || !this.anchorRoi) return;

    // Flow control: drop frame locally if client buffer exceeds 1 MB
    if (this.ws.bufferedAmount > 1048576) {
      this.droppedFrames++;
      return;
    }

    const tx = Math.max(0, Math.floor(this.targetRoi.x));
    const ty = Math.max(0, Math.floor(this.targetRoi.y));
    const tw = Math.floor(this.targetRoi.width);
    const th = Math.floor(this.targetRoi.height);
    const ax = Math.max(0, Math.floor(this.anchorRoi.x));
    const ay = Math.max(0, Math.floor(this.anchorRoi.y));
    const aw = Math.floor(this.anchorRoi.width);
    const ah = Math.floor(this.anchorRoi.height);

    if (tw <= 0 || th <= 0 || aw <= 0 || ah <= 0) return;

    const minX = Math.min(tx, ax);
    const minY = Math.min(ty, ay);
    const maxX = Math.max(tx + tw, ax + aw);
    const maxY = Math.max(ty + th, ay + ah);
    const spanW = maxX - minX;
    const spanH = maxY - minY;

    // Resize canvas only when needed
    if (this.offscreenCanvas.width < spanW || this.offscreenCanvas.height < spanH) {
      this.offscreenCanvas.width = Math.max(this.offscreenCanvas.width, spanW);
      this.offscreenCanvas.height = Math.max(this.offscreenCanvas.height, spanH);
    }

    // Single drawImage + single getImageData readback covering both Target and Anchor ROIs
    this.offscreenCtx.drawImage(
      this.videoEl,
      minX,
      minY,
      spanW,
      spanH,
      0,
      0,
      spanW,
      spanH
    );
    const spanData = this.offscreenCtx.getImageData(0, 0, spanW, spanH).data;

    const targetGray = new Uint8Array(tw * th);
    const txOff = tx - minX;
    const tyOff = ty - minY;
    for (let row = 0; row < th; row++) {
      let srcIdx = ((tyOff + row) * spanW + txOff) * 4;
      let dstIdx = row * tw;
      for (let col = 0; col < tw; col++, srcIdx += 4, dstIdx++) {
        targetGray[dstIdx] = Math.round(
          0.299 * spanData[srcIdx] +
          0.587 * spanData[srcIdx + 1] +
          0.114 * spanData[srcIdx + 2]
        );
      }
    }

    const anchorGray = new Uint8Array(aw * ah);
    const axOff = ax - minX;
    const ayOff = ay - minY;
    for (let row = 0; row < ah; row++) {
      let srcIdx = ((ayOff + row) * spanW + axOff) * 4;
      let dstIdx = row * aw;
      for (let col = 0; col < aw; col++, srcIdx += 4, dstIdx++) {
        anchorGray[dstIdx] = Math.round(
          0.299 * spanData[srcIdx] +
          0.587 * spanData[srcIdx + 1] +
          0.114 * spanData[srcIdx + 2]
        );
      }
    }

    // 3. Assemble binary packet: 24-byte header + target + anchor
    const totalBytes = 24 + targetGray.length + anchorGray.length;
    const buffer = new ArrayBuffer(totalBytes);
    const view = new DataView(buffer);
    const payload = new Uint8Array(buffer);

    let flags = 0;
    if (this.recalibrateRequested) {
      flags |= 1; // bit 0 = recalibrate reference
      this.recalibrateRequested = false;
    }

    // Header layout: <dIHHHHI
    view.setFloat64(0, mediaTime, true);
    view.setUint32(8, this.seq++, true);
    view.setUint16(12, tw, true);
    view.setUint16(14, th, true);
    view.setUint16(16, aw, true);
    view.setUint16(18, ah, true);
    view.setUint32(20, flags, true);

    payload.set(targetGray, 24);
    payload.set(anchorGray, 24 + targetGray.length);

    try {
      this.ws.send(buffer);
      this.frameCount++;
    } catch {
      this.droppedFrames++;
    }

    const now = performance.now();
    if (now - this.lastStatsTime >= 1000) {
      const dt = (now - this.lastStatsTime) / 1000;
      this.onStatsUpdate?.({
        fps: Math.round((this.frameCount / dt) * 10) / 10,
        droppedFrames: this.droppedFrames,
        bufferedAmount: this.ws.bufferedAmount,
      });
      this.frameCount = 0;
      this.lastStatsTime = now;
    }
  }

  stopStreaming() {
    this.isStreaming = false;
    this.clearWatchdog();
    if (
      this.videoCallbackId !== null &&
      this.videoEl &&
      typeof this.videoEl.cancelVideoFrameCallback === "function"
    ) {
      try {
        this.videoEl.cancelVideoFrameCallback(this.videoCallbackId);
      } catch {}
      this.videoCallbackId = null;
    }
    if (this.animFrameId !== null) {
      cancelAnimationFrame(this.animFrameId);
      this.animFrameId = null;
    }
    if (this.ws) {
      try {
        this.ws.close();
      } catch {}
      this.ws = null;
    }
  }

  stopCamera() {
    this.stopStreaming();
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.videoEl) {
      this.videoEl.srcObject = null;
    }
  }
}

type VideoWithFrameCallback = HTMLVideoElement & {
  requestVideoFrameCallback?: (
    cb: (now: DOMHighResTimeStamp, meta: { mediaTime?: number }) => void,
  ) => number;
  cancelVideoFrameCallback?: (id: number) => void;
};

export class MeshWebcamStreamer {
  private stream: MediaStream | null = null;
  private videoEl: VideoWithFrameCallback | null = null;
  private offscreenCanvas: HTMLCanvasElement | null = null;
  private offscreenCtx: CanvasRenderingContext2D | null = null;
  private isStreaming = false;
  private animFrameId: number | null = null;
  private videoCallbackId: number | null = null;
  private isEncoding = false;
  private recalibrateRequested = false;

  private frameCount = 0;
  private droppedFrames = 0;
  private lastStatsTime = 0;
  private lastPushTime = 0;
  private lastSentTimestamp = -1;
  private maxFpsCap: number | null = null;
  private maxWidthCap: number | null = null;
  private binarySender: ((buf: ArrayBuffer) => { sent: boolean; bufferedAmount: number }) | null = null;

  public onStatsUpdate?: (stats: {
    fps: number;
    droppedFrames: number;
    bufferedAmount: number;
  }) => void;
  public onStreamError?: (msg: string) => void;

  static async enumerateCameras(): Promise<Array<{ deviceId: string; label: string }>> {
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.enumerateDevices) {
      return [];
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices
        .filter((d) => d.kind === "videoinput")
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label || `Camera ${idx + 1}`,
        }));
    } catch {
      return [];
    }
  }

  hasActiveStream(): boolean {
    if (!this.stream) return false;
    return this.stream.getVideoTracks().some((t) => t.readyState === "live");
  }

  private ensureCanvas(): boolean {
    if (typeof document === "undefined") return false;
    if (!this.offscreenCanvas) {
      this.offscreenCanvas = document.createElement("canvas");
      this.offscreenCtx = this.offscreenCanvas.getContext("2d", {
        willReadFrequently: false,
      });
    }
    return this.offscreenCtx !== null;
  }

  async openCamera(
    deviceId?: string,
    opts?: {
      maxWidth?: number;
      maxHeight?: number;
      maxFps?: number;
      facingMode?: "environment" | "user";
    },
  ): Promise<MediaStream> {
    this.stopCamera();
    const targetW = opts?.maxWidth ? Math.min(1280, opts.maxWidth) : 1280;
    const targetH = opts?.maxHeight ? Math.min(720, opts.maxHeight) : 720;
    const targetFps = opts?.maxFps ? Math.min(30, opts.maxFps) : 30;
    const videoConstraint: MediaTrackConstraints = {
      width: { ideal: targetW },
      height: { ideal: targetH },
      frameRate: { ideal: targetFps },
    };
    if (deviceId) {
      videoConstraint.deviceId = { exact: deviceId };
    } else if (opts?.facingMode) {
      videoConstraint.facingMode = { ideal: opts.facingMode };
    }
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraint,
        audio: false,
      });
    } catch (err: unknown) {
      const name =
        typeof err === "object" && err !== null && "name" in err
          ? String((err as { name?: unknown }).name)
          : "";
      if (name === "OverconstrainedError" || name === "ConstraintNotSatisfiedError") {
        // Fallback cleanly for strict mobile/Safari camera drivers
        stream = await navigator.mediaDevices.getUserMedia({
          video: opts?.facingMode ? { facingMode: { ideal: opts.facingMode } } : true,
          audio: false,
        });
      } else {
        throw err;
      }
    }
    this.stream = stream;
    if (this.videoEl) {
      this.videoEl.srcObject = stream;
      await this.videoEl.play().catch(() => {});
    }
    return stream;
  }

  attachVideoElement(video: HTMLVideoElement) {
    this.videoEl = video;
    if (this.stream) {
      video.srcObject = this.stream;
      video.play().catch(() => {});
    }
  }

  getTrackSettings(): WebcamInfo | null {
    if (!this.stream) return null;
    const track = this.stream.getVideoTracks()[0];
    if (!track) return null;
    const settings = track.getSettings();
    const vw = this.videoEl?.videoWidth || settings.width || 640;
    const vh = this.videoEl?.videoHeight || settings.height || 480;
    return {
      deviceId: settings.deviceId || "",
      label: track.label || "Camera",
      width: vw,
      height: vh,
      frameRate: settings.frameRate || 30,
    };
  }

  captureSnapshotDataUrl(): { dataUrl: string; width: number; height: number } | null {
    if (!this.videoEl || this.videoEl.readyState < 2 || !this.ensureCanvas()) {
      return null;
    }
    const vw = this.videoEl.videoWidth || 1280;
    const vh = this.videoEl.videoHeight || 720;
    if (!this.offscreenCanvas || !this.offscreenCtx || vw <= 0 || vh <= 0) {
      return null;
    }
    this.offscreenCanvas.width = vw;
    this.offscreenCanvas.height = vh;
    this.offscreenCtx.drawImage(this.videoEl, 0, 0, vw, vh);
    return {
      dataUrl: this.offscreenCanvas.toDataURL("image/jpeg", 0.9),
      width: vw,
      height: vh,
    };
  }

  requestRecalibration() {
    this.recalibrateRequested = true;
  }

  startStreaming(
    binarySender: (buf: ArrayBuffer) => { sent: boolean; bufferedAmount: number },
    opts?: { maxFps?: number; maxWidth?: number },
  ) {
    this.stopStreaming();
    this.binarySender = binarySender;
    this.maxFpsCap = opts?.maxFps && opts.maxFps > 0 ? opts.maxFps : null;
    this.maxWidthCap = opts?.maxWidth && opts.maxWidth > 0 ? opts.maxWidth : null;
    this.lastPushTime = 0;
    this.lastSentTimestamp = -1;
    this.isStreaming = true;
    this.frameCount = 0;
    this.droppedFrames = 0;
    this.isEncoding = false;
    this.lastStatsTime = performance.now();

    const pump = (now: DOMHighResTimeStamp) => {
      if (!this.isStreaming) return;
      // Always use strictly monotonic high-resolution wall clock so Safari/mobile
      // browsers with frozen metadata.mediaTime=0 never stall backend ingestion.
      const rawSec = (Number.isFinite(now) && now > 0 ? now : performance.now()) / 1000.0;
      const mediaTime =
        this.lastSentTimestamp >= 0 && rawSec <= this.lastSentTimestamp
          ? this.lastSentTimestamp + 1e-3
          : rawSec;

      this.encodeAndPushFrame(mediaTime);

      if (this.videoEl?.requestVideoFrameCallback) {
        this.videoCallbackId = this.videoEl.requestVideoFrameCallback(
          (cbNow: DOMHighResTimeStamp) => pump(cbNow),
        );
      } else {
        this.animFrameId = requestAnimationFrame((rafNow) => pump(rafNow));
      }
    };

    if (this.videoEl?.requestVideoFrameCallback) {
      this.videoCallbackId = this.videoEl.requestVideoFrameCallback(
        (cbNow: DOMHighResTimeStamp) => pump(cbNow),
      );
    } else {
      this.animFrameId = requestAnimationFrame((rafNow) => pump(rafNow));
    }
  }

  private encodeAndPushFrame(mediaTime: number) {
    if (
      !this.isStreaming ||
      !this.binarySender ||
      !this.videoEl ||
      this.videoEl.readyState < 2 ||
      this.isEncoding ||
      !this.ensureCanvas() ||
      !this.offscreenCanvas ||
      !this.offscreenCtx
    ) {
      return;
    }
    const vw = this.videoEl.videoWidth || 1280;
    const vh = this.videoEl.videoHeight || 720;
    if (vw <= 0 || vh <= 0) return;

    const nowMs = performance.now();
    // Phase-locked 0.82 tolerance prevents 30 FPS -> 15 FPS beat-frequency skipping
    // (66.4 ms camera frames never miss a 66.67 ms cap and fall to 99.8 ms / 10 FPS).
    const minIntervalMs = this.maxFpsCap ? (1000 / this.maxFpsCap) * 0.82 : 0;
    if (minIntervalMs > 0 && this.lastPushTime > 0 && nowMs - this.lastPushTime < minIntervalMs) {
      return;
    }
    this.lastPushTime = nowMs;
    this.lastSentTimestamp = mediaTime;

    const outW = this.maxWidthCap && vw > this.maxWidthCap ? this.maxWidthCap : vw;
    const outH = Math.max(2, Math.round((vh * outW) / vw));

    if (this.offscreenCanvas.width !== outW || this.offscreenCanvas.height !== outH) {
      this.offscreenCanvas.width = outW;
      this.offscreenCanvas.height = outH;
    }

    this.offscreenCtx.drawImage(this.videoEl, 0, 0, outW, outH);
    this.isEncoding = true;
    const flags = this.recalibrateRequested ? 1 : 0;
    this.recalibrateRequested = false;

    this.offscreenCanvas.toBlob(
      async (blob) => {
        try {
          if (!blob || !this.isStreaming || !this.binarySender) {
            return;
          }
          const jpegArr = new Uint8Array(await blob.arrayBuffer());
          const packet = new ArrayBuffer(12 + jpegArr.byteLength);
          const view = new DataView(packet);
          view.setFloat64(0, mediaTime, true);
          view.setUint32(8, flags, true);
          new Uint8Array(packet, 12).set(jpegArr);

          const res = this.binarySender(packet);
          if (res.sent) {
            this.frameCount++;
          } else {
            this.droppedFrames++;
          }

          const now = performance.now();
          if (now - this.lastStatsTime >= 1000) {
            const dt = (now - this.lastStatsTime) / 1000;
            this.onStatsUpdate?.({
              fps: Math.round((this.frameCount / dt) * 10) / 10,
              droppedFrames: this.droppedFrames,
              bufferedAmount: res.bufferedAmount,
            });
            this.frameCount = 0;
            this.lastStatsTime = now;
          }
        } catch (err: unknown) {
          this.onStreamError?.(
            err instanceof Error ? err.message : "Webcam JPEG send error",
          );
        } finally {
          this.isEncoding = false;
        }
      },
      "image/jpeg",
      0.72,
    );
  }

  stopStreaming() {
    this.isStreaming = false;
    this.binarySender = null;
    if (this.videoCallbackId !== null && this.videoEl?.cancelVideoFrameCallback) {
      try {
        this.videoEl.cancelVideoFrameCallback(this.videoCallbackId);
      } catch {}
      this.videoCallbackId = null;
    }
    if (this.animFrameId !== null) {
      cancelAnimationFrame(this.animFrameId);
      this.animFrameId = null;
    }
  }

  stopCamera() {
    this.stopStreaming();
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.videoEl) {
      this.videoEl.srcObject = null;
    }
  }
}
