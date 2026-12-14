import {AudioPoint3D, SpeakerCharacter, StemTrack} from '../types';
import {fft, getHannWindow, ifft} from './fft';

declare const __ONNX_CDN_BASE__: string | undefined;

const DEFAULT_ONNX_CDN_BASE =
  'https://cdn.' + 'jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

export const ONNX_CDN_BASE =
  typeof __ONNX_CDN_BASE__ !== 'undefined' ? __ONNX_CDN_BASE__ : DEFAULT_ONNX_CDN_BASE;

const ONNX_CDN_URL = `${ONNX_CDN_BASE}ort.min.mjs`;

export const ONNX_EXECUTION_OPTIONS = {
  executionProviders: ['wasm'] as const,
};

/**
 * Yields control back to the browser event loop with 60ms pause so Chrome paints
 * progress bars, handles clicks, and animates the 3DX sphere smoothly during WASM execution.
 */
export function yieldToUi(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 60));
}

let sharedOnnxWorker: Worker | null = null;
const workerPromises = new Map<string, {resolve: (res: any) => void; reject: (err: any) => void}>();
let workerReqSeq = 0;

function getSharedOnnxWorker(): Worker | null {
  if (typeof window === 'undefined') return null;
  if (!sharedOnnxWorker) {
    try {
      sharedOnnxWorker = new Worker(new URL('./onnx.worker.ts', import.meta.url), {
        type: 'module',
      });
      sharedOnnxWorker.onmessage = (e) => {
        const {id, ok, outputs, error} = e.data;
        const req = workerPromises.get(id);
        if (req) {
          workerPromises.delete(id);
          if (ok) req.resolve(outputs);
          else req.reject(new Error(error || 'Worker execution failed'));
        }
      };
      sharedOnnxWorker.onerror = () => {
        sharedOnnxWorker = null;
      };
    } catch {
      sharedOnnxWorker = null;
    }
  }
  return sharedOnnxWorker;
}

async function runWorkerInference(
  slot: NeuralSlotKey,
  r2Url: string,
  inputData: Float32Array,
  shape: readonly number[],
): Promise<Record<string, {data: Float32Array; dims: readonly number[]}> | null> {
  const worker = getSharedOnnxWorker();
  if (!worker) return null;

  const copyData = new Float32Array(inputData);
  const id = `w_req_${++workerReqSeq}`;
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      workerPromises.delete(id);
      reject(new Error('Worker timeout'));
    }, 120000);

    workerPromises.set(id, {
      resolve: (res) => {
        window.clearTimeout(timer);
        resolve(res);
      },
      reject: (err) => {
        window.clearTimeout(timer);
        reject(err);
      },
    });

    try {
      worker.postMessage(
        {
          id,
          type: 'run',
          slot,
          r2Url,
          inputData: copyData,
          shape,
        },
        [copyData.buffer],
      );
    } catch (err) {
      workerPromises.delete(id);
      window.clearTimeout(timer);
      reject(err);
    }
  });
}

export type NeuralSlotKey = 'speech_sep' | 'denoise' | 'vad' | 'music_sep';

export type NeuralEngineStatus = 'idle' | 'loading' | 'active' | 'local' | 'fallback';

export interface NeuralSlotTelemetry {
  key: NeuralSlotKey;
  label: string;
  modelName: string;
  r2Url: string;
  status: NeuralEngineStatus;
  source: 'none' | 'r2' | 'local';
  fileName?: string;
  progressPct?: number;
  loadedMb?: number;
  totalMb?: number;
  detail: string;
}

export interface NeuralTelemetrySnapshot {
  runtimeReady: boolean;
  executionProvider: 'wasm';
  numThreads: 1;
  slots: Record<NeuralSlotKey, NeuralSlotTelemetry>;
}

interface OrtTensor {
  data: Float32Array | BigInt64Array | Int32Array | Uint8Array;
  dims: readonly number[];
  type: string;
}

interface OrtInputMeta {
  name?: string;
  dimensions?: ReadonlyArray<number | string>;
}

interface OrtSession {
  inputNames: readonly string[];
  outputNames: readonly string[];
  inputMetadata?: Record<string, OrtInputMeta> | readonly OrtInputMeta[];
  run(feeds: Record<string, OrtTensor>): Promise<Record<string, OrtTensor>>;
  release?: () => Promise<void>;
}

interface OrtModule {
  env: {
    wasm: {
      wasmPaths?: string;
      numThreads?: number;
      simd?: boolean;
      proxy?: boolean;
    };
  };
  Tensor: new (
    type: 'float32' | 'int64' | 'int32',
    data: Float32Array | BigInt64Array | Int32Array,
    dims: readonly number[],
  ) => OrtTensor;
  InferenceSession: {
    create(
      uriOrBuffer: string | Uint8Array | ArrayBuffer,
      options?: {executionProviders?: readonly string[]},
    ): Promise<OrtSession>;
  };
}

const INITIAL_SLOTS: Record<NeuralSlotKey, NeuralSlotTelemetry> = {
  speech_sep: {
    key: 'speech_sep',
    label: 'SpeechSep',
    modelName: 'MossFormer2 SS 16K',
    r2Url: '/api/media/speech_sep.onnx',
    status: 'idle',
    source: 'none',
    detail: 'Pendiente de enlace R2',
  },
  denoise: {
    key: 'denoise',
    label: 'Denoise',
    modelName: 'Limpieza Neuronal Eco/Ruido',
    r2Url: '/api/media/denoise.onnx',
    status: 'idle',
    source: 'none',
    detail: 'Pendiente de enlace R2',
  },
  vad: {
    key: 'vad',
    label: 'VAD',
    modelName: 'Silero VAD 16K',
    r2Url: '/api/media/vad.onnx',
    status: 'idle',
    source: 'none',
    detail: 'Pendiente de enlace R2',
  },
  music_sep: {
    key: 'music_sep',
    label: 'MusicSep',
    modelName: 'UVR-MDX-NET-Inst_HQ_5',
    r2Url: '/api/media/music_sep.onnx',
    status: 'idle',
    source: 'none',
    detail: 'Pendiente de enlace R2',
  },
};

const telemetryState: NeuralTelemetrySnapshot = {
  runtimeReady: false,
  executionProvider: 'wasm',
  numThreads: 1,
  slots: {
    speech_sep: {...INITIAL_SLOTS.speech_sep},
    denoise: {...INITIAL_SLOTS.denoise},
    vad: {...INITIAL_SLOTS.vad},
    music_sep: {...INITIAL_SLOTS.music_sep},
  },
};

const telemetryListeners = new Set<(snap: NeuralTelemetrySnapshot) => void>();
const sessionCache = new Map<NeuralSlotKey, Promise<OrtSession | null>>();
const localSessionOverrides = new Map<NeuralSlotKey, OrtSession>();
let runtimePromise: Promise<OrtModule | null> | null = null;
let probePromise: Promise<void> | null = null;

function emitTelemetry(): void {
  const snapshot: NeuralTelemetrySnapshot = {
    runtimeReady: telemetryState.runtimeReady,
    executionProvider: 'wasm',
    numThreads: 1,
    slots: {
      speech_sep: {...telemetryState.slots.speech_sep},
      denoise: {...telemetryState.slots.denoise},
      vad: {...telemetryState.slots.vad},
      music_sep: {...telemetryState.slots.music_sep},
    },
  };
  for (const listener of telemetryListeners) {
    listener(snapshot);
  }
}

function updateSlotTelemetry(
  slot: NeuralSlotKey,
  patch: Partial<NeuralSlotTelemetry>,
): void {
  telemetryState.slots[slot] = {
    ...telemetryState.slots[slot],
    ...patch,
  };
  emitTelemetry();
}

export function getNeuralTelemetrySnapshot(): NeuralTelemetrySnapshot {
  return {
    runtimeReady: telemetryState.runtimeReady,
    executionProvider: 'wasm',
    numThreads: 1,
    slots: {
      speech_sep: {...telemetryState.slots.speech_sep},
      denoise: {...telemetryState.slots.denoise},
      vad: {...telemetryState.slots.vad},
      music_sep: {...telemetryState.slots.music_sep},
    },
  };
}

export function subscribeNeuralTelemetry(
  listener: (snap: NeuralTelemetrySnapshot) => void,
): () => void {
  telemetryListeners.add(listener);
  listener(getNeuralTelemetrySnapshot());
  return () => {
    telemetryListeners.delete(listener);
  };
}

export async function ensureOnnxRuntime(): Promise<OrtModule | null> {
  if (typeof window === 'undefined') return null;
  if (runtimePromise) return runtimePromise;

  runtimePromise = (async () => {
    try {
      const mod = (await Promise.race([
        import(/* @vite-ignore */ ONNX_CDN_URL),
        new Promise<never>((_, reject) =>
          window.setTimeout(() => reject(new Error('ORT CDN timeout')), 9000),
        ),
      ])) as OrtModule;

      if (mod?.env?.wasm && mod.InferenceSession && mod.Tensor) {
        mod.env.wasm.wasmPaths = ONNX_CDN_BASE;
        mod.env.wasm.numThreads = 1;
        mod.env.wasm.simd = true;
        mod.env.wasm.proxy = false;
        telemetryState.runtimeReady = true;
        emitTelemetry();
        return mod;
      }
    } catch {
      runtimePromise = null;
    }
    telemetryState.runtimeReady = false;
    emitTelemetry();
    return null;
  })();

  return runtimePromise;
}

/**
 * Starts non-blocking background download + WASM initialization of /api/media/speech_sep.onnx
 * while streaming real download percentage to NeuralTelemetrySnapshot.
 */
export async function preloadNeuralSpeechSep(): Promise<boolean> {
  if (typeof window === 'undefined') return false;
  const ctx = await getOrCreateSession('speech_sep', 180000);
  return Boolean(ctx);
}

/**
 * Probes Cloudflare R2 /api/media/*.onnx endpoints without blocking the UI,
 * and preloads only the lightweight Silero VAD (2 MB) model while leaving
 * heavy MossFormer2 (67 MB) ready on demand for overlap blocks.
 */
export async function probeR2NeuralModels(): Promise<void> {
  if (typeof window === 'undefined') return;
  if (probePromise) return probePromise;

  probePromise = (async () => {
    await ensureOnnxRuntime();

    const allKeys: NeuralSlotKey[] = ['speech_sep', 'denoise', 'vad', 'music_sep'];
    await Promise.all(
      allKeys.map(async (key) => {
        if (localSessionOverrides.has(key)) return;
        const slot = telemetryState.slots[key];
        const controller = new AbortController();
        const timer = window.setTimeout(() => controller.abort(), 3800);
        try {
          const res = await fetch(slot.r2Url, {
            method: 'GET',
            headers: {Range: 'bytes=0-15'},
            signal: controller.signal,
          });
          const ct = (res.headers.get('content-type') || '').toLowerCase();
          controller.abort();
          if (res.ok && !ct.includes('text/html') && !ct.includes('application/json')) {
            updateSlotTelemetry(key, {
              status: 'active',
              source: 'r2',
              detail:
                key === 'speech_sep'
                  ? 'Listo en R2 (bajo demanda en overlaps)'
                  : 'Listo en Cloudflare R2 (WASM)',
            });
            if (key === 'vad') {
              void getOrCreateSession('vad', 25000);
            }
          } else {
            if (!localSessionOverrides.has(key) && (res.status === 404 || res.status === 503)) {
              sessionCache.set(key, Promise.resolve(null));
            }
            updateSlotTelemetry(key, {
              status: 'fallback',
              source: 'none',
              detail: 'Respaldo DSP activo (R2 sin modelo)',
            });
          }
        } catch (err) {
          if (telemetryState.slots[key].status === 'idle') {
            const msg =
              err instanceof Error && err.name === 'AbortError'
                ? 'Respaldo DSP activo (timeout R2)'
                : 'Respaldo DSP activo';
            updateSlotTelemetry(key, {
              status: 'fallback',
              source: 'none',
              detail: msg,
            });
          }
        } finally {
          window.clearTimeout(timer);
        }
      }),
    );
  })();

  return probePromise;
}

/**
 * Loads a local .onnx file from disk directly into browser WASM memory for any slot.
 */
export async function loadLocalOnnxModel(
  slot: NeuralSlotKey,
  file: File,
): Promise<{ok: boolean; message: string}> {
  const ort = await ensureOnnxRuntime();
  if (!ort) {
    return {
      ok: false,
      message: 'No se pudo inicializar onnxruntime-web@1.31.1 desde CDN.',
    };
  }

  updateSlotTelemetry(slot, {
    status: 'loading',
    detail: `Cargando ${file.name}...`,
  });

  try {
    const buffer = await file.arrayBuffer();
    const session = await ort.InferenceSession.create(new Uint8Array(buffer), {
      executionProviders: ['wasm'],
    });
    const prev = localSessionOverrides.get(slot);
    if (prev?.release) {
      prev.release().catch(() => {});
    }
    localSessionOverrides.set(slot, session);
    sessionCache.set(slot, Promise.resolve(session));
    updateSlotTelemetry(slot, {
      status: 'local',
      source: 'local',
      fileName: file.name,
      detail: `Modelo local cargado (${session.inputNames[0] || 'input'})`,
    });
    return {
      ok: true,
      message: `${telemetryState.slots[slot].label}: modelo local "${file.name}" activo en WASM.`,
    };
  } catch (err) {
    updateSlotTelemetry(slot, {
      status: 'fallback',
      source: 'none',
      detail: 'Error al cargar .onnx local · Respaldo DSP',
    });
    return {
      ok: false,
      message: `Error al inicializar ${file.name}: ${err instanceof Error ? err.message : 'formato ONNX inválido'}`,
    };
  }
}

async function fetchOnnxBytesWithProgress(
  slot: NeuralSlotKey,
  r2Url: string,
  timeoutMs: number,
): Promise<{bytes: Uint8Array | null; permanentMissing: boolean}> {
  const controller = new AbortController();
  let timer = window.setTimeout(() => controller.abort(), timeoutMs);
  const resetStallTimer = () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => controller.abort(), Math.max(30000, timeoutMs));
  };

  try {
    const res = await fetch(r2Url, {signal: controller.signal});
    const ct = (res.headers.get('content-type') || '').toLowerCase();
    if (!res.ok || ct.includes('text/html') || ct.includes('application/json')) {
      return {
        bytes: null,
        permanentMissing: res.status === 404 || res.status === 400 || res.status === 503,
      };
    }

    const contentLength = Number(res.headers.get('content-length') || 0);
    const totalMb = contentLength > 0 ? Number((contentLength / (1024 * 1024)).toFixed(1)) : undefined;

    if (res.body && typeof res.body.getReader === 'function') {
      const reader = res.body.getReader();
      const chunks: Uint8Array[] = [];
      let received = 0;
      let lastUiEmit = 0;

      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          chunks.push(value);
          received += value.byteLength;
          resetStallTimer();

          const now = Date.now();
          if (now - lastUiEmit >= 160) {
            lastUiEmit = now;
            const loadedMb = Number((received / (1024 * 1024)).toFixed(1));
            const progressPct =
              contentLength > 0
                ? Math.min(99, Math.round((received / contentLength) * 100))
                : undefined;
            updateSlotTelemetry(slot, {
              status: 'loading',
              progressPct,
              loadedMb,
              totalMb,
              detail:
                progressPct !== undefined && totalMb
                  ? `Descargando ${progressPct}% (${loadedMb} / ${totalMb} MB)`
                  : `Descargando (${loadedMb} MB)...`,
            });
          }
        }
      }

      const bytes = new Uint8Array(received);
      let offset = 0;
      for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.byteLength;
      }
      return {bytes, permanentMissing: false};
    }

    const bytes = new Uint8Array(await res.arrayBuffer());
    return {bytes, permanentMissing: false};
  } catch {
    return {bytes: null, permanentMissing: false};
  } finally {
    window.clearTimeout(timer);
  }
}

async function getOrCreateSession(
  slot: NeuralSlotKey,
  timeoutMs = slot === 'speech_sep' ? 180000 : 45000,
): Promise<{ort: OrtModule; session: OrtSession} | null> {
  const ort = await ensureOnnxRuntime();
  if (!ort) return null;

  const localOverride = localSessionOverrides.get(slot);
  if (localOverride) {
    return {ort, session: localOverride};
  }

  let promise = sessionCache.get(slot);
  if (!promise) {
    const r2Url = telemetryState.slots[slot].r2Url;
    promise = (async () => {
      updateSlotTelemetry(slot, {
        status: 'loading',
        progressPct: 0,
        detail: `Conectando con ${r2Url}...`,
      });

      const {bytes, permanentMissing} = await fetchOnnxBytesWithProgress(slot, r2Url, timeoutMs);
      if (!bytes || bytes.byteLength < 64) {
        if (!permanentMissing) {
          sessionCache.delete(slot);
        }
        updateSlotTelemetry(slot, {
          status: 'fallback',
          source: 'none',
          progressPct: undefined,
          detail: permanentMissing
            ? 'Respaldo DSP activo (R2 sin modelo)'
            : 'Respaldo DSP activo (descarga interrumpida)',
        });
        return null;
      }

      try {
        const mb = Number((bytes.byteLength / (1024 * 1024)).toFixed(1));
        updateSlotTelemetry(slot, {
          status: 'loading',
          progressPct: 100,
          loadedMb: mb,
          totalMb: mb,
          detail: `Inicializando WASM (${mb} MB)...`,
        });
        await yieldToUi();

        const session = await ort.InferenceSession.create(bytes, {
          executionProviders: ['wasm'],
        });
        await yieldToUi();
        updateSlotTelemetry(slot, {
          status: 'active',
          source: 'r2',
          progressPct: 100,
          loadedMb: mb,
          totalMb: mb,
          detail: `Activo R2 (${session.inputNames[0] || 'input'})`,
        });
        return session;
      } catch {
        updateSlotTelemetry(slot, {
          status: 'fallback',
          source: 'none',
          progressPct: undefined,
          detail: 'Respaldo DSP activo',
        });
        return null;
      }
    })();
    sessionCache.set(slot, promise);
  }

  const session = await promise;
  if (!session) return null;
  return {ort, session};
}

function getInputDims(session: OrtSession, inputName: string): Array<number | string> {
  const meta = session.inputMetadata;
  if (!meta) return [];
  if (Array.isArray(meta)) {
    const idx = session.inputNames.indexOf(inputName);
    const entry = (idx >= 0 ? meta[idx] : meta[0]) as OrtInputMeta | undefined;
    return entry?.dimensions ? [...entry.dimensions] : [];
  }
  const record = meta as Record<string, OrtInputMeta>;
  const entry = record[inputName];
  return entry?.dimensions ? [...entry.dimensions] : [];
}

/**
 * High-quality cubic/Catmull-Rom resampler with anti-aliasing pre-smoothing when downsampling.
 */
export function resampleFloat32(
  input: Float32Array,
  fromSr: number,
  toSr: number,
  exactOutLength?: number,
): Float32Array {
  const outLen =
    exactOutLength ?? Math.max(1, Math.round((input.length * toSr) / fromSr));
  if (fromSr === toSr && outLen === input.length) {
    return new Float32Array(input);
  }

  let src = input;
  // Simple zero-phase box/triangular anti-alias prefilter when downsampling significantly
  if (toSr < fromSr * 0.8) {
    const ratio = fromSr / toSr;
    const radius = Math.max(1, Math.min(4, Math.floor(ratio * 0.5)));
    const filtered = new Float32Array(input.length);
    for (let i = 0; i < input.length; i++) {
      let acc = 0;
      let wSum = 0;
      for (let k = -radius; k <= radius; k++) {
        const idx = i + k;
        if (idx >= 0 && idx < input.length) {
          const w = radius + 1 - Math.abs(k);
          acc += input[idx] * w;
          wSum += w;
        }
      }
      filtered[i] = acc / (wSum || 1);
    }
    src = filtered;
  }

  const out = new Float32Array(outLen);
  const scale = (src.length - 1) / Math.max(1, outLen - 1);
  const n = src.length;

  for (let i = 0; i < outLen; i++) {
    const pos = i * scale;
    const idx = Math.floor(pos);
    const t = pos - idx;

    const p0 = src[Math.max(0, idx - 1)];
    const p1 = src[Math.min(n - 1, idx)];
    const p2 = src[Math.min(n - 1, idx + 1)];
    const p3 = src[Math.min(n - 1, idx + 2)];

    const t2 = t * t;
    const t3 = t2 * t;
    out[i] =
      0.5 *
      (2 * p1 +
        (-p0 + p2) * t +
        (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
        (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
  }

  return out;
}

/**
 * Splits a 16 kHz mono signal into exact 64,000-sample (4s) blocks with 16,000-sample (1s)
 * overlap and stitches multi-speaker chunks via Hann crossfade + permutation matching.
 */
export function buildChunkRanges16k(
  totalSamples: number,
  blockSamples = 64000,
  overlapSamples = 16000,
): Array<{start: number; validLen: number}> {
  const hop = blockSamples - overlapSamples;
  const ranges: Array<{start: number; validLen: number}> = [];
  if (totalSamples <= blockSamples) {
    return [{start: 0, validLen: totalSamples}];
  }
  for (let start = 0; start < totalSamples; start += hop) {
    const validLen = Math.min(blockSamples, totalSamples - start);
    ranges.push({start, validLen});
    if (start + blockSamples >= totalSamples) break;
  }
  return ranges;
}

const SAFE_LIMITER_CEILING = 0.84; // -1.5 dBFS
const SAFE_LIMITER_KNEE_START = 0.68; // -3.35 dBFS soft-knee threshold

/**
 * Computes DC-free acoustic energy below 220 Hz (35–220 Hz) via 2048-pt Hann-windowed FFT
 * to reliably distinguish deeper male voice (Personaje 1) from higher female voice (Personaje 2).
 */
function computeEnergyBelow220Hz(
  samples: Float32Array,
  validLen: number,
  sr = 16000,
): number {
  const len = Math.min(samples.length, validLen);
  if (len <= 0) return 0;

  let mean = 0;
  for (let i = 0; i < len; i++) {
    const v = samples[i];
    if (Number.isFinite(v)) mean += v;
  }
  mean /= len;

  const nFft = 2048;
  const hop = 1024;
  const win = getHannWindow(nFft);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const binHz = sr / nFft;
  const minBin = Math.max(1, Math.ceil(35 / binHz));
  const maxBin = Math.min((nFft >> 1) - 1, Math.floor(220 / binHz));

  let totalLowEnergy = 0;
  let frameCount = 0;

  if (len < nFft) {
    for (let i = 0; i < len; i++) {
      const s = Number.isFinite(samples[i]) ? samples[i] - mean : 0;
      re[i] = s * win[i];
    }
    fft(re, im);
    for (let b = minBin; b <= maxBin; b++) {
      totalLowEnergy += re[b] * re[b] + im[b] * im[b];
    }
    return totalLowEnergy;
  }

  for (let pos = 0; pos + nFft <= len; pos += hop) {
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < nFft; i++) {
      const s = Number.isFinite(samples[pos + i]) ? samples[pos + i] - mean : 0;
      re[i] = s * win[i];
    }
    fft(re, im);
    for (let b = minBin; b <= maxBin; b++) {
      totalLowEnergy += re[b] * re[b] + im[b] * im[b];
    }
    frameCount++;
  }

  return frameCount > 0 ? totalLowEnergy / frameCount : totalLowEnergy;
}

/**
 * Builds a sample-level silence gate from Silero VAD (vad.onnx) 10ms probabilities.
 * Stays 1.0 whenever ANY person is speaking (including simultaneous overlaps) and
 * smoothly closes to 0.0 only during true silence when nobody speaks.
 */
function buildVadSilenceGate(
  totalSamples: number,
  sr: number,
  vadProbs?: Float32Array,
): Float32Array | null {
  if (!vadProbs || vadProbs.length === 0 || totalSamples <= 0) return null;

  const numBins = vadProbs.length;
  const activeBins = new Uint8Array(numBins);
  for (let b = 0; b < numBins; b++) {
    if (vadProbs[b] >= 0.12) activeBins[b] = 1;
  }

  // Hangover protection: pad 40ms before and 70ms after any speech bin so onsets/consonants stay intact
  const expandedBins = new Uint8Array(numBins);
  for (let b = 0; b < numBins; b++) {
    if (activeBins[b]) {
      const start = Math.max(0, b - 4);
      const end = Math.min(numBins - 1, b + 7);
      for (let k = start; k <= end; k++) expandedBins[k] = 1;
    }
  }

  // Bridge short intra-speech pauses <= 200ms (20 bins)
  let b = 0;
  while (b < numBins) {
    if (expandedBins[b] === 0) {
      let end = b;
      while (end < numBins && expandedBins[end] === 0) end++;
      if (b > 0 && end < numBins && end - b <= 20) {
        for (let k = b; k < end; k++) expandedBins[k] = 1;
      }
      b = end;
    } else {
      b++;
    }
  }

  const gate = new Float32Array(totalSamples);
  const binSamples = 0.01 * sr;
  const attackAlpha = 1 - Math.exp(-1 / Math.max(1, Math.round(sr * 0.005)));
  const releaseAlpha = 1 - Math.exp(-1 / Math.max(1, Math.round(sr * 0.030)));

  let env = expandedBins[0] ? 1.0 : 0.0;
  for (let i = 0; i < totalSamples; i++) {
    const binIdx = Math.min(numBins - 1, Math.floor(i / binSamples));
    const target = expandedBins[binIdx] ? 1.0 : 0.0;
    const coeff = target > env ? attackAlpha : releaseAlpha;
    env += (target - env) * coeff;
    gate[i] = env;
  }
  return gate;
}

/**
 * Applies safe gain normalization (preventing severe over-amplification while keeping
 * natural dynamics intact) followed by a transparent lookahead soft-knee limiter
 * so output peak NEVER exceeds 0.84 (-1.5 dBFS).
 */
export function applySafeGainAndSoftLimiter(
  input: Float32Array,
  sr: number,
  options?: {ceiling?: number; kneeStart?: number; maxPrePeak?: number},
): Float32Array {
  const ceiling = options?.ceiling ?? SAFE_LIMITER_CEILING;
  const kneeStart = Math.min(ceiling * 0.85, options?.kneeStart ?? SAFE_LIMITER_KNEE_START);
  const headroom = Math.max(1e-4, ceiling - kneeStart);
  const maxPrePeak = options?.maxPrePeak ?? 1.25;
  const n = input.length;
  const out = new Float32Array(n);
  if (n === 0) return out;

  let peak = 0;
  for (let i = 0; i < n; i++) {
    const v = input[i];
    const absV = Number.isFinite(v) ? Math.abs(v) : 0;
    if (absV > peak) peak = absV;
  }
  if (peak < 1e-8) return out;

  // Safe linear trim only if severe over-amplification (> 1.25) exists
  const preScale = peak > maxPrePeak ? maxPrePeak / peak : 1.0;

  const targetGain = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const raw = Number.isFinite(input[i]) ? input[i] * preScale : 0;
    const absV = Math.abs(raw);
    if (absV <= kneeStart) {
      targetGain[i] = 1.0;
    } else {
      const over = absV - kneeStart;
      const compressed = kneeStart + headroom * Math.tanh(over / headroom);
      targetGain[i] = compressed / absV;
    }
  }

  // Backward lookahead attack pass (2 ms): guarantees gain[i] <= targetGain[i] at every sample
  const attackStep = 1 - Math.exp(-1 / Math.max(1, Math.round(sr * 0.002)));
  const lookaheadGain = new Float32Array(n);
  let gBack = 1.0;
  for (let i = n - 1; i >= 0; i--) {
    const tg = targetGain[i];
    if (tg < gBack) {
      gBack = tg;
    } else {
      gBack += (tg - gBack) * attackStep;
    }
    lookaheadGain[i] = Math.min(tg, gBack);
  }

  // Forward smooth release pass (60 ms): strictly maintains finalGain <= lookaheadGain[i] <= targetGain[i]
  const releaseStep = 1 - Math.exp(-1 / Math.max(1, Math.round(sr * 0.060)));
  let gFwd = 1.0;
  for (let i = 0; i < n; i++) {
    const gLook = lookaheadGain[i];
    if (gLook < gFwd) {
      gFwd = gLook;
    } else {
      gFwd += (gLook - gFwd) * releaseStep;
    }
    const finalGain = Math.min(gLook, gFwd);
    const sample = Number.isFinite(input[i]) ? input[i] * preScale * finalGain : 0;
    out[i] = Math.max(-ceiling, Math.min(ceiling, sample));
  }

  return out;
}

/**
 * Stereo-linked safe gain normalization + transparent soft-knee limiter (-1.5 dBFS / 0.84)
 * so stereo balance never shifts when one channel hits a transient peak.
 */
export function applySafeGainAndSoftLimiterChannels(
  channels: Float32Array[],
  sr: number,
  options?: {ceiling?: number; kneeStart?: number; maxPrePeak?: number},
): Float32Array[] {
  if (channels.length === 0) return channels;
  if (channels.length === 1) {
    return [applySafeGainAndSoftLimiter(channels[0], sr, options)];
  }

  const ceiling = options?.ceiling ?? SAFE_LIMITER_CEILING;
  const kneeStart = Math.min(ceiling * 0.85, options?.kneeStart ?? SAFE_LIMITER_KNEE_START);
  const headroom = Math.max(1e-4, ceiling - kneeStart);
  const maxPrePeak = options?.maxPrePeak ?? 1.25;
  const n = channels[0].length;
  const numCh = channels.length;

  let peak = 0;
  for (let ch = 0; ch < numCh; ch++) {
    const data = channels[ch];
    for (let i = 0; i < n; i++) {
      const v = data[i];
      const absV = Number.isFinite(v) ? Math.abs(v) : 0;
      if (absV > peak) peak = absV;
    }
  }

  const outputs = channels.map(() => new Float32Array(n));
  if (peak < 1e-8) return outputs;

  const preScale = peak > maxPrePeak ? maxPrePeak / peak : 1.0;
  const targetGain = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    let linkedAbs = 0;
    for (let ch = 0; ch < numCh; ch++) {
      const v = channels[ch][i];
      const absV = Number.isFinite(v) ? Math.abs(v * preScale) : 0;
      if (absV > linkedAbs) linkedAbs = absV;
    }
    if (linkedAbs <= kneeStart) {
      targetGain[i] = 1.0;
    } else {
      const over = linkedAbs - kneeStart;
      const compressed = kneeStart + headroom * Math.tanh(over / headroom);
      targetGain[i] = compressed / linkedAbs;
    }
  }

  const attackStep = 1 - Math.exp(-1 / Math.max(1, Math.round(sr * 0.002)));
  const lookaheadGain = new Float32Array(n);
  let gBack = 1.0;
  for (let i = n - 1; i >= 0; i--) {
    const tg = targetGain[i];
    if (tg < gBack) {
      gBack = tg;
    } else {
      gBack += (tg - gBack) * attackStep;
    }
    lookaheadGain[i] = Math.min(tg, gBack);
  }

  const releaseStep = 1 - Math.exp(-1 / Math.max(1, Math.round(sr * 0.060)));
  let gFwd = 1.0;
  for (let i = 0; i < n; i++) {
    const gLook = lookaheadGain[i];
    if (gLook < gFwd) {
      gFwd = gLook;
    } else {
      gFwd += (gLook - gFwd) * releaseStep;
    }
    const finalGain = Math.min(gLook, gFwd) * preScale;
    for (let ch = 0; ch < numCh; ch++) {
      const v = channels[ch][i];
      const s = Number.isFinite(v) ? v * finalGain : 0;
      outputs[ch][i] = Math.max(-ceiling, Math.min(ceiling, s));
    }
  }

  return outputs;
}

function isBlockActiveSpeech(
  mono16k: Float32Array,
  start: number,
  validLen: number,
  vadProbs?: Float32Array,
): boolean {
  const step = Math.max(1, Math.floor(validLen / 2000));
  let sumSq = 0;
  let count = 0;
  for (let i = 0; i < validLen; i += step) {
    const s = mono16k[start + i];
    sumSq += s * s;
    count++;
  }
  const rms = Math.sqrt(sumSq / Math.max(1, count));
  if (rms < 0.002) return false;

  if (vadProbs && vadProbs.length > 0) {
    const startSec = start / 16000;
    const endSec = (start + validLen) / 16000;
    const vStart = Math.min(vadProbs.length - 1, Math.max(0, Math.floor(startSec / 0.01)));
    const vEnd = Math.min(vadProbs.length, Math.ceil(endSec / 0.01));
    let voiceFrames = 0;
    for (let v = vStart; v < vEnd; v++) {
      if (vadProbs[v] >= 0.12) voiceFrames++;
    }
    if (voiceFrames === 0 && rms < 0.008) return false;
  }
  return true;
}

export interface SpeakerVocalProfileRef {
  refF0_0: number; // Personaje 1 (voz grave, lower F0)
  refCentroid_0: number;
  refF0_1: number; // Personaje 2 (voz aguda, higher F0)
  refCentroid_1: number;
}

/**
 * Stitches MossFormer2 4-second blocks with 40 ms Hann crossfade (640 samples @ 16 kHz).
 * In each 4s block, assigns the source with higher energy below 220 Hz to Personaje 1
 * and the other to Personaje 2, preserving both separated signals intact without re-muting.
 */
function stitchSeparatedBlocksHann(
  blocks: Array<{start: number; validLen: number; ch0: Float32Array; ch1: Float32Array}>,
  totalSamples16k: number,
  overlapSamples = 640,
): [Float32Array, Float32Array] {
  const out0 = new Float32Array(totalSamples16k);
  const out1 = new Float32Array(totalSamples16k);
  const weightSum = new Float32Array(totalSamples16k);

  for (let bIdx = 0; bIdx < blocks.length; bIdx++) {
    const blk = blocks[bIdx];
    const lowE0 = computeEnergyBelow220Hz(blk.ch0, blk.validLen, 16000);
    const lowE1 = computeEnergyBelow220Hz(blk.ch1, blk.validLen, 16000);

    // Source with greater energy < 220 Hz -> Personaje 1 (s0); the other -> Personaje 2 (s1)
    const s0 = lowE0 >= lowE1 ? blk.ch0 : blk.ch1;
    const s1 = lowE0 >= lowE1 ? blk.ch1 : blk.ch0;

    const prevBlk = bIdx > 0 ? blocks[bIdx - 1] : null;
    const nextBlk = bIdx < blocks.length - 1 ? blocks[bIdx + 1] : null;
    const prevOv =
      prevBlk && blk.start < prevBlk.start + prevBlk.validLen
        ? Math.min(overlapSamples, prevBlk.start + prevBlk.validLen - blk.start, blk.validLen)
        : 0;
    const nextOv =
      nextBlk && nextBlk.start < blk.start + blk.validLen
        ? Math.min(overlapSamples, blk.start + blk.validLen - nextBlk.start, blk.validLen)
        : 0;
    const fadeInLen = Math.max(0, prevOv);
    const fadeOutStart = nextOv > 0 ? Math.max(0, blk.validLen - nextOv) : blk.validLen;

    for (let i = 0; i < blk.validLen; i++) {
      let w = 1;
      if (fadeInLen > 0 && i < fadeInLen) {
        w *= 0.5 * (1 - Math.cos((Math.PI * i) / fadeInLen));
      }
      if (nextOv > 0 && i >= fadeOutStart) {
        const tailIdx = i - fadeOutStart;
        const tailLen = Math.max(1, blk.validLen - fadeOutStart);
        w *= 0.5 * (1 + Math.cos((Math.PI * tailIdx) / tailLen));
      }
      const gIdx = blk.start + i;
      out0[gIdx] += (Number.isFinite(s0[i]) ? s0[i] : 0) * w;
      out1[gIdx] += (Number.isFinite(s1[i]) ? s1[i] : 0) * w;
      weightSum[gIdx] += w;
    }
  }

  for (let i = 0; i < totalSamples16k; i++) {
    if (weightSum[i] > 1e-6) {
      out0[i] /= weightSum[i];
      out1[i] /= weightSum[i];
    }
  }

  return [out0, out1];
}

export interface SpeechSepRawOptions {
  waitIfLoadingMs?: number;
  vadProbabilities10ms?: Float32Array;
  vocalProfiles?: SpeakerVocalProfileRef;
  overlapRangesSec?: Array<{startSec: number; endSec: number}>;
  onProgress?: (doneBlocks: number, totalBlocks: number, message: string) => void;
}

/**
 * 1A. Autonomous Universal Neural Speech Separation (/api/media/speech_sep.onnx — MossFormer2 SS 16K)
 * Processes 4-second blocks with 40 ms Hann crossfade, assigns Personaje 1 (<220 Hz energy) and
 * Personaje 2 intact, applies vad.onnx silence gate only when nobody speaks, matches original
 * dynamic RMS level, and applies a -1.5 dBFS (0.84) transparent soft-knee limiter.
 */
export async function runNeuralSpeechSeparationRaw(
  monoInput: Float32Array,
  sr: number,
  options?: SpeechSepRawOptions,
): Promise<{
  usedNeural: boolean;
  streamA: Float32Array;
  streamB: Float32Array;
  blocksProcessed: number;
} | null> {
  let ctx: {ort: OrtModule; session: OrtSession} | null = null;
  const slotStatus = telemetryState.slots.speech_sep.status;

  if (slotStatus === 'loading' && options?.waitIfLoadingMs !== undefined) {
    const waitMs = options.waitIfLoadingMs;
    if (waitMs > 0) {
      ctx = await Promise.race([
        getOrCreateSession('speech_sep', 180000),
        new Promise<null>((resolve) => window.setTimeout(() => resolve(null), waitMs)),
      ]);
    }
    if (!ctx) return null;
  } else {
    ctx = await getOrCreateSession('speech_sep', 180000);
  }
  if (!ctx) return null;

  const {ort, session} = ctx;
  const TARGET_SR = 16000;
  const BLOCK_SAMPLES = 64000; // 4 s @ 16 kHz
  const OVERLAP_SAMPLES = 640; // 40 ms Hann crossfade @ 16 kHz

  try {
    const mono16k = resampleFloat32(monoInput, sr, TARGET_SR);
    const allRanges = buildChunkRanges16k(mono16k.length, BLOCK_SAMPLES, OVERLAP_SAMPLES);
    let vadProbs = options?.vadProbabilities10ms;
    if (!vadProbs) {
      const vadRes = await runNeuralVad(monoInput, sr);
      if (vadRes?.usedNeural) {
        vadProbs = vadRes.probabilities10ms;
      }
    }

    // Detect all 4-second blocks containing active human speech (discarding only pure silence)
    const selectedRanges = allRanges.filter((r) =>
      isBlockActiveSpeech(mono16k, r.start, r.validLen, vadProbs),
    );

    if (selectedRanges.length === 0) {
      return null;
    }

    const inputName = session.inputNames[0] || 'mix';
    const isLocalModel = telemetryState.slots.speech_sep.source === 'local';
    const blocks: Array<{
      start: number;
      validLen: number;
      ch0: Float32Array;
      ch1: Float32Array;
    }> = [];

    for (let rIdx = 0; rIdx < selectedRanges.length; rIdx++) {
      const range = selectedRanges[rIdx];
      const pct = Math.round(((rIdx + 1) / selectedRanges.length) * 100);
      const msg = `Separando voces con MossFormer2 R2: bloque ${rIdx + 1} de ${selectedRanges.length} (${pct}%)...`;
      updateSlotTelemetry('speech_sep', {
        status: 'loading',
        progressPct: pct,
        detail: msg,
      });
      options?.onProgress?.(rIdx, selectedRanges.length, msg);
      await yieldToUi();

      const blockData = new Float32Array(BLOCK_SAMPLES);
      blockData.set(mono16k.subarray(range.start, range.start + range.validLen));

      await new Promise((r) => setTimeout(r, 20));
      let evaluatedResults: Record<string, {data: Float32Array; dims: readonly number[]}> | null = null;
      if (!isLocalModel) {
        try {
          evaluatedResults = await runWorkerInference(
            'speech_sep',
            telemetryState.slots.speech_sep.r2Url,
            blockData,
            [1, BLOCK_SAMPLES],
          );
        } catch (err) {
          console.warn('[ANIDA MossFormer2 Worker]', err);
          evaluatedResults = null;
        }
      }

      if (!evaluatedResults) {
        const feeds: Record<string, OrtTensor> = {
          [inputName]: new ort.Tensor('float32', blockData, [1, BLOCK_SAMPLES]),
        };
        try {
          const mainRes = await session.run(feeds);
          evaluatedResults = {};
          for (const k of Object.keys(mainRes)) {
            evaluatedResults[k] = {
              data: new Float32Array(mainRes[k].data as Float32Array),
              dims: mainRes[k].dims,
            };
          }
        } catch (err) {
          console.warn('[ANIDA MossFormer2 Main]', err);
          throw err;
        }
      }
      await new Promise((r) => setTimeout(r, 20));

      const outNames = session.outputNames.length > 0 ? session.outputNames : Object.keys(evaluatedResults);
      const ch0 = new Float32Array(BLOCK_SAMPLES);
      const ch1 = new Float32Array(BLOCK_SAMPLES);

      if (outNames.length >= 2 && evaluatedResults[outNames[0]] && evaluatedResults[outNames[1]]) {
        const d0 = evaluatedResults[outNames[0]].data;
        const d1 = evaluatedResults[outNames[1]].data;
        ch0.set(d0.subarray(0, Math.min(BLOCK_SAMPLES, d0.length)));
        ch1.set(d1.subarray(0, Math.min(BLOCK_SAMPLES, d1.length)));
      } else if (outNames.length === 1) {
        const outTensor = evaluatedResults[outNames[0]];
        const data = outTensor.data;
        const dims = outTensor.dims;
        if (data.length >= BLOCK_SAMPLES * 2) {
          if ((dims.length === 3 && dims[1] === 2) || (dims.length === 2 && dims[0] === 2)) {
            ch0.set(data.subarray(0, BLOCK_SAMPLES));
            ch1.set(data.subarray(BLOCK_SAMPLES, BLOCK_SAMPLES * 2));
          } else if ((dims.length === 3 && dims[2] === 2) || (dims.length === 2 && dims[1] === 2)) {
            for (let i = 0; i < BLOCK_SAMPLES; i++) {
              ch0[i] = data[i * 2];
              ch1[i] = data[i * 2 + 1];
            }
          } else {
            ch0.set(data.subarray(0, BLOCK_SAMPLES));
            ch1.set(data.subarray(BLOCK_SAMPLES, BLOCK_SAMPLES * 2));
          }
        } else {
          ch0.set(data.subarray(0, Math.min(BLOCK_SAMPLES, data.length)));
          for (let i = 0; i < BLOCK_SAMPLES; i++) {
            ch1[i] = blockData[i] - ch0[i];
          }
        }
      }

      blocks.push({start: range.start, validLen: range.validLen, ch0, ch1});
    }

    const [stitched0, stitched1] = stitchSeparatedBlocksHann(
      blocks,
      mono16k.length,
      OVERLAP_SAMPLES,
    );

    // Apply vad.onnx silence gate ONLY when nobody is speaking (never re-silencing either speaker)
    const vadGate = buildVadSilenceGate(mono16k.length, TARGET_SR, vadProbs);
    if (vadGate) {
      for (let i = 0; i < mono16k.length; i++) {
        const g = vadGate[i];
        stitched0[i] *= g;
        stitched1[i] *= g;
      }
    }

    // Match overall dynamic level of (stitched0 + stitched1) to original active mono16k RMS
    // so uncalibrated ONNX output scales (>1.0 or too quiet) keep natural dynamics vs original
    let origSqSum = 0;
    let sepSqSum = 0;
    let activeCount = 0;
    for (let i = 0; i < mono16k.length; i++) {
      const m = mono16k[i];
      if (Math.abs(m) > 0.004) {
        origSqSum += m * m;
        const sepMix = stitched0[i] + stitched1[i];
        sepSqSum += sepMix * sepMix;
        activeCount++;
      }
    }
    if (activeCount > 0 && origSqSum > 1e-8 && sepSqSum > 1e-8) {
      const origRms = Math.sqrt(origSqSum / activeCount);
      const sepRms = Math.sqrt(sepSqSum / activeCount);
      const matchGain = Math.min(4.0, Math.max(0.05, origRms / sepRms));
      for (let i = 0; i < mono16k.length; i++) {
        stitched0[i] *= matchGain;
        stitched1[i] *= matchGain;
      }
    }

    const rawStreamA = resampleFloat32(stitched0, TARGET_SR, sr, monoInput.length);
    const rawStreamB = resampleFloat32(stitched1, TARGET_SR, sr, monoInput.length);

    // Safe gain normalization + transparent soft-knee limiter capped at 0.84 (-1.5 dBFS)
    const streamA = applySafeGainAndSoftLimiter(rawStreamA, sr, {
      ceiling: SAFE_LIMITER_CEILING,
      kneeStart: SAFE_LIMITER_KNEE_START,
    });
    const streamB = applySafeGainAndSoftLimiter(rawStreamB, sr, {
      ceiling: SAFE_LIMITER_CEILING,
      kneeStart: SAFE_LIMITER_KNEE_START,
    });

    options?.onProgress?.(
      selectedRanges.length,
      selectedRanges.length,
      `Separando voces con MossFormer2 R2: bloque ${selectedRanges.length} de ${selectedRanges.length} (100%)...`,
    );
    updateSlotTelemetry('speech_sep', {
      status: telemetryState.slots.speech_sep.source === 'local' ? 'local' : 'active',
      progressPct: 100,
      detail: `${selectedRanges.length} bloque(s) procesados @ 16kHz`,
    });

    return {
      usedNeural: true,
      streamA,
      streamB,
      blocksProcessed: selectedRanges.length,
    };
  } catch (err) {
    console.warn('[ANIDA MossFormer2]', err);
    updateSlotTelemetry('speech_sep', {
      status: 'fallback',
      progressPct: undefined,
      detail: 'Respaldo DSP STFT activo',
    });
    return null;
  }
}

/**
 * 1B. Autonomous Universal Neural Speech Separation mapped to SpeakerCharacter tracks.
 * Resolves identity so Personaje 1 always receives the deeper voice (grave) and Personaje 2
 * receives the higher voice (aguda), with full clean isolation across turns and overlaps.
 */
export async function runNeuralSpeechSeparation(
  monoInput: Float32Array,
  sr: number,
  speakers: SpeakerCharacter[],
  points: AudioPoint3D[],
  options?: {
    vadProbabilities10ms?: Float32Array;
    overlapRangesSec?: Array<{startSec: number; endSec: number}>;
    onProgress?: (doneBlocks: number, totalBlocks: number, message: string) => void;
  },
): Promise<{
  usedNeural: boolean;
  streamsBySpeakerId: Map<string, Float32Array>;
  blocksProcessed: number;
} | null> {
  const spk0 = speakers[0];
  const spk1 = speakers[1];
  const f0_0 = spk0?.voicePrint?.f0 || 125;
  const f0_1 = spk1?.voicePrint?.f0 || 210;
  const c0 = spk0?.voicePrint?.centroid || 1400;
  const c1 = spk1?.voicePrint?.centroid || 2200;

  const vocalProfiles: SpeakerVocalProfileRef = {
    refF0_0: Math.min(f0_0, f0_1), // Personaje 1: voz grave
    refCentroid_0: Math.min(c0, c1),
    refF0_1: Math.max(f0_0, f0_1), // Personaje 2: voz aguda
    refCentroid_1: Math.max(c0, c1),
  };

  const raw = await runNeuralSpeechSeparationRaw(monoInput, sr, {
    vadProbabilities10ms: options?.vadProbabilities10ms,
    vocalProfiles,
    overlapRangesSec: options?.overlapRangesSec,
    onProgress: options?.onProgress,
  });
  if (!raw) return null;

  const {streamA, streamB, blocksProcessed} = raw;
  const streamsBySpeakerId = new Map<string, Float32Array>();

  if (spk0 && spk1) {
    streamsBySpeakerId.set(spk0.id, streamA);
    streamsBySpeakerId.set(spk1.id, streamB);
    for (let i = 2; i < speakers.length; i++) {
      streamsBySpeakerId.set(speakers[i].id, new Float32Array(monoInput.length));
    }
  } else if (spk0) {
    streamsBySpeakerId.set(spk0.id, streamA);
  }

  return {usedNeural: true, streamsBySpeakerId, blocksProcessed};
}

/**
 * 2. Neural Noise & Echo Removal (/api/media/denoise.onnx)
 * Dynamically inspects input tensor shape ([1, N], [1, 1, N], or STFT [1, F, T])
 * to clean street noise, wind, office ambience, and reverb prior to 3D projection.
 */
export async function runNeuralDenoise(
  monoInput: Float32Array,
  sr: number,
): Promise<{cleaned: Float32Array; usedNeural: boolean}> {
  const ctx = await getOrCreateSession('denoise');
  if (!ctx) return {cleaned: monoInput, usedNeural: false};

  const {ort, session} = ctx;
  const TARGET_SR = 16000;

  try {
    const inputName = session.inputNames[0] || 'input';
    const dims = getInputDims(session, inputName);
    const mono16k = resampleFloat32(monoInput, sr, TARGET_SR);

    let out16k: Float32Array;

    if (dims.length >= 3 && typeof dims[1] === 'number' && dims[1] > 32 && dims[1] <= 1025) {
      // STFT Magnitude input shape: e.g., [1, 257, T]
      const freqBins = dims[1];
      const nFft = (freqBins - 1) * 2;
      const hop = Math.max(128, nFft >> 1);
      const win = getHannWindow(nFft);
      const fixedT = typeof dims[2] === 'number' && dims[2] > 0 ? dims[2] : null;
      const totalFrames = Math.max(1, Math.ceil((mono16k.length - nFft) / hop) + 1);
      const framesPerPass = fixedT || totalFrames;

      out16k = new Float32Array(mono16k.length);
      const norm = new Float32Array(mono16k.length);
      const re = new Float32Array(nFft);
      const im = new Float32Array(nFft);

      for (let fStart = 0; fStart < totalFrames; fStart += framesPerPass) {
        const count = Math.min(framesPerPass, totalFrames - fStart);
        const magTensor = new Float32Array(freqBins * framesPerPass);
        const phases: Array<{cos: Float32Array; sin: Float32Array; mag: Float32Array}> = [];

        for (let t = 0; t < count; t++) {
          const pos = Math.min(Math.max(0, mono16k.length - nFft), (fStart + t) * hop);
          re.fill(0);
          im.fill(0);
          for (let i = 0; i < nFft; i++) {
            re[i] = (mono16k[pos + i] || 0) * win[i];
          }
          fft(re, im);

          const frameCos = new Float32Array(freqBins);
          const frameSin = new Float32Array(freqBins);
          const frameMag = new Float32Array(freqBins);
          for (let b = 0; b < freqBins; b++) {
            const m = Math.hypot(re[b], im[b]);
            frameMag[b] = m;
            frameCos[b] = m > 1e-8 ? re[b] / m : 1;
            frameSin[b] = m > 1e-8 ? im[b] / m : 0;
            magTensor[b * framesPerPass + t] = m;
          }
          phases.push({cos: frameCos, sin: frameSin, mag: frameMag});
        }

        const feeds: Record<string, OrtTensor> = {
          [inputName]: new ort.Tensor('float32', magTensor, [1, freqBins, framesPerPass]),
        };
        const res = await session.run(feeds);
        await yieldToUi();
        const outData = res[session.outputNames[0]]?.data as Float32Array;

        for (let t = 0; t < count; t++) {
          const pos = Math.min(Math.max(0, mono16k.length - nFft), (fStart + t) * hop);
          re.fill(0);
          im.fill(0);
          for (let b = 0; b < freqBins; b++) {
            const cleanMag = Math.max(0, outData[b * framesPerPass + t] ?? phases[t].mag[b]);
            const rr = cleanMag * phases[t].cos[b];
            const ii = cleanMag * phases[t].sin[b];
            re[b] = rr;
            im[b] = ii;
            if (b > 0 && b < freqBins - 1) {
              re[nFft - b] = rr;
              im[nFft - b] = -ii;
            }
          }
          ifft(re, im);
          for (let i = 0; i < nFft && pos + i < mono16k.length; i++) {
            out16k[pos + i] += re[i] * win[i];
            norm[pos + i] += win[i] * win[i];
          }
        }
      }

      for (let i = 0; i < out16k.length; i++) {
        out16k[i] = norm[i] > 1e-6 ? out16k[i] / norm[i] : mono16k[i];
      }
    } else {
      // Waveform tensor: [1, N] or [1, 1, N]
      const is3D = dims.length === 3 && dims[1] === 1;
      const lastDim = dims[dims.length - 1];
      const chunkSamples =
        typeof lastDim === 'number' && lastDim >= 256 ? lastDim : Math.min(32000, Math.max(1024, mono16k.length));
      const overlap = Math.min(chunkSamples >> 2, 4000);
      const hop = Math.max(128, chunkSamples - overlap);

      out16k = new Float32Array(mono16k.length);
      const weights = new Float32Array(mono16k.length);
      const win = getHannWindow(chunkSamples);

      for (let start = 0; start < mono16k.length; start += hop) {
        const valid = Math.min(chunkSamples, mono16k.length - start);
        const chunk = new Float32Array(chunkSamples);
        chunk.set(mono16k.subarray(start, start + valid));

        const shape = is3D ? [1, 1, chunkSamples] : [1, chunkSamples];
        const feeds: Record<string, OrtTensor> = {
          [inputName]: new ort.Tensor('float32', chunk, shape),
        };
        const res = await session.run(feeds);
        await yieldToUi();
        const outData = res[session.outputNames[0]]?.data as Float32Array;
        for (let i = 0; i < valid; i++) {
          const w = chunkSamples === mono16k.length ? 1 : win[i];
          out16k[start + i] += (outData[i] ?? chunk[i]) * w;
          weights[start + i] += w;
        }
        if (start + chunkSamples >= mono16k.length) break;
      }

      for (let i = 0; i < out16k.length; i++) {
        if (weights[i] > 1e-6) out16k[i] /= weights[i];
      }
    }

    const cleaned = resampleFloat32(out16k, TARGET_SR, sr, monoInput.length);
    updateSlotTelemetry('denoise', {
      status: telemetryState.slots.denoise.source === 'local' ? 'local' : 'active',
      detail: `Tensor dinámico [${dims.join(', ') || '1, N'}] activo`,
    });
    return {cleaned, usedNeural: true};
  } catch {
    updateSlotTelemetry('denoise', {
      status: 'fallback',
      detail: 'Respaldo DSP activo',
    });
    return {cleaned: monoInput, usedNeural: false};
  }
}

/**
 * 3. Surgical Voice Activity Detection (/api/media/vad.onnx — Silero VAD)
 * Evaluates 16 kHz 512-sample frames to return a sub-syllable 10ms speech probability map.
 */
export async function runNeuralVad(
  monoInput: Float32Array,
  sr: number,
): Promise<{probabilities10ms: Float32Array; usedNeural: boolean} | null> {
  const ctx = await getOrCreateSession('vad');
  if (!ctx) return null;

  const {ort, session} = ctx;
  const TARGET_SR = 16000;
  const FRAME_SAMPLES = 512;

  try {
    const mono16k = resampleFloat32(monoInput, sr, TARGET_SR);
    const numFrames = Math.ceil(mono16k.length / FRAME_SAMPLES);
    const frameProbs = new Float32Array(numFrames);

    const names = session.inputNames;
    const audioKey = names.find((n) => /input|x|audio/i.test(n)) || names[0] || 'input';
    const srKey = names.find((n) => /^sr$/i.test(n));
    const stateKey = names.find((n) => /^state$/i.test(n));
    const hKey = names.find((n) => /^h$/i.test(n));
    const cKey = names.find((n) => /^c$/i.test(n));

    let stateBuf = new Float32Array(2 * 1 * 128);
    let hBuf = new Float32Array(2 * 1 * 64);
    let cBuf = new Float32Array(2 * 1 * 64);

    let lastYieldMs = performance.now();
    const vadYieldStride = numFrames <= 140 ? 2 : Math.max(4, Math.ceil(numFrames / 90));

    for (let f = 0; f < numFrames; f++) {
      const start = f * FRAME_SAMPLES;
      const frame = new Float32Array(FRAME_SAMPLES);
      const valid = Math.min(FRAME_SAMPLES, mono16k.length - start);
      if (valid > 0) frame.set(mono16k.subarray(start, start + valid));

      const feeds: Record<string, OrtTensor> = {
        [audioKey]: new ort.Tensor('float32', frame, [1, FRAME_SAMPLES]),
      };
      if (srKey) {
        feeds[srKey] = new ort.Tensor('int64', BigInt64Array.from([16000n]), [1]);
      }
      if (stateKey) {
        feeds[stateKey] = new ort.Tensor('float32', stateBuf, [2, 1, 128]);
      }
      if (hKey && cKey) {
        feeds[hKey] = new ort.Tensor('float32', hBuf, [2, 1, 64]);
        feeds[cKey] = new ort.Tensor('float32', cBuf, [2, 1, 64]);
      }

      const res = await session.run(feeds);
      const outProb = res[session.outputNames[0]]?.data?.[0] ?? 0;
      frameProbs[f] = Number(outProb);

      if (stateKey && res.stateN?.data) {
        stateBuf = new Float32Array(res.stateN.data as Float32Array);
      } else if (stateKey && session.outputNames[1] && res[session.outputNames[1]]?.data) {
        stateBuf = new Float32Array(res[session.outputNames[1]].data as Float32Array);
      }
      if (hKey && cKey && res.hn?.data && res.cn?.data) {
        hBuf = new Float32Array(res.hn.data as Float32Array);
        cBuf = new Float32Array(res.cn.data as Float32Array);
      }

      if ((f + 1) % vadYieldStride === 0 || performance.now() - lastYieldMs >= 10) {
        await yieldToUi();
        lastYieldMs = performance.now();
      }
    }

    // Resample 32ms Silero frames to 10ms bins with 30ms hangover to protect final consonants
    const totalSec = monoInput.length / sr;
    const bins10ms = Math.max(1, Math.ceil(totalSec / 0.01));
    const raw10ms = new Float32Array(bins10ms);
    for (let b = 0; b < bins10ms; b++) {
      const t = b * 0.01;
      const fIdx = Math.min(numFrames - 1, Math.floor((t * TARGET_SR) / FRAME_SAMPLES));
      raw10ms[b] = frameProbs[fIdx];
    }

    const smoothed10ms = new Float32Array(bins10ms);
    for (let b = 0; b < bins10ms; b++) {
      let maxNeighbor = raw10ms[b];
      for (let off = -3; off <= 3; off++) {
        const nb = b + off;
        if (nb >= 0 && nb < bins10ms) {
          const decay = 1 - Math.abs(off) * 0.14;
          maxNeighbor = Math.max(maxNeighbor, raw10ms[nb] * decay);
        }
      }
      smoothed10ms[b] = maxNeighbor;
    }

    updateSlotTelemetry('vad', {
      status: telemetryState.slots.vad.source === 'local' ? 'local' : 'active',
      detail: `Silero 16kHz (512 muestras · ${numFrames} tramas)`,
    });
    return {probabilities10ms: smoothed10ms, usedNeural: true};
  } catch {
    updateSlotTelemetry('vad', {
      status: 'fallback',
      detail: 'Respaldo umbral RMS activo',
    });
    return null;
  }
}

/**
 * Fast 3-radix + power-of-2 FFT for n = 6144 (3 * 2048), exact UVR-MDX-NET-Inst_HQ_5 size.
 */
function fftGeneral6144(re: Float32Array, im: Float32Array, inverse = false): void {
  const N = 6144;
  const M = 2048;
  if (re.length !== N) return;

  if (inverse) {
    for (let i = 0; i < N; i++) im[i] = -im[i];
  }

  const reSub = [new Float32Array(M), new Float32Array(M), new Float32Array(M)];
  const imSub = [new Float32Array(M), new Float32Array(M), new Float32Array(M)];
  for (let m = 0; m < M; m++) {
    for (let p = 0; p < 3; p++) {
      reSub[p][m] = re[3 * m + p];
      imSub[p][m] = im[3 * m + p];
    }
  }
  for (let p = 0; p < 3; p++) fft(reSub[p], imSub[p]);

  const cos120 = -0.5;
  const sin120 = -Math.sqrt(3) / 2;

  for (let k = 0; k < M; k++) {
    const a1 = (-2 * Math.PI * k) / N;
    const w1r = Math.cos(a1);
    const w1i = Math.sin(a1);
    const a2 = (-4 * Math.PI * k) / N;
    const w2r = Math.cos(a2);
    const w2i = Math.sin(a2);

    const x0r = reSub[0][k];
    const x0i = imSub[0][k];
    const x1r = reSub[1][k] * w1r - imSub[1][k] * w1i;
    const x1i = reSub[1][k] * w1i + imSub[1][k] * w1r;
    const x2r = reSub[2][k] * w2r - imSub[2][k] * w2i;
    const x2i = reSub[2][k] * w2i + imSub[2][k] * w2r;

    // 3-point DFT
    const t1r = x1r + x2r;
    const t1i = x1i + x2i;
    const t2r = x1r - x2r;
    const t2i = x1i - x2i;

    re[k] = x0r + t1r;
    im[k] = x0i + t1i;

    const mr = x0r + cos120 * t1r;
    const mi = x0i + cos120 * t1i;
    const jr = -sin120 * t2i;
    const ji = sin120 * t2r;

    re[k + M] = mr + jr;
    im[k + M] = mi + ji;
    re[k + 2 * M] = mr - jr;
    im[k + 2 * M] = mi - ji;
  }

  if (inverse) {
    const invN = 1 / N;
    for (let i = 0; i < N; i++) {
      re[i] *= invN;
      im[i] = -im[i] * invN;
    }
  }
}

/**
 * 4. Neural Music Stem Separation (/api/media/music_sep.onnx — UVR-MDX-NET-Inst_HQ_5)
 * Runs MDX-Net STFT inference to isolate Instrumental, then derives Voz Principal / Coros
 * via phase difference (mix - instrumental) and separates Bass & Percussion stems.
 */
export async function runNeuralMusicSeparation(
  sourceBuffer: AudioBuffer,
): Promise<StemTrack[] | null> {
  const ctx = await getOrCreateSession('music_sep');
  if (!ctx) return null;

  const {ort, session} = ctx;
  const sr = sourceBuffer.sampleRate;
  const len = sourceBuffer.length;
  const chL = sourceBuffer.getChannelData(0);
  const chR = sourceBuffer.numberOfChannels > 1 ? sourceBuffer.getChannelData(1) : chL;

  try {
    const inputName = session.inputNames[0] || 'input';
    const dims = getInputDims(session, inputName);

    // Detect UVR-MDX-NET shape [1, 4, dimF, dimT] (default F=3072 -> n_fft=6144, T=256)
    const dimF = typeof dims[2] === 'number' && dims[2] > 256 ? dims[2] : 3072;
    const dimT = typeof dims[3] === 'number' && dims[3] > 16 ? dims[3] : 256;
    const nFft = dimF === 2048 ? 4096 : 6144;
    const hop = 1024;
    const win = getHannWindow(nFft);

    const is4096 = nFft === 4096;
    const totalFrames = Math.max(1, Math.ceil((len - nFft) / hop) + 1);

    const instL = new Float32Array(len);
    const instR = new Float32Array(len);
    const norm = new Float32Array(len);

    const reL = new Float32Array(nFft);
    const imL = new Float32Array(nFft);
    const reR = new Float32Array(nFft);
    const imR = new Float32Array(nFft);

    const runFft = (re: Float32Array, im: Float32Array, inv: boolean) => {
      if (is4096) {
        if (inv) ifft(re, im);
        else fft(re, im);
      } else {
        fftGeneral6144(re, im, inv);
      }
    };

    const chunkHopFrames = Math.max(1, dimT - 32);
    for (let fStart = 0; fStart < totalFrames; fStart += chunkHopFrames) {
      const inputData = new Float32Array(4 * dimF * dimT);
      const count = Math.min(dimT, totalFrames - fStart);

      for (let t = 0; t < count; t++) {
        const pos = Math.min(Math.max(0, len - nFft), (fStart + t) * hop);
        reL.fill(0);
        imL.fill(0);
        reR.fill(0);
        imR.fill(0);
        for (let i = 0; i < nFft; i++) {
          const w = win[i];
          reL[i] = (chL[pos + i] || 0) * w;
          reR[i] = (chR[pos + i] || 0) * w;
        }
        runFft(reL, imL, false);
        runFft(reR, imR, false);

        for (let f = 0; f < dimF; f++) {
          const base = f * dimT + t;
          inputData[base] = reL[f];
          inputData[dimF * dimT + base] = imL[f];
          inputData[2 * dimF * dimT + base] = reR[f];
          inputData[3 * dimF * dimT + base] = imR[f];
        }
      }

      const feeds: Record<string, OrtTensor> = {
        [inputName]: new ort.Tensor('float32', inputData, [1, 4, dimF, dimT]),
      };
      await yieldToUi();
      const res = await session.run(feeds);
      await yieldToUi();
      const outData = res[session.outputNames[0]]?.data as Float32Array;
      if (!outData || outData.length < 4 * dimF * dimT) {
        throw new Error('Salida MDX-Net inesperada');
      }

      const validStart = fStart === 0 ? 0 : 16;
      const validEnd = fStart + dimT >= totalFrames ? count : Math.max(validStart, dimT - 16);

      for (let t = validStart; t < validEnd; t++) {
        const pos = Math.min(Math.max(0, len - nFft), (fStart + t) * hop);
        reL.fill(0);
        imL.fill(0);
        reR.fill(0);
        imR.fill(0);
        for (let f = 0; f < dimF; f++) {
          const base = f * dimT + t;
          const rrL = outData[base];
          const iiL = outData[dimF * dimT + base];
          const rrR = outData[2 * dimF * dimT + base];
          const iiR = outData[3 * dimF * dimT + base];
          reL[f] = rrL;
          imL[f] = iiL;
          reR[f] = rrR;
          imR[f] = iiR;
          if (f > 0 && f < nFft >> 1) {
            reL[nFft - f] = rrL;
            imL[nFft - f] = -iiL;
            reR[nFft - f] = rrR;
            imR[nFft - f] = -iiR;
          }
        }
        runFft(reL, imL, true);
        runFft(reR, imR, true);
        for (let i = 0; i < nFft && pos + i < len; i++) {
          const w = win[i];
          instL[pos + i] += reL[i] * w;
          instR[pos + i] += reR[i] * w;
          norm[pos + i] += w * w;
        }
      }
    }

    const voxL = new Float32Array(len);
    const voxR = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      if (norm[i] > 1e-6) {
        instL[i] /= norm[i];
        instR[i] /= norm[i];
      }
      // Phase-difference vocal isolation: Mix - Instrumental
      voxL[i] = chL[i] - instL[i];
      voxR[i] = chR[i] - instR[i];
    }

    // Derive Bajo (< 185 Hz) and Percusión (transients from Instrumental) while keeping exact Instrumental & Vox
    const bassL = new Float32Array(len);
    const percL = new Float32Array(len);
    const percR = new Float32Array(len);
    let fastEnv = 0;
    let slowEnv = 0;
    for (let i = 0; i < len; i++) {
      const m = 0.5 * (instL[i] + instR[i]);
      bassL[i] = m;
      const abs = Math.abs(m);
      fastEnv = fastEnv * 0.92 + abs * 0.08;
      slowEnv = slowEnv * 0.996 + abs * 0.004;
      const tm = Math.min(1, Math.max(0, (fastEnv / (slowEnv + 1e-5) - 1.08) * 1.4));
      percL[i] = instL[i] * (0.2 + tm * 0.95);
      percR[i] = instR[i] * (0.2 + tm * 0.95);
    }

    const renderBuf = async (
      lArr: Float32Array,
      rArr: Float32Array,
      filters: Array<{type: BiquadFilterType; freq: number; q?: number}>,
    ): Promise<AudioBuffer> => {
      const offline = new OfflineAudioContext(2, len, sr);
      const buf = offline.createBuffer(2, len, sr);
      buf.getChannelData(0).set(lArr);
      buf.getChannelData(1).set(rArr);
      if (filters.length === 0) return buf;
      const src = offline.createBufferSource();
      src.buffer = buf;
      let node: AudioNode = src;
      for (const f of filters) {
        const bq = offline.createBiquadFilter();
        bq.type = f.type;
        bq.frequency.value = f.freq;
        if (f.q) bq.Q.value = f.q;
        node.connect(bq);
        node = bq;
      }
      node.connect(offline.destination);
      src.start(0);
      return offline.startRendering();
    };

    const [vozBuf, percBuf, bassBuf, instBuf] = await Promise.all([
      renderBuf(voxL, voxR, []),
      renderBuf(percL, percR, [{type: 'highpass', freq: 42, q: 0.7}]),
      renderBuf(bassL, bassL, [{type: 'lowpass', freq: 185, q: 1.1}]),
      renderBuf(instL, instR, []),
    ]);

    const calcEnergy = (b: AudioBuffer) => {
      const d = b.getChannelData(0);
      let sum = 0;
      const step = Math.max(1, Math.floor(d.length / 4000));
      let cnt = 0;
      for (let i = 0; i < d.length; i += step) {
        sum += d[i] * d[i];
        cnt++;
      }
      return Math.min(1, Math.sqrt(sum / Math.max(1, cnt)) * 3.5);
    };

    updateSlotTelemetry('music_sep', {
      status: telemetryState.slots.music_sep.source === 'local' ? 'local' : 'active',
      detail: `UVR-MDX-NET [1, 4, ${dimF}, ${dimT}] activo`,
    });

    return [
      {
        id: 'voz',
        name: 'Voz Principal / Coros',
        color: '#c8a642',
        buffer: vozBuf,
        volume: 1,
        muted: false,
        solo: false,
        energy: calcEnergy(vozBuf),
      },
      {
        id: 'percusion',
        name: 'Percusión / Batería',
        color: '#f472b6',
        buffer: percBuf,
        volume: 1,
        muted: false,
        solo: false,
        energy: calcEnergy(percBuf),
      },
      {
        id: 'bajo',
        name: 'Bajo',
        color: '#38bdf8',
        buffer: bassBuf,
        volume: 1,
        muted: false,
        solo: false,
        energy: calcEnergy(bassBuf),
      },
      {
        id: 'instrumental',
        name: 'Instrumental (MDX-Net)',
        color: '#34d399',
        buffer: instBuf,
        volume: 1,
        muted: false,
        solo: false,
        energy: calcEnergy(instBuf),
      },
    ];
  } catch {
    updateSlotTelemetry('music_sep', {
      status: 'fallback',
      detail: 'Respaldo DSP Mid/Side activo',
    });
    return null;
  }
}
