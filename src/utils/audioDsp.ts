import {
  buildChunkRanges16k,
  ensureOnnxRuntime,
  getNeuralTelemetrySnapshot,
  loadLocalOnnxModel,
  ONNX_EXECUTION_OPTIONS,
  probeR2NeuralModels,
  resampleFloat32,
  runNeuralMusicSeparation,
  runNeuralSpeechSeparation,
  subscribeNeuralTelemetry,
} from '../audio/onnxNeuralEngine';
import {binauralSphericalToCartesian} from '../audio/separationEngine';
import {BinauralPosition, LoudnessMetrics, LufsPreset, StemTrack} from '../types';
export type {NeuralSlotKey, NeuralTelemetrySnapshot} from '../audio/onnxNeuralEngine';
export type {AutoImportAnalysisResult} from '../audio/separationEngine';
export {
  attenuateBufferRangeWithCrossfade,
  autoAnalyzeImportedAudio,
  binauralSphericalToCartesian,
  computeGainReductionTelemetry,
  computeOverlapBlockRangesSec,
  extractAudioPoints3D,
  extractAudioPoints3DWithNeural,
  extractVoiceFingerprintFromBuffer,
  renderAllSpeakerIsolatedBuffers,
  renderBinauralMaster48k,
  renderCleanedAudioBuffer,
  renderIsolatedSpeakerBuffer,
} from '../audio/separationEngine';
export {
  buildChunkRanges16k,
  getNeuralTelemetrySnapshot,
  loadLocalOnnxModel,
  ONNX_EXECUTION_OPTIONS,
  probeR2NeuralModels,
  runNeuralSpeechSeparation,
  subscribeNeuralTelemetry,
};

export const SPEAKER_PALETTE = [
  '#c8a642', // ANIDA Gold
  '#38bdf8', // Sky Cyan
  '#f472b6', // Rose
  '#34d399', // Emerald
  '#fb923c', // Amber
  '#a78bfa', // Violet
  '#f87171', // Coral
  '#2dd4bf', // Teal
];

export async function tryInitOnnxWebFromCdn(): Promise<{
  ready: boolean;
  executionProviders: readonly ['wasm'];
}> {
  const ort = await ensureOnnxRuntime();
  return {
    ready: Boolean(ort),
    executionProviders: ONNX_EXECUTION_OPTIONS.executionProviders,
  };
}

export function getAudioContext(): AudioContext {
  const Ctx =
    window.AudioContext ||
    (window as unknown as {webkitAudioContext: typeof AudioContext}).webkitAudioContext;
  return new Ctx();
}

export async function decodeMediaFileToAudioBuffer(
  file: File,
  ctx: AudioContext,
): Promise<AudioBuffer> {
  const arrayBuffer = await file.arrayBuffer();
  return ctx.decodeAudioData(arrayBuffer.slice(0));
}

/**
 * Generates a realistic multi-speaker documentary/debate demo scene with
 * intentional set artifacts (boom thump, 50Hz hum, lav rustle, reverb tail)
 * so students can practice every DSP tool immediately.
 */
export function createDemoMultispeakerBuffer(ctx: AudioContext): AudioBuffer {
  const sr = ctx.sampleRate || 44100;
  const duration = 16;
  const length = sr * duration;
  const buffer = ctx.createBuffer(2, length, sr);
  const left = buffer.getChannelData(0);
  const right = buffer.getChannelData(1);

  const segments: Array<{
    start: number;
    end: number;
    f0: number;
    formant1: number;
    formant2: number;
    pan: number;
  }> = [
    {start: 0.6, end: 3.4, f0: 122, formant1: 520, formant2: 1450, pan: -0.35},
    {start: 3.8, end: 6.9, f0: 218, formant1: 710, formant2: 2100, pan: 0.4},
    {start: 7.3, end: 10.6, f0: 162, formant1: 610, formant2: 1750, pan: 0.05},
    {start: 11.0, end: 15.4, f0: 125, formant1: 540, formant2: 1480, pan: -0.32},
    {start: 13.0, end: 15.6, f0: 222, formant1: 730, formant2: 2150, pan: 0.38},
  ];

  // Deterministic pseudo-random noise
  let seed = 1337;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646 - 0.5;
  };

  for (let i = 0; i < length; i++) {
    const t = i / sr;
    // Ambient room tone + 50 Hz Chile mains hum
    let ambientL = rand() * 0.012 + Math.sin(2 * Math.PI * 50 * t) * 0.016 + Math.sin(2 * Math.PI * 100 * t) * 0.006;
    let ambientR = rand() * 0.012 + Math.sin(2 * Math.PI * 50 * t + 0.1) * 0.016 + Math.sin(2 * Math.PI * 100 * t) * 0.006;

    // Boom mic thump artifact at t = 4.2s and 11.4s (< 100 Hz impulse)
    for (const thumpT of [4.2, 11.4]) {
      const dt = t - thumpT;
      if (dt >= 0 && dt < 0.18) {
        const thump = Math.sin(2 * Math.PI * 58 * dt) * Math.exp(-dt * 24) * 0.42;
        ambientL += thump;
        ambientR += thump;
      }
    }

    // Lavalier clothes friction rustle burst around 8.4s - 8.75s (2.5 - 6 kHz)
    if (t >= 8.4 && t <= 8.75) {
      const env = Math.sin(((t - 8.4) / 0.35) * Math.PI);
      const rustle =
        (Math.sin(2 * Math.PI * 3400 * t) * 0.09 +
          Math.sin(2 * Math.PI * 5200 * t) * 0.07 +
          rand() * 0.14) *
        env;
      ambientL += rustle;
      ambientR += rustle * 0.85;
    }

    let voiceL = 0;
    let voiceR = 0;

    for (const seg of segments) {
      if (t >= seg.start && t <= seg.end) {
        const localT = t - seg.start;
        const dur = seg.end - seg.start;
        // Syllabic cadence envelope (~3.8 Hz)
        const syllable = Math.max(0, 0.55 + 0.45 * Math.sin(2 * Math.PI * 3.6 * localT));
        const edge =
          Math.min(1, localT / 0.06) * Math.min(1, (dur - localT) / 0.08);
        const pitchVib = seg.f0 * (1 + 0.03 * Math.sin(2 * Math.PI * 4.5 * localT));

        // Glottal harmonic stack shaped by formants
        const glottal =
          Math.sin(2 * Math.PI * pitchVib * t) * 0.32 +
          Math.sin(2 * Math.PI * pitchVib * 2 * t) * 0.18 +
          Math.sin(2 * Math.PI * seg.formant1 * t) * 0.16 * Math.sin(2 * Math.PI * pitchVib * t) +
          Math.sin(2 * Math.PI * seg.formant2 * t) * 0.08 * Math.sin(2 * Math.PI * pitchVib * t);

        const sample = glottal * syllable * edge * 0.55;
        const panL = Math.cos(((seg.pan + 1) * Math.PI) / 4);
        const panR = Math.sin(((seg.pan + 1) * Math.PI) / 4);
        voiceL += sample * panL;
        voiceR += sample * panR;
      }
    }

    // Add subtle room reflection delay (85ms)
    const delaySamples = Math.floor(0.085 * sr);
    const prevL = i > delaySamples ? left[i - delaySamples] * 0.18 : 0;
    const prevR = i > delaySamples ? right[i - delaySamples] * 0.18 : 0;

    left[i] = Math.max(-0.98, Math.min(0.98, ambientL + voiceL + prevR * 0.6));
    right[i] = Math.max(-0.98, Math.min(0.98, ambientR + voiceR + prevL * 0.6));
  }

  return buffer;
}

/**
 * Generates a rich musical mix demo (bass + drums + harmonic synth + lead vocal melody)
 * for the 3D Music Stem Separator tab.
 */
export function createDemoMusicMixBuffer(ctx: AudioContext): AudioBuffer {
  const sr = ctx.sampleRate || 44100;
  const duration = 12;
  const length = sr * duration;
  const buffer = ctx.createBuffer(2, length, sr);
  const left = buffer.getChannelData(0);
  const right = buffer.getChannelData(1);

  let seed = 4242;
  const rand = () => {
    seed = (seed * 48271) % 2147483647;
    return (seed - 1) / 2147483646 - 0.5;
  };

  const bpm = 110;
  const beatDur = 60 / bpm;

  for (let i = 0; i < length; i++) {
    const t = i / sr;
    const beatPos = (t % beatDur) / beatDur;
    const beatIdx = Math.floor(t / beatDur);

    // 1. Bass (mono 65-98 Hz)
    const bassFreq = [65.41, 65.41, 82.41, 73.42][beatIdx % 4];
    const bass = Math.sin(2 * Math.PI * bassFreq * t) * 0.24 * Math.exp(-beatPos * 2.1);

    // 2. Drums: kick on every beat, snare on odd beats, hi-hat on 8ths
    const kick = Math.sin(2 * Math.PI * (115 - beatPos * 75) * beatPos * beatDur) * Math.exp(-beatPos * 14) * 0.34;
    const snare = beatIdx % 2 === 1 ? rand() * Math.exp(-beatPos * 18) * 0.25 : 0;
    const eighthPos = ((t * 2) % beatDur) / beatDur;
    const hihat = rand() * Math.exp(-eighthPos * 32) * 0.08;

    // 3. Stereo Instrumental Pad (wide L/R detuned chords)
    const chordRoot = [261.63, 329.63, 392.0];
    let padL = 0;
    let padR = 0;
    for (const f of chordRoot) {
      padL += Math.sin(2 * Math.PI * (f * 0.997) * t) * 0.055;
      padR += Math.sin(2 * Math.PI * (f * 1.003) * t) * 0.055;
    }

    // 4. Center Lead Vocal Synth (440-660 Hz with vibrato)
    const melody = [440, 493.88, 523.25, 440, 587.33, 523.25, 493.88, 392][beatIdx % 8];
    const vibrato = melody * (1 + 0.015 * Math.sin(2 * Math.PI * 5.2 * t));
    const voxEnv = Math.sin(Math.min(1, beatPos) * Math.PI);
    const vox =
      (Math.sin(2 * Math.PI * vibrato * t) * 0.16 +
        Math.sin(2 * Math.PI * vibrato * 2 * t) * 0.06) *
      voxEnv;

    left[i] = Math.max(-0.98, Math.min(0.98, bass + kick + snare + hihat * 0.8 + padL + vox));
    right[i] = Math.max(-0.98, Math.min(0.98, bass + kick + snare + hihat * 1.1 + padR + vox));
  }

  return buffer;
}

// Voice separation, 10ms/4096-FFT analysis, and STFT Wiener rendering live in src/audio/separationEngine.ts

/**
 * Decomposes mixed stereo audio into 4 stems (Voz Principal, Percusión, Bajo, Instrumental)
 * using Mid/Side, multi-band filtering, and transient separation.
 */
export async function separateMusicStems(sourceBuffer: AudioBuffer): Promise<StemTrack[]> {
  await tryInitOnnxWebFromCdn();

  // Attempt UVR-MDX-NET-Inst_HQ_5 neural inference via R2 / local .onnx first
  const neuralStems = await runNeuralMusicSeparation(sourceBuffer);
  if (neuralStems && neuralStems.length === 4) {
    return neuralStems;
  }

  const sr = sourceBuffer.sampleRate;
  const len = sourceBuffer.length;
  const chL = sourceBuffer.getChannelData(0);
  const chR = sourceBuffer.numberOfChannels > 1 ? sourceBuffer.getChannelData(1) : chL;

  const makeBuf = () => {
    const ctx = new OfflineAudioContext(2, len, sr);
    return {ctx, buf: ctx.createBuffer(2, len, sr)};
  };

  // Precompute Mid/Side & simple transient energy
  const mid = new Float32Array(len);
  const sideL = new Float32Array(len);
  const sideR = new Float32Array(len);
  const transientMask = new Float32Array(len);

  let fastEnv = 0;
  let slowEnv = 0;
  for (let i = 0; i < len; i++) {
    const l = chL[i];
    const r = chR[i];
    const m = 0.5 * (l + r);
    mid[i] = m;
    sideL[i] = l - m * 0.82;
    sideR[i] = r - m * 0.82;

    const abs = Math.abs(m);
    fastEnv = fastEnv * 0.92 + abs * 0.08;
    slowEnv = slowEnv * 0.996 + abs * 0.004;
    const ratio = fastEnv / (slowEnv + 1e-5);
    transientMask[i] = Math.min(1, Math.max(0, (ratio - 1.08) * 1.4));
  }

  // Stem 1: Voz Principal (Center Mid band-passed 240 Hz - 4.4 kHz, reduced transients)
  const renderBand = async (
    leftArr: Float32Array,
    rightArr: Float32Array,
    filters: Array<{type: BiquadFilterType; freq: number; q?: number}>,
  ): Promise<AudioBuffer> => {
    const {ctx, buf} = makeBuf();
    buf.getChannelData(0).set(leftArr);
    buf.getChannelData(1).set(rightArr);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    let node: AudioNode = src;
    for (const f of filters) {
      const bq = ctx.createBiquadFilter();
      bq.type = f.type;
      bq.frequency.value = f.freq;
      if (f.q) bq.Q.value = f.q;
      node.connect(bq);
      node = bq;
    }
    node.connect(ctx.destination);
    src.start(0);
    return ctx.startRendering();
  };

  const voxArr = new Float32Array(len);
  const percL = new Float32Array(len);
  const percR = new Float32Array(len);
  const bassArr = new Float32Array(len);

  for (let i = 0; i < len; i++) {
    const tm = transientMask[i];
    voxArr[i] = mid[i] * (1 - tm * 0.45);
    percL[i] = chL[i] * (0.25 + tm * 0.95);
    percR[i] = chR[i] * (0.25 + tm * 0.95);
    bassArr[i] = mid[i] * 1.1;
  }

  const [vozBuf, percBuf, bassBuf, instBuf] = await Promise.all([
    renderBand(voxArr, voxArr, [
      {type: 'highpass', freq: 240, q: 0.9},
      {type: 'lowpass', freq: 4400, q: 0.8},
    ]),
    renderBand(percL, percR, [
      {type: 'highpass', freq: 42, q: 0.7},
    ]),
    renderBand(bassArr, bassArr, [
      {type: 'lowpass', freq: 185, q: 1.1},
    ]),
    renderBand(sideL, sideR, [
      {type: 'highpass', freq: 190, q: 0.8},
      {type: 'lowpass', freq: 11000, q: 0.7},
    ]),
  ]);

  const calcEnergy = (b: AudioBuffer) => {
    const d = b.getChannelData(0);
    let sum = 0;
    const step = Math.max(1, Math.floor(d.length / 4000));
    let count = 0;
    for (let i = 0; i < d.length; i += step) {
      sum += d[i] * d[i];
      count++;
    }
    return Math.min(1, Math.sqrt(sum / Math.max(1, count)) * 3.5);
  };

  return [
    {
      id: 'voz',
      name: 'Voz Principal',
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
      name: 'Instrumental',
      color: '#34d399',
      buffer: instBuf,
      volume: 1,
      muted: false,
      solo: false,
      energy: calcEnergy(instBuf),
    },
  ];
}

/**
 * ITU-R BS.1770 K-weighted LUFS & True Peak measurement
 */
export async function measureLoudnessMetrics(buffer: AudioBuffer): Promise<LoudnessMetrics> {
  const sr = buffer.sampleRate;
  const offline = new OfflineAudioContext(buffer.numberOfChannels, buffer.length, sr);
  const src = offline.createBufferSource();
  src.buffer = buffer;

  // Stage 1: K-weighting high-shelf (+4 dB above 1.5 kHz)
  const shelf = offline.createBiquadFilter();
  shelf.type = 'highshelf';
  shelf.frequency.value = 1500;
  shelf.gain.value = 4.0;

  // Stage 2: RLB high-pass (38 Hz)
  const hpf = offline.createBiquadFilter();
  hpf.type = 'highpass';
  hpf.frequency.value = 38;
  hpf.Q.value = 0.5;

  src.connect(shelf);
  shelf.connect(hpf);
  hpf.connect(offline.destination);
  src.start(0);
  const weighted = await offline.startRendering();

  const chCount = weighted.numberOfChannels;
  const winLen = Math.max(1, Math.floor(0.4 * sr)); // 400ms block
  const hop = Math.max(1, Math.floor(0.1 * sr));
  const blockLoudness: number[] = [];

  for (let start = 0; start + winLen <= weighted.length; start += hop) {
    let meanSqSum = 0;
    for (let ch = 0; ch < chCount; ch++) {
      const data = weighted.getChannelData(ch);
      let s = 0;
      for (let i = 0; i < winLen; i++) {
        const v = data[start + i];
        s += v * v;
      }
      meanSqSum += s / winLen;
    }
    const lu = -0.691 + 10 * Math.log10(Math.max(1e-12, meanSqSum));
    if (lu > -70) blockLoudness.push(lu);
  }

  const integratedLufs =
    blockLoudness.length > 0
      ? blockLoudness.reduce((a, b) => a + b, 0) / blockLoudness.length
      : -60;

  const shortTermMaxLufs =
    blockLoudness.length > 0 ? Math.max(...blockLoudness) : -60;
  const minLu = blockLoudness.length > 0 ? Math.min(...blockLoudness) : integratedLufs;

  // True Peak (4x linear oversampling approximation)
  let peak = 1e-6;
  for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
    const d = buffer.getChannelData(ch);
    for (let i = 1; i < d.length; i++) {
      const a = d[i - 1];
      const b = d[i];
      for (let k = 0; k < 4; k++) {
        const interp = Math.abs(a + (b - a) * (k / 4));
        if (interp > peak) peak = interp;
      }
    }
  }
  const truePeakDb = 20 * Math.log10(peak);

  return {
    integratedLufs: Number(integratedLufs.toFixed(1)),
    truePeakDb: Number(truePeakDb.toFixed(1)),
    shortTermMaxLufs: Number(shortTermMaxLufs.toFixed(1)),
    dynamicRangeLu: Number(Math.max(1, shortTermMaxLufs - minLu).toFixed(1)),
  };
}

export async function normalizeBufferToLufs(
  buffer: AudioBuffer,
  targetLufs: LufsPreset,
): Promise<AudioBuffer> {
  const metrics = await measureLoudnessMetrics(buffer);
  const deltaDb = targetLufs - metrics.integratedLufs;
  const linearGain = Math.pow(10, deltaDb / 20);
  const ceiling = Math.pow(10, -1.0 / 20); // -1.0 dBTP True Peak limit

  const ctx = new OfflineAudioContext(
    buffer.numberOfChannels,
    buffer.length,
    buffer.sampleRate,
  );
  const out = ctx.createBuffer(
    buffer.numberOfChannels,
    buffer.length,
    buffer.sampleRate,
  );

  for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
    const src = buffer.getChannelData(ch);
    const dst = out.getChannelData(ch);
    for (let i = 0; i < src.length; i++) {
      let val = src[i] * linearGain;
      if (Math.abs(val) > ceiling) {
        val = Math.sign(val) * ceiling;
      }
      dst[i] = val;
    }
  }
  return out;
}

/**
 * Room Tone Extractor (2s window) and seamless silence filler
 */
export function extractRoomToneSlice(
  buffer: AudioBuffer,
  startSec: number,
  durationSec = 2.0,
): AudioBuffer {
  const sr = buffer.sampleRate;
  const sliceLen = Math.max(Math.floor(0.5 * sr), Math.floor(durationSec * sr));
  const startIdx = Math.max(0, Math.min(buffer.length - sliceLen, Math.floor(startSec * sr)));

  const ctx = new OfflineAudioContext(buffer.numberOfChannels, sliceLen, sr);
  const tone = ctx.createBuffer(buffer.numberOfChannels, sliceLen, sr);
  const fade = Math.min(Math.floor(0.08 * sr), Math.floor(sliceLen / 4));

  for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
    const src = buffer.getChannelData(ch);
    const dst = tone.getChannelData(ch);
    for (let i = 0; i < sliceLen; i++) {
      const s = src[startIdx + i] ?? 0;
      let env = 1;
      if (i < fade) env = i / fade;
      else if (i > sliceLen - fade) env = (sliceLen - i) / fade;
      dst[i] = s * env;
    }
  }
  return tone;
}

export function applyRoomToneFill(
  sourceBuffer: AudioBuffer,
  roomTone: AudioBuffer,
  thresholdDbfs = -45,
): AudioBuffer {
  const sr = sourceBuffer.sampleRate;
  const ctx = new OfflineAudioContext(
    sourceBuffer.numberOfChannels,
    sourceBuffer.length,
    sr,
  );
  const out = ctx.createBuffer(
    sourceBuffer.numberOfChannels,
    sourceBuffer.length,
    sr,
  );
  const threshLin = Math.pow(10, thresholdDbfs / 20);
  const toneLen = roomTone.length;

  for (let ch = 0; ch < sourceBuffer.numberOfChannels; ch++) {
    const src = sourceBuffer.getChannelData(ch);
    const tone = roomTone.getChannelData(Math.min(ch, roomTone.numberOfChannels - 1));
    const dst = out.getChannelData(ch);

    let env = 0;
    for (let i = 0; i < src.length; i++) {
      const s = src[i];
      env = env * 0.995 + Math.abs(s) * 0.005;
      if (env < threshLin) {
        const blend = 1 - env / threshLin;
        dst[i] = s + tone[i % toneLen] * blend;
      } else {
        dst[i] = s;
      }
    }
  }
  return out;
}

/**
 * Cross-correlation waveform synchronizer between camera audio & external WAV recorder
 */
export function computeWaveformSyncOffset(
  cameraBuffer: AudioBuffer,
  externalBuffer: AudioBuffer,
): {offsetSeconds: number; confidence: number} {
  const downsampleRate = 500; // 2ms envelope bins
  const buildEnv = (buf: AudioBuffer) => {
    const step = Math.max(1, Math.floor(buf.sampleRate / downsampleRate));
    const data = buf.getChannelData(0);
    const out = new Float32Array(Math.floor(data.length / step));
    for (let i = 0; i < out.length; i++) {
      let peak = 0;
      const base = i * step;
      for (let j = 0; j < step && base + j < data.length; j++) {
        const v = Math.abs(data[base + j]);
        if (v > peak) peak = v;
      }
      out[i] = peak;
    }
    return out;
  };

  const envA = buildEnv(cameraBuffer);
  const envB = buildEnv(externalBuffer);
  const maxLag = Math.min(Math.floor(downsampleRate * 8), Math.floor(envA.length / 2));

  let bestLag = 0;
  let bestScore = -1;
  let normA = 0;
  for (let i = 0; i < envA.length; i++) normA += envA[i] * envA[i];
  let normB = 0;
  for (let i = 0; i < envB.length; i++) normB += envB[i] * envB[i];
  const denom = Math.sqrt(normA * normB) + 1e-8;

  for (let lag = -maxLag; lag <= maxLag; lag++) {
    let corr = 0;
    for (let i = 0; i < envA.length; i++) {
      const j = i + lag;
      if (j >= 0 && j < envB.length) {
        corr += envA[i] * envB[j];
      }
    }
    const score = corr / denom;
    if (score > bestScore) {
      bestScore = score;
      bestLag = lag;
    }
  }

  return {
    offsetSeconds: Number((bestLag / downsampleRate).toFixed(3)),
    confidence: Math.min(99, Math.max(15, Math.round(bestScore * 100))),
  };
}

export function computePhaseCorrelation(buffer: AudioBuffer, timeSec: number): number {
  if (buffer.numberOfChannels < 2) return 1.0;
  const sr = buffer.sampleRate;
  const start = Math.max(0, Math.floor(timeSec * sr));
  const len = Math.min(2048, buffer.length - start);
  if (len < 64) return 1.0;
  const l = buffer.getChannelData(0);
  const r = buffer.getChannelData(1);
  let lr = 0;
  let ll = 0;
  let rr = 0;
  for (let i = start; i < start + len; i++) {
    lr += l[i] * r[i];
    ll += l[i] * l[i];
    rr += r[i] * r[i];
  }
  const denom = Math.sqrt(ll * rr);
  if (denom < 1e-8) return 1.0;
  return Math.max(-1, Math.min(1, Number((lr / denom).toFixed(2))));
}

/**
 * Renders stems through Web Audio HRTF PannerNodes at 48 kHz for 24-bit binaural export.
 */
export async function renderBinauralStemsBuffer(
  stems: StemTrack[],
  binauralMap: Record<StemTrack['id'], BinauralPosition>,
  targetSr = 48000,
): Promise<AudioBuffer | null> {
  if (stems.length === 0) return null;
  const anySolo = stems.some((s) => s.solo);
  const activeStems = stems.filter((s) => (anySolo ? s.solo && !s.muted : !s.muted));
  if (activeStems.length === 0) return null;

  const refBuf = activeStems[0].buffer;
  const srcSr = refBuf.sampleRate;
  const targetLen =
    targetSr === srcSr
      ? refBuf.length
      : Math.max(1, Math.round((refBuf.length * targetSr) / srcSr));

  const offline = new OfflineAudioContext(2, targetLen, targetSr);
  for (const stem of activeStems) {
    const ch0 = stem.buffer.getChannelData(0);
    const ch1 = stem.buffer.numberOfChannels > 1 ? stem.buffer.getChannelData(1) : ch0;
    const mono = new Float32Array(stem.buffer.length);
    for (let i = 0; i < mono.length; i++) mono[i] = 0.5 * (ch0[i] + ch1[i]);
    const resampled =
      targetSr === srcSr ? mono : resampleFloat32(mono, srcSr, targetSr, targetLen);
    const b = offline.createBuffer(1, resampled.length, targetSr);
    b.getChannelData(0).set(resampled);

    const src = offline.createBufferSource();
    src.buffer = b;
    const gain = offline.createGain();
    gain.gain.value = stem.volume;
    src.connect(gain);

    const spatial = binauralMap[stem.id];
    if (spatial?.enabled) {
      const panner = offline.createPanner();
      panner.panningModel = 'HRTF';
      panner.distanceModel = 'inverse';
      panner.refDistance = 1.0;
      panner.maxDistance = 10.0;
      panner.rolloffFactor = 1.05;
      const pos = binauralSphericalToCartesian(spatial);
      panner.positionX.value = pos.x;
      panner.positionY.value = pos.y;
      panner.positionZ.value = pos.z;
      gain.connect(panner);
      panner.connect(offline.destination);
    } else {
      gain.connect(offline.destination);
    }
    src.start(0);
  }
  return offline.startRendering();
}

/**
 * Encodes any AudioBuffer into a downloadable 16-bit or 24-bit PCM WAV Blob.
 */
export function audioBufferToWavBlob(
  buffer: AudioBuffer,
  bitDepth: 16 | 24 = 16,
): Blob {
  const numChannels = Math.min(2, buffer.numberOfChannels);
  const sampleRate = buffer.sampleRate;
  const format = 1; // PCM
  const numSamples = buffer.length;
  const bytesPerSample = bitDepth / 8;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = numSamples * blockAlign;
  const arrayBuffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(arrayBuffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, format, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitDepth, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  const ch0 = buffer.getChannelData(0);
  const ch1 = numChannels > 1 ? buffer.getChannelData(1) : ch0;

  let offset = 44;
  if (bitDepth === 24) {
    const writeInt24 = (sample: number) => {
      const clamped = Math.max(-1, Math.min(1, sample));
      const val = clamped < 0 ? Math.round(clamped * 0x800000) : Math.round(clamped * 0x7fffff);
      view.setUint8(offset, val & 0xff);
      view.setUint8(offset + 1, (val >> 8) & 0xff);
      view.setUint8(offset + 2, (val >> 16) & 0xff);
      offset += 3;
    };
    for (let i = 0; i < numSamples; i++) {
      writeInt24(ch0[i]);
      if (numChannels > 1) writeInt24(ch1[i]);
    }
  } else {
    for (let i = 0; i < numSamples; i++) {
      const s0 = Math.max(-1, Math.min(1, ch0[i]));
      view.setInt16(offset, s0 < 0 ? s0 * 0x8000 : s0 * 0x7fff, true);
      offset += 2;
      if (numChannels > 1) {
        const s1 = Math.max(-1, Math.min(1, ch1[i]));
        view.setInt16(offset, s1 < 0 ? s1 * 0x8000 : s1 * 0x7fff, true);
        offset += 2;
      }
    }
  }

  return new Blob([arrayBuffer], {type: 'audio/wav'});
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}
