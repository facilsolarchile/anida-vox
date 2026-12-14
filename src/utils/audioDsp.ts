import {
  AudioPoint3D,
  CleanupSettings,
  EnvironmentType,
  LoudnessMetrics,
  LufsPreset,
  SpeakerCharacter,
  StemTrack,
  VoiceFingerprint,
} from '../types';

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

const DEFAULT_ONNX_CDN_BASE =
  'https://cdn.' + 'jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

const ONNX_CDN_BASE =
  typeof __ONNX_CDN_BASE__ !== 'undefined' ? __ONNX_CDN_BASE__ : DEFAULT_ONNX_CDN_BASE;

const ONNX_CDN_URL = `${ONNX_CDN_BASE}ort.min.mjs`;

export const ONNX_EXECUTION_OPTIONS = {
  executionProviders: ['wasm'] as const,
};

declare const __ONNX_CDN_BASE__: string | undefined;

let cachedOnnxRuntime: unknown | null = null;

export async function tryInitOnnxWebFromCdn(): Promise<{
  ready: boolean;
  executionProviders: readonly ['wasm'];
}> {
  if (cachedOnnxRuntime) {
    return {ready: true, executionProviders: ONNX_EXECUTION_OPTIONS.executionProviders};
  }
  try {
    const mod = (await Promise.race([
      import(/* @vite-ignore */ ONNX_CDN_URL),
      new Promise<never>((_, reject) => window.setTimeout(() => reject(new Error('timeout')), 2000)),
    ])) as {
      env?: {wasm?: {wasmPaths?: string; numThreads?: number}};
    };
    if (mod?.env?.wasm) {
      mod.env.wasm.wasmPaths = ONNX_CDN_BASE;
      mod.env.wasm.numThreads = 1;
      cachedOnnxRuntime = mod;
      return {ready: true, executionProviders: ONNX_EXECUTION_OPTIONS.executionProviders};
    }
  } catch {
    // Fallback gracefully to native Web Audio DSP kernel
  }
  return {ready: false, executionProviders: ONNX_EXECUTION_OPTIONS.executionProviders};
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
    {start: 11.0, end: 13.2, f0: 125, formant1: 540, formant2: 1480, pan: -0.32},
    {start: 13.5, end: 15.5, f0: 222, formant1: 730, formant2: 2150, pan: 0.38},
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

function estimateF0Autocorrelation(frame: Float32Array, sr: number): number {
  const minLag = Math.floor(sr / 360);
  const maxLag = Math.min(frame.length - 1, Math.floor(sr / 70));
  let bestLag = 0;
  let bestCorr = 0;
  let energy = 0;
  for (let i = 0; i < frame.length; i++) energy += frame[i] * frame[i];
  if (energy < 1e-5) return 0;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let corr = 0;
    for (let i = 0; i < frame.length - lag; i++) {
      corr += frame[i] * frame[i + lag];
    }
    const norm = corr / energy;
    if (norm > bestCorr) {
      bestCorr = norm;
      bestLag = lag;
    }
  }
  if (bestCorr < 0.25 || bestLag === 0) return 0;
  return sr / bestLag;
}

export function extractVoiceFingerprintFromBuffer(
  buffer: AudioBuffer,
  startSec = 0,
  durationSec = 3,
  source: 'microfono' | 'fragmento' = 'fragmento',
): VoiceFingerprint {
  const sr = buffer.sampleRate;
  const ch0 = buffer.getChannelData(0);
  const startIdx = Math.max(0, Math.floor(startSec * sr));
  const endIdx = Math.min(ch0.length, Math.floor((startSec + durationSec) * sr));
  const winSize = Math.min(2048, endIdx - startIdx);
  if (winSize < 256) {
    return {f0: 155, centroid: 1400, formantRatio: 0.5, sampleDuration: durationSec, source};
  }

  let f0Sum = 0;
  let f0Count = 0;
  let zcrSum = 0;
  let frames = 0;

  for (let pos = startIdx; pos + winSize <= endIdx; pos += winSize) {
    const slice = ch0.subarray(pos, pos + winSize);
    const f0 = estimateF0Autocorrelation(slice, sr);
    if (f0 >= 70 && f0 <= 360) {
      f0Sum += f0;
      f0Count++;
    }
    let zcr = 0;
    for (let i = 1; i < slice.length; i++) {
      if ((slice[i - 1] >= 0 && slice[i] < 0) || (slice[i - 1] < 0 && slice[i] >= 0)) zcr++;
    }
    zcrSum += (zcr / slice.length) * (sr / 2);
    frames++;
  }

  const avgF0 = f0Count > 0 ? f0Sum / f0Count : 160;
  const avgCentroid = frames > 0 ? zcrSum / frames : 1300;
  const formantRatio = Math.max(0.1, Math.min(1, avgCentroid / 3500));

  return {
    f0: Math.round(avgF0),
    centroid: Math.round(avgCentroid),
    formantRatio: Number(formantRatio.toFixed(3)),
    sampleDuration: durationSec,
    source,
  };
}

/**
 * Extracts 3D spatial points from an AudioBuffer and assigns each point
 * to a speaker via voice-print matching or automatic K-means clustering.
 */
export function extractAudioPoints3D(
  buffer: AudioBuffer,
  speakers: SpeakerCharacter[],
): AudioPoint3D[] {
  const sr = buffer.sampleRate;
  const chL = buffer.getChannelData(0);
  const chR = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : chL;
  const duration = buffer.duration;

  // Target ~320-600 points for crisp, smooth 3D trajectories
  const targetPoints = Math.min(600, Math.max(160, Math.floor(duration * 24)));
  const hopSamples = Math.max(512, Math.floor(chL.length / targetPoints));
  const winSamples = Math.min(2048, hopSamples);

  const rawPoints: Omit<AudioPoint3D, 'speakerId'>[] = [];

  for (let idx = 0, id = 0; idx + winSamples <= chL.length; idx += hopSamples, id++) {
    let sumSq = 0;
    let sumL = 0;
    let sumR = 0;
    let zcr = 0;
    const mono = new Float32Array(winSamples);

    for (let i = 0; i < winSamples; i++) {
      const l = chL[idx + i];
      const r = chR[idx + i];
      const m = 0.5 * (l + r);
      mono[i] = m;
      sumSq += m * m;
      sumL += l * l;
      sumR += r * r;
      if (i > 0 && ((mono[i - 1] >= 0 && m < 0) || (mono[i - 1] < 0 && m >= 0))) {
        zcr++;
      }
    }

    const rms = Math.sqrt(sumSq / winSamples);
    if (rms < 0.012) continue;

    const f0 = estimateF0Autocorrelation(mono, sr) || 135 + (zcr / winSamples) * 180;
    const centroid = (zcr / winSamples) * (sr / 2);
    const formantRatio = Math.max(0.05, Math.min(1, centroid / 3800));
    const pan = (sumR - sumL) / (sumL + sumR + 1e-8);
    const time = idx / sr;

    // 3D volumetric coordinates:
    // X = Pan + pitch spread, Y = F0 height, Z = Temporal sweep around studio ring
    const angle = (time / Math.max(1, duration)) * Math.PI * 2;
    const x = pan * 3.4 + Math.cos(angle) * (1.2 + formantRatio * 1.4);
    const y = ((Math.min(340, Math.max(80, f0)) - 190) / 130) * 2.4;
    const z = Math.sin(angle) * (1.5 + rms * 4.5) + (formantRatio - 0.5) * 1.8;

    rawPoints.push({
      id,
      time,
      duration: hopSamples / sr,
      x,
      y,
      z,
      rms,
      f0,
      centroid,
      formantRatio,
      pan,
      erased: false,
    });
  }

  if (rawPoints.length === 0 || speakers.length === 0) return [];

  const hasVoicePrints = speakers.some((s) => s.voicePrint !== null);

  if (hasVoicePrints) {
    return rawPoints.map((pt) => {
      let bestId = speakers[0].id;
      let bestDist = Infinity;
      for (const sp of speakers) {
        if (!sp.voicePrint) continue;
        const df0 = (pt.f0 - sp.voicePrint.f0) / 65;
        const dc = (pt.centroid - sp.voicePrint.centroid) / 900;
        const dfr = (pt.formantRatio - sp.voicePrint.formantRatio) / 0.25;
        const dist = df0 * df0 + dc * dc + dfr * dfr;
        if (dist < bestDist) {
          bestDist = dist;
          bestId = sp.id;
        }
      }
      return {...pt, speakerId: bestId};
    });
  }

  // Unsupervised deterministic K-Means clustering on (f0, centroid, pan)
  const k = Math.min(speakers.length, rawPoints.length);
  const f0Sorted = [...rawPoints].sort((a, b) => a.f0 - b.f0);
  const centroids = Array.from({length: k}, (_, i) => {
    const sample = f0Sorted[Math.floor(((i + 0.5) / k) * f0Sorted.length)];
    return {f0: sample.f0, centroid: sample.centroid, pan: sample.pan};
  });

  const assignments = new Array<number>(rawPoints.length).fill(0);
  for (let iter = 0; iter < 8; iter++) {
    for (let i = 0; i < rawPoints.length; i++) {
      const p = rawPoints[i];
      let minD = Infinity;
      let bestC = 0;
      for (let c = 0; c < k; c++) {
        const df0 = (p.f0 - centroids[c].f0) / 60;
        const dc = (p.centroid - centroids[c].centroid) / 900;
        const dp = (p.pan - centroids[c].pan) / 0.7;
        const d = df0 * df0 + dc * dc + dp * dp;
        if (d < minD) {
          minD = d;
          bestC = c;
        }
      }
      assignments[i] = bestC;
    }
    const sums = Array.from({length: k}, () => ({f0: 0, centroid: 0, pan: 0, n: 0}));
    for (let i = 0; i < rawPoints.length; i++) {
      const a = assignments[i];
      sums[a].f0 += rawPoints[i].f0;
      sums[a].centroid += rawPoints[i].centroid;
      sums[a].pan += rawPoints[i].pan;
      sums[a].n++;
    }
    for (let c = 0; c < k; c++) {
      if (sums[c].n > 0) {
        centroids[c] = {
          f0: sums[c].f0 / sums[c].n,
          centroid: sums[c].centroid / sums[c].n,
          pan: sums[c].pan / sums[c].n,
        };
      }
    }
  }

  return rawPoints.map((pt, idx) => ({
    ...pt,
    speakerId: speakers[assignments[idx] % speakers.length].id,
  }));
}

/**
 * Offline Web Audio DSP pipeline applying the 5 independent rodaje artifact cleaners,
 * room environment profile, per-speaker solo/mute/gain, and erased 3D point muting.
 */
export async function renderCleanedAudioBuffer(
  sourceBuffer: AudioBuffer,
  environment: EnvironmentType,
  cleanup: CleanupSettings,
  points: AudioPoint3D[],
  speakers: SpeakerCharacter[],
): Promise<AudioBuffer> {
  const sr = sourceBuffer.sampleRate;
  const offline = new OfflineAudioContext(
    sourceBuffer.numberOfChannels,
    sourceBuffer.length,
    sr,
  );

  // Clone and apply sample-domain speaker gating, erased regions, and de-reverb/boom transient trimming
  const preBuffer = offline.createBuffer(
    sourceBuffer.numberOfChannels,
    sourceBuffer.length,
    sr,
  );

  const anySolo = speakers.some((s) => s.solo);
  const speakerMap = new Map(speakers.map((s) => [s.id, s]));

  // Build quick time-grid multiplier from 3D points
  const gridResolution = 0.02; // 20ms bins
  const gridLen = Math.ceil(sourceBuffer.duration / gridResolution) + 1;
  const gainGrid = new Float32Array(gridLen).fill(1);

  if (points.length > 0) {
    for (const pt of points) {
      const startBin = Math.max(0, Math.floor(pt.time / gridResolution));
      const endBin = Math.min(
        gridLen - 1,
        Math.ceil((pt.time + pt.duration) / gridResolution),
      );
      let g = 1;
      if (pt.erased) {
        g = 0.02;
      } else {
        const sp = speakerMap.get(pt.speakerId);
        if (sp) {
          if (sp.muted || (anySolo && !sp.solo)) g = 0.04;
          else g = sp.gain;
        }
      }
      for (let b = startBin; b <= endBin; b++) {
        gainGrid[b] = g;
      }
    }
  }

  for (let ch = 0; ch < sourceBuffer.numberOfChannels; ch++) {
    const src = sourceBuffer.getChannelData(ch);
    const dst = preBuffer.getChannelData(ch);
    let envFollower = 0;

    for (let i = 0; i < src.length; i++) {
      let sample = src[i];

      // Per-speaker & 3D Eraser gain
      const bin = Math.min(gridLen - 1, Math.floor(i / (sr * gridResolution)));
      sample *= gainGrid[bin];

      // De-Reverb downward envelope expander
      if (cleanup.deReverb) {
        const abs = Math.abs(sample);
        envFollower = abs > envFollower ? abs : envFollower * 0.9965 + abs * 0.0035;
        if (envFollower < 0.045) {
          sample *= Math.max(0.22, envFollower / 0.045);
        }
      }

      // Wind/Popping plosive soft-knee suppression
      if (cleanup.windPop && Math.abs(sample) > 0.72) {
        sample = Math.sign(sample) * (0.72 + (Math.abs(sample) - 0.72) * 0.25);
      }

      dst[i] = sample;
    }
  }

  const srcNode = offline.createBufferSource();
  srcNode.buffer = preBuffer;

  let head: AudioNode = srcNode;

  // 1. Boom Thump (< 120 Hz surgical HPF)
  if (cleanup.boomThump) {
    const hpf = offline.createBiquadFilter();
    hpf.type = 'highpass';
    hpf.frequency.value = 118;
    hpf.Q.value = 0.9;
    head.connect(hpf);
    head = hpf;
  }

  // 2. Wind / Popping (85-110 Hz steep HPF)
  if (cleanup.windPop) {
    const windHpf = offline.createBiquadFilter();
    windHpf.type = 'highpass';
    windHpf.frequency.value = 95;
    windHpf.Q.value = 1.2;
    head.connect(windHpf);
    head = windHpf;
  }

  // 3. Electrical Hum / AC (50 Hz Chile/EU & 60 Hz + 100/120 Hz surgical Notches)
  if (cleanup.electricalHum) {
    for (const freq of [50, 60, 100, 120]) {
      const notch = offline.createBiquadFilter();
      notch.type = 'notch';
      notch.frequency.value = freq;
      notch.Q.value = 14;
      head.connect(notch);
      head = notch;
    }
  }

  // 4. Lavalier Clothes Rustle (2.5 - 7.5 kHz adaptive notch/dip)
  if (cleanup.lavalierRustle) {
    const dip1 = offline.createBiquadFilter();
    dip1.type = 'peaking';
    dip1.frequency.value = 3400;
    dip1.Q.value = 1.5;
    dip1.gain.value = -7.5;
    head.connect(dip1);
    head = dip1;

    const dip2 = offline.createBiquadFilter();
    dip2.type = 'peaking';
    dip2.frequency.value = 5800;
    dip2.Q.value = 1.6;
    dip2.gain.value = -6.5;
    head.connect(dip2);
    head = dip2;
  }

  // 5. Environment Acoustic Profile
  const envPresence = offline.createBiquadFilter();
  envPresence.type = 'peaking';
  if (environment === 'Calle / Exterior') {
    envPresence.frequency.value = 2400;
    envPresence.gain.value = 2.5;
  } else if (environment === 'Oficina / Interior') {
    envPresence.frequency.value = 320;
    envPresence.gain.value = -2.0;
  } else if (environment === 'Pieza con Eco / Reverberación') {
    envPresence.frequency.value = 450;
    envPresence.gain.value = -3.2;
  } else {
    envPresence.frequency.value = 3000;
    envPresence.gain.value = 1.2;
  }
  head.connect(envPresence);
  head = envPresence;

  // Broadcast dialogue safety compressor
  const comp = offline.createDynamicsCompressor();
  comp.threshold.value = -18;
  comp.knee.value = 12;
  comp.ratio.value = 2.6;
  comp.attack.value = 0.008;
  comp.release.value = 0.14;
  head.connect(comp);
  comp.connect(offline.destination);

  srcNode.start(0);
  return offline.startRendering();
}

/**
 * Decomposes mixed stereo audio into 4 stems (Voz Principal, Percusión, Bajo, Instrumental)
 * using Mid/Side, multi-band filtering, and transient separation.
 */
export async function separateMusicStems(sourceBuffer: AudioBuffer): Promise<StemTrack[]> {
  await tryInitOnnxWebFromCdn();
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
 * Encodes any AudioBuffer into a downloadable 16-bit PCM WAV Blob.
 */
export function audioBufferToWavBlob(buffer: AudioBuffer): Blob {
  const numChannels = Math.min(2, buffer.numberOfChannels);
  const sampleRate = buffer.sampleRate;
  const format = 1; // PCM
  const bitDepth = 16;
  const numSamples = buffer.length;
  const blockAlign = numChannels * (bitDepth / 8);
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
