import {
  AudioPoint3D,
  BinauralPosition,
  CleanupSettings,
  EnvironmentType,
  GainReductionTelemetry,
  SpeakerCharacter,
  VoiceFingerprint,
} from '../types';
import {
  estimatePitchYin,
  fft,
  findBestHarmonicComb,
  getHannWindow,
  ifft,
} from './fft';
import {
  applySafeGainAndSoftLimiterChannels,
  resampleFloat32,
  runNeuralDenoise,
  runNeuralVad,
  yieldToUi,
} from './onnxNeuralEngine';

const ANALYSIS_FFT_SIZE = 4096;
const ANALYSIS_WIN_SIZE = 2048;
const ANALYSIS_HOP_SEC = 0.01; // 10 ms sub-syllable resolution (480 samples @ 48 kHz)
const STFT_WIN_SIZE = 2048; // 2048-sample Hann window
const STFT_FFT_SIZE = 4096; // 4096-pt zero-padded FFT for 11.7 Hz bin resolution
const STFT_HOP = 480; // 10 ms hop @ 48 kHz (~76.6% overlap)
const ENVELOPE_BANDS = 32;

function getBandIndex(freq: number, maxFreq = 7600): number {
  if (freq <= 65) return 0;
  const norm = Math.log2(Math.min(maxFreq, freq) / 65) / Math.log2(maxFreq / 65);
  return Math.max(0, Math.min(ENVELOPE_BANDS - 1, Math.floor(norm * ENVELOPE_BANDS)));
}

const MFCC_FILTERS = 26;
const MFCC_COEFFS = 13;

function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel: number): number {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

const melBankCache = new Map<string, Float32Array[]>();

function getMelFilterbank(sr: number, fftSize: number): Float32Array[] {
  const key = `${sr}:${fftSize}`;
  const existing = melBankCache.get(key);
  if (existing) return existing;

  const half = fftSize >> 1;
  const lowMel = hzToMel(80);
  const highMel = hzToMel(Math.min(7600, sr * 0.48));
  const melPoints = new Float32Array(MFCC_FILTERS + 2);
  for (let i = 0; i < melPoints.length; i++) {
    melPoints[i] = lowMel + ((highMel - lowMel) * i) / (MFCC_FILTERS + 1);
  }
  const bins = Array.from(melPoints, (m) =>
    Math.min(half, Math.max(1, Math.floor(((fftSize + 1) * melToHz(m)) / sr))),
  );

  const filters: Float32Array[] = [];
  for (let m = 1; m <= MFCC_FILTERS; m++) {
    const f = new Float32Array(half + 1);
    const left = bins[m - 1];
    const center = bins[m];
    const right = bins[m + 1];
    for (let k = left; k < center; k++) {
      f[k] = (k - left) / Math.max(1, center - left);
    }
    for (let k = center; k <= right; k++) {
      f[k] = (right - k) / Math.max(1, right - center);
    }
    filters.push(f);
  }
  melBankCache.set(key, filters);
  return filters;
}

function computeMfcc13FromMagSq(
  magSq: Float32Array,
  sr: number,
  fftSize: number,
): number[] {
  const bank = getMelFilterbank(sr, fftSize);
  const logEnergies = new Float32Array(MFCC_FILTERS);
  for (let m = 0; m < MFCC_FILTERS; m++) {
    const f = bank[m];
    let e = 1e-10;
    for (let k = 1; k < f.length; k++) {
      if (f[k] > 0) e += magSq[k] * f[k];
    }
    logEnergies[m] = Math.log(e);
  }

  // Type-II DCT for c0..c12; normalize c1..c12 for timbre comparison independent of overall loudness
  const mfcc = new Array<number>(MFCC_COEFFS).fill(0);
  const scale = Math.sqrt(2 / MFCC_FILTERS);
  for (let n = 0; n < MFCC_COEFFS; n++) {
    let sum = 0;
    for (let m = 0; m < MFCC_FILTERS; m++) {
      sum += logEnergies[m] * Math.cos((Math.PI * n * (m + 0.5)) / MFCC_FILTERS);
    }
    mfcc[n] = Number((sum * scale).toFixed(4));
  }
  return mfcc;
}

function mfccDistance(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  if (len <= 1) return 0;
  // Skip c0 (overall gain) and compare c1..c12 vocal tract shape
  let sumSq = 0;
  for (let i = 1; i < len; i++) {
    const d = (a[i] - b[i]) / (i <= 4 ? 3.2 : 2.2);
    sumSq += d * d;
  }
  return sumSq / Math.max(1, len - 1);
}

function computeSpectralFeaturesFromFft(
  slice: Float32Array,
  sr: number,
  fftSize: number,
): {
  centroid: number;
  formant1: number;
  formant2: number;
  formantRatio: number;
  envelope32: number[];
  mfcc: number[];
  magSq: Float32Array;
} {
  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);
  const win = getHannWindow(slice.length);
  for (let i = 0; i < slice.length; i++) {
    re[i] = slice[i] * win[i];
  }
  fft(re, im);

  const half = fftSize >> 1;
  const binHz = sr / fftSize;
  const magSq = new Float32Array(half + 1);
  const bands = new Float32Array(ENVELOPE_BANDS);
  const bandCounts = new Float32Array(ENVELOPE_BANDS);

  let weightedFreq = 0;
  let totalMag = 0;
  let f1Peak = 0;
  let f1Freq = 540;
  let f2Peak = 0;
  let f2Freq = 1650;

  const maxBin = Math.min(half, Math.floor(8000 / binHz));
  for (let b = 1; b <= maxBin; b++) {
    const p = re[b] * re[b] + im[b] * im[b];
    magSq[b] = p;
    const m = Math.sqrt(p);
    const freq = b * binHz;

    if (freq >= 70 && freq <= 7600) {
      weightedFreq += freq * m;
      totalMag += m;
      const band = getBandIndex(freq);
      bands[band] += p;
      bandCounts[band] += 1;
    }

    if (freq >= 240 && freq <= 900 && p > f1Peak) {
      f1Peak = p;
      f1Freq = freq;
    } else if (freq > 900 && freq <= 2900 && p > f2Peak) {
      f2Peak = p;
      f2Freq = freq;
    }
  }

  let envNorm = 0;
  const envelope32 = new Array<number>(ENVELOPE_BANDS);
  for (let i = 0; i < ENVELOPE_BANDS; i++) {
    const val = Math.log1p((bands[i] / Math.max(1, bandCounts[i])) * 400);
    envelope32[i] = val;
    envNorm += val * val;
  }
  const denom = Math.sqrt(envNorm) || 1;
  for (let i = 0; i < ENVELOPE_BANDS; i++) {
    envelope32[i] = Number((envelope32[i] / denom).toFixed(4));
  }

  const centroid = totalMag > 1e-8 ? weightedFreq / totalMag : 1350;
  const formantRatio = Math.max(0.05, Math.min(1, (f2Freq - f1Freq) / 2200));
  const mfcc = computeMfcc13FromMagSq(magSq, sr, fftSize);

  return {centroid, formant1: f1Freq, formant2: f2Freq, formantRatio, envelope32, mfcc, magSq};
}

function cosineSimilarity(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0.5;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na * nb);
  return denom > 1e-8 ? dot / denom : 0;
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
  const winSize = Math.min(ANALYSIS_WIN_SIZE, Math.max(256, endIdx - startIdx));
  const hop = Math.max(128, Math.round(sr * ANALYSIS_HOP_SEC));

  if (endIdx - startIdx < 512) {
    return {
      f0: 155,
      centroid: 1400,
      formantRatio: 0.5,
      formant1: 560,
      formant2: 1650,
      sampleDuration: durationSec,
      source,
    };
  }

  let f0WeightedSum = 0;
  let f0Weight = 0;
  let centroidSum = 0;
  let f1Sum = 0;
  let f2Sum = 0;
  let frSum = 0;
  let frames = 0;
  const envAccum = new Array<number>(ENVELOPE_BANDS).fill(0);
  const mfccAccum = new Array<number>(MFCC_COEFFS).fill(0);

  for (let pos = startIdx; pos + winSize <= endIdx; pos += hop) {
    const slice = ch0.subarray(pos, pos + winSize);
    let sq = 0;
    for (let i = 0; i < winSize; i++) sq += slice[i] * slice[i];
    const rms = Math.sqrt(sq / winSize);
    if (rms < 0.01) continue;

    const yin = estimatePitchYin(slice, sr);
    const feat = computeSpectralFeaturesFromFft(slice, sr, ANALYSIS_FFT_SIZE);

    if (yin.f0 >= 70 && yin.f0 <= 360 && yin.confidence > 0.45) {
      const w = yin.confidence * rms;
      f0WeightedSum += yin.f0 * w;
      f0Weight += w;
    }
    centroidSum += feat.centroid;
    f1Sum += feat.formant1;
    f2Sum += feat.formant2;
    frSum += feat.formantRatio;
    for (let b = 0; b < ENVELOPE_BANDS; b++) envAccum[b] += feat.envelope32[b];
    for (let m = 0; m < MFCC_COEFFS; m++) mfccAccum[m] += feat.mfcc[m];
    frames++;
  }

  if (frames === 0) {
    return {
      f0: 160,
      centroid: 1350,
      formantRatio: 0.5,
      formant1: 560,
      formant2: 1650,
      sampleDuration: durationSec,
      source,
    };
  }

  let norm = 0;
  for (let b = 0; b < ENVELOPE_BANDS; b++) {
    envAccum[b] /= frames;
    norm += envAccum[b] * envAccum[b];
  }
  const envDenom = Math.sqrt(norm) || 1;
  const spectralEnvelope = envAccum.map((v) => Number((v / envDenom).toFixed(4)));
  const mfcc = mfccAccum.map((v) => Number((v / frames).toFixed(4)));

  return {
    f0: Math.round(f0Weight > 0 ? f0WeightedSum / f0Weight : 160),
    centroid: Math.round(centroidSum / frames),
    formantRatio: Number((frSum / frames).toFixed(3)),
    formant1: Math.round(f1Sum / frames),
    formant2: Math.round(f2Sum / frames),
    spectralEnvelope,
    mfcc,
    sampleDuration: durationSec,
    source,
  };
}

interface RawPointInternal extends Omit<AudioPoint3D, 'speakerId'> {
  voicedConf: number;
  hasYinF0: boolean;
  envelope32: number[];
  mfcc: number[];
  magSq: Float32Array;
  formant1: number;
  formant2: number;
}

/**
 * 300 ms Temporal Median / Majority Voting Filter (+/- 150 ms around each 10 ms frame)
 * with adaptive F0 thresholding, voiced-nucleus weighting and unvoiced consonant lock so sharp sibilants
 * ("s", "z", "seis", "siete", "diez") never flicker into another speaker's profile
 * and clean individual turns transition without lag.
 */
function smoothSpeakerAssignmentsWithConsonantLock(
  rawAssign: number[],
  rawFrames: RawPointInternal[],
  numClusters: number,
): number[] {
  const n = rawAssign.length;
  if (n === 0 || numClusters <= 1) return [...rawAssign];

  const HALF_WIN_SEC = 0.150; // 300 ms sliding temporal window

  // Pass 1: Voiced-anchored 300 ms weighted voting with adaptive F0 thresholding
  const pass1 = new Array<number>(n);
  const weightedVotes = new Float64Array(numClusters);

  for (let idx = 0; idx < n; idx++) {
    weightedVotes.fill(0);
    const centerFrame = rawFrames[idx];
    const tCenter = centerFrame.time;

    // Self-anchor: Confident voiced frames strongly assert their own initial assignment
    if (centerFrame.hasYinF0 && centerFrame.voicedConf >= 0.48) {
      weightedVotes[rawAssign[idx]] += 4.5;
    } else if (centerFrame.voicedConf >= 0.35) {
      weightedVotes[rawAssign[idx]] += 1.5;
    }

    for (let j = idx - 1; j >= 0; j--) {
      const dt = tCenter - rawFrames[j].time;
      if (dt > HALF_WIN_SEC) break;
      const distW = 1 - dt / (HALF_WIN_SEC + 0.02);
      let pitchCompW = 1.0;
      if (centerFrame.hasYinF0 && rawFrames[j].hasYinF0) {
        const f0Diff = Math.abs(centerFrame.f0 - rawFrames[j].f0);
        if (f0Diff > 28) pitchCompW = 0.05;
      }
      const voiceW =
        rawFrames[j].hasYinF0 && rawFrames[j].voicedConf >= 0.48
          ? 3.2
          : rawFrames[j].voicedConf >= 0.35
            ? 1.3
            : 0.25;
      weightedVotes[rawAssign[j]] += distW * voiceW * pitchCompW;
    }

    for (let j = idx + 1; j < n; j++) {
      const dt = rawFrames[j].time - tCenter;
      if (dt > HALF_WIN_SEC) break;
      const distW = 1 - dt / (HALF_WIN_SEC + 0.02);
      let pitchCompW = 1.0;
      if (centerFrame.hasYinF0 && rawFrames[j].hasYinF0) {
        const f0Diff = Math.abs(centerFrame.f0 - rawFrames[j].f0);
        if (f0Diff > 28) pitchCompW = 0.05;
      }
      const voiceW =
        rawFrames[j].hasYinF0 && rawFrames[j].voicedConf >= 0.48
          ? 3.2
          : rawFrames[j].voicedConf >= 0.35
            ? 1.3
            : 0.25;
      weightedVotes[rawAssign[j]] += distW * voiceW * pitchCompW;
    }

    let bestC = rawAssign[idx];
    let bestScore = -1;
    for (let c = 0; c < numClusters; c++) {
      if (weightedVotes[c] > bestScore) {
        bestScore = weightedVotes[c];
        bestC = c;
      }
    }
    pass1[idx] = bestC;
  }

  // Pass 2: Pure 300 ms Temporal Median / Majority Voting Filter over speaker labels
  const medianFiltered = new Array<number>(n);
  const labelCounts = new Int32Array(numClusters);

  for (let idx = 0; idx < n; idx++) {
    labelCounts.fill(0);
    const tCenter = rawFrames[idx].time;
    let totalInWin = 0;

    for (let j = idx; j >= 0; j--) {
      if (tCenter - rawFrames[j].time > HALF_WIN_SEC) break;
      labelCounts[pass1[j]]++;
      totalInWin++;
    }
    for (let j = idx + 1; j < n; j++) {
      if (rawFrames[j].time - tCenter > HALF_WIN_SEC) break;
      labelCounts[pass1[j]]++;
      totalInWin++;
    }

    let modeC = pass1[idx];
    let modeCount = labelCounts[modeC];
    for (let c = 0; c < numClusters; c++) {
      if (labelCounts[c] > modeCount) {
        modeCount = labelCounts[c];
        modeC = c;
      }
    }
    medianFiltered[idx] = modeCount >= Math.ceil(totalInWin * 0.5) ? modeC : pass1[idx];
  }

  // Pass 3: Lock boundary unvoiced sibilants (!hasYinF0) to nearest strongly voiced nucleus within 150 ms
  const locked = [...medianFiltered];
  for (let idx = 0; idx < n; idx++) {
    if (rawFrames[idx].hasYinF0 && rawFrames[idx].voicedConf >= 0.45) continue;
    const t = rawFrames[idx].time;
    let nearestDist = 0.15;
    let nearestSpeaker = locked[idx];

    for (let j = idx - 1; j >= 0; j--) {
      const dt = t - rawFrames[j].time;
      if (dt > nearestDist) break;
      if (rawFrames[j].hasYinF0 && rawFrames[j].voicedConf >= 0.5) {
        nearestDist = dt;
        nearestSpeaker = medianFiltered[j];
        break;
      }
    }
    for (let j = idx + 1; j < n; j++) {
      const dt = rawFrames[j].time - t;
      if (dt >= nearestDist) break;
      if (rawFrames[j].hasYinF0 && rawFrames[j].voicedConf >= 0.5) {
        nearestDist = dt;
        nearestSpeaker = medianFiltered[j];
        break;
      }
    }
    locked[idx] = nearestSpeaker;
  }

  // Pass 4: Merge any remaining short isolated island (< 140 ms) flanked by the same speaker
  let i = 0;
  while (i < n) {
    const cls = locked[i];
    let j = i + 1;
    while (j < n && locked[j] === cls && rawFrames[j].time - rawFrames[j - 1].time < 0.15) {
      j++;
    }
    const runDur = rawFrames[j - 1].time - rawFrames[i].time;
    if (
      i > 0 &&
      j < n &&
      runDur < 0.14 &&
      locked[i - 1] === locked[j] &&
      rawFrames[i].time - rawFrames[i - 1].time < 0.25 &&
      rawFrames[j].time - rawFrames[j - 1].time < 0.25
    ) {
      const target = locked[i - 1];
      for (let k = i; k < j; k++) locked[k] = target;
    }
    i = j;
  }

  return locked;
}

/**
 * Strict acoustic overlap detector using 4096-pt FFT harmonic combs (with octave alias rejection)
 * instead of cosine similarity, preventing single-speaker turns from falsely triggering overlap mode.
 */
function detectHarmonicOverlaps(
  rawFrames: RawPointInternal[],
  assignedIds: string[],
  profiles: Array<{id: string; f0: number}>,
  sr: number,
): Array<{secondarySpeakerId: string | null; overlapRatio: number}> {
  const out = rawFrames.map(() => ({
    secondarySpeakerId: null as string | null,
    overlapRatio: 0,
  }));
  if (profiles.length < 2 || rawFrames.length === 0) return out;

  const profById = new Map(profiles.map((p) => [p.id, p]));
  const rawCand: Array<{secId: string | null; ratio: number}> = rawFrames.map((pt, idx) => {
    const ownId = assignedIds[idx];
    const ownProf = profById.get(ownId);
    if (!ownProf || pt.rms < 0.022 || pt.voicedConf < 0.42) {
      return {secId: null, ratio: 0};
    }

    let bestOtherId: string | null = null;
    let bestOtherRatio = 0;

    for (const otherProf of profiles) {
      if (otherProf.id === ownId) continue;
      if (Math.abs(ownProf.f0 - otherProf.f0) < 20) continue;

      const binHz = sr / ANALYSIS_FFT_SIZE;
      const otherF0Bin = Math.min(pt.magSq.length - 1, Math.max(1, Math.round(otherProf.f0 / binHz)));
      const otherF0Peak = Math.max(
        pt.magSq[otherF0Bin - 1] || 0,
        pt.magSq[otherF0Bin] || 0,
        pt.magSq[otherF0Bin + 1] || 0,
      );
      const ownF0Bin = Math.min(pt.magSq.length - 1, Math.max(1, Math.round(ownProf.f0 / binHz)));
      const ownF0Peak = Math.max(
        pt.magSq[ownF0Bin - 1] || 0,
        pt.magSq[ownF0Bin] || 0,
        pt.magSq[ownF0Bin + 1] || 0,
      );
      if (otherF0Peak < ownF0Peak * 0.15) {
        continue;
      }

      const combOwn = findBestHarmonicComb(
        pt.magSq,
        sr,
        ANALYSIS_FFT_SIZE,
        ownProf.f0,
        [otherProf.f0],
      );
      const combOther = findBestHarmonicComb(
        pt.magSq,
        sr,
        ANALYSIS_FFT_SIZE,
        otherProf.f0,
        [ownProf.f0],
      );

      // Octave alias rejection: if higher F0 is ~2x lower F0 without strong independent energy
      const lowF0 = Math.min(combOwn.bestF0, combOther.bestF0);
      const highF0 = Math.max(combOwn.bestF0, combOther.bestF0);
      const isOctaveRelation = Math.abs(highF0 - lowF0 * 2) < lowF0 * 0.22;
      if (isOctaveRelation) {
        const half = pt.magSq.length - 1;
        const f1Bin = Math.min(half, Math.max(1, Math.round(lowF0 / binHz)));
        const f3Bin = Math.min(half, Math.max(1, Math.round((lowF0 * 3) / binHz)));
        const f2Bin = Math.min(half, Math.max(1, Math.round(highF0 / binHz)));
        const oddE = pt.magSq[f1Bin] + pt.magSq[f3Bin];
        if (oddE > pt.magSq[f2Bin] * 0.55 && combOwn.bestF0 < combOther.bestF0) {
          continue;
        }
      }

      const sumE = combOwn.harmonicEnergy + combOther.harmonicEnergy + 1e-12;
      const otherShare = combOther.harmonicEnergy / sumE;
      const ownShare = combOwn.harmonicEnergy / sumE;
      const minRequiredShare = isOctaveRelation && combOwn.bestF0 < combOther.bestF0 ? 0.48 : 0.44;
      if (otherShare >= minRequiredShare && ownShare >= 0.40 && otherShare > bestOtherRatio) {
        bestOtherRatio = otherShare;
        bestOtherId = otherProf.id;
      }
    }

    return {
      secId: bestOtherId,
      ratio: bestOtherId ? Number(Math.min(1, bestOtherRatio * 1.6).toFixed(2)) : 0,
    };
  });

  // Require sustained overlap of at least 14 frames out of 20 (>= 140 ms of continuous dual-harmonic presence)
  for (let i = 0; i < rawFrames.length; i++) {
    if (!rawCand[i].secId) continue;
    let hits = 0;
    const win = 10;
    for (let k = Math.max(0, i - win); k <= Math.min(rawFrames.length - 1, i + win); k++) {
      if (rawCand[k].secId === rawCand[i].secId) hits++;
    }
    if (hits >= 14) {
      out[i] = {
        secondarySpeakerId: rawCand[i].secId,
        overlapRatio: rawCand[i].ratio,
      };
    }
  }

  return out;
}

export interface NeuralPreAnalysisOptions {
  denoisedMono?: Float32Array;
  vadProbabilities10ms?: Float32Array;
}

/**
 * Extracts sub-syllable 10ms (480 samples @ 48 kHz) 4096-pt FFT 3D points,
 * performs silhouette-aware speaker diarization or voiceprint matching,
 * and flags simultaneous speech overlaps. Optionally guided by ONNX Denoise + Silero VAD.
 */
export function extractAudioPoints3D(
  buffer: AudioBuffer,
  speakers: SpeakerCharacter[],
  neuralOpts?: NeuralPreAnalysisOptions,
): AudioPoint3D[] {
  const sr = buffer.sampleRate;
  const chL = buffer.getChannelData(0);
  const chR = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : chL;
  const duration = buffer.duration;
  const denoisedMono = neuralOpts?.denoisedMono;
  const vadProbs = neuralOpts?.vadProbabilities10ms;

  // Sub-syllable 10ms hop (100 points/sec), capping only on very long (>3 min) files
  const minHop = Math.max(128, Math.round(sr * ANALYSIS_HOP_SEC));
  const maxPointsCap = 18000;
  const hopSamples = Math.max(minHop, Math.floor(chL.length / maxPointsCap));
  const winSamples = Math.min(ANALYSIS_WIN_SIZE, Math.max(512, chL.length));

  const rawPoints: RawPointInternal[] = [];
  const mono = new Float32Array(winSamples);

  for (let idx = 0, id = 0; idx + winSamples <= chL.length; idx += hopSamples, id++) {
    let sumSq = 0;
    let sumL = 0;
    let sumR = 0;

    for (let i = 0; i < winSamples; i++) {
      const l = chL[idx + i];
      const r = chR[idx + i];
      const m = denoisedMono ? denoisedMono[idx + i] : 0.5 * (l + r);
      mono[i] = m;
      sumSq += m * m;
      sumL += l * l;
      sumR += r * r;
    }

    const rms = Math.sqrt(sumSq / winSamples);
    const time = idx / sr;
    if (vadProbs && vadProbs.length > 0) {
      const vIdx = Math.min(vadProbs.length - 1, Math.max(0, Math.round(time / 0.01)));
      const vadProb = vadProbs[vIdx];
      // Silero VAD preserves quiet final consonants / breaths while rejecting pure room noise
      if (vadProb < 0.14 && rms < 0.022) continue;
      if (rms < 0.0025) continue;
    } else if (rms < 0.008) {
      continue;
    }

    const yin = estimatePitchYin(mono, sr);
    const feat = computeSpectralFeaturesFromFft(mono, sr, ANALYSIS_FFT_SIZE);
    const f0 =
      yin.f0 >= 70 && yin.f0 <= 360
        ? yin.f0
        : Math.max(85, Math.min(310, 95 + (feat.centroid / 3600) * 165));
    const pan = (sumR - sumL) / (sumL + sumR + 1e-8);

    // 3D coordinates: X = Pan + formant spread, Y = F0 height, Z = Temporal ring sweep
    const angle = (time / Math.max(1, duration)) * Math.PI * 2;
    const x = pan * 3.4 + Math.cos(angle) * (1.2 + feat.formantRatio * 1.4);
    const y = ((Math.min(340, Math.max(80, f0)) - 190) / 130) * 2.4;
    const z = Math.sin(angle) * (1.5 + rms * 4.5) + (feat.formantRatio - 0.5) * 1.8;

    rawPoints.push({
      id,
      time,
      duration: hopSamples / sr,
      x,
      y,
      z,
      rms,
      f0,
      centroid: feat.centroid,
      formantRatio: feat.formantRatio,
      pan,
      voicedConf: yin.confidence,
      hasYinF0: yin.f0 >= 70 && yin.f0 <= 360 && yin.confidence >= 0.45,
      envelope32: feat.envelope32,
      mfcc: feat.mfcc,
      magSq: feat.magSq,
      formant1: feat.formant1,
      formant2: feat.formant2,
      secondarySpeakerId: null,
      overlapRatio: 0,
      erased: false,
    });
  }

  if (rawPoints.length === 0 || speakers.length === 0) return [];

  const calibratedSpeakers = speakers.filter((s) => s.voicePrint !== null);
  let assignedIds: string[];

  if (calibratedSpeakers.length > 0) {
    const rawAssignCal = rawPoints.map((pt) => {
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let sIdx = 0; sIdx < calibratedSpeakers.length; sIdx++) {
        const vp = calibratedSpeakers[sIdx].voicePrint!;
        const df0 = pt.hasYinF0 ? (pt.f0 - vp.f0) / 42 : 0;
        const dc = (pt.centroid - vp.centroid) / 850;
        const dfr = (pt.formantRatio - vp.formantRatio) / 0.22;
        const dMfcc = vp.mfcc ? mfccDistance(pt.mfcc, vp.mfcc) : 0.4;
        const envSim = vp.spectralEnvelope
          ? 1 - cosineSimilarity(pt.envelope32, vp.spectralEnvelope)
          : 0.25;
        const dist =
          df0 * df0 * 1.65 + dMfcc * 1.65 + dc * dc * 0.55 + dfr * dfr * 0.5 + envSim * 1.8;
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = sIdx;
        }
      }
      return bestIdx;
    });
    const smoothedCal = smoothSpeakerAssignmentsWithConsonantLock(
      rawAssignCal,
      rawPoints,
      calibratedSpeakers.length,
    );
    assignedIds = smoothedCal.map((idx) => calibratedSpeakers[idx].id);
  } else {
    // Auto-diarization using voiced frames + F0 + MFCC penalized silhouette selection
    const voicedIndices = rawPoints
      .map((p, idx) => ({p, idx}))
      .filter(({p}) => p.voicedConf >= 0.52);
    const trainIndices =
      voicedIndices.length >= Math.min(20, rawPoints.length)
        ? voicedIndices.map((v) => v.idx)
        : rawPoints.map((_, idx) => idx);

    const maxK = Math.min(speakers.length, 6, trainIndices.length);

    const runKMeans = (k: number) => {
      const sortedTrain = [...trainIndices].sort(
        (a, b) => rawPoints[a].f0 - rawPoints[b].f0,
      );
      const centroids = Array.from({length: k}, (_, i) => {
        const p = rawPoints[sortedTrain[Math.floor(((i + 0.5) / k) * sortedTrain.length)]];
        return {
          f0: p.f0,
          centroid: p.centroid,
          pan: p.pan,
          env: [...p.envelope32],
          mfcc: [...p.mfcc],
        };
      });

      const assign = new Array<number>(rawPoints.length).fill(0);
      const distFn = (p: RawPointInternal, c: (typeof centroids)[number]) => {
        const df0 = (p.f0 - c.f0) / 42;
        const dc = (p.centroid - c.centroid) / 850;
        const dp = (p.pan - c.pan) / 0.65;
        const dMfcc = mfccDistance(p.mfcc, c.mfcc);
        const denv = 1 - cosineSimilarity(p.envelope32, c.env);
        return df0 * df0 * 1.55 + dMfcc * 1.7 + dc * dc * 0.5 + dp * dp * 0.65 + denv * 1.4;
      };

      for (let iter = 0; iter < 12; iter++) {
        for (const i of trainIndices) {
          let bestC = 0;
          let minD = Infinity;
          for (let c = 0; c < k; c++) {
            const d = distFn(rawPoints[i], centroids[c]);
            if (d < minD) {
              minD = d;
              bestC = c;
            }
          }
          assign[i] = bestC;
        }

        const sums = Array.from({length: k}, () => ({
          f0: 0,
          centroid: 0,
          pan: 0,
          env: new Array<number>(ENVELOPE_BANDS).fill(0),
          mfcc: new Array<number>(MFCC_COEFFS).fill(0),
          n: 0,
        }));
        for (const i of trainIndices) {
          const a = assign[i];
          const p = rawPoints[i];
          sums[a].f0 += p.f0;
          sums[a].centroid += p.centroid;
          sums[a].pan += p.pan;
          for (let b = 0; b < ENVELOPE_BANDS; b++) sums[a].env[b] += p.envelope32[b];
          for (let m = 0; m < MFCC_COEFFS; m++) sums[a].mfcc[m] += p.mfcc[m];
          sums[a].n++;
        }
        for (let c = 0; c < k; c++) {
          if (sums[c].n > 0) {
            centroids[c] = {
              f0: sums[c].f0 / sums[c].n,
              centroid: sums[c].centroid / sums[c].n,
              pan: sums[c].pan / sums[c].n,
              env: sums[c].env.map((v) => v / sums[c].n),
              mfcc: sums[c].mfcc.map((v) => v / sums[c].n),
            };
          }
        }
      }

      // Compute minimum inter-centroid separation & silhouette score on train set
      let minCentroidF0Diff = Infinity;
      for (let a = 0; a < k; a++) {
        for (let b = a + 1; b < k; b++) {
          const fDiff = Math.abs(centroids[a].f0 - centroids[b].f0);
          const pDiff = Math.abs(centroids[a].pan - centroids[b].pan);
          const eff = fDiff + pDiff * 45;
          if (eff < minCentroidF0Diff) minCentroidF0Diff = eff;
        }
      }

      let silSum = 0;
      const step = Math.max(1, Math.floor(trainIndices.length / 240));
      let silCount = 0;
      for (let idx = 0; idx < trainIndices.length; idx += step) {
        const i = trainIndices[idx];
        const cOwn = assign[i];
        const aDist = distFn(rawPoints[i], centroids[cOwn]);
        let bDist = Infinity;
        for (let c = 0; c < k; c++) {
          if (c !== cOwn) {
            const d = distFn(rawPoints[i], centroids[c]);
            if (d < bDist) bDist = d;
          }
        }
        const s = bDist < Infinity ? (bDist - aDist) / Math.max(aDist, bDist, 1e-6) : 0;
        silSum += s;
        silCount++;
      }

      const avgSil = silCount > 0 ? silSum / silCount : 0;
      // Reject over-splitting a single speaker into near-identical F0/timbre clusters
      const penalty = k > 1 && minCentroidF0Diff < 24 ? -0.45 : 0;
      return {k, centroids, score: avgSil + penalty, distFn};
    };

    let bestModel = runKMeans(1);
    bestModel.score = 0.12; // baseline for single speaker
    for (let k = 2; k <= maxK; k++) {
      const candidate = runKMeans(k);
      if (candidate.score > bestModel.score) {
        bestModel = candidate;
      }
    }

    // Order centroids deterministically by earliest dominant appearance so Hablante 1 is first speaker
    const firstAppearance = new Array<number>(bestModel.k).fill(Infinity);
    const rawAssign = rawPoints.map((pt) => {
      let bestC = 0;
      let minD = Infinity;
      for (let c = 0; c < bestModel.k; c++) {
        const d = bestModel.distFn(pt, bestModel.centroids[c]);
        if (d < minD) {
          minD = d;
          bestC = c;
        }
      }
      return bestC;
    });

    // Temporal turn-level smoothing to lock unvoiced consonants to active speaker
    const smoothedAssign = smoothSpeakerAssignmentsWithConsonantLock(
      rawAssign,
      rawPoints,
      bestModel.k,
    );

    for (let i = 0; i < smoothedAssign.length; i++) {
      if (rawPoints[i].hasYinF0 && firstAppearance[smoothedAssign[i]] === Infinity) {
        firstAppearance[smoothedAssign[i]] = i;
      }
    }
    const clusterOrder = Array.from({length: bestModel.k}, (_, c) => c).sort(
      (a, b) => firstAppearance[a] - firstAppearance[b],
    );
    const remap = new Map<number, number>();
    clusterOrder.forEach((origCluster, rank) => remap.set(origCluster, rank));

    assignedIds = smoothedAssign.map((c) => speakers[(remap.get(c) ?? c) % speakers.length].id);
  }

  // Compute speaker mean F0 for strict harmonic-comb overlap detection
  const spStats = new Map<string, {f0Sum: number; weight: number}>();
  for (let i = 0; i < rawPoints.length; i++) {
    const sid = assignedIds[i];
    const p = rawPoints[i];
    if (!p.hasYinF0) continue;
    let st = spStats.get(sid);
    if (!st) {
      st = {f0Sum: 0, weight: 0};
      spStats.set(sid, st);
    }
    const w = p.rms * p.voicedConf;
    st.f0Sum += p.f0 * w;
    st.weight += w;
  }

  const profiles = speakers
    .map((sp) => {
      const st = spStats.get(sp.id);
      const f0 = sp.voicePrint?.f0 || (st && st.weight > 0 ? st.f0Sum / st.weight : 0);
      return f0 > 0 ? {id: sp.id, f0} : null;
    })
    .filter((p): p is {id: string; f0: number} => p !== null);

  const overlaps = detectHarmonicOverlaps(rawPoints, assignedIds, profiles, sr);

  return rawPoints.map((pt, idx) => ({
    id: pt.id,
    time: pt.time,
    duration: pt.duration,
    x: pt.x,
    y: pt.y,
    z: pt.z,
    rms: pt.rms,
    f0: pt.f0,
    centroid: pt.centroid,
    formantRatio: pt.formantRatio,
    pan: pt.pan,
    speakerId: assignedIds[idx],
    secondarySpeakerId: overlaps[idx].secondarySpeakerId,
    overlapRatio: overlaps[idx].overlapRatio,
    erased: false,
  }));
}

/**
 * Runs ONNX Denoise (/api/media/denoise.onnx) + Silero VAD (/api/media/vad.onnx) when available,
 * then extracts 10ms 4096-pt FFT 3D points (falling back automatically to native DSP).
 */
export async function extractAudioPoints3DWithNeural(
  buffer: AudioBuffer,
  speakers: SpeakerCharacter[],
  environment: EnvironmentType = 'Estudio / Set',
): Promise<AudioPoint3D[]> {
  const sr = buffer.sampleRate;
  const len = buffer.length;
  const chL = buffer.getChannelData(0);
  const chR = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : chL;
  const mono = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    mono[i] = 0.5 * (chL[i] + chR[i]);
  }

  const runDenoise = environment !== 'Estudio / Set';
  const denoiseRes = runDenoise
    ? await runNeuralDenoise(mono, sr)
    : {cleaned: mono, usedNeural: false};
  const analysisMono = denoiseRes.usedNeural ? denoiseRes.cleaned : mono;
  const vadRes = await runNeuralVad(analysisMono, sr);

  return extractAudioPoints3D(buffer, speakers, {
    denoisedMono: denoiseRes.usedNeural ? denoiseRes.cleaned : undefined,
    vadProbabilities10ms: vadRes?.usedNeural ? vadRes.probabilities10ms : undefined,
  });
}

export interface AutoImportAnalysisResult {
  speakers: SpeakerCharacter[];
  points: AudioPoint3D[];
  cachedNeuralStreams: Map<string, Float32Array> | null;
  usedVadOnnx: boolean;
  usedSpeechSepOnnx: boolean;
  usedDenoiseOnnx: boolean;
  vadProbabilities10ms?: Float32Array;
}

/**
 * Merges sustained simultaneous two-voice overlap detections (`secondarySpeakerId !== null`)
 * into padded time ranges so MossFormer2 only runs on actual overlap 4s blocks.
 * Filters out transient single-frame spikes (< 280 ms), isolating only real simultaneous cross-talk.
 */
export function computeOverlapBlockRangesSec(
  points: AudioPoint3D[],
  padSec = 0.25,
  mergeGapSec = 0.5,
  minOverlapDurationSec = 0.28,
): Array<{startSec: number; endSec: number}> {
  const candidateRuns: Array<{startSec: number; endSec: number}> = [];
  let currentRunStart: number | null = null;
  let currentRunEnd = 0;

  for (let i = 0; i < points.length; i++) {
    const pt = points[i];
    if (pt.erased) continue;
    const isOverlap = Boolean(pt.secondarySpeakerId);

    if (isOverlap) {
      if (currentRunStart === null) {
        currentRunStart = pt.time;
      }
      currentRunEnd = pt.time + Math.max(0.01, pt.duration);
    } else {
      if (currentRunStart !== null) {
        const dur = currentRunEnd - currentRunStart;
        if (dur >= minOverlapDurationSec) {
          candidateRuns.push({startSec: currentRunStart, endSec: currentRunEnd});
        }
        currentRunStart = null;
      }
    }
  }
  if (currentRunStart !== null) {
    const dur = currentRunEnd - currentRunStart;
    if (dur >= minOverlapDurationSec) {
      candidateRuns.push({startSec: currentRunStart, endSec: currentRunEnd});
    }
  }

  if (candidateRuns.length === 0) return [];

  const merged: Array<{startSec: number; endSec: number}> = [];
  for (const run of candidateRuns) {
    const s = Math.max(0, run.startSec - padSec);
    const e = run.endSec + padSec;
    if (merged.length > 0 && s <= merged[merged.length - 1].endSec + mergeGapSec) {
      merged[merged.length - 1].endSec = Math.max(merged[merged.length - 1].endSec, e);
    } else {
      merged.push({startSec: s, endSec: e});
    }
  }
  return merged;
}

/**
 * 100% Fast Automatic Import Pipeline (< 1.5s):
 * 1. Silero Voice Activity Detection (vad.onnx, 2 MB, yielded to UI)
 * 2. Sub-syllable 10ms FFT + YIN F0/MFCC extraction + 300ms Temporal Median Filter
 * 3. Instant STFT Wiener overlap mask + absolute `gain = 0` on other-speaker turns.
 *    (Heavy 67MB MossFormer2 runs selectively only on overlap blocks on demand.)
 */
export async function autoAnalyzeImportedAudio(
  buffer: AudioBuffer,
  palette: string[],
  onStage?: (stageLabel: string) => void,
): Promise<AutoImportAnalysisResult> {
  const sr = buffer.sampleRate;
  const len = buffer.length;
  const chL = buffer.getChannelData(0);
  const chR = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : chL;
  const mono = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    mono[i] = 0.5 * (chL[i] + chR[i]);
  }

  onStage?.('Detectando voz con vad.onnx...');
  await yieldToUi();
  const vadRes = await runNeuralVad(mono, sr);

  onStage?.('Separando personajes con STFT + filtro de mediana 300 ms...');
  await yieldToUi();

  // Extract raw 10ms speech frames with F0 + MFCC across VAD-active windows (yielding periodically to keep UI fluid)
  const vadProbs = vadRes?.usedNeural ? vadRes.probabilities10ms : undefined;
  const minHop = Math.max(128, Math.round(sr * ANALYSIS_HOP_SEC));
  const maxPointsCap = 12000;
  const hopSamples = Math.max(minHop, Math.floor(len / maxPointsCap));
  const winSamples = Math.min(ANALYSIS_WIN_SIZE, Math.max(512, len));
  const winBuf = new Float32Array(winSamples);

  const rawFrames: RawPointInternal[] = [];
  let lastYieldMs = performance.now();
  for (let idx = 0, id = 0; idx + winSamples <= len; idx += hopSamples, id++) {
    if ((id & 63) === 63 || performance.now() - lastYieldMs >= 14) {
      await yieldToUi();
      lastYieldMs = performance.now();
    }

    let sumSq = 0;
    let sumL = 0;
    let sumR = 0;
    for (let i = 0; i < winSamples; i++) {
      const l = chL[idx + i];
      const r = chR[idx + i];
      const m = mono[idx + i];
      winBuf[i] = m;
      sumSq += m * m;
      sumL += l * l;
      sumR += r * r;
    }
    const rms = Math.sqrt(sumSq / winSamples);
    const time = idx / sr;

    if (vadProbs && vadProbs.length > 0) {
      const vIdx = Math.min(vadProbs.length - 1, Math.max(0, Math.round(time / 0.01)));
      if (vadProbs[vIdx] < 0.14 && rms < 0.022) continue;
      if (rms < 0.0025) continue;
    } else if (rms < 0.008) {
      continue;
    }

    const yin = estimatePitchYin(winBuf, sr);
    const feat = computeSpectralFeaturesFromFft(winBuf, sr, ANALYSIS_FFT_SIZE);
    const f0 =
      yin.f0 >= 70 && yin.f0 <= 360
        ? yin.f0
        : Math.max(85, Math.min(310, 95 + (feat.centroid / 3600) * 165));
    const pan = (sumR - sumL) / (sumL + sumR + 1e-8);
    const angle = (time / Math.max(1, buffer.duration)) * Math.PI * 2;
    const x = pan * 3.4 + Math.cos(angle) * (1.2 + feat.formantRatio * 1.4);
    const y = ((Math.min(340, Math.max(80, f0)) - 190) / 130) * 2.4;
    const z = Math.sin(angle) * (1.5 + rms * 4.5) + (feat.formantRatio - 0.5) * 1.8;

    rawFrames.push({
      id,
      time,
      duration: hopSamples / sr,
      x,
      y,
      z,
      rms,
      f0,
      centroid: feat.centroid,
      formantRatio: feat.formantRatio,
      pan,
      voicedConf: yin.confidence,
      hasYinF0: yin.f0 >= 70 && yin.f0 <= 360 && yin.confidence >= 0.45,
      envelope32: feat.envelope32,
      mfcc: feat.mfcc,
      magSq: feat.magSq,
      formant1: feat.formant1,
      formant2: feat.formant2,
      secondarySpeakerId: null,
      overlapRatio: 0,
      erased: false,
    });
  }

  // Fallback if recording is pure quiet ambient
  const baseId = Date.now();
  const azimuthPresets = [-28, 28, 0, -55, 55, -90];

  if (rawFrames.length === 0) {
    const fallbackSpeaker: SpeakerCharacter = {
      id: `spk-${baseId}-1`,
      name: 'Personaje 1',
      color: palette[0] || '#c8a642',
      muted: false,
      solo: false,
      gain: 1.0,
      vocalSelectivity: 68,
      otherTurnAttenuationDb: -60,
      releaseMs: 20,
      studioPresence: 0,
      binaural: {enabled: false, azimuthDeg: 0, elevationDeg: 0, distanceM: 1.5},
      voicePrint: null,
    };
    return {
      speakers: [fallbackSpeaker],
      points: [],
      cachedNeuralStreams: null,
      usedVadOnnx: Boolean(vadRes?.usedNeural),
      usedSpeechSepOnnx: false,
      usedDenoiseOnnx: false,
      vadProbabilities10ms: vadRes?.usedNeural ? vadRes.probabilities10ms : undefined,
    };
  }

  // Discover optimal number of speakers k in [1..6] using strongly voiced F0 + MFCC + Pan clustering
  const voicedIdx = rawFrames
    .map((p, idx) => ({p, idx}))
    .filter(({p}) => p.hasYinF0 && p.voicedConf >= 0.5);
  const trainIdx =
    voicedIdx.length >= Math.min(18, rawFrames.length)
      ? voicedIdx.map((v) => v.idx)
      : rawFrames.map((_, idx) => idx);

  const minK = 1;
  const maxK = Math.min(6, Math.max(minK, Math.floor(trainIdx.length / 12)));

  const fitKMeans = (k: number) => {
    const sorted = [...trainIdx].sort((a, b) => rawFrames[a].f0 - rawFrames[b].f0);
    const centroids = Array.from({length: k}, (_, i) => {
      const p = rawFrames[sorted[Math.floor(((i + 0.5) / k) * sorted.length)]];
      return {
        f0: p.f0,
        centroid: p.centroid,
        pan: p.pan,
        env: [...p.envelope32],
        mfcc: [...p.mfcc],
      };
    });

    const assign = new Array<number>(rawFrames.length).fill(0);
    const distFn = (p: RawPointInternal, c: (typeof centroids)[number]) => {
      const df0 = (p.f0 - c.f0) / 36;
      const dc = (p.centroid - c.centroid) / 850;
      const dp = (p.pan - c.pan) / 0.65;
      const dMfcc = mfccDistance(p.mfcc, c.mfcc);
      const denv = 1 - cosineSimilarity(p.envelope32, c.env);
      return df0 * df0 * 2.2 + dMfcc * 1.55 + dc * dc * 0.45 + dp * dp * 0.65 + denv * 1.25;
    };

    for (let iter = 0; iter < 12; iter++) {
      for (const i of trainIdx) {
        let bestC = 0;
        let minD = Infinity;
        for (let c = 0; c < k; c++) {
          const d = distFn(rawFrames[i], centroids[c]);
          if (d < minD) {
            minD = d;
            bestC = c;
          }
        }
        assign[i] = bestC;
      }

      const sums = Array.from({length: k}, () => ({
        f0: 0,
        centroid: 0,
        pan: 0,
        env: new Array<number>(ENVELOPE_BANDS).fill(0),
        mfcc: new Array<number>(MFCC_COEFFS).fill(0),
        n: 0,
      }));
      for (const i of trainIdx) {
        const a = assign[i];
        const p = rawFrames[i];
        sums[a].f0 += p.f0;
        sums[a].centroid += p.centroid;
        sums[a].pan += p.pan;
        for (let b = 0; b < ENVELOPE_BANDS; b++) sums[a].env[b] += p.envelope32[b];
        for (let m = 0; m < MFCC_COEFFS; m++) sums[a].mfcc[m] += p.mfcc[m];
        sums[a].n++;
      }
      for (let c = 0; c < k; c++) {
        if (sums[c].n > 0) {
          centroids[c] = {
            f0: sums[c].f0 / sums[c].n,
            centroid: sums[c].centroid / sums[c].n,
            pan: sums[c].pan / sums[c].n,
            env: sums[c].env.map((v) => v / sums[c].n),
            mfcc: sums[c].mfcc.map((v) => v / sums[c].n),
          };
        }
      }
    }

    // Check minimum vocal distance (F0 + MFCC + Pan) so 1 voice is never split into duplicates
    let minInterSpeakerDist = Infinity;
    const clusterCounts = new Array<number>(k).fill(0);
    for (const i of trainIdx) clusterCounts[assign[i]]++;

    for (let a = 0; a < k; a++) {
      for (let b = a + 1; b < k; b++) {
        const fDiff = Math.abs(centroids[a].f0 - centroids[b].f0);
        const mDiff = mfccDistance(centroids[a].mfcc, centroids[b].mfcc);
        const pDiff = Math.abs(centroids[a].pan - centroids[b].pan);
        const eff = fDiff + mDiff * 18 + pDiff * 40;
        if (eff < minInterSpeakerDist) minInterSpeakerDist = eff;
      }
    }
    const minClusterShare = Math.min(...clusterCounts) / Math.max(1, trainIdx.length);

    let silSum = 0;
    const step = Math.max(1, Math.floor(trainIdx.length / 240));
    let silCount = 0;
    for (let idx = 0; idx < trainIdx.length; idx += step) {
      const i = trainIdx[idx];
      const cOwn = assign[i];
      const aDist = distFn(rawFrames[i], centroids[cOwn]);
      let bDist = Infinity;
      for (let c = 0; c < k; c++) {
        if (c !== cOwn) {
          const d = distFn(rawFrames[i], centroids[c]);
          if (d < bDist) bDist = d;
        }
      }
      const s = bDist < Infinity ? (bDist - aDist) / Math.max(aDist, bDist, 1e-6) : 0;
      silSum += s;
      silCount++;
    }

    const avgSil = silCount > 0 ? silSum / silCount : 0;
    const penalty =
      k > minK && (minInterSpeakerDist < 26 || minClusterShare < 0.04) ? -0.55 : 0;
    return {k, centroids, score: avgSil + penalty, distFn};
  };

  let bestModel = fitKMeans(minK);
  if (minK === 1) bestModel.score = 0.1;
  for (let k = minK + 1; k <= maxK; k++) {
    const candidate = fitKMeans(k);
    if (candidate.score > bestModel.score) {
      bestModel = candidate;
    }
  }

  // Assign every 10ms frame (ignoring centroid-derived F0 on unvoiced consonants) + turn-level consonant lock
  const rawAssign = rawFrames.map((pt) => {
    let bestC = 0;
    let minD = Infinity;
    for (let c = 0; c < bestModel.k; c++) {
      const cent = bestModel.centroids[c];
      const df0 = pt.hasYinF0 ? (pt.f0 - cent.f0) / 42 : 0;
      const dc = (pt.centroid - cent.centroid) / 850;
      const dp = (pt.pan - cent.pan) / 0.65;
      const dMfcc = mfccDistance(pt.mfcc, cent.mfcc);
      const denv = 1 - cosineSimilarity(pt.envelope32, cent.env);
      const d = df0 * df0 * 1.6 + dMfcc * 1.75 + dc * dc * 0.45 + dp * dp * 0.65 + denv * 1.35;
      if (d < minD) {
        minD = d;
        bestC = c;
      }
    }
    return bestC;
  });

  const smoothedAssign = smoothSpeakerAssignmentsWithConsonantLock(
    rawAssign,
    rawFrames,
    bestModel.k,
  );

  // Order clusters by F0 (pitch) ascending: deeper voice (grave) -> Personaje 1, higher voice (aguda) -> Personaje 2
  const clusterF0Sums = new Float64Array(bestModel.k);
  const clusterF0Weights = new Float64Array(bestModel.k);
  for (let i = 0; i < smoothedAssign.length; i++) {
    const p = rawFrames[i];
    if (p.hasYinF0 && p.f0 >= 70 && p.f0 <= 380) {
      const c = smoothedAssign[i];
      const w = p.rms * p.voicedConf;
      clusterF0Sums[c] += p.f0 * w;
      clusterF0Weights[c] += w;
    }
  }
  const avgClusterF0 = (c: number) =>
    clusterF0Weights[c] > 0
      ? clusterF0Sums[c] / clusterF0Weights[c]
      : bestModel.centroids[c]?.f0 || 160;

  const activeClusters = Array.from({length: bestModel.k}, (_, c) => c)
    .filter((c) => smoothedAssign.some((a) => a === c))
    .sort((a, b) => avgClusterF0(a) - avgClusterF0(b));

  const clusterToRank = new Map<number, number>();
  activeClusters.forEach((orig, rank) => clusterToRank.set(orig, rank));

  // Build auto-calibrated SpeakerCharacter[] with F0 + MFCC VoiceFingerprint (default -60 dB turn muting)
  const autoSpeakers: SpeakerCharacter[] = activeClusters.map((origCluster, rank) => {
    let f0Sum = 0;
    let f0W = 0;
    let cSum = 0;
    let f1Sum = 0;
    let f2Sum = 0;
    let frSum = 0;
    let count = 0;
    const envSum = new Array<number>(ENVELOPE_BANDS).fill(0);
    const mfccSum = new Array<number>(MFCC_COEFFS).fill(0);

    for (let i = 0; i < rawFrames.length; i++) {
      if (smoothedAssign[i] !== origCluster) continue;
      const p = rawFrames[i];
      if (p.hasYinF0) {
        const w = p.rms * p.voicedConf;
        f0Sum += p.f0 * w;
        f0W += w;
      }
      cSum += p.centroid;
      f1Sum += p.formant1;
      f2Sum += p.formant2;
      frSum += p.formantRatio;
      for (let b = 0; b < ENVELOPE_BANDS; b++) envSum[b] += p.envelope32[b];
      for (let m = 0; m < MFCC_COEFFS; m++) mfccSum[m] += p.mfcc[m];
      count++;
    }

    let envNorm = 0;
    for (let b = 0; b < ENVELOPE_BANDS; b++) {
      envSum[b] /= Math.max(1, count);
      envNorm += envSum[b] * envSum[b];
    }
    const envDenom = Math.sqrt(envNorm) || 1;

    const voicePrint: VoiceFingerprint = {
      f0: Math.round(f0W > 0 ? f0Sum / f0W : 160),
      centroid: Math.round(cSum / Math.max(1, count)),
      formantRatio: Number((frSum / Math.max(1, count)).toFixed(3)),
      formant1: Math.round(f1Sum / Math.max(1, count)),
      formant2: Math.round(f2Sum / Math.max(1, count)),
      spectralEnvelope: envSum.map((v) => Number((v / envDenom).toFixed(4))),
      mfcc: mfccSum.map((v) => Number((v / Math.max(1, count)).toFixed(4))),
      sampleDuration: Number((count * 0.01).toFixed(1)),
      source: 'auto',
    };

    return {
      id: `spk-${baseId}-${rank + 1}`,
      name: `Personaje ${rank + 1}`,
      color: palette[rank % palette.length] || '#c8a642',
      muted: false,
      solo: false,
      gain: 1.0,
      vocalSelectivity: 68,
      otherTurnAttenuationDb: -60,
      releaseMs: 20,
      studioPresence: 0,
      binaural: {
        enabled: false,
        azimuthDeg: azimuthPresets[rank % azimuthPresets.length],
        elevationDeg: 0,
        distanceM: 1.5,
      },
      voicePrint,
    };
  });

  // Guarantee at least 2 speaker tracks so MossFormer2 neural sources can map to both Personaje 1 (grave) and Personaje 2 (aguda)
  if (autoSpeakers.length === 1) {
    const sp1 = autoSpeakers[0];
    const isDeep = (sp1.voicePrint?.f0 || 160) < 165;
    const complementaryF0 = isDeep ? 215 : 115;
    const complementaryCentroid = isDeep ? 2200 : 1350;
    autoSpeakers.push({
      id: `spk-${baseId}-2`,
      name: 'Personaje 2',
      color: palette[1] || '#38bdf8',
      muted: false,
      solo: false,
      gain: 1.0,
      vocalSelectivity: 68,
      otherTurnAttenuationDb: -60,
      releaseMs: 20,
      studioPresence: 0,
      binaural: {
        enabled: false,
        azimuthDeg: azimuthPresets[1] || 28,
        elevationDeg: 0,
        distanceM: 1.5,
      },
      voicePrint: {
        f0: complementaryF0,
        centroid: complementaryCentroid,
        formantRatio: 1.0,
        formant1: isDeep ? 600 : 450,
        formant2: isDeep ? 1800 : 1300,
        spectralEnvelope: [],
        mfcc: [],
        sampleDuration: 0,
        source: 'auto',
      },
    });
  }

  // Assign points + detect genuine simultaneous harmonic overlaps across discovered speakers
  const speakerIds = smoothedAssign.map((c) => {
    const rank = clusterToRank.get(c) ?? 0;
    return autoSpeakers[rank]?.id || autoSpeakers[0].id;
  });

  const spProfiles = autoSpeakers.map((sp) => ({
    id: sp.id,
    f0: sp.voicePrint?.f0 || 160,
  }));
  const overlaps = detectHarmonicOverlaps(rawFrames, speakerIds, spProfiles, sr);

  const points: AudioPoint3D[] = rawFrames.map((pt, idx) => ({
    id: pt.id,
    time: pt.time,
    duration: pt.duration,
    x: pt.x,
    y: pt.y,
    z: pt.z,
    rms: pt.rms,
    f0: pt.f0,
    centroid: pt.centroid,
    formantRatio: pt.formantRatio,
    pan: pt.pan,
    speakerId: speakerIds[idx],
    secondarySpeakerId: overlaps[idx].secondarySpeakerId,
    overlapRatio: overlaps[idx].overlapRatio,
    erased: false,
  }));

  return {
    speakers: autoSpeakers,
    points,
    cachedNeuralStreams: null,
    usedVadOnnx: Boolean(vadRes?.usedNeural),
    usedSpeechSepOnnx: false,
    usedDenoiseOnnx: false,
    vadProbabilities10ms: vadRes?.usedNeural ? vadRes.probabilities10ms : undefined,
  };
}

interface SpeakerSpectralProfile {
  speaker: SpeakerCharacter;
  f0: number;
  spectralEnv: Float32Array; // size STFT_SIZE/2 + 1
  hasTrainingData: boolean;
}

/**
 * Learns per-speaker harmonic/formant spectral templates across all 1025 STFT bins
 * directly from non-overlapping frames + calibrated VoiceFingerprint.
 */
function buildSpeakerSpectralProfiles(
  monoData: Float32Array,
  sr: number,
  speakers: SpeakerCharacter[],
  points: AudioPoint3D[],
): SpeakerSpectralProfile[] {
  const half = STFT_FFT_SIZE >> 1;
  const binHz = sr / STFT_FFT_SIZE;
  const win = getHannWindow(STFT_WIN_SIZE);

  // Build quick time lookup from points (10ms resolution)
  const ptBinSec = 0.01;
  const totalBins = Math.ceil(monoData.length / (sr * ptBinSec)) + 1;
  const pointByBin = new Array<AudioPoint3D | null>(totalBins).fill(null);
  for (const pt of points) {
    const b = Math.min(totalBins - 1, Math.max(0, Math.round(pt.time / ptBinSec)));
    pointByBin[b] = pt;
  }

  const accums = new Map<
    string,
    {env: Float32Array; f0Sum: number; f0Weight: number; frameCount: number}
  >();
  for (const sp of speakers) {
    accums.set(sp.id, {
      env: new Float32Array(half + 1),
      f0Sum: 0,
      f0Weight: 0,
      frameCount: 0,
    });
  }

  const re = new Float32Array(STFT_FFT_SIZE);
  const im = new Float32Array(STFT_FFT_SIZE);

  for (let pos = 0; pos + STFT_WIN_SIZE <= monoData.length; pos += STFT_HOP * 2) {
    const centerTime = (pos + STFT_WIN_SIZE * 0.5) / sr;
    const tBin = Math.min(totalBins - 1, Math.max(0, Math.round(centerTime / ptBinSec)));
    const pt = pointByBin[tBin];
    if (!pt || pt.erased || pt.secondarySpeakerId) continue;

    const acc = accums.get(pt.speakerId);
    if (!acc) continue;

    re.fill(0);
    im.fill(0);
    for (let i = 0; i < STFT_WIN_SIZE; i++) {
      re[i] = monoData[pos + i] * win[i];
    }
    fft(re, im);

    for (let b = 0; b <= half; b++) {
      acc.env[b] += Math.sqrt(re[b] * re[b] + im[b] * im[b]);
    }
    acc.f0Sum += pt.f0 * pt.rms;
    acc.f0Weight += pt.rms;
    acc.frameCount++;
  }

  return speakers.map((sp) => {
    const acc = accums.get(sp.id)!;
    const env = new Float32Array(half + 1);
    const vp = sp.voicePrint;
    const f0 = vp?.f0 || (acc.f0Weight > 0 ? acc.f0Sum / acc.f0Weight : 160);
    const hasTrainingData = acc.frameCount > 0 || Boolean(vp);

    if (acc.frameCount > 0) {
      // Formant envelope (smooth 12-bin moving average ~140 Hz) so formants guide high freqs without smearing F0 harmonics
      const raw = acc.env;
      let maxVal = 1e-8;
      for (let b = 0; b <= half; b++) {
        let s = 0;
        let cnt = 0;
        for (let k = Math.max(0, b - 10); k <= Math.min(half, b + 10); k++) {
          s += raw[k];
          cnt++;
        }
        env[b] = s / cnt;
        if (env[b] > maxVal) maxVal = env[b];
      }
      for (let b = 0; b <= half; b++) {
        env[b] = Math.max(0.06, env[b] / maxVal);
      }
    } else {
      // Parametric vocal formant fallback from VoiceFingerprint or default
      const f1 = vp?.formant1 || (f0 < 165 ? 520 : 710);
      const f2 = vp?.formant2 || (f0 < 165 ? 1480 : 2100);
      for (let b = 0; b <= half; b++) {
        const freq = b * binHz;
        const g1 = Math.exp(-Math.pow((freq - f1) / 260, 2));
        const g2 = Math.exp(-Math.pow((freq - f2) / 420, 2)) * 0.7;
        const tilt = Math.exp(-freq / 3800) * 0.35;
        env[b] = Math.max(0.06, g1 + g2 + tilt);
      }
    }

    return {speaker: sp, f0, spectralEnv: env, hasTrainingData};
  });
}

function dbToLinearAttenuation(db: number): number {
  if (db <= -60) return 0.0; // Silencio digital absoluto (0.0) en turnos ajenos
  return Math.pow(10, db / 20);
}

/**
 * Builds an exact sample-level PCM gain envelope (Float32Array) for target speakers:
 * - `speakerGain` (default 1.0) in the selected speaker's turns and confirmed overlaps
 * - `otherGain` (default 0.0 = absolute digital silence) in ALL windows belonging to other speakers or silence
 * - Smooth 20 ms raised-cosine Hann crossfade at every turn transition (zero clicks)
 */
export function buildTurnPcmGainEnvelope(
  len: number,
  sr: number,
  durationSec: number,
  points: AudioPoint3D[],
  activeSpeakerIds: Set<string>,
  otherGain = 0.0,
  speakerGain = 1.0,
  crossfadeMs = 20,
): {
  pcmGain: Float32Array;
  isOverlapPerBin: Uint8Array;
  pointByBin: Array<AudioPoint3D | null>;
  ptGridLen: number;
} {
  const ptBinSec = 0.01;
  const ptGridLen = Math.ceil(Math.max(durationSec, len / sr) / ptBinSec) + 2;
  const pointByBin = new Array<AudioPoint3D | null>(ptGridLen).fill(null);

  for (const pt of points) {
    const b = Math.min(ptGridLen - 1, Math.max(0, Math.round(pt.time / ptBinSec)));
    pointByBin[b] = pt;
  }

  // Classify every 10ms bin: 0 = muted (other speaker / pause), 1 = pure own turn, 2 = genuine overlap
  const binState = new Uint8Array(ptGridLen);
  const isOverlapPerBin = new Uint8Array(ptGridLen);

  for (let b = 0; b < ptGridLen; b++) {
    const pt = pointByBin[b];
    if (!pt || pt.erased) {
      binState[b] = 0;
      continue;
    }
    if (activeSpeakerIds.has(pt.speakerId)) {
      binState[b] = pt.secondarySpeakerId && !activeSpeakerIds.has(pt.secondarySpeakerId) ? 2 : 1;
      if (binState[b] === 2) isOverlapPerBin[b] = 1;
    } else if (pt.secondarySpeakerId && activeSpeakerIds.has(pt.secondarySpeakerId)) {
      binState[b] = 2;
      isOverlapPerBin[b] = 1;
    } else {
      binState[b] = 0;
    }
  }

  // Bridge brief intra-word unvoiced pauses (<= 160 ms) ONLY when flanked on BOTH sides by the active speaker
  // and NEVER crossing an explicit other-speaker frame.
  let b = 0;
  while (b < ptGridLen) {
    if (binState[b] === 0 && !pointByBin[b]) {
      let end = b;
      while (end < ptGridLen && binState[end] === 0 && !pointByBin[end]) {
        end++;
      }
      const gapBins = end - b;
      const leftActive = b > 0 && binState[b - 1] > 0;
      const rightActive = end < ptGridLen && binState[end] > 0;
      if (leftActive && rightActive && gapBins <= 16) {
        for (let k = b; k < end; k++) binState[k] = 1;
      }
      b = end;
    } else {
      b++;
    }
  }

  // Convert active bin runs into sample intervals and paint 25 ms Hann crossfade ramps onto pcmGain
  const pcmGain = new Float32Array(len);
  pcmGain.fill(otherGain);

  const binSamples = ptBinSec * sr;
  const fadeSamples = Math.max(1, Math.round((crossfadeMs / 1000) * sr));
  const halfFade = Math.round(fadeSamples * 0.5);

  let idx = 0;
  while (idx < ptGridLen) {
    if (binState[idx] === 0) {
      idx++;
      continue;
    }
    let endBin = idx;
    while (endBin < ptGridLen && binState[endBin] > 0) endBin++;

    const rawStart = Math.max(0, Math.floor(idx * binSamples));
    const rawEnd = Math.min(len, Math.ceil(endBin * binSamples));

    // Pre-attack Hann crossfade (25ms centered around onset)
    const upStart = Math.max(0, rawStart - halfFade);
    const upEnd = Math.min(len, upStart + fadeSamples);
    const upLen = Math.max(1, upEnd - upStart);
    for (let i = upStart; i < upEnd; i++) {
      const t = (i - upStart) / upLen;
      const hann = 0.5 * (1 - Math.cos(Math.PI * t));
      const g = otherGain + (speakerGain - otherGain) * hann;
      if (g > pcmGain[i]) pcmGain[i] = g;
    }

    // Sustain target speaker turn cleanly at speakerGain
    const holdStart = Math.min(len, upEnd);
    const downStart = Math.max(holdStart, rawEnd - halfFade);
    for (let i = holdStart; i < downStart; i++) {
      if (speakerGain > pcmGain[i]) pcmGain[i] = speakerGain;
    }

    // Post-release Hann crossfade (25ms down to otherGain = 0.001 / -60 dB)
    const downEnd = Math.min(len, downStart + fadeSamples);
    const downLen = Math.max(1, downEnd - downStart);
    for (let i = downStart; i < downEnd; i++) {
      const t = (i - downStart) / downLen;
      const hann = 0.5 * (1 + Math.cos(Math.PI * t));
      const g = otherGain + (speakerGain - otherGain) * hann;
      if (g > pcmGain[i]) pcmGain[i] = g;
    }

    idx = endBin;
  }

  return {pcmGain, isOverlapPerBin, pointByBin, ptGridLen};
}

/**
 * Applies STFT Wiener spectral separation (only during genuine simultaneous overlaps)
 * and multiplies PCM samples directly by the 25 ms Hann crossfade turn-gain envelope
 * (`0.001` = `-60 dB` outside the selected speaker's turns).
 */
export function applyStftWienerAndTurnMask(
  sourceBuffer: AudioBuffer,
  points: AudioPoint3D[],
  speakers: SpeakerCharacter[],
): Float32Array[] {
  const sr = sourceBuffer.sampleRate;
  const numChannels = sourceBuffer.numberOfChannels;
  const len = sourceBuffer.length;

  const channelsIn: Float32Array[] = [];
  for (let c = 0; c < numChannels; c++) {
    channelsIn.push(sourceBuffer.getChannelData(c));
  }

  const anySolo = speakers.some((s) => s.solo);
  const anyMuted = speakers.some((s) => s.muted);
  const anyGainChanged = speakers.some((s) => Math.abs(s.gain - 1) > 0.01);
  const anyErased = points.some((p) => p.erased);

  if (!anySolo && !anyMuted && !anyGainChanged && !anyErased) {
    return channelsIn.map((ch) => new Float32Array(ch));
  }

  const activeSpeakers = speakers.filter((s) =>
    anySolo ? s.solo && !s.muted : !s.muted,
  );
  if (activeSpeakers.length === 0) {
    return channelsIn.map(() => new Float32Array(len));
  }

  const mono = new Float32Array(len);
  const ch0 = channelsIn[0];
  const ch1 = numChannels > 1 ? channelsIn[1] : ch0;
  for (let i = 0; i < len; i++) {
    mono[i] = 0.5 * (ch0[i] + ch1[i]);
  }

  const primaryActive = activeSpeakers[0];
  const selectivity = primaryActive.vocalSelectivity ?? 68; // 0..100
  const wienerExp = 1.0 + (Math.max(0, Math.min(100, selectivity)) / 100) * 3.0;
  const otherAttenDb = primaryActive.otherTurnAttenuationDb ?? -60;
  const otherGain = dbToLinearAttenuation(otherAttenDb);
  const crossfadeMs = Math.max(20, Math.min(200, primaryActive.releaseMs ?? 20));
  const activeSet = new Set(activeSpeakers.map((s) => s.id));
  const hasIsolation = anySolo || anyMuted;

  // Build exact sample-level PCM turn envelope (0.0 = absolute silence on other speaker turns, 1.0 on target turns)
  const {pcmGain, isOverlapPerBin, pointByBin, ptGridLen} = buildTurnPcmGainEnvelope(
    len,
    sr,
    sourceBuffer.duration,
    points,
    activeSet,
    hasIsolation ? otherGain : 1.0,
    primaryActive.gain,
    crossfadeMs,
  );

  // If isolating multiple non-primary speakers, honor each speaker's individual gain
  if (activeSpeakers.length > 1) {
    const gainById = new Map(activeSpeakers.map((s) => [s.id, s.gain]));
    const ptBinSec = 0.01;
    for (let i = 0; i < len; i++) {
      if (pcmGain[i] <= Math.max(1e-6, otherGain * 1.1)) continue;
      const b = Math.min(ptGridLen - 1, Math.floor(i / (sr * ptBinSec)));
      const pt = pointByBin[b];
      if (pt) {
        const g = gainById.get(pt.speakerId) ?? primaryActive.gain;
        pcmGain[i] = (pcmGain[i] / Math.max(0.01, primaryActive.gain)) * g;
      }
    }
  }

  // Check if any genuine simultaneous overlap exists for active speakers; if not, direct PCM multiplication is exact & click-free
  let hasAnyOverlap = false;
  for (let b = 0; b < ptGridLen; b++) {
    if (isOverlapPerBin[b] === 1) {
      hasAnyOverlap = true;
      break;
    }
  }

  if (!hasAnyOverlap || !hasIsolation) {
    return channelsIn.map((input) => {
      const out = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        out[i] = input[i] * pcmGain[i];
      }
      return out;
    });
  }

  // Genuine simultaneous overlap exists -> apply 4096-pt STFT Wiener mask strictly inside overlap windows + pcmGain everywhere
  const profiles = buildSpeakerSpectralProfiles(mono, sr, speakers, points);
  const activeProfiles = profiles.filter((p) => activeSet.has(p.speaker.id));
  const mutedProfiles = profiles.filter((p) => !activeSet.has(p.speaker.id));

  const half = STFT_FFT_SIZE >> 1;
  const binHz = sr / STFT_FFT_SIZE;
  const win = getHannWindow(STFT_WIN_SIZE);
  const numFrames = Math.max(1, Math.ceil((len - STFT_WIN_SIZE) / STFT_HOP) + 1);
  const isOverlapFrame = new Uint8Array(numFrames);
  const frameMasks: Array<Float32Array | null> = new Array(numFrames).fill(null);

  const re = new Float32Array(STFT_FFT_SIZE);
  const im = new Float32Array(STFT_FFT_SIZE);
  const magSq = new Float32Array(half + 1);
  const keepEnergy = new Float32Array(half + 1);
  const muteEnergy = new Float32Array(half + 1);
  const prevMask = new Float32Array(half + 1).fill(1);
  const combKeep = new Float32Array(half + 1);
  const combMute = new Float32Array(half + 1);

  const activeBaseF0s = activeProfiles.filter((p) => p.hasTrainingData).map((p) => p.f0);
  const mutedBaseF0s = mutedProfiles.filter((p) => p.hasTrainingData).map((p) => p.f0);

  for (let f = 0; f < numFrames; f++) {
    const pos = Math.min(Math.max(0, len - STFT_WIN_SIZE), f * STFT_HOP);
    const centerTime = (pos + STFT_WIN_SIZE * 0.5) / sr;
    const tBin = Math.min(ptGridLen - 1, Math.max(0, Math.round(centerTime / 0.01)));
    if (isOverlapPerBin[tBin] !== 1 || mutedProfiles.length === 0) {
      prevMask.fill(1);
      continue;
    }

    isOverlapFrame[f] = 1;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < STFT_WIN_SIZE; i++) {
      re[i] = mono[pos + i] * win[i];
    }
    fft(re, im);
    for (let b = 0; b <= half; b++) {
      magSq[b] = re[b] * re[b] + im[b] * im[b];
    }

    let bestKeepComb = 0;
    let bestKeepF0 = activeProfiles[0].f0;
    let bestKeepProf = activeProfiles[0];
    for (const prof of activeProfiles) {
      if (!prof.hasTrainingData) continue;
      const comb = findBestHarmonicComb(magSq, sr, STFT_FFT_SIZE, prof.f0, mutedBaseF0s);
      if (comb.harmonicEnergy > bestKeepComb) {
        bestKeepComb = comb.harmonicEnergy;
        bestKeepF0 = comb.bestF0;
        bestKeepProf = prof;
      }
    }

    let bestMuteComb = 0;
    let bestMuteF0 = mutedProfiles[0]?.f0 || 160;
    let bestMuteProf = mutedProfiles[0];
    for (const prof of mutedProfiles) {
      if (!prof.hasTrainingData) continue;
      const comb = findBestHarmonicComb(magSq, sr, STFT_FFT_SIZE, prof.f0, activeBaseF0s);
      if (comb.harmonicEnergy > bestMuteComb) {
        bestMuteComb = comb.harmonicEnergy;
        bestMuteF0 = comb.bestF0;
        bestMuteProf = prof;
      }
    }

    const totalComb = bestKeepComb + bestMuteComb + 1e-10;
    const keepShare = bestKeepComb / totalComb;
    const muteShare = bestMuteComb / totalComb;

    const bwHz = Math.max(7, Math.min(12, bestKeepF0 * 0.065));
    const bwMuteHz = Math.max(7, Math.min(14, bestMuteF0 * 0.065));
    combKeep.fill(0.005);
    combMute.fill(0.005);

    for (let m = 1; m <= 20; m++) {
      const fK = bestKeepF0 * m;
      if (fK <= 5000) {
        const bMin = Math.max(1, Math.floor((fK - bwHz * 2.2) / binHz));
        const bMax = Math.min(half, Math.ceil((fK + bwHz * 2.2) / binHz));
        for (let b = bMin; b <= bMax; b++) {
          const df = (b * binHz - fK) / bwHz;
          combKeep[b] = Math.max(combKeep[b], Math.exp(-0.5 * df * df));
        }
      }
      const fM = bestMuteF0 * m;
      if (fM <= 5000) {
        const bMin = Math.max(1, Math.floor((fM - bwMuteHz * 2.2) / binHz));
        const bMax = Math.min(half, Math.ceil((fM + bwMuteHz * 2.2) / binHz));
        for (let b = bMin; b <= bMax; b++) {
          const df = (b * binHz - fM) / bwMuteHz;
          combMute[b] = Math.max(combMute[b], Math.exp(-0.5 * df * df));
        }
      }
    }

    const wKeep = Math.max(0.04, keepShare);
    const wMute = Math.max(0.04, muteShare);
    for (let b = 0; b <= half; b++) {
      const freq = b * binHz;
      const harmonicBlend = freq <= 4800 ? 0.96 : 0.35;
      keepEnergy[b] =
        wKeep *
        bestKeepProf.spectralEnv[b] *
        (harmonicBlend * combKeep[b] + (1 - harmonicBlend));
      muteEnergy[b] =
        wMute *
        bestMuteProf.spectralEnv[b] *
        (harmonicBlend * combMute[b] + (1 - harmonicBlend));
    }

    const rawMask = new Float32Array(half + 1);
    for (let b = 0; b <= half; b++) {
      const ea2 = keepEnergy[b] * keepEnergy[b];
      const eb2 = muteEnergy[b] * muteEnergy[b];
      const wiener = ea2 / (ea2 + eb2 + 1e-12);
      rawMask[b] = Math.max(otherGain, Math.pow(wiener, wienerExp));
    }

    const frameMask = new Float32Array(half + 1);
    for (let b = 0; b <= half; b++) {
      const left = rawMask[Math.max(0, b - 1)];
      const mid = rawMask[b];
      const right = rawMask[Math.min(half, b + 1)];
      const freq = b * binHz;
      const specSmoothed =
        freq < 800
          ? 0.02 * left + 0.96 * mid + 0.02 * right
          : 0.12 * left + 0.76 * mid + 0.12 * right;
      const tempSmoothed = 0.78 * specSmoothed + 0.22 * prevMask[b];
      frameMask[b] = tempSmoothed;
      prevMask[b] = tempSmoothed;
    }
    frameMasks[f] = frameMask;
  }

  const outputs: Float32Array[] = [];
  const normBuf = new Float32Array(len);
  for (let f = 0; f < numFrames; f++) {
    const pos = Math.min(Math.max(0, len - STFT_WIN_SIZE), f * STFT_HOP);
    for (let i = 0; i < STFT_WIN_SIZE; i++) {
      normBuf[pos + i] += win[i] * win[i];
    }
  }

  for (let ch = 0; ch < numChannels; ch++) {
    const input = channelsIn[ch];
    const out = new Float32Array(len);

    for (let f = 0; f < numFrames; f++) {
      const pos = Math.min(Math.max(0, len - STFT_WIN_SIZE), f * STFT_HOP);
      const mask = frameMasks[f];

      if (isOverlapFrame[f] && mask) {
        re.fill(0);
        im.fill(0);
        for (let i = 0; i < STFT_WIN_SIZE; i++) {
          re[i] = input[pos + i] * win[i];
        }
        fft(re, im);

        re[0] *= mask[0];
        im[0] *= mask[0];
        re[half] *= mask[half];
        im[half] *= mask[half];
        for (let b = 1; b < half; b++) {
          const m = mask[b];
          re[b] *= m;
          im[b] *= m;
          re[STFT_FFT_SIZE - b] *= m;
          im[STFT_FFT_SIZE - b] *= m;
        }

        ifft(re, im);
        for (let i = 0; i < STFT_WIN_SIZE; i++) {
          out[pos + i] += re[i] * win[i];
        }
      } else {
        for (let i = 0; i < STFT_WIN_SIZE; i++) {
          out[pos + i] += input[pos + i] * win[i] * win[i];
        }
      }
    }

    // Direct sample-level multiplication of PCM samples by the 25ms Hann crossfade turn envelope
    for (let i = 0; i < len; i++) {
      const n = normBuf[i];
      const normalized = n > 1e-6 ? out[i] / n : input[i];
      out[i] = normalized * pcmGain[i];
    }

    outputs.push(out);
  }

  return outputs;
}

/**
 * Builds an optional erasure-only gain mask when the user manually erased 3D points,
 * without ever silencing speakers based on diarization turn labels.
 */
function buildErasedPointsMask(
  len: number,
  sr: number,
  points: AudioPoint3D[],
): Float32Array | null {
  const erasedPoints = points.filter((p) => p.erased);
  if (erasedPoints.length === 0) return null;

  const mask = new Float32Array(len).fill(1.0);
  const fadeSamples = Math.max(1, Math.round(0.02 * sr));
  for (const pt of erasedPoints) {
    const s0 = Math.max(0, Math.floor(pt.time * sr));
    const s1 = Math.min(len, Math.ceil((pt.time + Math.max(0.01, pt.duration)) * sr));
    for (let i = s0; i < s1; i++) {
      mask[i] = 0.0;
    }
    for (let k = 1; k <= fadeSamples; k++) {
      const w = 0.5 * (1 - Math.cos((Math.PI * k) / fadeSamples));
      if (s0 - k >= 0 && w < mask[s0 - k]) mask[s0 - k] = w;
      if (s1 - 1 + k < len && w < mask[s1 - 1 + k]) mask[s1 - 1 + k] = w;
    }
  }
  return mask;
}

/**
 * Combines MossFormer2 neural separated speaker streams (/api/media/speech_sep.onnx)
 * directly without re-silencing quieter speakers during simultaneous dialogue.
 */
function renderNeuralSeparatedChannels(
  sourceBuffer: AudioBuffer,
  points: AudioPoint3D[],
  speakers: SpeakerCharacter[],
  streamsBySpeakerId: Map<string, Float32Array>,
): Float32Array[] {
  const sr = sourceBuffer.sampleRate;
  const numChannels = sourceBuffer.numberOfChannels;
  const len = sourceBuffer.length;

  const anySolo = speakers.some((s) => s.solo);
  const activeSpeakers = speakers.filter((s) =>
    anySolo ? s.solo && !s.muted : !s.muted,
  );
  if (activeSpeakers.length === 0) {
    return Array.from({length: numChannels}, () => new Float32Array(len));
  }

  const hasIsolation = anySolo || speakers.some((s) => s.muted);
  const mixedNeural = new Float32Array(len);
  let usedAnyStream = false;

  for (const sp of activeSpeakers) {
    const stream = streamsBySpeakerId.get(sp.id);
    if (!stream) continue;
    usedAnyStream = true;
    const g = sp.gain;
    for (let i = 0; i < len; i++) {
      mixedNeural[i] += stream[i] * g;
    }
  }

  if (!usedAnyStream) {
    return applyStftWienerAndTurnMask(sourceBuffer, points, speakers);
  }

  const erasedMask = buildErasedPointsMask(len, sr, points);
  if (erasedMask) {
    for (let i = 0; i < len; i++) {
      mixedNeural[i] *= erasedMask[i];
    }
  }

  const outputs: Float32Array[] = Array.from({length: numChannels}, () => new Float32Array(len));

  if (numChannels === 1) {
    outputs[0].set(mixedNeural);
    return outputs;
  }

  if (activeSpeakers.length === 1 && hasIsolation) {
    outputs[0].set(mixedNeural);
    outputs[1].set(mixedNeural);
    return outputs;
  }

  const ch0In = sourceBuffer.getChannelData(0);
  const ch1In = sourceBuffer.getChannelData(1);
  for (let i = 0; i < len; i++) {
    const sample = mixedNeural[i];
    const lAbs = Math.abs(ch0In[i]);
    const rAbs = Math.abs(ch1In[i]);
    const sumAbs = lAbs + rAbs + 1e-6;
    const panBias = (rAbs - lAbs) / sumAbs;
    const gainL = 1 - Math.max(0, panBias) * 0.25;
    const gainR = 1 - Math.max(0, -panBias) * 0.25;
    outputs[0][i] = sample * gainL;
    outputs[1][i] = sample * gainR;
  }

  return outputs;
}

/**
 * Converts spherical binaural coordinates (Azimuth -180..+180, Elevation -45..+45, Distance 0.5..5.0m)
 * into Web Audio listener-relative Cartesian coordinates (+X right, +Y up, -Z front).
 */
export function binauralSphericalToCartesian(b: BinauralPosition): {
  x: number;
  y: number;
  z: number;
} {
  const az = (b.azimuthDeg * Math.PI) / 180;
  const el = (b.elevationDeg * Math.PI) / 180;
  const d = Math.max(0.5, Math.min(5.0, b.distanceM));
  return {
    x: d * Math.cos(el) * Math.sin(az),
    y: d * Math.sin(el),
    z: -d * Math.cos(el) * Math.cos(az),
  };
}

/**
 * VAD-guided "Studio Presence" Harmonic Resynthesis (3.5-10 kHz upper harmonics + 110-220 Hz proximity warmth).
 * Rescues distant/off-axis voices without boosting room hiss during pauses.
 */
function applyStudioPresenceToChannels(
  channels: Float32Array[],
  sr: number,
  points: AudioPoint3D[],
  presencePct: number,
  targetSpeakerId?: string,
): Float32Array[] {
  const amt = Math.max(0, Math.min(100, presencePct)) / 100;
  if (amt <= 0.01 || channels.length === 0) return channels;

  const len = channels[0].length;
  const ptBinSec = 0.01;
  const gridLen = Math.ceil(len / (sr * ptBinSec)) + 2;
  const vadBin = new Float32Array(gridLen);
  for (const pt of points) {
    if (pt.erased) continue;
    if (targetSpeakerId && pt.speakerId !== targetSpeakerId && pt.secondarySpeakerId !== targetSpeakerId) {
      continue;
    }
    const b = Math.min(gridLen - 1, Math.max(0, Math.round(pt.time / ptBinSec)));
    // Soft breath & consonant hangover around active speech bins
    vadBin[b] = Math.max(vadBin[b], Math.min(1, pt.rms * 14));
    if (b + 1 < gridLen) vadBin[b + 1] = Math.max(vadBin[b + 1], Math.min(1, pt.rms * 10));
    if (b - 1 >= 0) vadBin[b - 1] = Math.max(vadBin[b - 1], Math.min(1, pt.rms * 10));
  }

  // Filter coefficients (1-pole / 2-pole SVF for crisp real-time harmonic & warmth shaping)
  const dt = 1 / sr;
  const hpMidAlpha = 1 / (1 + 2 * Math.PI * 1300 * dt);
  const lpMidAlpha = (2 * Math.PI * 3800 * dt) / (1 + 2 * Math.PI * 3800 * dt);
  const hpAirAlpha = 1 / (1 + 2 * Math.PI * 3400 * dt);
  const lpAirAlpha = (2 * Math.PI * 10000 * dt) / (1 + 2 * Math.PI * 10000 * dt);
  const hpWarmAlpha = 1 / (1 + 2 * Math.PI * 105 * dt);
  const lpWarmAlpha = (2 * Math.PI * 225 * dt) / (1 + 2 * Math.PI * 225 * dt);

  return channels.map((src) => {
    const out = new Float32Array(len);
    let gateEnv = 0;

    let hpMidPrevIn = 0;
    let hpMidPrevOut = 0;
    let lpMidState = 0;

    let hpAirPrevIn = 0;
    let hpAirPrevOut = 0;
    let lpAirState = 0;

    let hpWarmPrevIn = 0;
    let hpWarmPrevOut = 0;
    let lpWarmState = 0;

    for (let i = 0; i < len; i++) {
      const x = src[i];
      const b = Math.min(gridLen - 1, Math.floor(i / (sr * ptBinSec)));
      const targetGate = points.length > 0 ? vadBin[b] : Math.min(1, Math.abs(x) * 16);
      gateEnv = targetGate > gateEnv ? gateEnv * 0.96 + targetGate * 0.04 : gateEnv * 0.997 + targetGate * 0.003;

      // 1. Mid vocal band (1.3-3.8 kHz) -> nonlinear harmonic synthesis -> 3.4-10 kHz air harmonics
      hpMidPrevOut = hpMidAlpha * (hpMidPrevOut + x - hpMidPrevIn);
      hpMidPrevIn = x;
      lpMidState += lpMidAlpha * (hpMidPrevOut - lpMidState);

      const exc = Math.tanh(lpMidState * 3.4) + 0.32 * lpMidState * lpMidState - lpMidState;
      hpAirPrevOut = hpAirAlpha * (hpAirPrevOut + exc - hpAirPrevIn);
      hpAirPrevIn = exc;
      lpAirState += lpAirAlpha * (hpAirPrevOut - lpAirState);

      // 2. Proximity warmth band (105-225 Hz)
      hpWarmPrevOut = hpWarmAlpha * (hpWarmPrevOut + x - hpWarmPrevIn);
      hpWarmPrevIn = x;
      lpWarmState += lpWarmAlpha * (hpWarmPrevOut - lpWarmState);

      const enriched = x + (lpAirState * 0.58 + lpWarmState * 0.48) * amt * gateEnv;
      out[i] = Math.max(-0.98, Math.min(0.98, enriched));
    }
    return out;
  });
}

function buildDeReverbAndWindPreChannels(
  channels: Float32Array[],
  cleanup: CleanupSettings,
  sr = 48000,
): Float32Array[] {
  const dt = 1 / Math.max(8000, sr);
  const hp60Alpha = 1 / (1 + 2 * Math.PI * 60 * dt);
  const lp280Alpha = (2 * Math.PI * 280 * dt) / (1 + 2 * Math.PI * 280 * dt);
  const fastCoeff = Math.exp(-1 / Math.max(1, 0.004 * sr));
  const slowCoeff = Math.exp(-1 / Math.max(1, 0.14 * sr));
  const attAttack = Math.exp(-1 / Math.max(1, 0.0015 * sr));
  const attRelease = Math.exp(-1 / Math.max(1, 0.055 * sr));
  const floor24dB = 0.0631; // -24 dB attenuation on impulsive 60-280 Hz thumps

  return channels.map((src) => {
    const dst = new Float32Array(src.length);
    let envFollower = 0;

    // 60-280 Hz impulsive boom/thump transient detector state
    let hpPrevIn = 0;
    let hpPrevOut = 0;
    let lpState = 0;
    let fastEnv = 0;
    let slowEnv = 0;
    let thumpGain = 1.0;

    for (let i = 0; i < src.length; i++) {
      let sample = src[i];

      if (cleanup.boomThump) {
        hpPrevOut = hp60Alpha * (hpPrevOut + sample - hpPrevIn);
        hpPrevIn = sample;
        lpState += lp280Alpha * (hpPrevOut - lpState);
        const absBand = Math.abs(lpState);
        fastEnv = fastEnv * fastCoeff + absBand * (1 - fastCoeff);
        slowEnv = slowEnv * slowCoeff + absBand * (1 - slowCoeff);

        const isImpulsiveThump = fastEnv > Math.max(0.028, slowEnv * 2.5);
        const targetGain = isImpulsiveThump ? floor24dB : 1.0;
        if (targetGain < thumpGain) {
          thumpGain = thumpGain * attAttack + targetGain * (1 - attAttack);
        } else {
          thumpGain = thumpGain * attRelease + targetGain * (1 - attRelease);
        }
        sample -= (1 - thumpGain) * lpState;
      }

      if (cleanup.deReverb) {
        const abs = Math.abs(sample);
        envFollower = abs > envFollower ? abs : envFollower * 0.9965 + abs * 0.0035;
        if (envFollower < 0.045) {
          sample *= Math.max(0.22, envFollower / 0.045);
        }
      }
      if (cleanup.windPop && Math.abs(sample) > 0.72) {
        sample = Math.sign(sample) * (0.72 + (Math.abs(sample) - 0.72) * 0.25);
      }
      dst[i] = sample;
    }
    return dst;
  });
}

/**
 * Manually attenuates/silences or fills with sampled Room Tone a selected timeline interval [startSec, endSec]
 * using a click-free 15 ms raised-cosine Hann crossfade.
 */
export function attenuateBufferRangeWithCrossfade(
  sourceBuffer: AudioBuffer,
  startSec: number,
  endSec: number,
  mode: 'silence' | 'roomtone' = 'silence',
  crossfadeMs = 15,
): AudioBuffer {
  const sr = sourceBuffer.sampleRate;
  const len = sourceBuffer.length;
  const numChannels = sourceBuffer.numberOfChannels;
  const out = new AudioBuffer({length: len, numberOfChannels: numChannels, sampleRate: sr});

  const sIdx = Math.max(0, Math.min(len - 1, Math.floor(Math.min(startSec, endSec) * sr)));
  const eIdx = Math.max(sIdx + 1, Math.min(len, Math.ceil(Math.max(startSec, endSec) * sr)));
  const fadeSamples = Math.max(1, Math.round((crossfadeMs / 1000) * sr));
  const targetFloor = mode === 'silence' ? 0.004 : 0.0; // -48 dB subtle floor or pure Room Tone mix

  // Find quietest 120 ms slice in the audio for natural Room Tone fill
  let roomStart = 0;
  const roomLen = Math.min(len, Math.max(512, Math.round(sr * 0.12)));
  if (mode === 'roomtone' && len > roomLen) {
    const ch0 = sourceBuffer.getChannelData(0);
    let minRms = Infinity;
    const hop = Math.max(256, Math.floor(sr * 0.06));
    for (let pos = 0; pos + roomLen <= len; pos += hop) {
      if (pos + roomLen > sIdx && pos < eIdx) continue;
      let sq = 0;
      for (let i = 0; i < roomLen; i += 4) {
        const v = ch0[pos + i];
        sq += v * v;
      }
      const rms = sq / (roomLen / 4);
      if (rms < minRms && rms > 1e-10) {
        minRms = rms;
        roomStart = pos;
      }
    }
  }

  for (let ch = 0; ch < numChannels; ch++) {
    const src = sourceBuffer.getChannelData(ch);
    const dst = out.getChannelData(ch);
    dst.set(src);

    for (let i = sIdx; i < eIdx; i++) {
      let wetWeight = 1;
      if (i - sIdx < fadeSamples) {
        const t = (i - sIdx) / fadeSamples;
        wetWeight = 0.5 * (1 - Math.cos(Math.PI * t));
      } else if (eIdx - i <= fadeSamples) {
        const t = (eIdx - i) / fadeSamples;
        wetWeight = 0.5 * (1 - Math.cos(Math.PI * t));
      }
      const dryWeight = 1 - wetWeight;
      const roomSample =
        mode === 'roomtone' ? src[roomStart + ((i - sIdx) % roomLen)] * 0.75 : src[i] * targetFloor;
      dst[i] = src[i] * dryWeight + roomSample * wetWeight;
    }
  }

  return out;
}

/**
 * Offline Web Audio DSP pipeline applying MossFormer2 neural separation (when R2/local
 * ONNX models are available) or STFT Wiener separation + turn gain masking,
 * Studio Presence harmonic resynthesis, optional 3D HRTF Binaural PannerNode spatialization,
 * ONNX Denoise, and the 5 rodaje artifact cleaners.
 */
export async function renderCleanedAudioBuffer(
  sourceBuffer: AudioBuffer,
  environment: EnvironmentType,
  cleanup: CleanupSettings,
  points: AudioPoint3D[],
  speakers: SpeakerCharacter[],
  options?: {
    targetSampleRate?: number;
    cachedNeuralStreams?: Map<string, Float32Array> | null;
    skipNeuralDenoise?: boolean;
  },
): Promise<AudioBuffer> {
  const srcSr = sourceBuffer.sampleRate;
  const targetSr = options?.targetSampleRate || srcSr;
  const targetLen =
    targetSr === srcSr
      ? sourceBuffer.length
      : Math.max(1, Math.round((sourceBuffer.length * targetSr) / srcSr));

  const anySolo = speakers.some((s) => s.solo);
  const anyMuted = speakers.some((s) => s.muted);
  const anyGainChanged = speakers.some((s) => Math.abs(s.gain - 1) > 0.01);
  const anyErased = points.some((p) => p.erased);
  const activeSpeakers = speakers.filter((s) => (anySolo ? s.solo && !s.muted : !s.muted));
  const anyBinauralActive = activeSpeakers.some((s) => s.binaural?.enabled);
  const outChannels = anyBinauralActive ? 2 : sourceBuffer.numberOfChannels;

  const offline = new OfflineAudioContext(outChannels, targetLen, targetSr);

  const ch0 = sourceBuffer.getChannelData(0);
  const ch1 = sourceBuffer.numberOfChannels > 1 ? sourceBuffer.getChannelData(1) : ch0;
  const mono = new Float32Array(sourceBuffer.length);
  for (let i = 0; i < mono.length; i++) mono[i] = 0.5 * (ch0[i] + ch1[i]);

  // 1. Optional ONNX Neural Denoise (/api/media/denoise.onnx) when enabled & not skipped during instant render
  let workingBuffer = sourceBuffer;
  const runDenoise = environment !== 'Estudio / Set' || cleanup.deReverb || cleanup.windPop || cleanup.electricalHum;
  if (!options?.skipNeuralDenoise && runDenoise) {
    const denoiseRes = await runNeuralDenoise(mono, srcSr);
    if (denoiseRes.usedNeural) {
      const tempCtx = new OfflineAudioContext(
        sourceBuffer.numberOfChannels,
        sourceBuffer.length,
        srcSr,
      );
      const denoisedBuf = tempCtx.createBuffer(
        sourceBuffer.numberOfChannels,
        sourceBuffer.length,
        srcSr,
      );
      for (let ch = 0; ch < sourceBuffer.numberOfChannels; ch++) {
        denoisedBuf.getChannelData(ch).set(denoiseRes.cleaned);
      }
      workingBuffer = denoisedBuf;
    }
  }

  // Reuse pre-separated MossFormer2 streams ONLY when refined on demand (never block UI render)
  const needsSpeakerSeparation = anySolo || anyMuted || anyGainChanged || anyErased || anyBinauralActive;
  const neuralStreams: Map<string, Float32Array> | null =
    options?.cachedNeuralStreams && options.cachedNeuralStreams.size > 0
      ? options.cachedNeuralStreams
      : null;

  // Create shared post-filter master bus (5 rodaje cleaners + environment EQ + compressor)
  const busEntry = offline.createGain();
  busEntry.gain.value = 1;
  let head: AudioNode = busEntry;

  if (cleanup.boomThump) {
    // 4th-order Butterworth High-Pass Filter @ 115 Hz (-24 dB/oct cascade)
    for (const qVal of [0.5411961, 1.306563]) {
      const hpf = offline.createBiquadFilter();
      hpf.type = 'highpass';
      hpf.frequency.value = 115;
      hpf.Q.value = qVal;
      head.connect(hpf);
      head = hpf;
    }
  }

  if (cleanup.windPop) {
    const windHpf = offline.createBiquadFilter();
    windHpf.type = 'highpass';
    windHpf.frequency.value = 95;
    windHpf.Q.value = 1.2;
    head.connect(windHpf);
    head = windHpf;
  }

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

  const comp = offline.createDynamicsCompressor();
  comp.threshold.value = -18;
  comp.knee.value = 12;
  comp.ratio.value = 2.6;
  comp.attack.value = 0.008;
  comp.release.value = 0.14;
  head.connect(comp);
  comp.connect(offline.destination);

  let usedNeuralStreams = false;

  if (anyBinauralActive && activeSpeakers.length > 0) {
    // Route each active speaker independently through Studio Presence + Web Audio HRTF PannerNode
    for (const sp of activeSpeakers) {
      const soloSpeakerList = speakers.map((s) => ({
        ...s,
        solo: s.id === sp.id,
        muted: s.id !== sp.id,
      }));
      let spChannels: Float32Array[];
      if (neuralStreams && neuralStreams.has(sp.id)) {
        usedNeuralStreams = true;
        spChannels = renderNeuralSeparatedChannels(
          workingBuffer,
          points,
          soloSpeakerList,
          neuralStreams,
        );
      } else {
        spChannels = applyStftWienerAndTurnMask(workingBuffer, points, soloSpeakerList);
      }

      if ((sp.studioPresence ?? 0) > 0) {
        spChannels = applyStudioPresenceToChannels(
          spChannels,
          srcSr,
          points,
          sp.studioPresence,
          sp.id,
        );
      }
      spChannels = buildDeReverbAndWindPreChannels(spChannels, cleanup, srcSr);

      if (sp.binaural?.enabled) {
        const monoSp = new Float32Array(spChannels[0].length);
        const c0 = spChannels[0];
        const c1 = spChannels[1] || c0;
        for (let i = 0; i < monoSp.length; i++) monoSp[i] = 0.5 * (c0[i] + c1[i]);
        const resampled =
          targetSr === srcSr ? monoSp : resampleFloat32(monoSp, srcSr, targetSr, targetLen);
        const spBuf = offline.createBuffer(1, resampled.length, targetSr);
        spBuf.getChannelData(0).set(resampled);

        const spSrc = offline.createBufferSource();
        spSrc.buffer = spBuf;

        const panner = offline.createPanner();
        panner.panningModel = 'HRTF';
        panner.distanceModel = 'inverse';
        panner.refDistance = 1.0;
        panner.maxDistance = 10.0;
        panner.rolloffFactor = 1.05;
        const pos = binauralSphericalToCartesian(sp.binaural);
        panner.positionX.value = pos.x;
        panner.positionY.value = pos.y;
        panner.positionZ.value = pos.z;
        spSrc.connect(panner);
        panner.connect(busEntry);
        spSrc.start(0);
      } else {
        const resampledChans =
          targetSr === srcSr
            ? spChannels
            : spChannels.map((ch) => resampleFloat32(ch, srcSr, targetSr, targetLen));
        const spBuf = offline.createBuffer(
          resampledChans.length,
          resampledChans[0].length,
          targetSr,
        );
        for (let ch = 0; ch < resampledChans.length; ch++) {
          spBuf.getChannelData(ch).set(resampledChans[ch]);
        }
        const spSrc = offline.createBufferSource();
        spSrc.buffer = spBuf;
        spSrc.connect(busEntry);
        spSrc.start(0);
      }
    }
  } else {
    // Single-pass fast mix path + active speaker Studio Presence
    let separatedChannels: Float32Array[] | null = null;
    if (
      needsSpeakerSeparation &&
      neuralStreams &&
      activeSpeakers.length > 0 &&
      activeSpeakers.every((s) => neuralStreams!.has(s.id))
    ) {
      usedNeuralStreams = true;
      separatedChannels = renderNeuralSeparatedChannels(
        workingBuffer,
        points,
        speakers,
        neuralStreams,
      );
    }

    if (!separatedChannels) {
      separatedChannels = applyStftWienerAndTurnMask(workingBuffer, points, speakers);
    }

    const maxPresence = activeSpeakers.reduce(
      (max, sp) => Math.max(max, sp.studioPresence ?? 0),
      0,
    );
    if (maxPresence > 0) {
      const targetId = activeSpeakers.length === 1 ? activeSpeakers[0].id : undefined;
      separatedChannels = applyStudioPresenceToChannels(
        separatedChannels,
        srcSr,
        points,
        maxPresence,
        targetId,
      );
    }

    const preCleaned = buildDeReverbAndWindPreChannels(separatedChannels, cleanup, srcSr);
    const resampledPre =
      targetSr === srcSr
        ? preCleaned
        : preCleaned.map((ch) => resampleFloat32(ch, srcSr, targetSr, targetLen));
    const preBuffer = offline.createBuffer(
      resampledPre.length,
      resampledPre[0].length,
      targetSr,
    );
    for (let ch = 0; ch < resampledPre.length; ch++) {
      preBuffer.getChannelData(ch).set(resampledPre[ch]);
    }
    const srcNode = offline.createBufferSource();
    srcNode.buffer = preBuffer;
    srcNode.connect(busEntry);
    srcNode.start(0);
  }

  const rendered = await offline.startRendering();

  // Final guaranteed PCM sample-level gate ONLY for heuristic STFT-Wiener fallback
  // (never re-silence intact MossFormer2 neural separated streams).
  if (
    !usedNeuralStreams &&
    (anySolo || anyMuted) &&
    !anyBinauralActive &&
    activeSpeakers.length > 0 &&
    points.length > 0
  ) {
    const primary = activeSpeakers[0];
    const otherGain = dbToLinearAttenuation(primary.otherTurnAttenuationDb ?? -60);
    const crossfadeMs = Math.max(20, Math.min(200, primary.releaseMs ?? 20));
    const activeSet = new Set(activeSpeakers.map((s) => s.id));
    const {pcmGain} = buildTurnPcmGainEnvelope(
      rendered.length,
      rendered.sampleRate,
      rendered.duration,
      points,
      activeSet,
      otherGain,
      1.0,
      crossfadeMs,
    );
    for (let ch = 0; ch < rendered.numberOfChannels; ch++) {
      const data = rendered.getChannelData(ch);
      for (let i = 0; i < data.length; i++) {
        data[i] *= pcmGain[i];
      }
    }
  }

  // Final transparent soft-knee limiter (-1.5 dBFS / 0.84) before playback or WAV export
  const renderedChannels: Float32Array[] = [];
  for (let ch = 0; ch < rendered.numberOfChannels; ch++) {
    renderedChannels.push(rendered.getChannelData(ch));
  }
  const limitedChannels = applySafeGainAndSoftLimiterChannels(
    renderedChannels,
    rendered.sampleRate,
    {ceiling: 0.84, kneeStart: 0.68},
  );
  for (let ch = 0; ch < rendered.numberOfChannels; ch++) {
    rendered.getChannelData(ch).set(limitedChannels[ch]);
  }

  return rendered;
}

/**
 * Renders the full scene or active speakers strictly at 48 kHz with HRTF spatialization
 * ready for 24-bit WAV binaural download.
 */
export async function renderBinauralMaster48k(
  sourceBuffer: AudioBuffer,
  environment: EnvironmentType,
  cleanup: CleanupSettings,
  points: AudioPoint3D[],
  speakers: SpeakerCharacter[],
  cachedNeuralStreams?: Map<string, Float32Array> | null,
): Promise<AudioBuffer> {
  return renderCleanedAudioBuffer(sourceBuffer, environment, cleanup, points, speakers, {
    targetSampleRate: 48000,
    cachedNeuralStreams,
  });
}

/**
 * Computes real gain-reduction & peak telemetry comparing original vs processed AudioBuffer.
 */
export function computeGainReductionTelemetry(
  originalBuffer: AudioBuffer | null,
  cleanedBuffer: AudioBuffer | null,
  speakers: SpeakerCharacter[],
): GainReductionTelemetry {
  const anySolo = speakers.some((s) => s.solo);
  const activeSpeakers = speakers.filter((s) => (anySolo ? s.solo && !s.muted : !s.muted));
  const binauralActive = activeSpeakers.some((s) => s.binaural?.enabled);
  const presenceActivePct = activeSpeakers.reduce(
    (max, s) => Math.max(max, s.studioPresence ?? 0),
    0,
  );

  if (!originalBuffer || !cleanedBuffer) {
    return {
      peakReductionDb: 0,
      turnGateReductionDb: 0,
      outputPeakDb: -60,
      binauralActive,
      presenceActivePct,
    };
  }

  const orig = originalBuffer.getChannelData(0);
  const clean = cleanedBuffer.getChannelData(0);
  const step = Math.max(1, Math.floor(Math.min(orig.length, clean.length) / 6000));

  let origPeak = 1e-6;
  let cleanPeak = 1e-6;
  let origSq = 0;
  let cleanSq = 0;
  let count = 0;

  const limit = Math.min(orig.length, clean.length);
  for (let i = 0; i < limit; i += step) {
    const o = Math.abs(orig[i]);
    const c = Math.abs(clean[i]);
    if (o > origPeak) origPeak = o;
    if (c > cleanPeak) cleanPeak = c;
    origSq += o * o;
    cleanSq += c * c;
    count++;
  }

  const origRms = Math.sqrt(origSq / Math.max(1, count)) + 1e-6;
  const cleanRms = Math.sqrt(cleanSq / Math.max(1, count)) + 1e-6;
  const peakReductionDb = Number(
    Math.max(0, Math.min(36, 20 * Math.log10(origPeak / cleanPeak))).toFixed(1),
  );
  const turnGateReductionDb = Number(
    Math.max(0, Math.min(60, 20 * Math.log10(origRms / cleanRms))).toFixed(1),
  );
  const outputPeakDb = Number(Math.max(-60, 20 * Math.log10(cleanPeak)).toFixed(1));

  return {
    peakReductionDb,
    turnGateReductionDb,
    outputPeakDb,
    binauralActive,
    presenceActivePct,
  };
}

/**
 * Renders a single character completely isolated using the exact STFT Wiener + Turn Masking
 * pipeline and that speaker's selectivity, attenuation, release, Studio Presence, and HRTF settings.
 */
export async function renderIsolatedSpeakerBuffer(
  sourceBuffer: AudioBuffer,
  targetSpeakerId: string,
  environment: EnvironmentType,
  cleanup: CleanupSettings,
  points: AudioPoint3D[],
  speakers: SpeakerCharacter[],
  options?: {
    targetSampleRate?: number;
    cachedNeuralStreams?: Map<string, Float32Array> | null;
    skipNeuralDenoise?: boolean;
  },
): Promise<AudioBuffer> {
  const isolatedSpeakers = speakers.map((sp) => ({
    ...sp,
    solo: sp.id === targetSpeakerId,
    muted: sp.id !== targetSpeakerId,
  }));
  return renderCleanedAudioBuffer(
    sourceBuffer,
    environment,
    cleanup,
    points,
    isolatedSpeakers,
    options,
  );
}

export const sintetizarPistaPersonaje = renderIsolatedSpeakerBuffer;

/**
 * Renders separated and turn-masked AudioBuffers for every detected speaker in parallel,
 * ensuring Multitrack waveforms, Solo playback, and individual WAV downloads strictly use
 * isolated processed audio instead of the raw mix.
 */
export async function renderAllSpeakerIsolatedBuffers(
  sourceBuffer: AudioBuffer,
  environment: EnvironmentType,
  cleanup: CleanupSettings,
  points: AudioPoint3D[],
  speakers: SpeakerCharacter[],
  cachedNeuralStreams?: Map<string, Float32Array> | null,
  skipNeuralDenoise = true,
): Promise<Map<string, AudioBuffer>> {
  const entries = await Promise.all(
    speakers.map(async (sp) => {
      const buf = await renderIsolatedSpeakerBuffer(
        sourceBuffer,
        sp.id,
        environment,
        cleanup,
        points,
        speakers,
        {cachedNeuralStreams, skipNeuralDenoise},
      );
      return [sp.id, buf] as const;
    }),
  );
  return new Map(entries);
}
