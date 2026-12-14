import {
  AudioPoint3D,
  CleanupSettings,
  EnvironmentType,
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
  runNeuralDenoise,
  runNeuralSpeechSeparation,
  runNeuralVad,
} from './onnxNeuralEngine';

const ANALYSIS_FFT_SIZE = 4096;
const ANALYSIS_WIN_SIZE = 2048;
const ANALYSIS_HOP_SEC = 0.01; // 10 ms sub-syllable resolution (480 samples @ 48 kHz)
const STFT_WIN_SIZE = 2048; // 2048-sample Hann window
const STFT_FFT_SIZE = 4096; // 4096-pt zero-padded FFT for 11.7 Hz bin resolution
const STFT_HOP = 512; // 75% overlap
const ENVELOPE_BANDS = 32;

function getBandIndex(freq: number, maxFreq = 7600): number {
  if (freq <= 65) return 0;
  const norm = Math.log2(Math.min(maxFreq, freq) / 65) / Math.log2(maxFreq / 65);
  return Math.max(0, Math.min(ENVELOPE_BANDS - 1, Math.floor(norm * ENVELOPE_BANDS)));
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

  return {centroid, formant1: f1Freq, formant2: f2Freq, formantRatio, envelope32, magSq};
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

  return {
    f0: Math.round(f0Weight > 0 ? f0WeightedSum / f0Weight : 160),
    centroid: Math.round(centroidSum / frames),
    formantRatio: Number((frSum / frames).toFixed(3)),
    formant1: Math.round(f1Sum / frames),
    formant2: Math.round(f2Sum / frames),
    spectralEnvelope,
    sampleDuration: durationSec,
    source,
  };
}

interface RawPointInternal extends Omit<AudioPoint3D, 'speakerId'> {
  voicedConf: number;
  envelope32: number[];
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
      envelope32: feat.envelope32,
      secondarySpeakerId: null,
      overlapRatio: 0,
      erased: false,
    });
  }

  if (rawPoints.length === 0 || speakers.length === 0) return [];

  const calibratedSpeakers = speakers.filter((s) => s.voicePrint !== null);
  let assignedIds: string[];

  if (calibratedSpeakers.length > 0) {
    assignedIds = rawPoints.map((pt) => {
      let bestId = calibratedSpeakers[0].id;
      let bestDist = Infinity;
      for (const sp of calibratedSpeakers) {
        const vp = sp.voicePrint!;
        const df0 = (pt.f0 - vp.f0) / 48;
        const dc = (pt.centroid - vp.centroid) / 850;
        const dfr = (pt.formantRatio - vp.formantRatio) / 0.22;
        const envSim = vp.spectralEnvelope
          ? 1 - cosineSimilarity(pt.envelope32, vp.spectralEnvelope)
          : 0.25;
        const dist = df0 * df0 * 1.4 + dc * dc * 0.7 + dfr * dfr * 0.6 + envSim * 2.2;
        if (dist < bestDist) {
          bestDist = dist;
          bestId = sp.id;
        }
      }
      return bestId;
    });
  } else {
    // Auto-diarization using voiced frames + penalized silhouette model selection
    const voicedIndices = rawPoints
      .map((p, idx) => ({p, idx}))
      .filter(({p}) => p.voicedConf >= 0.52);
    const trainIndices =
      voicedIndices.length >= Math.min(20, rawPoints.length)
        ? voicedIndices.map((v) => v.idx)
        : rawPoints.map((_, idx) => idx);

    const maxK = Math.min(speakers.length, 4, trainIndices.length);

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
        };
      });

      const assign = new Array<number>(rawPoints.length).fill(0);
      const distFn = (p: RawPointInternal, c: (typeof centroids)[number]) => {
        const df0 = (p.f0 - c.f0) / 42;
        const dc = (p.centroid - c.centroid) / 850;
        const dp = (p.pan - c.pan) / 0.65;
        const denv = 1 - cosineSimilarity(p.envelope32, c.env);
        return df0 * df0 * 1.6 + dc * dc * 0.6 + dp * dp * 0.7 + denv * 1.8;
      };

      for (let iter = 0; iter < 10; iter++) {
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
          n: 0,
        }));
        for (const i of trainIndices) {
          const a = assign[i];
          const p = rawPoints[i];
          sums[a].f0 += p.f0;
          sums[a].centroid += p.centroid;
          sums[a].pan += p.pan;
          for (let b = 0; b < ENVELOPE_BANDS; b++) sums[a].env[b] += p.envelope32[b];
          sums[a].n++;
        }
        for (let c = 0; c < k; c++) {
          if (sums[c].n > 0) {
            centroids[c] = {
              f0: sums[c].f0 / sums[c].n,
              centroid: sums[c].centroid / sums[c].n,
              pan: sums[c].pan / sums[c].n,
              env: sums[c].env.map((v) => v / sums[c].n),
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

    // Temporal mode smoothing on 50ms window (+/-2 points) to avoid mid-word consonant jitter
    const smoothedAssign = rawAssign.map((val, idx) => {
      const counts = new Array<number>(bestModel.k).fill(0);
      for (let j = Math.max(0, idx - 2); j <= Math.min(rawAssign.length - 1, idx + 2); j++) {
        counts[rawAssign[j]] += rawPoints[j].voicedConf > 0.5 ? 2 : 1;
      }
      let bestC = val;
      let bestCount = -1;
      for (let c = 0; c < bestModel.k; c++) {
        if (counts[c] > bestCount) {
          bestCount = counts[c];
          bestC = c;
        }
      }
      return bestC;
    });

    for (let i = 0; i < smoothedAssign.length; i++) {
      if (rawPoints[i].voicedConf >= 0.45 && firstAppearance[smoothedAssign[i]] === Infinity) {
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

  // Compute speaker mean F0 & envelope for overlap detection
  const spStats = new Map<
    string,
    {f0Sum: number; count: number; env: number[]}
  >();
  for (let i = 0; i < rawPoints.length; i++) {
    const sid = assignedIds[i];
    const p = rawPoints[i];
    if (p.voicedConf < 0.45) continue;
    let st = spStats.get(sid);
    if (!st) {
      st = {f0Sum: 0, count: 0, env: new Array<number>(ENVELOPE_BANDS).fill(0)};
      spStats.set(sid, st);
    }
    st.f0Sum += p.f0;
    st.count++;
    for (let b = 0; b < ENVELOPE_BANDS; b++) st.env[b] += p.envelope32[b];
  }

  const profiles = Array.from(spStats.entries()).map(([id, st]) => ({
    id,
    f0: st.count > 0 ? st.f0Sum / st.count : 160,
    env: st.env.map((v) => v / Math.max(1, st.count)),
  }));

  return rawPoints.map((pt, idx) => {
    const speakerId = assignedIds[idx];
    let secondarySpeakerId: string | null = null;
    let overlapRatio = 0;

    if (profiles.length > 1 && pt.voicedConf > 0.3) {
      const ownProf = profiles.find((pr) => pr.id === speakerId);
      let bestOtherId: string | null = null;
      let bestOtherSim = 0;
      for (const pr of profiles) {
        if (pr.id === speakerId) continue;
        const sim = cosineSimilarity(pt.envelope32, pr.env);
        if (sim > bestOtherSim) {
          bestOtherSim = sim;
          bestOtherId = pr.id;
        }
      }
      if (ownProf && bestOtherId) {
        const ownSim = cosineSimilarity(pt.envelope32, ownProf.env);
        // If frame's spectral shape sits midway between two speakers' templates, flag potential overlap
        if (bestOtherSim > 0.72 && ownSim > 0.65 && bestOtherSim / (ownSim + 1e-6) > 0.86) {
          secondarySpeakerId = bestOtherId;
          overlapRatio = Number(Math.min(1, bestOtherSim / (ownSim + 1e-6)).toFixed(2));
        }
      }
    }

    return {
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
      speakerId,
      secondarySpeakerId,
      overlapRatio,
      erased: false,
    };
  });
}

/**
 * Runs ONNX Denoise (/api/media/denoise.onnx) + Silero VAD (/api/media/vad.onnx) when available,
 * then extracts 10ms 4096-pt FFT 3D points (falling back automatically to native DSP).
 */
export async function extractAudioPoints3DWithNeural(
  buffer: AudioBuffer,
  speakers: SpeakerCharacter[],
): Promise<AudioPoint3D[]> {
  const sr = buffer.sampleRate;
  const len = buffer.length;
  const chL = buffer.getChannelData(0);
  const chR = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : chL;
  const mono = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    mono[i] = 0.5 * (chL[i] + chR[i]);
  }

  const denoiseRes = await runNeuralDenoise(mono, sr);
  const analysisMono = denoiseRes.usedNeural ? denoiseRes.cleaned : mono;
  const vadRes = await runNeuralVad(analysisMono, sr);

  return extractAudioPoints3D(buffer, speakers, {
    denoisedMono: denoiseRes.usedNeural ? denoiseRes.cleaned : undefined,
    vadProbabilities10ms: vadRes?.usedNeural ? vadRes.probabilities10ms : undefined,
  });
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
    if (!pt || pt.erased || (pt.overlapRatio && pt.overlapRatio > 0.92)) continue;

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
  if (db <= -60) return 0; // Silencio total
  return Math.pow(10, db / 20);
}

/**
 * Applies real STFT Wiener spectral separation (2048 samples, Hann, 75% overlap)
 * + turn gain masking (-12 to -60 dB / silence) with 25ms attack crossfade and
 * configurable release (10-200 ms).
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

  const mono = new Float32Array(len);
  const ch0 = channelsIn[0];
  const ch1 = numChannels > 1 ? channelsIn[1] : ch0;
  for (let i = 0; i < len; i++) {
    mono[i] = 0.5 * (ch0[i] + ch1[i]);
  }

  const profiles = buildSpeakerSpectralProfiles(mono, sr, speakers, points);
  const activeProfiles = profiles.filter((p) =>
    anySolo ? p.speaker.solo && !p.speaker.muted : !p.speaker.muted,
  );
  const mutedProfiles = profiles.filter((p) =>
    anySolo ? !p.speaker.solo || p.speaker.muted : p.speaker.muted,
  );

  // If all speakers are muted (nothing active), silence cleanly
  if (activeProfiles.length === 0) {
    return channelsIn.map(() => new Float32Array(len));
  }

  // Primary isolated speaker parameters (for selectivity, attenuation floor, release)
  const primaryActive = activeProfiles[0].speaker;
  const selectivity = primaryActive.vocalSelectivity ?? 55; // 0..100
  const wienerExp = 1.0 + (Math.max(0, Math.min(100, selectivity)) / 100) * 3.0; // 1.0 .. 4.0
  const otherAttenDb = primaryActive.otherTurnAttenuationDb ?? -48; // -12 .. -60
  const otherGain = dbToLinearAttenuation(otherAttenDb);
  const releaseMs = Math.max(10, Math.min(200, primaryActive.releaseMs ?? 50));

  // Build 10ms point lookup grid for diarization/manual Lasso/Eraser guidance
  const ptBinSec = 0.01;
  const ptGridLen = Math.ceil(sourceBuffer.duration / ptBinSec) + 2;
  const pointByBin = new Array<AudioPoint3D | null>(ptGridLen).fill(null);
  for (const pt of points) {
    const b = Math.min(ptGridLen - 1, Math.max(0, Math.round(pt.time / ptBinSec)));
    pointByBin[b] = pt;
  }

  const half = STFT_FFT_SIZE >> 1;
  const binHz = sr / STFT_FFT_SIZE;
  const win = getHannWindow(STFT_WIN_SIZE);

  const numFrames = Math.max(1, Math.ceil((len - STFT_WIN_SIZE) / STFT_HOP) + 1);
  const turnTargetPerFrame = new Float32Array(numFrames).fill(otherGain);
  const isOverlapFrame = new Uint8Array(numFrames);
  const frameMasks: Float32Array[] = new Array(numFrames);

  const re = new Float32Array(STFT_FFT_SIZE);
  const im = new Float32Array(STFT_FFT_SIZE);
  const magSq = new Float32Array(half + 1);
  const keepEnergy = new Float32Array(half + 1);
  const muteEnergy = new Float32Array(half + 1);
  const prevMask = new Float32Array(half + 1).fill(1);
  const combKeep = new Float32Array(half + 1);
  const combMute = new Float32Array(half + 1);

  const activeSet = new Set(activeProfiles.map((p) => p.speaker.id));

  for (let f = 0; f < numFrames; f++) {
    const pos = Math.min(Math.max(0, len - STFT_WIN_SIZE), f * STFT_HOP);
    const centerTime = (pos + STFT_WIN_SIZE * 0.5) / sr;
    const tBin = Math.min(ptGridLen - 1, Math.max(0, Math.round(centerTime / ptBinSec)));

    // Inspect local +/- 20ms points for erasure & speaker assignment
    let pt: AudioPoint3D | null = pointByBin[tBin];
    if (!pt) {
      for (let off = 1; off <= 2; off++) {
        if (tBin - off >= 0 && pointByBin[tBin - off]) {
          pt = pointByBin[tBin - off];
          break;
        }
        if (tBin + off < ptGridLen && pointByBin[tBin + off]) {
          pt = pointByBin[tBin + off];
          break;
        }
      }
    }

    if (pt?.erased) {
      turnTargetPerFrame[f] = Math.min(otherGain, 0.004);
      const m = new Float32Array(half + 1).fill(Math.min(otherGain, 0.004));
      frameMasks[f] = m;
      continue;
    }

    // Forward STFT on 2048-sample Hann window zero-padded to 4096-pt FFT
    let frameRmsSq = 0;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < STFT_WIN_SIZE; i++) {
      const s = mono[pos + i];
      frameRmsSq += s * s;
      re[i] = s * win[i];
    }
    const frameRms = Math.sqrt(frameRmsSq / STFT_WIN_SIZE);
    fft(re, im);

    for (let b = 0; b <= half; b++) {
      magSq[b] = re[b] * re[b] + im[b] * im[b];
    }

    // Score active & muted speakers in this STFT frame using harmonic comb (with competing F0 collision avoidance)
    const activeBaseF0s = activeProfiles.filter((p) => p.hasTrainingData).map((p) => p.f0);
    const mutedBaseF0s = mutedProfiles.filter((p) => p.hasTrainingData).map((p) => p.f0);

    let bestKeepComb = 0;
    let bestKeepF0 = activeProfiles[0].f0;
    let bestKeepProf = activeProfiles[0];
    for (const prof of activeProfiles) {
      if (!prof.hasTrainingData) continue;
      const comb = findBestHarmonicComb(magSq, sr, STFT_FFT_SIZE, prof.f0, mutedBaseF0s);
      // Octave-check against muted speakers: if a muted speaker has half this F0 with strong odd harmonics, discount false octave hit
      let octavePenalty = 1;
      for (const mp of mutedProfiles) {
        if (Math.abs(comb.bestF0 - mp.f0 * 2) < mp.f0 * 0.28) {
          const halfBin = Math.round(mp.f0 / binHz);
          const odd3Bin = Math.round((mp.f0 * 3) / binHz);
          const f0Bin = Math.round(comb.bestF0 / binHz);
          const subEnergy =
            (halfBin > 1 && halfBin < half ? magSq[halfBin] : 0) +
            (odd3Bin > 1 && odd3Bin < half ? magSq[odd3Bin] : 0);
          const mainEnergy = f0Bin > 1 && f0Bin < half ? magSq[f0Bin] : 1e-8;
          if (subEnergy > mainEnergy * 0.55) {
            octavePenalty = 0.04;
          }
        }
      }
      const adjusted = comb.harmonicEnergy * octavePenalty;
      if (adjusted > bestKeepComb) {
        bestKeepComb = adjusted;
        bestKeepF0 = comb.bestF0;
        bestKeepProf = prof;
      }
    }

    let bestMuteComb = 0;
    let bestMuteF0 = mutedProfiles[0]?.f0 || 160;
    let bestMuteProf = mutedProfiles[0] || null;
    for (const prof of mutedProfiles) {
      if (!prof.hasTrainingData) continue;
      const comb = findBestHarmonicComb(magSq, sr, STFT_FFT_SIZE, prof.f0, activeBaseF0s);
      let octavePenalty = 1;
      for (const ap of activeProfiles) {
        if (Math.abs(comb.bestF0 - ap.f0 * 2) < ap.f0 * 0.28) {
          const halfBin = Math.round(ap.f0 / binHz);
          const odd3Bin = Math.round((ap.f0 * 3) / binHz);
          const f0Bin = Math.round(comb.bestF0 / binHz);
          const subEnergy =
            (halfBin > 1 && halfBin < half ? magSq[halfBin] : 0) +
            (odd3Bin > 1 && odd3Bin < half ? magSq[odd3Bin] : 0);
          const mainEnergy = f0Bin > 1 && f0Bin < half ? magSq[f0Bin] : 1e-8;
          if (subEnergy > mainEnergy * 0.55) {
            octavePenalty = 0.04;
          }
        }
      }
      const adjusted = comb.harmonicEnergy * octavePenalty;
      if (adjusted > bestMuteComb) {
        bestMuteComb = adjusted;
        bestMuteF0 = comb.bestF0;
        bestMuteProf = prof;
      }
    }

    const totalComb = bestKeepComb + bestMuteComb + 1e-10;
    const keepShare = bestKeepComb / totalComb;
    const muteShare = bestMuteComb / totalComb;

    const assignedIsKeep = pt ? activeSet.has(pt.speakerId) : false;
    const assignedIsMute = pt ? !activeSet.has(pt.speakerId) : false;
    const pointFlaggedOverlap = Boolean(
      pt?.secondarySpeakerId &&
        ((activeSet.has(pt.speakerId) && !activeSet.has(pt.secondarySpeakerId)) ||
          (!activeSet.has(pt.speakerId) && activeSet.has(pt.secondarySpeakerId))),
    );

    // Detect if this frame is pure Keep, pure Mute, silence, or simultaneous Overlap
    const spectralOverlap =
      mutedProfiles.length > 0 &&
      frameRms > 0.012 &&
      keepShare > 0.2 &&
      muteShare > 0.2 &&
      Math.abs(bestKeepF0 - bestMuteF0) > 16;

    const isOverlap =
      mutedProfiles.length > 0 && (pointFlaggedOverlap || spectralOverlap);

    const frameMask = new Float32Array(half + 1);

    if (frameRms < 0.008 && !assignedIsKeep) {
      // Quiet room pause outside target speaker turns -> attenuate smoothly
      turnTargetPerFrame[f] = otherGain;
      frameMask.fill(1);
    } else if (isOverlap && bestMuteProf) {
      // Simultaneous dialogue overlap -> full STFT Wiener harmonic + formant mask
      isOverlapFrame[f] = 1;
      turnTargetPerFrame[f] = bestKeepProf.speaker.gain;

      const bwHz = Math.max(9, Math.min(14, bestKeepF0 * 0.075));
      const bwMuteHz = Math.max(9, Math.min(16, bestMuteF0 * 0.075));

      combKeep.fill(0.015);
      combMute.fill(0.015);

      for (let m = 1; m <= 16; m++) {
        const fK = bestKeepF0 * m;
        if (fK <= 4600) {
          const bMin = Math.max(1, Math.floor((fK - bwHz * 2.2) / binHz));
          const bMax = Math.min(half, Math.ceil((fK + bwHz * 2.2) / binHz));
          for (let b = bMin; b <= bMax; b++) {
            const df = (b * binHz - fK) / bwHz;
            combKeep[b] = Math.max(combKeep[b], Math.exp(-0.5 * df * df));
          }
        }
        const fM = bestMuteF0 * m;
        if (fM <= 4600) {
          const bMin = Math.max(1, Math.floor((fM - bwMuteHz * 2.2) / binHz));
          const bMax = Math.min(half, Math.ceil((fM + bwMuteHz * 2.2) / binHz));
          for (let b = bMin; b <= bMax; b++) {
            const df = (b * binHz - fM) / bwMuteHz;
            combMute[b] = Math.max(combMute[b], Math.exp(-0.5 * df * df));
          }
        }
      }

      const wKeep = Math.max(0.25, keepShare);
      const wMute = Math.max(0.25, muteShare);

      for (let b = 0; b <= half; b++) {
        const freq = b * binHz;
        const harmonicBlend = freq <= 4200 ? 0.94 : 0.3;
        const eA =
          wKeep *
          bestKeepProf.spectralEnv[b] *
          (harmonicBlend * combKeep[b] + (1 - harmonicBlend));
        const eB =
          wMute *
          bestMuteProf.spectralEnv[b] *
          (harmonicBlend * combMute[b] + (1 - harmonicBlend));
        keepEnergy[b] = eA;
        muteEnergy[b] = eB;
      }

      // Compute Wiener ratio M_A(t, f)^p
      const rawMask = new Float32Array(half + 1);
      for (let b = 0; b <= half; b++) {
        const ea2 = keepEnergy[b] * keepEnergy[b];
        const eb2 = muteEnergy[b] * muteEnergy[b];
        const wiener = ea2 / (ea2 + eb2 + 1e-12);
        rawMask[b] = Math.max(otherGain, Math.pow(wiener, wienerExp));
      }

      // Sharp bin resolution below 800 Hz (to separate close F0s), light smoothing above 800 Hz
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
    } else if (
      (assignedIsMute && keepShare < 0.62) ||
      (!assignedIsKeep && muteShare > 0.56)
    ) {
      // Non-target speaker turn -> silence/attenuate cleanly to otherTurnAttenuationDb (-48 dB default)
      turnTargetPerFrame[f] = otherGain;
      frameMask.fill(1);
    } else if (assignedIsKeep || keepShare >= 0.45) {
      // Pure target speaker turn -> crisp natural pass-through
      const spGain =
        pt && activeSet.has(pt.speakerId)
          ? (speakers.find((s) => s.id === pt.speakerId)?.gain ?? bestKeepProf.speaker.gain)
          : bestKeepProf.speaker.gain;
      turnTargetPerFrame[f] = spGain;
      frameMask.fill(1);
      prevMask.fill(1);
    } else {
      turnTargetPerFrame[f] = otherGain;
      frameMask.fill(1);
    }

    frameMasks[f] = frameMask;
  }

  // Smooth sample-level gain envelope with 12ms lookahead, 25ms attack crossfade, and configurable Release (10..200ms)
  const lookaheadSamples = Math.round(0.012 * sr);
  const attackSamples = Math.max(1, Math.round(0.025 * sr)); // 25ms crossfade
  const releaseSamples = Math.max(1, Math.round((releaseMs / 1000) * sr));
  const attackStep = 1 / attackSamples;
  const releaseCoeff = Math.exp(-5.5 / releaseSamples);

  const smoothTurnGain = new Float32Array(len);
  let env = turnTargetPerFrame[0] ?? otherGain;

  for (let i = 0; i < len; i++) {
    const lookIdx = Math.min(len - 1, i + lookaheadSamples);
    const frameIdx = Math.min(numFrames - 1, Math.floor(lookIdx / STFT_HOP));
    const target = turnTargetPerFrame[frameIdx];

    if (target > env) {
      // 25 ms smooth attack crossfade
      env = Math.min(target, env + attackStep * Math.max(0.25, target - otherGain));
    } else if (target < env) {
      // Smooth configurable release (10..200 ms)
      env = env * releaseCoeff + target * (1 - releaseCoeff);
      if (Math.abs(env - target) < 1e-5) env = target;
    }
    smoothTurnGain[i] = env;
  }

  // Reconstruct each audio channel via WOLA STFT + apply smoothTurnGain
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

      if (isOverlapFrame[f]) {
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
        // Pure non-overlap frame: exact WOLA pass-through (zero spectral distortion)
        for (let i = 0; i < STFT_WIN_SIZE; i++) {
          out[pos + i] += input[pos + i] * win[i] * win[i];
        }
      }
    }

    for (let i = 0; i < len; i++) {
      const n = normBuf[i];
      const normalized = n > 1e-6 ? out[i] / n : input[i];
      out[i] = normalized * smoothTurnGain[i];
    }

    outputs.push(out);
  }

  return outputs;
}

/**
 * Combines MossFormer2 neural separated speaker streams (/api/media/speech_sep.onnx)
 * with surgical turn gain masking (-48 to -60 dB), 25ms crossfade, eraser points,
 * and selectivity refinement.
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

  const ptBinSec = 0.01;
  const ptGridLen = Math.ceil(sourceBuffer.duration / ptBinSec) + 2;
  const pointByBin = new Array<AudioPoint3D | null>(ptGridLen).fill(null);
  for (const pt of points) {
    const b = Math.min(ptGridLen - 1, Math.max(0, Math.round(pt.time / ptBinSec)));
    pointByBin[b] = pt;
  }

  const primary = activeSpeakers[0];
  const otherAttenDb = primary.otherTurnAttenuationDb ?? -48;
  const otherGain = dbToLinearAttenuation(otherAttenDb);
  const releaseMs = Math.max(10, Math.min(200, primary.releaseMs ?? 50));
  const activeSet = new Set(activeSpeakers.map((s) => s.id));

  // Build smoothed turn mask over 10ms bins so non-target turns still drop cleanly to otherAttenDb
  const turnTarget = new Float32Array(ptGridLen).fill(1);
  for (let b = 0; b < ptGridLen; b++) {
    const pt = pointByBin[b];
    if (!pt) continue;
    if (pt.erased) {
      turnTarget[b] = Math.min(otherGain, 0.004);
      continue;
    }
    const ownActive = activeSet.has(pt.speakerId);
    const secActive = pt.secondarySpeakerId ? activeSet.has(pt.secondarySpeakerId) : false;
    if (!ownActive && !secActive) {
      turnTarget[b] = otherGain;
    } else {
      turnTarget[b] = 1;
    }
  }

  const lookaheadSamples = Math.round(0.012 * sr);
  const attackSamples = Math.max(1, Math.round(0.025 * sr));
  const releaseSamples = Math.max(1, Math.round((releaseMs / 1000) * sr));
  const attackStep = 1 / attackSamples;
  const releaseCoeff = Math.exp(-5.5 / releaseSamples);

  const smoothGate = new Float32Array(len);
  let env = turnTarget[0] ?? 1;
  for (let i = 0; i < len; i++) {
    const lookTime = Math.min(sourceBuffer.duration, (i + lookaheadSamples) / sr);
    const b = Math.min(ptGridLen - 1, Math.max(0, Math.round(lookTime / ptBinSec)));
    const target = turnTarget[b];
    if (target > env) {
      env = Math.min(target, env + attackStep * Math.max(0.25, target - otherGain));
    } else if (target < env) {
      env = env * releaseCoeff + target * (1 - releaseCoeff);
      if (Math.abs(env - target) < 1e-5) env = target;
    }
    smoothGate[i] = env;
  }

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

  // Apply gentle stereo pan preservation from original L/R channels
  const ch0In = sourceBuffer.getChannelData(0);
  const ch1In = numChannels > 1 ? sourceBuffer.getChannelData(1) : ch0In;
  const outputs: Float32Array[] = Array.from({length: numChannels}, () => new Float32Array(len));

  for (let i = 0; i < len; i++) {
    const gated = mixedNeural[i] * smoothGate[i];
    if (numChannels === 1) {
      outputs[0][i] = gated;
    } else {
      const lAbs = Math.abs(ch0In[i]);
      const rAbs = Math.abs(ch1In[i]);
      const sumAbs = lAbs + rAbs + 1e-6;
      const panBias = (rAbs - lAbs) / sumAbs; // -1..1
      const gainL = 1 - Math.max(0, panBias) * 0.25;
      const gainR = 1 - Math.max(0, -panBias) * 0.25;
      outputs[0][i] = gated * gainL;
      outputs[1][i] = gated * gainR;
    }
  }

  return outputs;
}

/**
 * Offline Web Audio DSP pipeline applying MossFormer2 neural separation (when R2/local
 * ONNX models are available) or STFT Wiener separation + turn gain masking,
 * followed by optional ONNX Denoise and the 5 rodaje artifact cleaners.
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

  const anySolo = speakers.some((s) => s.solo);
  const anyMuted = speakers.some((s) => s.muted);
  const anyGainChanged = speakers.some((s) => Math.abs(s.gain - 1) > 0.01);
  const anyErased = points.some((p) => p.erased);
  const needsSpeakerSeparation = anySolo || anyMuted || anyGainChanged || anyErased;

  const ch0 = sourceBuffer.getChannelData(0);
  const ch1 = sourceBuffer.numberOfChannels > 1 ? sourceBuffer.getChannelData(1) : ch0;
  const mono = new Float32Array(sourceBuffer.length);
  for (let i = 0; i < mono.length; i++) mono[i] = 0.5 * (ch0[i] + ch1[i]);

  // 1. Optional ONNX Neural Denoise (/api/media/denoise.onnx) before separation when dereverb/cleanup active
  let workingBuffer = sourceBuffer;
  if (cleanup.deReverb || cleanup.windPop || cleanup.electricalHum) {
    const denoiseRes = await runNeuralDenoise(mono, sr);
    if (denoiseRes.usedNeural) {
      const denoisedBuf = offline.createBuffer(
        sourceBuffer.numberOfChannels,
        sourceBuffer.length,
        sr,
      );
      for (let ch = 0; ch < sourceBuffer.numberOfChannels; ch++) {
        denoisedBuf.getChannelData(ch).set(denoiseRes.cleaned);
      }
      workingBuffer = denoisedBuf;
    }
  }

  // 2. Neural Speech Separation (MossFormer2 16kHz [1, 64000] Hann blocks) or STFT Wiener fallback
  let separatedChannels: Float32Array[] | null = null;
  if (needsSpeakerSeparation) {
    const workMono = new Float32Array(workingBuffer.length);
    const w0 = workingBuffer.getChannelData(0);
    const w1 = workingBuffer.numberOfChannels > 1 ? workingBuffer.getChannelData(1) : w0;
    for (let i = 0; i < workMono.length; i++) workMono[i] = 0.5 * (w0[i] + w1[i]);

    const neuralSep = await runNeuralSpeechSeparation(workMono, sr, speakers, points);
    if (neuralSep?.usedNeural && neuralSep.streamsBySpeakerId.size > 0) {
      const activeSpeakers = speakers.filter((s) => (anySolo ? s.solo && !s.muted : !s.muted));
      const allActiveCovered = activeSpeakers.every((s) => neuralSep.streamsBySpeakerId.has(s.id));
      if (allActiveCovered && activeSpeakers.length > 0) {
        separatedChannels = renderNeuralSeparatedChannels(
          workingBuffer,
          points,
          speakers,
          neuralSep.streamsBySpeakerId,
        );
      }
    }
  }

  if (!separatedChannels) {
    separatedChannels = applyStftWienerAndTurnMask(workingBuffer, points, speakers);
  }

  const preBuffer = offline.createBuffer(
    sourceBuffer.numberOfChannels,
    sourceBuffer.length,
    sr,
  );

  for (let ch = 0; ch < sourceBuffer.numberOfChannels; ch++) {
    const src = separatedChannels[ch];
    const dst = preBuffer.getChannelData(ch);
    let envFollower = 0;

    for (let i = 0; i < src.length; i++) {
      let sample = src[i];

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
 * Renders a single character completely isolated using the exact STFT Wiener + Turn Masking
 * pipeline and that speaker's selectivity, attenuation, and release precision settings.
 */
export async function renderIsolatedSpeakerBuffer(
  sourceBuffer: AudioBuffer,
  targetSpeakerId: string,
  environment: EnvironmentType,
  cleanup: CleanupSettings,
  points: AudioPoint3D[],
  speakers: SpeakerCharacter[],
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
  );
}
