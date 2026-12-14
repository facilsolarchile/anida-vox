// High-speed Radix-2 Cooley-Tukey FFT/IFFT, Hann windows, and YIN F0 / Harmonic Comb analysis

const hannCache = new Map<number, Float32Array>();
const bitRevCache = new Map<number, Uint32Array>();
const twiddleCache = new Map<number, {cos: Float32Array; sin: Float32Array}>();

export function getHannWindow(size: number): Float32Array {
  const existing = hannCache.get(size);
  if (existing) return existing;
  const win = new Float32Array(size);
  const denom = size > 1 ? size : 1;
  for (let i = 0; i < size; i++) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / denom));
  }
  hannCache.set(size, win);
  return win;
}

function getBitRev(n: number): Uint32Array {
  const existing = bitRevCache.get(n);
  if (existing) return existing;
  const bits = Math.round(Math.log2(n));
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    rev[i] = r;
  }
  bitRevCache.set(n, rev);
  return rev;
}

function getTwiddles(n: number): {cos: Float32Array; sin: Float32Array} {
  const existing = twiddleCache.get(n);
  if (existing) return existing;
  const half = n >> 1;
  const cos = new Float32Array(half);
  const sin = new Float32Array(half);
  for (let i = 0; i < half; i++) {
    const angle = (-2 * Math.PI * i) / n;
    cos[i] = Math.cos(angle);
    sin[i] = Math.sin(angle);
  }
  const res = {cos, sin};
  twiddleCache.set(n, res);
  return res;
}

/**
 * In-place Radix-2 Cooley-Tukey FFT. `n` must be a power of 2.
 */
export function fft(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  const rev = getBitRev(n);
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (i < j) {
      const tr = re[i];
      const ti = im[i];
      re[i] = re[j];
      im[i] = im[j];
      re[j] = tr;
      im[j] = ti;
    }
  }

  const {cos, sin} = getTwiddles(n);
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = n / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < half; k++) {
        const twIdx = k * step;
        const wr = cos[twIdx];
        const wi = sin[twIdx];
        const idx1 = start + k;
        const idx2 = idx1 + half;
        const xr = re[idx2] * wr - im[idx2] * wi;
        const xi = re[idx2] * wi + im[idx2] * wr;
        re[idx2] = re[idx1] - xr;
        im[idx2] = im[idx1] - xi;
        re[idx1] += xr;
        im[idx1] += xi;
      }
    }
  }
}

/**
 * In-place Inverse Radix-2 FFT normalized by 1/N.
 */
export function ifft(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 0; i < n; i++) im[i] = -im[i];
  fft(re, im);
  const invN = 1 / n;
  for (let i = 0; i < n; i++) {
    re[i] *= invN;
    im[i] = -im[i] * invN;
  }
}

/**
 * YIN fundamental frequency estimator with cumulative mean normalized difference.
 * Prevents octave-doubling/halving errors on male (80-165 Hz) & female (165-320 Hz) voices.
 */
export function estimatePitchYin(
  frame: Float32Array,
  sr: number,
  minHz = 70,
  maxHz = 360,
): {f0: number; confidence: number} {
  const step = sr > 32000 ? 2 : 1;
  const effSr = sr / step;
  const n = Math.floor(frame.length / step);
  const minTau = Math.max(2, Math.floor(effSr / maxHz));
  const maxTau = Math.min(Math.floor(n / 2) - 1, Math.floor(effSr / minHz));
  if (maxTau <= minTau) return {f0: 0, confidence: 0};

  let energy = 0;
  for (let i = 0; i < n; i++) {
    const s = frame[i * step];
    energy += s * s;
  }
  if (energy < 1e-6) return {f0: 0, confidence: 0};

  const diff = new Float32Array(maxTau + 1);
  const cmndf = new Float32Array(maxTau + 1);
  cmndf[0] = 1;

  let runningSum = 0;
  for (let tau = 1; tau <= maxTau; tau++) {
    let sum = 0;
    const limit = n - tau;
    if (step === 1) {
      for (let i = 0; i < limit; i++) {
        const d = frame[i] - frame[i + tau];
        sum += d * d;
      }
    } else {
      const tauOffset = tau * step;
      for (let i = 0, idx = 0; i < limit; i++, idx += step) {
        const d = frame[idx] - frame[idx + tauOffset];
        sum += d * d;
      }
    }
    diff[tau] = sum;
    runningSum += sum;
    cmndf[tau] = runningSum > 1e-12 ? (diff[tau] * tau) / runningSum : 1;
  }

  const threshold = 0.2;
  let chosenTau = -1;
  for (let tau = minTau; tau <= maxTau; tau++) {
    if (cmndf[tau] < threshold) {
      while (tau + 1 <= maxTau && cmndf[tau + 1] < cmndf[tau]) {
        tau++;
      }
      chosenTau = tau;
      break;
    }
  }

  if (chosenTau === -1) {
    let bestVal = 1;
    for (let tau = minTau; tau <= maxTau; tau++) {
      if (cmndf[tau] < bestVal) {
        bestVal = cmndf[tau];
        chosenTau = tau;
      }
    }
    if (bestVal > 0.42 || chosenTau <= 0) {
      return {f0: 0, confidence: 0};
    }
  }

  // Parabolic interpolation around chosenTau
  let refinedTau = chosenTau;
  if (chosenTau > minTau && chosenTau < maxTau) {
    const s0 = cmndf[chosenTau - 1];
    const s1 = cmndf[chosenTau];
    const s2 = cmndf[chosenTau + 1];
    const denom = 2 * (2 * s1 - s2 - s0);
    if (Math.abs(denom) > 1e-9) {
      refinedTau += (s2 - s0) / denom;
    }
  }

  const confidence = Math.max(0, Math.min(1, 1 - cmndf[chosenTau]));
  return {f0: effSr / refinedTau, confidence};
}

/**
 * Evaluates harmonic comb energy for a candidate F0 within a power spectrum magSq[0..fftSize/2].
 * Also scans +/- 18% around baseF0 to follow natural speech pitch inflection.
 */
export function findBestHarmonicComb(
  magSq: Float32Array,
  sr: number,
  fftSize: number,
  baseF0: number,
  avoidF0s: number[] = [],
): {bestF0: number; harmonicEnergy: number} {
  const half = fftSize >> 1;
  const binHz = sr / fftSize;
  const minF0 = Math.max(68, baseF0 * 0.84);
  const maxF0 = Math.min(380, baseF0 * 1.18);
  const stepHz = Math.max(1.2, binHz * 0.15);

  let bestF0 = baseF0;
  let bestScore = 0;

  // Linearly interpolate magSq at exact frequency
  const interpMagSq = (freq: number) => {
    const exactBin = freq / binHz;
    const b0 = Math.floor(exactBin);
    if (b0 <= 0 || b0 >= half) return 0;
    const frac = exactBin - b0;
    return magSq[b0] * (1 - frac) + magSq[b0 + 1] * frac;
  };

  for (let cand = minF0; cand <= maxF0; cand += stepHz) {
    let oddEnergy = 0;
    let evenEnergy = 0;
    let fundEnergy = 0;
    for (let m = 1; m <= 12; m++) {
      const freq = cand * m;
      if (freq > 3600) break;
      const localPeak = interpMagSq(freq);

      // Discount harmonic m during pitch search if it sits right on a competing speaker's F0 or harmonic
      let collisionFactor = 1;
      for (const other of avoidF0s) {
        const nearestK = Math.max(1, Math.round(freq / other));
        if (Math.abs(freq - other * nearestK) < 15) {
          collisionFactor = 0.15;
          break;
        }
      }

      const weight = (1 / Math.pow(m, 1.1)) * collisionFactor;
      if (m === 1) fundEnergy = localPeak * collisionFactor;
      if (m % 2 === 1) {
        oddEnergy += localPeak * weight;
      } else {
        evenEnergy += localPeak * weight;
      }
    }
    let score = oddEnergy + evenEnergy;
    // Reject subharmonic alias (e.g. F0/2 matching even harmonics of a higher voice)
    if (oddEnergy < 0.25 * evenEnergy) {
      score *= Math.pow(oddEnergy / (0.25 * evenEnergy + 1e-12), 2);
    }
    // Require fundamental F0 presence so accidental high-harmonic coincidences don't false-trigger
    const fundRatio = fundEnergy / (score + 1e-12);
    if (fundRatio < 0.08) {
      score *= Math.pow(fundRatio / 0.08, 2);
    }
    if (score > bestScore) {
      bestScore = score;
      bestF0 = cand;
    }
  }

  return {bestF0, harmonicEnergy: bestScore};
}
