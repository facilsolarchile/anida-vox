import {FpsOption} from '../types';

export function getNumericFps(fps: FpsOption): number {
  switch (fps) {
    case '23.976':
      return 24000 / 1001;
    case '29.97':
      return 30000 / 1001;
    case '59.94':
      return 60000 / 1001;
    default:
      return Number(fps) || 24;
  }
}

export function formatTimecode(seconds: number, fps: FpsOption): string {
  const safeSec = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const rate = getNumericFps(fps);
  const nominalRate = Math.round(rate);
  const totalFrames = Math.floor(safeSec * rate + 1e-6);

  const ff = totalFrames % nominalRate;
  const totalSeconds = Math.floor(totalFrames / nominalRate);
  const ss = totalSeconds % 60;
  const totalMinutes = Math.floor(totalSeconds / 60);
  const mm = totalMinutes % 60;
  const hh = Math.floor(totalMinutes / 60);

  const pad = (n: number) => String(n).padStart(2, '0');
  const sep = fps === '29.97' || fps === '59.94' ? ';' : ':';
  return `${pad(hh)}:${pad(mm)}:${pad(ss)}${sep}${pad(ff)}`;
}

export function stepByFrames(currentSeconds: number, deltaFrames: number, fps: FpsOption): number {
  const rate = getNumericFps(fps);
  return Math.max(0, currentSeconds + deltaFrames / rate);
}

export function formatDurationCompact(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, '0')}`;
}
