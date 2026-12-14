import React, {useEffect, useMemo, useRef, useState} from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  Maximize2,
  Pause,
  Play,
  Plus,
  Repeat,
  Scissors,
  SkipBack,
  VolumeX,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import {
  AudioPoint3D,
  EssentialSoundTarget,
  FpsOption,
  SpeakerCharacter,
} from '../types';
import {formatTimecode, getNumericFps, stepByFrames} from '../utils/timecode';

interface MultitrackTimelineProps {
  originalBuffer: AudioBuffer | null;
  cleanedBuffer: AudioBuffer | null;
  speakerBuffers?: Map<string, AudioBuffer>;
  points: AudioPoint3D[];
  speakers: SpeakerCharacter[];
  duration: number;
  currentTime: number;
  fps: FpsOption;
  isPlaying: boolean;
  loopEnabled: boolean;
  abMode: 'limpio' | 'original';
  essentialTarget: EssentialSoundTarget;
  selectedPointIds: Set<number>;
  exportingSpeakerId?: string | null;
  onSelectTarget: (t: EssentialSoundTarget) => void;
  onTogglePlay: () => void;
  onSeek: (timeSec: number) => void;
  onToggleLoop: () => void;
  onChangeAbMode: (mode: 'limpio' | 'original') => void;
  onToggleSolo: (id: string) => void;
  onToggleMute: (id: string) => void;
  onDownloadSpeakerWav?: (id: string) => void;
  onAddSpeaker: () => void;
  onSelectPoints: (ids: Set<number>) => void;
  onAttenuateTimeRange?: (
    startSec: number,
    endSec: number,
    mode: 'silence' | 'roomtone',
  ) => void;
}

const RULER_H = 24;
const ROW_H = 56;
const MAX_ZOOM = 200;

function rmsToDbLabel(rms: number): {db: number; pct: number} {
  if (rms <= 1e-4) return {db: -60, pct: 0};
  const db = Math.max(-60, Math.min(0, 20 * Math.log10(rms)));
  const pct = Math.max(2, Math.min(100, ((db + 60) / 60) * 100));
  return {db: Math.round(db), pct};
}

/**
 * Renders true sample-by-sample Peak (min/max envelope) + inner RMS energy
 * for the visible time window [viewStartSec, viewEndSec] inside a fixed-size
 * viewport canvas (prevents browser canvas memory blanking up to 200X zoom).
 */
function drawBufferViewportWaveform(
  ctx: CanvasRenderingContext2D,
  buf: AudioBuffer,
  viewStartSec: number,
  viewEndSec: number,
  viewW: number,
  midY: number,
  maxHalfH: number,
  color: string,
  alpha: number,
) {
  const sr = buf.sampleRate;
  const ch0 = buf.getChannelData(0);
  const ch1 = buf.numberOfChannels > 1 ? buf.getChannelData(1) : null;
  const totalSamples = ch0.length;
  const viewDur = Math.max(1e-6, viewEndSec - viewStartSec);
  const cols = Math.max(1, Math.floor(viewW));

  ctx.fillStyle = color;

  for (let px = 0; px < cols; px++) {
    const t0 = viewStartSec + (px / viewW) * viewDur;
    const t1 = viewStartSec + ((px + 1) / viewW) * viewDur;
    const s0 = Math.max(0, Math.min(totalSamples - 1, Math.floor(t0 * sr)));
    const s1 = Math.max(s0 + 1, Math.min(totalSamples, Math.ceil(t1 * sr)));
    const span = s1 - s0;
    const stride = span > 48 ? Math.floor(span / 24) : 1;

    let minVal = 0;
    let maxVal = 0;
    let sqSum = 0;
    let count = 0;

    for (let i = s0; i < s1; i += stride) {
      const sample = ch1 ? 0.5 * (ch0[i] + ch1[i]) : ch0[i];
      if (sample < minVal) minVal = sample;
      if (sample > maxVal) maxVal = sample;
      sqSum += sample * sample;
      count++;
    }

    const peakAbs = Math.max(Math.abs(minVal), Math.abs(maxVal));
    if (peakAbs < 0.0008) {
      // Digital silence (-62 dB or lower): crisp flat 1px floor line
      ctx.globalAlpha = alpha * 0.45;
      ctx.fillRect(px, midY - 0.5, 1, 1);
      continue;
    }

    const rms = Math.sqrt(sqSum / Math.max(1, count));
    const topPeak = Math.min(maxHalfH, Math.max(1.2, maxVal * maxHalfH * 1.08));
    const botPeak = Math.min(maxHalfH, Math.max(1.2, -minVal * maxHalfH * 1.08));
    const peakHeight = Math.max(2, topPeak + botPeak);

    // Outer asymmetric Peak silhouette (reveals transients, thumps & sibilance)
    ctx.globalAlpha = alpha * 0.44;
    ctx.fillRect(px, midY - topPeak, 1, peakHeight);

    // Inner dense RMS core
    const rmsH = Math.min(maxHalfH, Math.max(1, rms * maxHalfH * 1.18));
    ctx.globalAlpha = Math.min(1, alpha * 0.96);
    ctx.fillRect(px, midY - rmsH, 1, rmsH * 2);
  }
  ctx.globalAlpha = 1;
}

export const MultitrackTimeline: React.FC<MultitrackTimelineProps> = ({
  originalBuffer,
  cleanedBuffer,
  speakerBuffers,
  points,
  speakers,
  duration,
  currentTime,
  fps,
  isPlaying,
  loopEnabled,
  abMode,
  essentialTarget,
  selectedPointIds,
  exportingSpeakerId,
  onSelectTarget,
  onTogglePlay,
  onSeek,
  onToggleLoop,
  onChangeAbMode,
  onToggleSolo,
  onToggleMute,
  onDownloadSpeakerWav,
  onAddSpeaker,
  onSelectPoints,
  onAttenuateTimeRange,
}) => {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [containerWidth, setContainerWidth] = useState(720);
  const [scrollLeft, setScrollLeft] = useState(0);
  const [autoScroll, setAutoScroll] = useState(true);
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const [selRange, setSelRange] = useState<{startSec: number; endSec: number} | null>(null);

  const dragStateRef = useRef<{
    mode: 'none' | 'ruler' | 'range-pending' | 'range';
    startClientX: number;
    startTime: number;
  }>({mode: 'none', startClientX: 0, startTime: 0});

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      setContainerWidth(Math.max(320, el.clientWidth));
      setScrollLeft(el.scrollLeft);
    });
    ro.observe(el);
    setContainerWidth(Math.max(320, el.clientWidth));
    return () => ro.disconnect();
  }, []);

  // Esc clears active waveform range selection
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setSelRange(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  // Reset range selection if a new audio buffer is loaded
  useEffect(() => {
    setSelRange(null);
  }, [originalBuffer]);

  const totalWidth = Math.max(containerWidth, Math.round(containerWidth * zoom));
  const totalCanvasHeight = RULER_H + ROW_H * (1 + speakers.length);

  // Clamp scrollLeft cleanly if zoom decreases
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const maxScroll = Math.max(0, totalWidth - containerWidth);
    if (el.scrollLeft > maxScroll) {
      el.scrollLeft = maxScroll;
      setScrollLeft(maxScroll);
    }
  }, [containerWidth, totalWidth]);

  // Live dB meters per track around currentTime reading directly from separated AudioBuffers
  const liveMeters = useMemo(() => {
    const sampleRmsAtTime = (buf: AudioBuffer | null | undefined, t: number): number => {
      if (!buf || duration <= 0) return 0;
      const idx = Math.min(buf.length - 1, Math.max(0, Math.floor(t * buf.sampleRate)));
      const data = buf.getChannelData(0);
      let sq = 0;
      const win = Math.min(512, buf.length - idx);
      for (let i = 0; i < win; i++) sq += data[idx + i] * data[idx + i];
      return Math.sqrt(sq / Math.max(1, win));
    };

    const masterBuf = abMode === 'original' ? originalBuffer : cleanedBuffer || originalBuffer;
    const masterRms = sampleRmsAtTime(masterBuf, currentTime);

    const anySolo = speakers.some((s) => s.solo);
    const bySpeaker = new Map<string, {db: number; pct: number}>();
    const nearPts = points.filter((p) => !p.erased && Math.abs(p.time - currentTime) <= 0.06);

    for (const sp of speakers) {
      const silenced = sp.muted || (anySolo && !sp.solo);
      if (silenced) {
        bySpeaker.set(sp.id, {db: -60, pct: 0});
        continue;
      }
      const spBuf = speakerBuffers?.get(sp.id);
      if (spBuf) {
        bySpeaker.set(sp.id, rmsToDbLabel(sampleRmsAtTime(spBuf, currentTime)));
      } else {
        const spPts = nearPts.filter(
          (p) => p.speakerId === sp.id || p.secondarySpeakerId === sp.id,
        );
        const r =
          spPts.length > 0
            ? Math.max(...spPts.map((p) => p.rms * (p.speakerId === sp.id ? 1 : 0.75))) * sp.gain
            : 0;
        bySpeaker.set(sp.id, rmsToDbLabel(r));
      }
    }

    return {
      master: rmsToDbLabel(masterRms),
      bySpeaker,
    };
  }, [
    abMode,
    cleanedBuffer,
    currentTime,
    duration,
    originalBuffer,
    points,
    speakerBuffers,
    speakers,
  ]);

  // Auto-keep playhead visible when zoomed in
  useEffect(() => {
    if (!autoScroll || !scrollRef.current || duration <= 0 || zoom <= 1.05) return;
    if (dragStateRef.current.mode !== 'none') return;
    const el = scrollRef.current;
    const playheadX = (currentTime / duration) * totalWidth;
    const left = el.scrollLeft;
    const right = left + el.clientWidth;
    if (playheadX < left + 40 || playheadX > right - 40) {
      const nextLeft = Math.max(
        0,
        Math.min(totalWidth - el.clientWidth, playheadX - el.clientWidth * 0.35),
      );
      el.scrollLeft = nextLeft;
      setScrollLeft(nextLeft);
    }
  }, [autoScroll, currentTime, duration, totalWidth, zoom]);

  // Sticky Virtual Viewport Paint (High-Res PCM Peaks + RMS up to 200X without canvas memory overflow)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const viewW = Math.max(1, containerWidth);
    const renderH = totalCanvasHeight;

    const pixelW = Math.round(viewW * dpr);
    const pixelH = Math.round(renderH * dpr);
    if (canvas.width !== pixelW || canvas.height !== pixelH) {
      canvas.width = pixelW;
      canvas.height = pixelH;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Base background
    ctx.fillStyle = '#0c0f12';
    ctx.fillRect(0, 0, viewW, renderH);

    // Top Ruler
    ctx.fillStyle = '#12171d';
    ctx.fillRect(0, 0, viewW, RULER_H);
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.beginPath();
    ctx.moveTo(0, RULER_H);
    ctx.lineTo(viewW, RULER_H);
    ctx.stroke();

    // Alternating lane backgrounds, horizontal dividers & subtle centerlines
    for (let r = 0; r < 1 + speakers.length; r++) {
      const y0 = RULER_H + r * ROW_H;
      if (r % 2 === 1) {
        ctx.fillStyle = 'rgba(255,255,255,0.018)';
        ctx.fillRect(0, y0, viewW, ROW_H);
      }
      ctx.strokeStyle = 'rgba(255,255,255,0.07)';
      ctx.beginPath();
      ctx.moveTo(0, y0 + ROW_H * 0.5);
      ctx.lineTo(viewW, y0 + ROW_H * 0.5);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(255,255,255,0.06)';
      ctx.beginPath();
      ctx.moveTo(0, y0 + ROW_H);
      ctx.lineTo(viewW, y0 + ROW_H);
      ctx.stroke();
    }

    if (duration > 0) {
      const maxScroll = Math.max(0, totalWidth - viewW);
      const effScroll = Math.max(0, Math.min(maxScroll, scrollLeft));
      const viewStartSec = (effScroll / totalWidth) * duration;
      const viewEndSec = ((effScroll + viewW) / totalWidth) * duration;
      const viewDur = Math.max(1e-6, viewEndSec - viewStartSec);
      const timeToViewX = (t: number) => ((t - viewStartSec) / viewDur) * viewW;

      const pxPerSec = totalWidth / duration;
      const numericFps = getNumericFps(fps);
      const pxPerFrame = pxPerSec / numericFps;

      // Visible Frame ticks when zoomed in
      if (pxPerFrame >= 8) {
        const fStart = Math.max(0, Math.floor(viewStartSec * numericFps));
        const fEnd = Math.min(
          Math.ceil(duration * numericFps),
          Math.ceil(viewEndSec * numericFps),
        );
        ctx.strokeStyle = 'rgba(200, 166, 66, 0.12)';
        ctx.lineWidth = 1;
        for (let f = fStart; f <= fEnd; f++) {
          const x = timeToViewX(f / numericFps);
          ctx.beginPath();
          ctx.moveTo(x, RULER_H);
          ctx.lineTo(x, renderH);
          ctx.stroke();
        }
      }

      // Adaptive time ruler labels over visible window
      const candidates = [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30];
      let stepSec = 10;
      for (const c of candidates) {
        if (c * pxPerSec >= 68) {
          stepSec = c;
          break;
        }
      }
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.fillStyle = '#8f9baa';
      ctx.textBaseline = 'middle';

      const firstTick = Math.max(0, Math.floor(viewStartSec / stepSec) * stepSec);
      for (let t = firstTick; t <= Math.min(duration + 1e-6, viewEndSec + stepSec); t += stepSec) {
        const x = timeToViewX(t);
        if (x < -40 || x > viewW + 10) continue;
        ctx.strokeStyle = 'rgba(255,255,255,0.16)';
        ctx.beginPath();
        ctx.moveTo(x, 15);
        ctx.lineTo(x, RULER_H);
        ctx.stroke();
        const label =
          stepSec < 0.1
            ? `${(t * 1000).toFixed(0)}ms`
            : stepSec < 1
              ? `${t.toFixed(2)}s`
              : `${t.toFixed(1)}s`;
        if (x + 42 < viewW) ctx.fillText(label, x + 3, 11);
      }

      // Row 0: High-Res Real PCM Peak + RMS Master / Original Waveform
      const masterBuf = abMode === 'original' ? originalBuffer : cleanedBuffer || originalBuffer;
      if (masterBuf) {
        drawBufferViewportWaveform(
          ctx,
          masterBuf,
          viewStartSec,
          viewEndSec,
          viewW,
          RULER_H + ROW_H * 0.5,
          ROW_H * 0.43,
          abMode === 'original' ? '#8b99ab' : '#c8a642',
          0.84,
        );
      }

      // Rows 1..N: Real Separated Character PCM Waveforms
      const anySolo = speakers.some((s) => s.solo);
      speakers.forEach((sp, idx) => {
        const midY = RULER_H + (1 + idx) * ROW_H + ROW_H * 0.5;
        const muted = sp.muted || (anySolo && !sp.solo);
        const spBuf = speakerBuffers?.get(sp.id);

        if (spBuf) {
          drawBufferViewportWaveform(
            ctx,
            spBuf,
            viewStartSec,
            viewEndSec,
            viewW,
            midY,
            ROW_H * 0.43,
            sp.color,
            muted ? 0.22 : 0.94,
          );
        } else {
          // Fallback to speech points while isolated buffers render
          for (const pt of points) {
            if (pt.erased) continue;
            if (pt.time + pt.duration < viewStartSec || pt.time > viewEndSec) continue;
            if (pt.speakerId !== sp.id && pt.secondarySpeakerId !== sp.id) continue;
            const x = timeToViewX(pt.time);
            const w = Math.max(1.6, (pt.duration / viewDur) * viewW - 0.4);
            const maxH = ROW_H - 14;
            const barH = Math.min(maxH, Math.max(4, pt.rms * maxH * 2.2));
            ctx.fillStyle = selectedPointIds.has(pt.id) ? '#ffffff' : sp.color;
            ctx.globalAlpha = muted ? 0.2 : 0.85;
            ctx.fillRect(x, midY - barH * 0.5, w, barH);
          }
          ctx.globalAlpha = 1;
        }
      });

      // Active Manual Selection Range [t1, t2] for thump attenuation
      if (selRange && selRange.endSec - selRange.startSec >= 0.002) {
        const x1 = Math.max(0, Math.min(viewW, timeToViewX(selRange.startSec)));
        const x2 = Math.max(0, Math.min(viewW, timeToViewX(selRange.endSec)));
        if (x2 > 0 && x1 < viewW) {
          const drawX1 = timeToViewX(selRange.startSec);
          const drawX2 = timeToViewX(selRange.endSec);
          const selW = Math.max(2, drawX2 - drawX1);
          ctx.fillStyle = 'rgba(200, 166, 66, 0.22)';
          ctx.fillRect(drawX1, RULER_H, selW, renderH - RULER_H);

          ctx.strokeStyle = '#f5dfa0';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(drawX1, RULER_H);
          ctx.lineTo(drawX1, renderH);
          ctx.moveTo(drawX2, RULER_H);
          ctx.lineTo(drawX2, renderH);
          ctx.stroke();

          const msLabel = `${Math.round((selRange.endSec - selRange.startSec) * 1000)} ms`;
          const badgeW = Math.max(46, msLabel.length * 6.5 + 10);
          const badgeX = Math.min(viewW - badgeW - 4, Math.max(4, drawX1));
          ctx.fillStyle = '#c8a642';
          ctx.fillRect(badgeX, RULER_H + 3, badgeW, 16);
          ctx.fillStyle = '#0c0f12';
          ctx.font = 'bold 10px "JetBrains Mono", monospace';
          ctx.fillText(msLabel, badgeX + 5, RULER_H + 11);
        }
      }

      // Hover guide line
      if (hoverTime !== null && hoverTime >= viewStartSec && hoverTime <= viewEndSec) {
        const hx = timeToViewX(hoverTime);
        ctx.strokeStyle = 'rgba(255,255,255,0.32)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hx, RULER_H);
        ctx.lineTo(hx, renderH);
        ctx.stroke();
      }

      // Full-height Playhead Needle + Gold Cap (when visible in viewport)
      if (currentTime >= viewStartSec - 0.05 && currentTime <= viewEndSec + 0.05) {
        const px = timeToViewX(currentTime);
        ctx.fillStyle = '#f5dfa0';
        ctx.beginPath();
        ctx.moveTo(px - 5, 0);
        ctx.lineTo(px + 5, 0);
        ctx.lineTo(px, 8);
        ctx.closePath();
        ctx.fill();

        ctx.strokeStyle = '#f5dfa0';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, renderH);
        ctx.stroke();
      }
    } else {
      ctx.fillStyle = '#6c7887';
      ctx.font = '12px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(
        'Sube un video o audio en el Paso 1 para ver las pistas separadas y su forma de onda real.',
        14,
        RULER_H + 30,
      );
    }

    ctx.restore();
  }, [
    abMode,
    cleanedBuffer,
    containerWidth,
    currentTime,
    duration,
    fps,
    hoverTime,
    originalBuffer,
    points,
    scrollLeft,
    selRange,
    selectedPointIds,
    speakerBuffers,
    speakers,
    totalCanvasHeight,
    totalWidth,
  ]);

  const timeFromClientX = (clientX: number): number => {
    const el = scrollRef.current;
    if (!el || duration <= 0) return 0;
    const rect = el.getBoundingClientRect();
    const localX = clientX - rect.left + el.scrollLeft;
    const pct = Math.max(0, Math.min(1, localX / totalWidth));
    return pct * duration;
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!duration) return;
    const t = timeFromClientX(e.clientX);

    if (e.shiftKey) {
      const tol = Math.max(0.015, duration / (totalWidth * 0.25));
      const next = new Set(selectedPointIds);
      for (const pt of points) {
        if (!pt.erased && Math.abs(pt.time - t) <= tol) {
          if (next.has(pt.id)) next.delete(pt.id);
          else next.add(pt.id);
        }
      }
      onSelectPoints(next);
      return;
    }

    const rect = e.currentTarget.getBoundingClientRect();
    const localY = e.clientY - rect.top;
    (e.currentTarget as Element).setPointerCapture(e.pointerId);

    if (localY <= RULER_H) {
      dragStateRef.current = {mode: 'ruler', startClientX: e.clientX, startTime: t};
      onSeek(t);
    } else {
      dragStateRef.current = {mode: 'range-pending', startClientX: e.clientX, startTime: t};
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!duration) return;
    const t = timeFromClientX(e.clientX);
    setHoverTime(t);

    const st = dragStateRef.current;
    if (st.mode === 'ruler') {
      onSeek(t);
    } else if (st.mode === 'range-pending' || st.mode === 'range') {
      if (st.mode === 'range-pending' && Math.abs(e.clientX - st.startClientX) > 4) {
        st.mode = 'range';
      }
      if (st.mode === 'range') {
        setSelRange({
          startSec: Math.min(st.startTime, t),
          endSec: Math.max(st.startTime, t),
        });
      }
    }
  };

  const handlePointerUp = () => {
    const st = dragStateRef.current;
    if (st.mode === 'range-pending') {
      setSelRange(null);
      onSeek(st.startTime);
    } else if (st.mode === 'range') {
      setSelRange((curr) => {
        if (!curr || curr.endSec - curr.startSec < 0.005) {
          onSeek(st.startTime);
          return null;
        }
        onSeek(curr.startSec);
        return curr;
      });
    }
    dragStateRef.current = {mode: 'none', startClientX: 0, startTime: 0};
  };

  const applyZoomAnchored = (nextZoomRaw: number, anchorClientX?: number) => {
    const nextZoom = Math.max(1, Math.min(MAX_ZOOM, Number(nextZoomRaw.toFixed(1))));
    const el = scrollRef.current;
    if (el && duration > 0) {
      const rect = el.getBoundingClientRect();
      const offsetInView =
        anchorClientX !== undefined
          ? Math.max(0, Math.min(el.clientWidth, anchorClientX - rect.left))
          : Math.max(
              0,
              Math.min(el.clientWidth, (currentTime / duration) * totalWidth - el.scrollLeft),
            );
      const anchorTime = ((el.scrollLeft + offsetInView) / totalWidth) * duration;
      const nextTotalW = Math.max(containerWidth, Math.round(containerWidth * nextZoom));
      const nextScroll = Math.max(
        0,
        Math.min(nextTotalW - el.clientWidth, (anchorTime / duration) * nextTotalW - offsetInView),
      );
      setZoom(nextZoom);
      requestAnimationFrame(() => {
        if (scrollRef.current) {
          scrollRef.current.scrollLeft = nextScroll;
          setScrollLeft(nextScroll);
        }
      });
      return;
    }
    setZoom(nextZoom);
  };

  const handleWheelZoom = (e: React.WheelEvent<HTMLDivElement>) => {
    if (Math.abs(e.deltaX) > Math.abs(e.deltaY) && !e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.25 : 0.8;
    applyZoomAnchored(zoom * factor, e.clientX);
  };

  const hasBuffer = Boolean(originalBuffer);
  const hasActiveRange = Boolean(selRange && selRange.endSec - selRange.startSec >= 0.005);

  return (
    <section className="rounded-xl bg-[#151a20] border border-white/[0.08] overflow-hidden flex flex-col">
      {/* Pro Transport Bar */}
      <div className="px-4 py-2.5 border-b border-white/[0.08] bg-[#11151a] flex flex-wrap items-center justify-between gap-3">
        {/* Left: Primary Transport Controls */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            disabled={!hasBuffer}
            onClick={() => onSeek(0)}
            title="Inicio (00:00:00:00)"
            className="px-2.5 py-2 rounded-lg bg-[#0c0f12] border border-white/10 text-[#cfd8e3] hover:text-white disabled:opacity-35 cursor-pointer"
          >
            <SkipBack className="w-4 h-4" />
          </button>

          <button
            type="button"
            disabled={!hasBuffer}
            onClick={() => onSeek(stepByFrames(currentTime, -1, fps))}
            title="Fotograma anterior (-1f)"
            className="px-2.5 py-2 rounded-lg bg-[#0c0f12] border border-white/10 text-xs font-mono text-[#cfd8e3] hover:text-white disabled:opacity-35 flex items-center gap-1 cursor-pointer"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
            <span>-1f</span>
          </button>

          <button
            type="button"
            disabled={!hasBuffer}
            onClick={onTogglePlay}
            title="Reproducir / Pausar (Barra Espaciadora)"
            className="px-4 py-2 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-bold flex items-center gap-1.5 disabled:opacity-35 cursor-pointer whitespace-nowrap shrink-0"
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            <span>{isPlaying ? 'Pausa' : 'Play'}</span>
          </button>

          <button
            type="button"
            disabled={!hasBuffer}
            onClick={() => onSeek(stepByFrames(currentTime, 1, fps))}
            title="Fotograma siguiente (+1f)"
            className="px-2.5 py-2 rounded-lg bg-[#0c0f12] border border-white/10 text-xs font-mono text-[#cfd8e3] hover:text-white disabled:opacity-35 flex items-center gap-1 cursor-pointer"
          >
            <span>+1f</span>
            <ChevronRight className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            disabled={!hasBuffer}
            onClick={onToggleLoop}
            title="Reproducción en bucle"
            className={`px-2.5 py-2 rounded-lg border text-xs font-medium flex items-center gap-1.5 disabled:opacity-35 cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
              loopEnabled
                ? 'bg-[#c8a642]/20 border-[#c8a642] text-[#f5dfa0]'
                : 'bg-[#0c0f12] border-white/10 text-[#9aa6b4] hover:text-white'
            }`}
          >
            <Repeat className="w-3.5 h-3.5" />
            <span>Bucle</span>
          </button>

          <div className="ml-2 font-mono text-sm font-semibold text-[#f5dfa0] bg-[#0c0f12] border border-white/10 rounded-lg px-3 py-1.5 tabular-nums tracking-wider">
            {formatTimecode(currentTime, fps)}
          </div>

          {hasActiveRange && selRange && onAttenuateTimeRange && (
            <div className="ml-2 flex items-center gap-1.5 px-2 py-1 rounded-lg bg-[#c8a642]/15 border border-[#c8a642]/50">
              <span className="font-mono text-[11px] text-[#f5dfa0] tabular-nums">
                {selRange.startSec.toFixed(2)}s–{selRange.endSec.toFixed(2)}s (
                {Math.round((selRange.endSec - selRange.startSec) * 1000)}ms)
              </span>
              <button
                type="button"
                onClick={() => {
                  onAttenuateTimeRange(selRange.startSec, selRange.endSec, 'silence');
                  setSelRange(null);
                }}
                title="Atenúa golpes o picos seleccionados a -48 dB con crossfade Hann de 15 ms"
                className="px-2.5 py-1 rounded bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-[11px] font-bold flex items-center gap-1 cursor-pointer whitespace-nowrap"
              >
                <VolumeX className="w-3.5 h-3.5" />
                <span>Silenciar / Atenuar Golpe</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  onAttenuateTimeRange(selRange.startSec, selRange.endSec, 'roomtone');
                  setSelRange(null);
                }}
                title="Reemplaza el golpe por Room Tone natural con crossfade Hann de 15 ms"
                className="px-2 py-1 rounded bg-[#0c0f12] hover:bg-[#1e252e] border border-white/15 text-[#cfd8e3] text-[11px] font-medium flex items-center gap-1 cursor-pointer whitespace-nowrap"
              >
                <Scissors className="w-3 h-3 text-[#c8a642]" />
                <span>Room Tone</span>
              </button>
              <button
                type="button"
                onClick={() => setSelRange(null)}
                title="Limpiar selección (Esc)"
                aria-label="Limpiar selección"
                className="p-0.5 text-[#a4b0be] hover:text-white cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
        </div>

        {/* Center/Right: A/B Comparator & Horizontal Zoom (1X-200X) */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 p-1 rounded-lg bg-[#0c0f12] border border-white/10">
            <button
              type="button"
              onClick={() => onChangeAbMode('original')}
              className={`px-2.5 py-1 rounded text-xs font-medium cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
                abMode === 'original'
                  ? 'bg-amber-500/25 text-amber-200 border border-amber-400/50'
                  : 'text-[#8f9baa] hover:text-white'
              }`}
            >
              A · Original
            </button>
            <button
              type="button"
              onClick={() => onChangeAbMode('limpio')}
              className={`px-2.5 py-1 rounded text-xs font-semibold cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
                abMode === 'limpio'
                  ? 'bg-[#c8a642] text-[#0c0f12]'
                  : 'text-[#8f9baa] hover:text-white'
              }`}
            >
              B · Separado
            </button>
          </div>

          <div className="flex items-center gap-1.5 bg-[#0c0f12] border border-white/10 rounded-lg px-2 py-1">
            <button
              type="button"
              onClick={() => applyZoomAnchored(zoom / 1.5)}
              title="Alejar zoom"
              className="text-[#9aa6b4] hover:text-white cursor-pointer"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <input
              type="range"
              min={1}
              max={MAX_ZOOM}
              step={1}
              value={zoom}
              onChange={(e) => applyZoomAnchored(Number(e.target.value))}
              aria-label="Zoom horizontal multipista"
              className="w-20 accent-[#c8a642] cursor-pointer"
            />
            <button
              type="button"
              onClick={() => applyZoomAnchored(zoom * 1.5)}
              title="Acercar zoom (hasta 200x)"
              className="text-[#9aa6b4] hover:text-white cursor-pointer"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono text-[11px] text-[#f5dfa0] w-10 text-right tabular-nums">
              {zoom.toFixed(0)}x
            </span>
            {zoom > 1 && (
              <button
                type="button"
                onClick={() => applyZoomAnchored(1)}
                title="Ajustar a pantalla"
                className="text-[#8f9baa] hover:text-white px-1 border-l border-white/10 cursor-pointer"
              >
                <Maximize2 className="w-3 h-3" />
              </button>
            )}
          </div>

          <button
            type="button"
            onClick={() => setAutoScroll((v) => !v)}
            className={`px-2.5 py-1.5 rounded-lg text-[11px] border cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
              autoScroll
                ? 'bg-[#c8a642]/15 border-[#c8a642]/45 text-[#f5dfa0]'
                : 'bg-[#0c0f12] border-white/10 text-[#8f9baa]'
            }`}
          >
            Seguir
          </button>
        </div>
      </div>

      {/* Multitrack Lanes Container */}
      <div className="flex bg-[#0c0f12]">
        {/* Left Track Headers Column */}
        <div className="w-[348px] shrink-0 border-r border-white/[0.08] bg-[#11151a] flex flex-col">
          {/* Ruler spacer */}
          <div className="h-[24px] px-3 border-b border-white/[0.08] flex items-center justify-between text-[10px] font-mono text-[#7c8795]">
            <span>PASO 2 · PISTAS ({1 + speakers.length})</span>
            <span>{fps} fps</span>
          </div>

          {/* Row 0: Original / Master Track Header */}
          <div
            onClick={() => onSelectTarget({kind: 'scene'})}
            className={`h-[56px] px-3 border-b border-white/[0.06] flex items-center justify-between gap-2 cursor-pointer transition-colors ${
              essentialTarget.kind === 'scene' ? 'bg-[#1a2028]' : 'hover:bg-white/[0.02]'
            }`}
          >
            <div className="min-w-0">
              <div className="text-xs font-semibold text-[#e8ecf1] truncate">Original</div>
              <div className="text-[10px] font-mono text-[#8f9baa] truncate">
                {abMode === 'original' ? 'Escuchando Original' : 'Mezcla Activa'}
              </div>
            </div>
            <div className="w-20 shrink-0">
              <div className="flex justify-between font-mono text-[9px] text-[#8f9baa] mb-0.5 tabular-nums">
                <span>dB</span>
                <span>{liveMeters.master.db}</span>
              </div>
              <div className="h-1.5 rounded-full bg-[#0c0f12] overflow-hidden">
                <div
                  className="h-full bg-[#c8a642] transition-all duration-75"
                  style={{width: `${liveMeters.master.pct}%`}}
                />
              </div>
            </div>
          </div>

          {/* Rows 1..N: Individual Separated Speaker Tracks with S / M / Descargar WAV */}
          {speakers.map((sp) => {
            const isSel =
              essentialTarget.kind === 'speaker' && essentialTarget.speakerId === sp.id;
            const meter = liveMeters.bySpeaker.get(sp.id) || {db: -60, pct: 0};
            return (
              <div
                key={sp.id}
                onClick={() => onSelectTarget({kind: 'speaker', speakerId: sp.id})}
                className={`h-[56px] px-2.5 border-b border-white/[0.06] flex items-center justify-between gap-2 cursor-pointer transition-colors ${
                  isSel ? 'bg-[#1d242d]' : 'hover:bg-white/[0.02]'
                }`}
              >
                <div className="flex items-center gap-2 min-w-0 flex-1">
                  <span
                    className="w-2 h-8 rounded-sm shrink-0"
                    style={{backgroundColor: sp.color}}
                  />
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-[#e8ecf1] truncate">
                      {sp.name}
                    </div>
                    <div className="text-[10px] font-mono text-[#7c8795] truncate tabular-nums">
                      {sp.binaural?.enabled
                        ? `HRTF ${sp.binaural.azimuthDeg}°`
                        : sp.voicePrint
                          ? `${sp.voicePrint.f0} Hz · ${meter.db} dB`
                          : `${meter.db} dB`}
                    </div>
                  </div>
                </div>

                <div
                  className="flex items-center gap-1.5 shrink-0"
                  onClick={(e) => e.stopPropagation()}
                >
                  <button
                    type="button"
                    onClick={() => onToggleSolo(sp.id)}
                    title={`Escuchar solo a ${sp.name}`}
                    className={`h-8 px-2.5 rounded-md text-xs font-mono font-bold cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
                      sp.solo
                        ? 'bg-[#c8a642] text-[#0c0f12]'
                        : 'bg-[#0c0f12] text-[#cfd8e3] hover:text-white border border-white/10'
                    }`}
                  >
                    S
                  </button>
                  <button
                    type="button"
                    onClick={() => onToggleMute(sp.id)}
                    title={`Silenciar a ${sp.name}`}
                    className={`h-8 px-2.5 rounded-md text-xs font-mono font-bold cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
                      sp.muted
                        ? 'bg-red-500 text-white'
                        : 'bg-[#0c0f12] text-[#cfd8e3] hover:text-white border border-white/10'
                    }`}
                  >
                    M
                  </button>
                  {onDownloadSpeakerWav && (
                    <button
                      type="button"
                      disabled={!hasBuffer || exportingSpeakerId === sp.id}
                      onClick={() => onDownloadSpeakerWav(sp.id)}
                      title={`Descargar pista aislada de ${sp.name} (.WAV)`}
                      className="h-8 px-2.5 rounded-md bg-[#0c0f12] hover:bg-[#1e252e] border border-[#c8a642]/45 text-[11px] font-semibold text-[#f5dfa0] flex items-center gap-1 disabled:opacity-35 cursor-pointer whitespace-nowrap shrink-0"
                    >
                      <Download className="w-3.5 h-3.5 text-[#c8a642]" />
                      <span>{exportingSpeakerId === sp.id ? '...' : 'WAV'}</span>
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* Right Scrollable Virtual Viewport Canvas (Supports 1X–200X zoom cleanly) */}
        <div
          ref={scrollRef}
          onScroll={(e) => setScrollLeft(e.currentTarget.scrollLeft)}
          onWheel={handleWheelZoom}
          className="flex-1 overflow-x-auto bg-[#0c0f12]"
        >
          <div
            style={{width: `${totalWidth}px`, height: `${totalCanvasHeight}px`}}
            className="relative"
          >
            <canvas
              ref={canvasRef}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerLeave={() => {
                setHoverTime(null);
                handlePointerUp();
              }}
              style={{width: `${containerWidth}px`, height: `${totalCanvasHeight}px`}}
              className="block sticky left-0 cursor-crosshair"
            />
          </div>
        </div>
      </div>

      {/* Compact Timeline Footer Hint & Quick Add Track */}
      <div className="px-4 py-2 border-t border-white/[0.06] bg-[#11151a] flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#7c8795]">
        <span>
          Arrastra sobre la onda para marcar un golpe y silenciarlo (15 ms crossfade) · Regla = Scrub · Rueda = Zoom (1x–200x)
        </span>
        <button
          type="button"
          onClick={onAddSpeaker}
          className="text-[#c8a642] hover:text-[#f5dfa0] font-medium flex items-center gap-1 cursor-pointer whitespace-nowrap shrink-0"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>Añadir Pista</span>
        </button>
      </div>
    </section>
  );
};
