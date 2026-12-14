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
  SkipBack,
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
}

const RULER_H = 24;
const ROW_H = 56;

function rmsToDbLabel(rms: number): {db: number; pct: number} {
  if (rms <= 1e-4) return {db: -60, pct: 0};
  const db = Math.max(-60, Math.min(0, 20 * Math.log10(rms)));
  const pct = Math.max(2, Math.min(100, ((db + 60) / 60) * 100));
  return {db: Math.round(db), pct};
}

function computePeakEnvelope(buf: AudioBuffer | null | undefined, maxBins = 1600): Float32Array {
  if (!buf) return new Float32Array(0);
  const ch = buf.getChannelData(0);
  const numBins = Math.min(maxBins, Math.max(160, Math.round(buf.duration * 50)));
  const peaks = new Float32Array(numBins);
  const step = Math.max(1, Math.floor(ch.length / numBins));
  for (let b = 0; b < numBins; b++) {
    let max = 0;
    const start = b * step;
    const end = Math.min(ch.length, start + step);
    const stride = Math.max(1, Math.floor(step / 16));
    for (let i = start; i < end; i += stride) {
      const a = Math.abs(ch[i]);
      if (a > max) max = a;
    }
    peaks[b] = max;
  }
  return peaks;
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
}) => {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [containerWidth, setContainerWidth] = useState(720);
  const [autoScroll, setAutoScroll] = useState(true);
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const isScrubbingRef = useRef(false);

  const maxZoom = useMemo(
    () => Math.max(40, Math.min(200, Math.ceil(Math.max(1, duration) * 5))),
    [duration],
  );

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      setContainerWidth(Math.max(320, el.clientWidth));
    });
    ro.observe(el);
    setContainerWidth(Math.max(320, el.clientWidth));
    return () => ro.disconnect();
  }, []);

  const totalWidth = Math.max(containerWidth, Math.round(containerWidth * zoom));
  const totalCanvasHeight = RULER_H + ROW_H * (1 + speakers.length);

  // Original / Master waveform envelope peaks
  const originalPeaks = useMemo(() => {
    const buf = abMode === 'original' ? originalBuffer : cleanedBuffer || originalBuffer;
    return computePeakEnvelope(buf);
  }, [abMode, cleanedBuffer, originalBuffer]);

  // Real separated AudioBuffer waveform peaks per character
  const speakerPeaksMap = useMemo(() => {
    const map = new Map<string, Float32Array>();
    if (!speakerBuffers) return map;
    for (const sp of speakers) {
      const buf = speakerBuffers.get(sp.id);
      if (buf) {
        map.set(sp.id, computePeakEnvelope(buf));
      }
    }
    return map;
  }, [speakerBuffers, speakers]);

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
    const el = scrollRef.current;
    const playheadX = (currentTime / duration) * totalWidth;
    const left = el.scrollLeft;
    const right = left + el.clientWidth;
    if (playheadX < left + 40 || playheadX > right - 40) {
      el.scrollLeft = Math.max(0, playheadX - el.clientWidth * 0.35);
    }
  }, [autoScroll, currentTime, duration, totalWidth, zoom]);

  // Paint high-DPI Multitrack Canvas (Ruler + Original + Real Separated Speaker Waveforms)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const renderW = totalWidth;
    const renderH = totalCanvasHeight;

    if (canvas.width !== renderW * dpr || canvas.height !== renderH * dpr) {
      canvas.width = renderW * dpr;
      canvas.height = renderH * dpr;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Base background
    ctx.fillStyle = '#0c0f12';
    ctx.fillRect(0, 0, renderW, renderH);

    // Top Ruler
    ctx.fillStyle = '#12171d';
    ctx.fillRect(0, 0, renderW, RULER_H);
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.beginPath();
    ctx.moveTo(0, RULER_H);
    ctx.lineTo(renderW, RULER_H);
    ctx.stroke();

    // Alternating lane backgrounds, horizontal dividers & subtle centerlines
    for (let r = 0; r < 1 + speakers.length; r++) {
      const y0 = RULER_H + r * ROW_H;
      if (r % 2 === 1) {
        ctx.fillStyle = 'rgba(255,255,255,0.018)';
        ctx.fillRect(0, y0, renderW, ROW_H);
      }
      // Subtle zero-line centerline so flat silent sections are unmistakably readable
      ctx.strokeStyle = 'rgba(255,255,255,0.07)';
      ctx.beginPath();
      ctx.moveTo(0, y0 + ROW_H * 0.5);
      ctx.lineTo(renderW, y0 + ROW_H * 0.5);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(255,255,255,0.06)';
      ctx.beginPath();
      ctx.moveTo(0, y0 + ROW_H);
      ctx.lineTo(renderW, y0 + ROW_H);
      ctx.stroke();
    }

    if (duration > 0) {
      const pxPerSec = renderW / duration;
      const numericFps = getNumericFps(fps);
      const pxPerFrame = pxPerSec / numericFps;

      // Frame ticks when zoomed in
      if (pxPerFrame >= 8) {
        const frameCount = Math.floor(duration * numericFps);
        ctx.strokeStyle = 'rgba(200, 166, 66, 0.12)';
        ctx.lineWidth = 1;
        for (let f = 0; f <= frameCount; f++) {
          const x = (f / numericFps / duration) * renderW;
          ctx.beginPath();
          ctx.moveTo(x, RULER_H);
          ctx.lineTo(x, renderH);
          ctx.stroke();
        }
      }

      // Adaptive time ruler labels
      const candidates = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30];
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

      for (let t = 0; t <= duration + 1e-6; t += stepSec) {
        const x = (t / duration) * renderW;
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
        if (x + 42 < renderW) ctx.fillText(label, x + 3, 11);
      }

      const drawRealWaveform = (
        peaks: Float32Array,
        midY: number,
        maxHalfH: number,
        color: string,
        alpha: number,
      ) => {
        if (peaks.length === 0) return;
        ctx.fillStyle = color;
        ctx.globalAlpha = alpha;
        const binW = renderW / peaks.length;
        for (let b = 0; b < peaks.length; b++) {
          const p = peaks[b];
          // Draw true flat 1px line when signal is at -60 dB silence floor (< 0.004)
          const amp = p < 0.004 ? 0.6 : Math.max(1.5, Math.min(maxHalfH, p * maxHalfH * 1.15));
          ctx.fillRect(b * binW, midY - amp, Math.max(1, binW - 0.35), amp * 2);
        }
        ctx.globalAlpha = 1;
      };

      // Row 0: Original / Master Waveform
      drawRealWaveform(
        originalPeaks,
        RULER_H + ROW_H * 0.5,
        ROW_H * 0.42,
        abMode === 'original' ? '#8b99ab' : '#c8a642',
        0.78,
      );

      // Rows 1..N: Real Separated Character Waveforms (flat line when silent!)
      const anySolo = speakers.some((s) => s.solo);
      speakers.forEach((sp, idx) => {
        const midY = RULER_H + (1 + idx) * ROW_H + ROW_H * 0.5;
        const muted = sp.muted || (anySolo && !sp.solo);
        const peaks = speakerPeaksMap.get(sp.id);

        if (peaks && peaks.length > 0) {
          drawRealWaveform(peaks, midY, ROW_H * 0.42, sp.color, muted ? 0.22 : 0.92);
        } else {
          // Fallback to 10ms speech points while isolated buffers render
          for (const pt of points) {
            if (pt.erased) continue;
            if (pt.speakerId !== sp.id && pt.secondarySpeakerId !== sp.id) continue;
            const x = (pt.time / duration) * renderW;
            const w = Math.max(1.6, (pt.duration / duration) * renderW - 0.4);
            const maxH = ROW_H - 14;
            const barH = Math.min(maxH, Math.max(4, pt.rms * maxH * 2.2));
            ctx.fillStyle = selectedPointIds.has(pt.id) ? '#ffffff' : sp.color;
            ctx.globalAlpha = muted ? 0.2 : 0.85;
            ctx.fillRect(x, midY - barH * 0.5, w, barH);
          }
          ctx.globalAlpha = 1;
        }
      });

      // Hover guide line
      if (hoverTime !== null) {
        const hx = (hoverTime / duration) * renderW;
        ctx.strokeStyle = 'rgba(255,255,255,0.32)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hx, RULER_H);
        ctx.lineTo(hx, renderH);
        ctx.stroke();
      }

      // Full-height Playhead Needle + Gold Cap
      const px = (currentTime / duration) * renderW;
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
    currentTime,
    duration,
    fps,
    hoverTime,
    originalPeaks,
    points,
    selectedPointIds,
    speakerPeaksMap,
    speakers,
    totalCanvasHeight,
    totalWidth,
  ]);

  const timeFromClientX = (clientX: number): number => {
    const canvas = canvasRef.current;
    if (!canvas || duration <= 0) return 0;
    const rect = canvas.getBoundingClientRect();
    const pct = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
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
    isScrubbingRef.current = true;
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    onSeek(t);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!duration) return;
    const t = timeFromClientX(e.clientX);
    setHoverTime(t);
    if (isScrubbingRef.current) onSeek(t);
  };

  const handlePointerUp = () => {
    isScrubbingRef.current = false;
  };

  const handleWheelZoom = (e: React.WheelEvent<HTMLDivElement>) => {
    if (Math.abs(e.deltaX) > Math.abs(e.deltaY) && !e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.2 : 0.84;
    setZoom((z) => Math.max(1, Math.min(maxZoom, Number((z * factor).toFixed(1)))));
  };

  const hasBuffer = Boolean(originalBuffer);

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
        </div>

        {/* Center/Right: A/B Comparator & Horizontal Zoom */}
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
              onClick={() => setZoom((z) => Math.max(1, Number((z / 1.5).toFixed(1))))}
              title="Alejar zoom"
              className="text-[#9aa6b4] hover:text-white cursor-pointer"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <input
              type="range"
              min={1}
              max={maxZoom}
              step={0.5}
              value={zoom}
              onChange={(e) => setZoom(Number(e.target.value))}
              aria-label="Zoom horizontal multipista"
              className="w-20 accent-[#c8a642] cursor-pointer"
            />
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(maxZoom, Number((z * 1.5).toFixed(1))))}
              title="Acercar zoom"
              className="text-[#9aa6b4] hover:text-white cursor-pointer"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono text-[11px] text-[#f5dfa0] w-9 text-right tabular-nums">
              {zoom.toFixed(0)}x
            </span>
            {zoom > 1 && (
              <button
                type="button"
                onClick={() => setZoom(1)}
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

        {/* Right Scrollable Synchronized Canvas Lanes */}
        <div
          ref={scrollRef}
          onWheel={handleWheelZoom}
          className="flex-1 overflow-x-auto bg-[#0c0f12]"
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
            style={{width: `${totalWidth}px`, height: `${totalCanvasHeight}px`}}
            className="block cursor-crosshair"
          />
        </div>
      </div>

      {/* Compact Timeline Footer Hint & Quick Add Track */}
      <div className="px-4 py-2 border-t border-white/[0.06] bg-[#11151a] flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#7c8795]">
        <span>
          S = Escuchar Solo · M = Silenciar · WAV = Descargar pista separada · Rueda = Zoom · Espacio = Play/Pausa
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
