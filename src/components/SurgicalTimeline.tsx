import React, {useEffect, useMemo, useRef, useState} from 'react';
import {Maximize2, Wand2, ZoomIn, ZoomOut} from 'lucide-react';
import {AudioPoint3D, FpsOption, SpeakerCharacter} from '../types';
import {getNumericFps} from '../utils/timecode';

interface SurgicalTimelineProps {
  points: AudioPoint3D[];
  speakers: SpeakerCharacter[];
  duration: number;
  currentTime: number;
  fps: FpsOption;
  selectedPointIds: Set<number>;
  onSeek: (timeSec: number) => void;
  onSelectPoints: (ids: Set<number>) => void;
}

export const SurgicalTimeline: React.FC<SurgicalTimelineProps> = ({
  points,
  speakers,
  duration,
  currentTime,
  fps,
  selectedPointIds,
  onSeek,
  onSelectPoints,
}) => {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [containerWidth, setContainerWidth] = useState(800);
  const [autoScroll, setAutoScroll] = useState(true);
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const isScrubbingRef = useRef(false);

  const maxZoom = useMemo(
    () => Math.max(40, Math.min(200, Math.ceil(Math.max(1, duration) * 5))),
    [duration],
  );

  const speakerColorMap = useMemo(
    () => new Map(speakers.map((s) => [s.id, s.color])),
    [speakers],
  );

  const overlapCount = useMemo(
    () => points.filter((p) => !p.erased && p.secondarySpeakerId).length,
    [points],
  );

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      setContainerWidth(Math.max(300, el.clientWidth));
    });
    ro.observe(el);
    setContainerWidth(Math.max(300, el.clientWidth));
    return () => ro.disconnect();
  }, []);

  const totalWidth = Math.max(containerWidth, Math.round(containerWidth * zoom));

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

  // Render high-DPI millisecond & frame-accurate timeline canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    const scroller = scrollRef.current;
    if (!canvas || !scroller) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const height = 104;
    const renderW = totalWidth;
    if (canvas.width !== renderW * dpr || canvas.height !== height * dpr) {
      canvas.width = renderW * dpr;
      canvas.height = height * dpr;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Background
    ctx.fillStyle = '#0c0f12';
    ctx.fillRect(0, 0, renderW, height);

    // Ruler strip
    ctx.fillStyle = '#12171d';
    ctx.fillRect(0, 0, renderW, 22);
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.beginPath();
    ctx.moveTo(0, 22);
    ctx.lineTo(renderW, 22);
    ctx.stroke();

    if (duration > 0) {
      const pxPerSec = renderW / duration;
      const numericFps = getNumericFps(fps);
      const pxPerFrame = pxPerSec / numericFps;

      // Individual video frame grid ticks when zoomed in enough
      if (pxPerFrame >= 8) {
        const frameCount = Math.floor(duration * numericFps);
        ctx.strokeStyle = 'rgba(200, 166, 66, 0.14)';
        ctx.lineWidth = 1;
        for (let f = 0; f <= frameCount; f++) {
          const x = (f / numericFps / duration) * renderW;
          ctx.beginPath();
          ctx.moveTo(x, 22);
          ctx.lineTo(x, height);
          ctx.stroke();
        }
      }

      // Adaptive time ruler labels (down to 10ms / 50ms / 100ms when zoomed in)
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
        ctx.moveTo(x, 14);
        ctx.lineTo(x, 22);
        ctx.stroke();
        const label =
          stepSec < 0.1
            ? `${(t * 1000).toFixed(0)}ms`
            : stepSec < 1
              ? `${t.toFixed(2)}s`
              : `${t.toFixed(1)}s`;
        if (x + 42 < renderW) {
          ctx.fillText(label, x + 3, 11);
        }
      }

      // Draw 10ms audio points
      const trackTop = 26;
      const trackHeight = height - trackTop - 6;

      for (const pt of points) {
        if (pt.erased) continue;
        const x = (pt.time / duration) * renderW;
        const w = Math.max(1.5, (pt.duration / duration) * renderW - 0.5);
        const barH = Math.min(trackHeight, Math.max(8, pt.rms * trackHeight * 2.5));
        const y = trackTop + (trackHeight - barH);
        const isSel = selectedPointIds.has(pt.id);

        ctx.fillStyle = isSel ? '#ffffff' : speakerColorMap.get(pt.speakerId) || '#c8a642';
        ctx.globalAlpha = isSel ? 1 : 0.86;
        ctx.fillRect(x, y, w, barH);

        // Dual-speaker overlap cap indicator
        if (pt.secondarySpeakerId && !isSel) {
          ctx.fillStyle = speakerColorMap.get(pt.secondarySpeakerId) || '#f5dfa0';
          ctx.globalAlpha = 0.95;
          ctx.fillRect(x, y, w, Math.min(4, barH * 0.35));
        }
      }
      ctx.globalAlpha = 1;

      // Hover cursor line
      if (hoverTime !== null) {
        const hx = (hoverTime / duration) * renderW;
        ctx.strokeStyle = 'rgba(255,255,255,0.35)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hx, 22);
        ctx.lineTo(hx, height);
        ctx.stroke();
      }

      // Playhead needle
      const px = (currentTime / duration) * renderW;
      ctx.strokeStyle = '#f5dfa0';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();
    } else {
      ctx.fillStyle = '#5e6a78';
      ctx.font = '11px "Plus Jakarta Sans", sans-serif';
      ctx.fillText('Carga un archivo o inicia la Escena Demo para visualizar los nodos de 10 ms.', 14, 62);
    }

    ctx.restore();
  }, [currentTime, duration, fps, hoverTime, points, selectedPointIds, speakerColorMap, totalWidth]);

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
      // Shift+Click selects nearby 10ms nodes for surgical reassignment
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
    onSeek(t);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!duration) return;
    const t = timeFromClientX(e.clientX);
    setHoverTime(t);
    if (isScrubbingRef.current) {
      onSeek(t);
    }
  };

  const handlePointerUp = () => {
    isScrubbingRef.current = false;
  };

  const handleWheelZoom = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.25 : 0.8;
    setZoom((z) => Math.max(1, Math.min(maxZoom, Number((z * factor).toFixed(1)))));
  };

  return (
    <div className="rounded-xl bg-[#151a20] border border-white/[0.08] p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Wand2 className="w-4 h-4 text-[#c8a642]" />
          <h3 className="text-sm font-semibold text-[#e8ecf1]">
            Línea de Tiempo Quirúrgica (10 ms · Fotograma {fps} fps)
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <span className="font-mono text-[11px] text-[#8f9baa] tabular-nums">
            {points.filter((p) => !p.erased).length} nodos
            {overlapCount > 0 ? ` · ${overlapCount} overlaps` : ''}
            {hoverTime !== null ? ` · ${(hoverTime * 1000).toFixed(0)} ms` : ''}
          </span>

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
              aria-label="Zoom horizontal de línea de tiempo"
              className="w-24 accent-[#c8a642] cursor-pointer"
            />
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(maxZoom, Number((z * 1.5).toFixed(1))))}
              title="Acercar hasta nivel de milisegundos"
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
                onClick={() => setZoom(1)}
                title="Ver escena completa"
                className="text-[10px] text-[#8f9baa] hover:text-white px-1 border-l border-white/10 cursor-pointer"
              >
                <Maximize2 className="w-3 h-3" />
              </button>
            )}
          </div>

          <button
            type="button"
            onClick={() => setAutoScroll((v) => !v)}
            className={`px-2 py-1 rounded text-[11px] border cursor-pointer transition-colors ${
              autoScroll
                ? 'bg-[#c8a642]/15 border-[#c8a642]/45 text-[#f5dfa0]'
                : 'bg-[#0c0f12] border-white/10 text-[#8f9baa]'
            }`}
          >
            Seguir cabezal
          </button>
        </div>
      </div>

      <div
        ref={scrollRef}
        onWheel={handleWheelZoom}
        className="w-full overflow-x-auto rounded-lg border border-white/[0.08] bg-[#0c0f12]"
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
          style={{width: `${totalWidth}px`, height: '104px'}}
          className="block cursor-crosshair"
        />
      </div>

      <p className="text-[11px] text-[#7c8795]">
        Clic o arrastre para posicionar el cabezal al milisegundo · Shift+Clic para seleccionar nodos y reasignarlos · Ctrl+Z para deshacer.
      </p>
    </div>
  );
};
