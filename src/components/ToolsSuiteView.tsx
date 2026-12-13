import React, {useEffect, useState} from 'react';
import {
  Activity,
  Download,
  Gauge,
  Headphones,
  Link2,
  Smartphone,
  Speaker,
  Tv,
  Waves,
} from 'lucide-react';
import {
  FpsOption,
  LoudnessMetrics,
  LufsPreset,
  MonitorMode,
} from '../types';
import {
  applyRoomToneFill,
  audioBufferToWavBlob,
  computePhaseCorrelation,
  computeWaveformSyncOffset,
  decodeMediaFileToAudioBuffer,
  extractRoomToneSlice,
  getAudioContext,
  measureLoudnessMetrics,
  normalizeBufferToLufs,
  triggerBlobDownload,
} from '../utils/audioDsp';
import {getNumericFps} from '../utils/timecode';

interface ToolsSuiteViewProps {
  activeBuffer: AudioBuffer | null;
  currentTime: number;
  fps: FpsOption;
  monitorMode: MonitorMode;
  onMonitorModeChange: (mode: MonitorMode) => void;
  onApplyProcessedBuffer: (newBuffer: AudioBuffer, label: string) => void;
  onLogProject: (herramienta: string, duracion: number) => void;
}

export const ToolsSuiteView: React.FC<ToolsSuiteViewProps> = ({
  activeBuffer,
  currentTime,
  fps,
  monitorMode,
  onMonitorModeChange,
  onApplyProcessedBuffer,
  onLogProject,
}) => {
  // 1. LUFS & True Peak State
  const [loudness, setLoudness] = useState<LoudnessMetrics | null>(null);
  const [lufsPreset, setLufsPreset] = useState<LufsPreset>(-14);
  const [measuringLufs, setMeasuringLufs] = useState(false);

  // 2. Room Tone State
  const [roomToneBuf, setRoomToneBuf] = useState<AudioBuffer | null>(null);
  const [roomToneStatus, setRoomToneStatus] = useState('');

  // 3. Waveform Sync State
  const [extSyncResult, setExtSyncResult] = useState<{
    filename: string;
    offsetSeconds: number;
    offsetFrames: number;
    confidence: number;
  } | null>(null);
  const [syncing, setSyncing] = useState(false);

  // 4. Phase Correlation for Monitor Check
  const [phaseCorr, setPhaseCorr] = useState(1.0);

  useEffect(() => {
    if (!activeBuffer) {
      setLoudness(null);
      return;
    }
    let cancelled = false;
    setMeasuringLufs(true);
    measureLoudnessMetrics(activeBuffer)
      .then((res) => {
        if (!cancelled) setLoudness(res);
      })
      .finally(() => {
        if (!cancelled) setMeasuringLufs(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeBuffer]);

  useEffect(() => {
    if (!activeBuffer) return;
    setPhaseCorr(computePhaseCorrelation(activeBuffer, currentTime));
  }, [activeBuffer, currentTime]);

  const handleNormalizeAndApply = async () => {
    if (!activeBuffer) return;
    const normalized = await normalizeBufferToLufs(activeBuffer, lufsPreset);
    onApplyProcessedBuffer(normalized, `Normalizado a ${lufsPreset} LUFS`);
    onLogProject(`Normalizador ${lufsPreset} LUFS`, activeBuffer.duration);
  };

  const handleDownloadNormalized = async () => {
    if (!activeBuffer) return;
    const normalized = await normalizeBufferToLufs(activeBuffer, lufsPreset);
    const blob = audioBufferToWavBlob(normalized);
    triggerBlobDownload(blob, `ANIDA_Master_${lufsPreset}LUFS.wav`);
    onLogProject(`Exportación ${lufsPreset} LUFS`, activeBuffer.duration);
  };

  const handleCaptureRoomTone = () => {
    if (!activeBuffer) return;
    const start = Math.max(0, Math.min(activeBuffer.duration - 2, currentTime));
    const slice = extractRoomToneSlice(activeBuffer, start, 2.0);
    setRoomToneBuf(slice);
    setRoomToneStatus(`Tono de sala de 2.0s capturado en ${start.toFixed(1)}s.`);
  };

  const handleFillWithRoomTone = () => {
    if (!activeBuffer || !roomToneBuf) return;
    const filled = applyRoomToneFill(activeBuffer, roomToneBuf, -44);
    onApplyProcessedBuffer(filled, 'Cortes rellenados con Room Tone');
    setRoomToneStatus('Silencios rellenados con cama orgánica de Room Tone.');
    onLogProject('Rellenador de Room Tone', activeBuffer.duration);
  };

  const handleSyncExternalAudio = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !activeBuffer) return;
    setSyncing(true);
    try {
      const ctx = getAudioContext();
      const extBuf = await decodeMediaFileToAudioBuffer(file, ctx);
      await ctx.close();
      const {offsetSeconds, confidence} = computeWaveformSyncOffset(activeBuffer, extBuf);
      const offsetFrames = Math.round(offsetSeconds * getNumericFps(fps));
      setExtSyncResult({
        filename: file.name,
        offsetSeconds,
        offsetFrames,
        confidence,
      });
      onLogProject('Sincronizador por Forma de Onda', activeBuffer.duration);
    } finally {
      setSyncing(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
      {/* 1. Medidor y Normalizador LUFS / True Peak */}
      <section className="rounded-xl bg-[#151a20] border border-white/[0.08] p-5 flex flex-col gap-4">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-[#e8ecf1] flex items-center gap-2">
              <Gauge className="w-4 h-4 text-[#c8a642]" />
              <span>Medidor y Normalizador LUFS / True Peak</span>
            </h3>
            <p className="text-xs text-[#8f9baa] mt-1">
              Medición ITU-R BS.1770 con techo de seguridad -1.0 dBTP.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-3 rounded-lg bg-[#0c0f12] border border-white/[0.06] p-3">
          <div>
            <div className="text-[11px] text-[#8f9baa]">Integrado</div>
            <div className="font-mono text-lg font-semibold text-[#e8ecf1] tabular-nums">
              {measuringLufs ? '...' : loudness ? `${loudness.integratedLufs}` : '--'}
              <span className="text-xs text-[#8f9baa] ml-1">LUFS</span>
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[#8f9baa]">True Peak</div>
            <div
              className={`font-mono text-lg font-semibold tabular-nums ${
                loudness && loudness.truePeakDb > -1 ? 'text-amber-400' : 'text-[#e8ecf1]'
              }`}
            >
              {measuringLufs ? '...' : loudness ? `${loudness.truePeakDb}` : '--'}
              <span className="text-xs text-[#8f9baa] ml-1">dBTP</span>
            </div>
          </div>
          <div>
            <div className="text-[11px] text-[#8f9baa]">Rango Dinámico</div>
            <div className="font-mono text-lg font-semibold text-[#e8ecf1] tabular-nums">
              {measuringLufs ? '...' : loudness ? `${loudness.dynamicRangeLu}` : '--'}
              <span className="text-xs text-[#8f9baa] ml-1">LU</span>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-2">
          {[
            {val: -14 as LufsPreset, label: 'YouTube / Web', sub: '-14 LUFS'},
            {val: -23 as LufsPreset, label: 'TV Broadcast', sub: '-23 LUFS'},
            {val: -24 as LufsPreset, label: 'Cine DCP', sub: '-24 LUFS'},
          ].map((p) => (
            <button
              key={p.val}
              type="button"
              onClick={() => setLufsPreset(p.val)}
              className={`p-2.5 rounded-lg border text-left transition-colors cursor-pointer ${
                lufsPreset === p.val
                  ? 'bg-[#c8a642]/15 border-[#c8a642] text-[#f5dfa0]'
                  : 'bg-[#0c0f12] border-white/[0.08] text-[#9aa6b4] hover:text-white'
              }`}
            >
              <div className="text-xs font-semibold">{p.label}</div>
              <div className="font-mono text-[11px] tabular-nums opacity-85">{p.sub}</div>
            </button>
          ))}
        </div>

        <div className="flex flex-wrap gap-2 mt-auto">
          <button
            type="button"
            disabled={!activeBuffer}
            onClick={handleNormalizeAndApply}
            className="flex-1 py-2 px-3 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] font-semibold text-xs cursor-pointer disabled:opacity-40"
          >
            Normalizar en Estudio
          </button>
          <button
            type="button"
            disabled={!activeBuffer}
            onClick={handleDownloadNormalized}
            className="py-2 px-3 rounded-lg bg-[#0c0f12] hover:bg-[#1d242d] border border-white/12 text-xs font-medium text-[#e8ecf1] flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5 text-[#c8a642]" />
            <span>Exportar WAV</span>
          </button>
        </div>
      </section>

      {/* 2. Extractor y Rellenador de Room Tone */}
      <section className="rounded-xl bg-[#151a20] border border-white/[0.08] p-5 flex flex-col gap-4">
        <div>
          <h3 className="text-base font-semibold text-[#e8ecf1] flex items-center gap-2">
            <Waves className="w-4 h-4 text-[#c8a642]" />
            <span>Extractor y Rellenador de Room Tone</span>
          </h3>
          <p className="text-xs text-[#8f9baa] mt-1">
            Captura 2 segundos de ambiente limpio de la locación para rellenar cortes sin silencios
            digitales artificiales.
          </p>
        </div>

        <div className="rounded-lg bg-[#0c0f12] border border-white/[0.06] p-3.5 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#8f9baa]">Estado de muestra</span>
            <span className="font-mono text-[#e8ecf1] tabular-nums">
              {roomToneBuf ? '2.0s listos (44.1kHz)' : 'Sin captura'}
            </span>
          </div>
          <p className="text-xs text-[#a4b0be]">
            {roomToneStatus ||
              'Sitúa el cabezal de reproducción sobre una pausa sin diálogo y captura el tono de sala.'}
          </p>
        </div>

        <div className="flex flex-wrap gap-2 mt-auto">
          <button
            type="button"
            disabled={!activeBuffer}
            onClick={handleCaptureRoomTone}
            className="flex-1 py-2 px-3 rounded-lg bg-[#0c0f12] hover:bg-[#1d242d] border border-white/15 text-xs font-medium text-[#e8ecf1] cursor-pointer disabled:opacity-40"
          >
            Capturar 2s de Ambiente
          </button>
          <button
            type="button"
            disabled={!activeBuffer || !roomToneBuf}
            onClick={handleFillWithRoomTone}
            className="flex-1 py-2 px-3 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] font-semibold text-xs cursor-pointer disabled:opacity-40"
          >
            Rellenar Cortes
          </button>
        </div>
      </section>

      {/* 3. Sincronizador por Forma de Onda */}
      <section className="rounded-xl bg-[#151a20] border border-white/[0.08] p-5 flex flex-col gap-4">
        <div>
          <h3 className="text-base font-semibold text-[#e8ecf1] flex items-center gap-2">
            <Link2 className="w-4 h-4 text-[#c8a642]" />
            <span>Sincronizador por Forma de Onda (Claqueta)</span>
          </h3>
          <p className="text-xs text-[#8f9baa] mt-1">
            Alinea una pista de grabadora externa (.wav) con el audio de cámara calculando
            correlación cruzada a {fps} fps.
          </p>
        </div>

        <label className="block rounded-lg border border-dashed border-white/20 hover:border-[#c8a642]/70 bg-[#0c0f12] p-4 text-center cursor-pointer transition-colors">
          <input
            type="file"
            accept=".wav,.mp3,.m4a,.webm"
            onChange={handleSyncExternalAudio}
            disabled={!activeBuffer || syncing}
            className="hidden"
          />
          <span className="text-xs font-medium text-[#cfd8e3]">
            {syncing
              ? 'Calculando correlación de picos...'
              : 'Seleccionar audio de grabadora externa (.wav / .mp3)'}
          </span>
        </label>

        {extSyncResult && (
          <div className="rounded-lg bg-[#0c0f12] border border-white/[0.06] p-3 grid grid-cols-3 gap-2 text-xs">
            <div>
              <div className="text-[#8f9baa]">Desfase (ms)</div>
              <div className="font-mono font-semibold text-[#e8ecf1] tabular-nums">
                {Math.round(extSyncResult.offsetSeconds * 1000)} ms
              </div>
            </div>
            <div>
              <div className="text-[#8f9baa]">Cuadros ({fps})</div>
              <div className="font-mono font-semibold text-[#c8a642] tabular-nums">
                {extSyncResult.offsetFrames} f
              </div>
            </div>
            <div>
              <div className="text-[#8f9baa]">Confianza</div>
              <div className="font-mono font-semibold text-emerald-400 tabular-nums">
                {extSyncResult.confidence}%
              </div>
            </div>
          </div>
        )}
      </section>

      {/* 4. Simulador de Escucha Crítica (Monitor Check) */}
      <section className="rounded-xl bg-[#151a20] border border-white/[0.08] p-5 flex flex-col gap-4">
        <div>
          <h3 className="text-base font-semibold text-[#e8ecf1] flex items-center gap-2">
            <Activity className="w-4 h-4 text-[#c8a642]" />
            <span>Simulador de Escucha Crítica (Monitor Check)</span>
          </h3>
          <p className="text-xs text-[#8f9baa] mt-1">
            Audiciona en tiempo real la traducción de tu mezcla y verifica correlación de fase en
            Suma Mono.
          </p>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {[
            {id: 'audifonos' as MonitorMode, label: 'Audífonos', icon: Headphones},
            {id: 'celular' as MonitorMode, label: 'Celular', icon: Smartphone},
            {id: 'televisor' as MonitorMode, label: 'Televisor', icon: Tv},
            {id: 'mono' as MonitorMode, label: 'Suma Mono', icon: Speaker},
          ].map((m) => {
            const Icon = m.icon;
            const active = monitorMode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => onMonitorModeChange(m.id)}
                className={`py-2.5 px-2 rounded-lg border text-xs font-medium flex flex-col items-center gap-1.5 cursor-pointer transition-colors ${
                  active
                    ? 'bg-[#c8a642] border-[#c8a642] text-[#0c0f12]'
                    : 'bg-[#0c0f12] border-white/[0.08] text-[#9aa6b4] hover:text-white'
                }`}
              >
                <Icon className="w-4 h-4" />
                <span>{m.label}</span>
              </button>
            );
          })}
        </div>

        <div className="rounded-lg bg-[#0c0f12] border border-white/[0.06] p-3">
          <div className="flex items-center justify-between text-xs mb-2">
            <span className="text-[#8f9baa]">Correlación de Fase Estéreo</span>
            <span
              className={`font-mono font-semibold tabular-nums ${
                phaseCorr < 0 ? 'text-red-400' : 'text-emerald-400'
              }`}
            >
              {phaseCorr > 0 ? `+${phaseCorr.toFixed(2)}` : phaseCorr.toFixed(2)}
            </span>
          </div>
          <div className="w-full h-2 rounded-full bg-[#1a2028] relative overflow-hidden">
            <div
              className="absolute top-0 bottom-0 w-2.5 rounded-full bg-[#c8a642] transition-all"
              style={{left: `calc(${((phaseCorr + 1) / 2) * 100}% - 5px)`}}
            />
          </div>
          <div className="flex justify-between text-[10px] font-mono text-[#6a7684] mt-1">
            <span>-1.0 (Cancelación)</span>
            <span>0.0</span>
            <span>+1.0 (En Fase)</span>
          </div>
        </div>
      </section>
    </div>
  );
};
