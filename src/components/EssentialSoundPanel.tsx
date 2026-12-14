import React, {useEffect, useMemo, useRef, useState} from 'react';
import {
  Activity,
  AudioWaveform,
  ChevronDown,
  ChevronRight,
  Compass,
  Download,
  Headphones,
  Mic,
  Plus,
  Scissors,
  Sliders,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  Waves,
  Wind,
} from 'lucide-react';
import {
  BinauralPosition,
  CleanupSettings,
  ENVIRONMENT_OPTIONS,
  EnvironmentType,
  EssentialSoundTarget,
  GainReductionTelemetry,
  LufsPreset,
  SpeakerCharacter,
  VoiceFingerprint,
} from '../types';
import {
  applyRoomToneFill,
  extractRoomToneSlice,
  extractVoiceFingerprintFromBuffer,
  getAudioContext,
  normalizeBufferToLufs,
} from '../utils/audioDsp';
import {BinauralRadar3D, mapSpeakersToOtherSources} from './BinauralRadar3D';

interface EssentialSoundPanelProps {
  target: EssentialSoundTarget;
  onChangeTarget: (t: EssentialSoundTarget) => void;
  speakers: SpeakerCharacter[];
  activeBuffer: AudioBuffer | null;
  cleanedBuffer: AudioBuffer | null;
  currentTime: number;
  environment: EnvironmentType;
  onChangeEnvironment: (env: EnvironmentType) => void;
  cleanup: CleanupSettings;
  onToggleCleanup: (key: keyof CleanupSettings) => void;
  gainTelemetry: GainReductionTelemetry;
  exportingSpeakerId: string | null;
  exportingBinaural: boolean;
  onAddSpeaker: () => void;
  onRenameSpeaker: (id: string, name: string) => void;
  onRemoveSpeaker: (id: string) => void;
  onToggleMute: (id: string) => void;
  onToggleSolo: (id: string) => void;
  onChangeGain: (id: string, gain: number) => void;
  onChangeSelectivity: (id: string, val: number) => void;
  onChangeAttenuationDb: (id: string, db: number) => void;
  onChangeReleaseMs: (id: string, ms: number) => void;
  onChangePresence: (id: string, pct: number) => void;
  onChangeBinaural: (id: string, next: BinauralPosition) => void;
  onSelectSpeakerColor: (id: string) => void;
  onUpdateVoicePrint: (id: string, vp: VoiceFingerprint) => void;
  onDownloadSpeakerWav: (id: string) => void;
  onExportBinaural24Bit: () => void;
  onApplyProcessedBuffer: (buf: AudioBuffer, label: string) => void;
}

export const EssentialSoundPanel: React.FC<EssentialSoundPanelProps> = ({
  target,
  onChangeTarget,
  speakers,
  activeBuffer,
  cleanedBuffer,
  currentTime,
  environment,
  onChangeEnvironment,
  cleanup,
  onToggleCleanup,
  gainTelemetry,
  exportingSpeakerId,
  exportingBinaural,
  onAddSpeaker,
  onRenameSpeaker,
  onRemoveSpeaker,
  onToggleMute,
  onToggleSolo,
  onChangeGain,
  onChangeSelectivity,
  onChangeAttenuationDb,
  onChangeReleaseMs,
  onChangePresence,
  onChangeBinaural,
  onSelectSpeakerColor,
  onUpdateVoicePrint,
  onDownloadSpeakerWav,
  onExportBinaural24Bit,
  onApplyProcessedBuffer,
}) => {
  const [recordingId, setRecordingId] = useState<string | null>(null);
  const [recordCountdown, setRecordCountdown] = useState(0);
  const [micError, setMicError] = useState('');
  const [roomToneSlice, setRoomToneSlice] = useState<AudioBuffer | null>(null);
  const [busyTool, setBusyTool] = useState(false);

  // 3 Collapsible Accordion Cards (Ambiente, Resíntesis Vocal, Mezcla Binaural HRTF)
  const [openCards, setOpenCards] = useState<{
    ambiente: boolean;
    resintesis: boolean;
    binaural: boolean;
  }>({
    ambiente: true,
    resintesis: true,
    binaural: false,
  });
  const [soundcheckOpen, setSoundcheckOpen] = useState(false);
  const timerRef = useRef<number | null>(null);

  const selectedSpeaker = useMemo(() => {
    if (target.kind === 'speaker') {
      return speakers.find((s) => s.id === target.speakerId) || speakers[0] || null;
    }
    return speakers[0] || null;
  }, [speakers, target]);

  // Automatically expand Vocal Resynthesis card when selecting a specific character
  useEffect(() => {
    if (target.kind === 'speaker') {
      setOpenCards((prev) => ({...prev, resintesis: true}));
    }
  }, [target]);

  const toggleCard = (key: 'ambiente' | 'resintesis' | 'binaural') => {
    setOpenCards((prev) => ({...prev, [key]: !prev[key]}));
  };

  // Real visual SVG spectral frequency response curve (20 Hz -> 16 kHz)
  const eqCurvePath = useMemo(() => {
    const w = 280;
    const midY = 32;
    const pts: string[] = [];
    const presenceAmt = selectedSpeaker ? (selectedSpeaker.studioPresence ?? 0) / 100 : 0;

    for (let i = 0; i <= 56; i++) {
      const t = i / 56;
      const freq = 20 * Math.pow(800, t);
      let db = 0;

      if (cleanup.boomThump && freq < 130) {
        db -= 14 * Math.pow(Math.max(0, 1 - freq / 130), 1.6);
      }
      if (cleanup.windPop && freq < 105) {
        db -= 12 * Math.pow(Math.max(0, 1 - freq / 105), 1.5);
      }
      if (cleanup.electricalHum) {
        if (Math.abs(freq - 55) < 12) db -= 9;
        if (Math.abs(freq - 110) < 16) db -= 6;
      }
      if (cleanup.lavalierRustle) {
        db -= 6.5 * Math.exp(-Math.pow(Math.log2(freq / 3400) / 0.45, 2));
        db -= 5.5 * Math.exp(-Math.pow(Math.log2(freq / 5800) / 0.42, 2));
      }
      if (environment === 'Calle / Exterior') {
        db += 2.5 * Math.exp(-Math.pow(Math.log2(freq / 2400) / 0.6, 2));
      } else if (environment === 'Oficina / Interior') {
        db -= 2.2 * Math.exp(-Math.pow(Math.log2(freq / 320) / 0.6, 2));
      } else if (environment === 'Pieza con Eco / Reverberación') {
        db -= 3.2 * Math.exp(-Math.pow(Math.log2(freq / 450) / 0.65, 2));
      }

      if (presenceAmt > 0) {
        db += 5.2 * presenceAmt * Math.exp(-Math.pow(Math.log2(freq / 160) / 0.55, 2));
        db += 6.2 * presenceAmt * Math.exp(-Math.pow(Math.log2(freq / 6200) / 0.85, 2));
      }

      const x = t * w;
      const clampedDb = Math.max(-15, Math.min(10, db));
      const y = midY - (clampedDb / 15) * 23;
      pts.push(`${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`);
    }
    return pts.join(' ');
  }, [cleanup, environment, selectedSpeaker]);

  const handleRecordMic5s = async (speakerId: string) => {
    setMicError('');
    if (!navigator.mediaDevices?.getUserMedia) {
      setMicError('Tu navegador no permite captura de micrófono en este contexto.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({audio: true});
      const chunks: BlobPart[] = [];
      const recorder = new MediaRecorder(stream);
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (timerRef.current) window.clearInterval(timerRef.current);
        setRecordingId(null);
        setRecordCountdown(0);
        try {
          const blob = new Blob(chunks, {type: recorder.mimeType || 'audio/webm'});
          const arr = await blob.arrayBuffer();
          const ctx = getAudioContext();
          const decoded = await ctx.decodeAudioData(arr);
          const vp = extractVoiceFingerprintFromBuffer(decoded, 0, decoded.duration, 'microfono');
          onUpdateVoicePrint(speakerId, vp);
          await ctx.close();
        } catch {
          setMicError('No se pudo decodificar la muestra de micrófono.');
        }
      };
      setRecordingId(speakerId);
      setRecordCountdown(5);
      recorder.start();
      let left = 5;
      timerRef.current = window.setInterval(() => {
        left -= 1;
        setRecordCountdown(Math.max(0, left));
        if (left <= 0 && recorder.state === 'recording') recorder.stop();
      }, 1000);
    } catch {
      setMicError('Permiso de micrófono denegado o no disponible.');
      setRecordingId(null);
    }
  };

  const handleCaptureSlice3s = (speakerId: string) => {
    if (!activeBuffer) return;
    const start = Math.max(0, Math.min(activeBuffer.duration - 3, currentTime));
    const vp = extractVoiceFingerprintFromBuffer(activeBuffer, start, 3, 'fragmento');
    onUpdateVoicePrint(speakerId, vp);
  };

  const handleCaptureRoomTone = () => {
    if (!activeBuffer) return;
    const tone = extractRoomToneSlice(activeBuffer, currentTime, 2.0);
    setRoomToneSlice(tone);
  };

  const handleApplyRoomTone = () => {
    if (!activeBuffer || !roomToneSlice) return;
    const filled = applyRoomToneFill(activeBuffer, roomToneSlice, -44);
    onApplyProcessedBuffer(filled, 'Room Tone aplicado sobre silencios de corte (-44 dBFS).');
  };

  const handleQuickLufs = async (preset: LufsPreset) => {
    const src = cleanedBuffer || activeBuffer;
    if (!src) return;
    setBusyTool(true);
    try {
      const norm = await normalizeBufferToLufs(src, preset);
      onApplyProcessedBuffer(norm, `Normalizado a ${preset} LUFS (True Peak -1.0 dBTP).`);
    } finally {
      setBusyTool(false);
    }
  };

  const activeFiltersCount = Object.values(cleanup).filter(Boolean).length;
  const binauralCount = speakers.filter((s) => s.binaural?.enabled).length;
  const reductionPct = Math.min(100, Math.round((gainTelemetry.peakReductionDb / 24) * 100));
  const turnGatePct = Math.min(100, Math.round((gainTelemetry.turnGateReductionDb / 60) * 100));

  return (
    <aside className="rounded-xl bg-[#151a20] border border-white/[0.08] flex flex-col overflow-hidden">
      {/* Header: Paso 3 Sonido Esencial */}
      <div className="px-4 py-3 border-b border-white/[0.08] bg-[#11151a] flex items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-[#c8a642] shrink-0" />
            <h2 className="text-sm font-semibold text-[#e8ecf1] truncate">
              Paso 3 · Sonido Esencial
            </h2>
          </div>
          <p className="text-[11px] text-[#8f9baa] truncate">
            {target.kind === 'scene'
              ? 'Escena Master · Limpieza y Espacialidad'
              : `Personaje · ${selectedSpeaker?.name || ''}`}
          </p>
        </div>

        <button
          type="button"
          onClick={onAddSpeaker}
          className="px-2.5 py-1.5 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-[11px] font-semibold flex items-center gap-1 cursor-pointer whitespace-nowrap shrink-0"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>Personaje</span>
        </button>
      </div>

      {/* Character Switcher */}
      <div className="px-3 py-2 border-b border-white/[0.06] bg-[#0e1217] flex items-center gap-1.5 overflow-x-auto">
        <button
          type="button"
          onClick={() => onChangeTarget({kind: 'scene'})}
          className={`px-2.5 py-1 rounded-md text-[11px] font-medium whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
            target.kind === 'scene'
              ? 'bg-[#c8a642] text-[#0c0f12] font-semibold'
              : 'bg-[#151a20] text-[#9aa6b4] hover:text-white border border-white/10'
          }`}
        >
          Escena Master
        </button>
        {speakers.map((sp) => {
          const isActive = target.kind === 'speaker' && selectedSpeaker?.id === sp.id;
          return (
            <button
              key={sp.id}
              type="button"
              onClick={() => onChangeTarget({kind: 'speaker', speakerId: sp.id})}
              className={`px-2.5 py-1 rounded-md text-[11px] font-medium whitespace-nowrap shrink-0 cursor-pointer flex items-center gap-1.5 transition-colors border ${
                isActive
                  ? 'bg-[#1e252e] text-[#f5dfa0] border-[#c8a642]'
                  : 'bg-[#151a20] text-[#9aa6b4] hover:text-white border-white/10'
              }`}
            >
              <span
                className="w-2 h-2 rounded-full shrink-0"
                style={{backgroundColor: sp.color}}
              />
              <span className="max-w-[96px] truncate">{sp.name}</span>
            </button>
          );
        })}
      </div>

      <div className="p-3.5 space-y-3 overflow-y-auto max-h-[780px]">
        {/* Compact Spectral Curve & Real-Time dB Telemetry */}
        <div className="rounded-lg bg-[#0c0f12] border border-white/[0.07] p-3 space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-medium text-[#cfd8e3] flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-[#c8a642]" />
              <span>Respuesta Espectral y Reducción</span>
            </span>
            <span className="font-mono text-[#8f9baa] tabular-nums">20 Hz – 16 kHz</span>
          </div>

          <svg viewBox="0 0 280 60" className="w-full h-14 rounded bg-[#090c0f] border border-white/[0.05]">
            <line x1="0" y1="32" x2="280" y2="32" stroke="rgba(255,255,255,0.08)" strokeDasharray="3 3" />
            <line x1="70" y1="0" x2="70" y2="60" stroke="rgba(255,255,255,0.04)" />
            <line x1="140" y1="0" x2="140" y2="60" stroke="rgba(255,255,255,0.04)" />
            <line x1="210" y1="0" x2="210" y2="60" stroke="rgba(255,255,255,0.04)" />
            <path d={eqCurvePath} fill="none" stroke="#c8a642" strokeWidth="2" strokeLinecap="round" />
          </svg>

          <div className="grid grid-cols-3 gap-2 pt-0.5 text-[11px]">
            <div>
              <div className="flex justify-between text-[#8f9baa] mb-1">
                <span>Comp/GR</span>
                <span className="font-mono text-[#f5dfa0] tabular-nums">
                  -{gainTelemetry.peakReductionDb.toFixed(1)} dB
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-[#151a20] overflow-hidden">
                <div className="h-full bg-[#c8a642]" style={{width: `${reductionPct}%`}} />
              </div>
            </div>
            <div>
              <div className="flex justify-between text-[#8f9baa] mb-1">
                <span>Aten. Turno</span>
                <span className="font-mono text-sky-300 tabular-nums">
                  -{gainTelemetry.turnGateReductionDb.toFixed(1)} dB
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-[#151a20] overflow-hidden">
                <div className="h-full bg-sky-400" style={{width: `${turnGatePct}%`}} />
              </div>
            </div>
            <div>
              <div className="flex justify-between text-[#8f9baa] mb-1">
                <span>Pico Salida</span>
                <span className="font-mono text-emerald-300 tabular-nums">
                  {gainTelemetry.outputPeakDb.toFixed(1)} dB
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-[#151a20] overflow-hidden">
                <div
                  className="h-full bg-emerald-400"
                  style={{
                    width: `${Math.max(4, Math.min(100, ((gainTelemetry.outputPeakDb + 60) / 60) * 100))}%`,
                  }}
                />
              </div>
            </div>
          </div>
        </div>

        {/* ACCORDION CARD 1: LIMPIEZA DE AMBIENTE */}
        <section className="rounded-lg bg-[#0c0f12] border border-white/[0.08] overflow-hidden">
          <button
            type="button"
            onClick={() => toggleCard('ambiente')}
            aria-expanded={openCards.ambiente}
            className="w-full px-3.5 py-2.5 flex items-center justify-between gap-2 bg-[#11151b] hover:bg-[#171d25] transition-colors cursor-pointer text-left"
          >
            <span className="flex items-center gap-2 text-xs font-semibold text-[#e8ecf1]">
              <Wind className="w-3.5 h-3.5 text-[#c8a642]" />
              <span>Limpieza de Ambiente</span>
            </span>
            <span className="flex items-center gap-2">
              <span className="font-mono text-[10px] text-[#9aa6b4] tabular-nums">
                {activeFiltersCount} activos
              </span>
              {openCards.ambiente ? (
                <ChevronDown className="w-4 h-4 text-[#8f9baa]" />
              ) : (
                <ChevronRight className="w-4 h-4 text-[#8f9baa]" />
              )}
            </span>
          </button>

          {openCards.ambiente && (
            <div className="p-3.5 space-y-3 border-t border-white/[0.06]">
              <div>
                <label htmlFor="es-env-select" className="block text-[11px] text-[#8f9baa] mb-1">
                  Entorno Acústico (Calle, Oficina, Eco)
                </label>
                <select
                  id="es-env-select"
                  value={environment}
                  onChange={(e) => onChangeEnvironment(e.target.value as EnvironmentType)}
                  className="w-full rounded-lg bg-[#151a20] border border-white/12 px-2.5 py-1.5 text-xs text-[#e8ecf1] focus:outline-none focus:border-[#c8a642]"
                >
                  {ENVIRONMENT_OPTIONS.map((env) => (
                    <option key={env} value={env}>
                      {env}
                    </option>
                  ))}
                </select>
              </div>

              <div className="divide-y divide-white/[0.06] rounded-lg border border-white/[0.06] bg-[#11151b] overflow-hidden">
                {[
                  {
                    key: 'boomThump' as const,
                    label: 'Golpes de Micrófono / Boom',
                    hint: 'Corte < 120 Hz',
                  },
                  {
                    key: 'lavalierRustle' as const,
                    label: 'Roce de Ropa / Lavalier',
                    hint: 'Fricción 2–8 kHz',
                  },
                  {
                    key: 'windPop' as const,
                    label: 'Viento / Popping',
                    hint: 'Pasa-altos 95 Hz',
                  },
                  {
                    key: 'electricalHum' as const,
                    label: 'Zumbido Eléctrico 50/60 Hz',
                    hint: 'Notch armónico',
                  },
                  {
                    key: 'deReverb' as const,
                    label: 'Cola de Eco (De-Reverb)',
                    hint: 'Supresión de reflexiones',
                  },
                ].map((item) => {
                  const active = cleanup[item.key];
                  return (
                    <button
                      key={item.key}
                      type="button"
                      onClick={() => onToggleCleanup(item.key)}
                      className="w-full px-2.5 py-2 flex items-center justify-between gap-2 text-left hover:bg-white/[0.03] transition-colors cursor-pointer"
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-medium text-[#e8ecf1]">{item.label}</div>
                        <div className="text-[10px] text-[#7c8795]">{item.hint}</div>
                      </div>
                      <span
                        className={`px-2 py-0.5 rounded font-mono text-[10px] font-semibold shrink-0 ${
                          active
                            ? 'bg-[#c8a642] text-[#0c0f12]'
                            : 'bg-white/5 text-[#7c8795]'
                        }`}
                      >
                        {active ? 'ON' : 'OFF'}
                      </span>
                    </button>
                  );
                })}
              </div>

              <div className="pt-2 border-t border-white/[0.06] space-y-2">
                <div className="text-[11px] font-medium text-[#cfd8e3] flex items-center gap-1.5">
                  <Waves className="w-3.5 h-3.5 text-[#c8a642]" />
                  <span>Room Tone y Normalización LUFS</span>
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    disabled={!activeBuffer}
                    onClick={handleCaptureRoomTone}
                    className="py-1.5 px-2 rounded-md bg-[#151a20] hover:bg-[#1e252e] border border-white/10 text-[11px] text-[#cfd8e3] disabled:opacity-40 cursor-pointer"
                  >
                    Capturar Ambiente 2s
                  </button>
                  <button
                    type="button"
                    disabled={!activeBuffer || !roomToneSlice}
                    onClick={handleApplyRoomTone}
                    className="py-1.5 px-2 rounded-md bg-[#c8a642]/20 hover:bg-[#c8a642]/30 border border-[#c8a642]/45 text-[11px] font-medium text-[#f5dfa0] disabled:opacity-40 cursor-pointer"
                  >
                    Rellenar Cortes
                  </button>
                </div>
                <div className="grid grid-cols-3 gap-1.5">
                  {([-14, -23, -24] as LufsPreset[]).map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      disabled={!activeBuffer || busyTool}
                      onClick={() => handleQuickLufs(preset)}
                      className="py-1 px-2 rounded-md bg-[#151a20] hover:bg-[#222933] border border-white/10 font-mono text-[11px] text-[#e8ecf1] disabled:opacity-40 cursor-pointer tabular-nums"
                    >
                      {preset} LUFS
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* ACCORDION CARD 2: RESÍNTESIS VOCAL (0-100%) Y AISLAMIENTO */}
        <section className="rounded-lg bg-[#0c0f12] border border-white/[0.08] overflow-hidden">
          <button
            type="button"
            onClick={() => toggleCard('resintesis')}
            aria-expanded={openCards.resintesis}
            className="w-full px-3.5 py-2.5 flex items-center justify-between gap-2 bg-[#11151b] hover:bg-[#171d25] transition-colors cursor-pointer text-left"
          >
            <span className="flex items-center gap-2 text-xs font-semibold text-[#e8ecf1]">
              <Sparkles className="w-3.5 h-3.5 text-[#c8a642]" />
              <span>Resíntesis Vocal (0–100%)</span>
            </span>
            <span className="flex items-center gap-2">
              <span className="font-mono text-[10px] text-[#f5dfa0] tabular-nums">
                {selectedSpeaker ? `${selectedSpeaker.studioPresence}%` : '—'}
              </span>
              {openCards.resintesis ? (
                <ChevronDown className="w-4 h-4 text-[#8f9baa]" />
              ) : (
                <ChevronRight className="w-4 h-4 text-[#8f9baa]" />
              )}
            </span>
          </button>

          {openCards.resintesis && (
            <div className="p-3.5 space-y-3 border-t border-white/[0.06]">
              {!selectedSpeaker ? (
                <p className="text-xs text-[#8f9baa]">
                  Sube un archivo de audio o video para calibrar automáticamente los personajes.
                </p>
              ) : (
                <>
                  {micError && (
                    <div className="text-xs text-amber-300 bg-amber-950/40 border border-amber-500/30 rounded-lg px-3 py-2">
                      {micError}
                    </div>
                  )}

                  {/* Character Identity & Direct Controls */}
                  <div className="space-y-2 pb-2.5 border-b border-white/[0.06]">
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => onSelectSpeakerColor(selectedSpeaker.id)}
                        title="Iluminar constelación 3D"
                        className="w-4 h-4 rounded border border-white/25 shrink-0 cursor-pointer"
                        style={{backgroundColor: selectedSpeaker.color}}
                      />
                      <input
                        type="text"
                        value={selectedSpeaker.name}
                        onChange={(e) => onRenameSpeaker(selectedSpeaker.id, e.target.value)}
                        className="flex-1 min-w-0 bg-transparent border-b border-white/10 focus:border-[#c8a642] text-xs font-semibold text-[#e8ecf1] py-0.5 focus:outline-none"
                      />
                      {speakers.length > 1 && (
                        <button
                          type="button"
                          onClick={() => {
                            onRemoveSpeaker(selectedSpeaker.id);
                            onChangeTarget({kind: 'scene'});
                          }}
                          title="Eliminar personaje"
                          className="p-1 text-[#8f9baa] hover:text-red-400 cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        disabled={!activeBuffer}
                        onClick={() => onToggleSolo(selectedSpeaker.id)}
                        className={`flex-1 py-1.5 px-2.5 rounded-md text-[11px] font-semibold flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-40 ${
                          selectedSpeaker.solo
                            ? 'bg-[#c8a642] text-[#0c0f12]'
                            : 'bg-[#151a20] hover:bg-[#1e252e] text-[#e8ecf1] border border-white/10'
                        }`}
                      >
                        <Headphones className="w-3.5 h-3.5" />
                        <span>{selectedSpeaker.solo ? 'Solo Activo' : 'Solo'}</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onToggleMute(selectedSpeaker.id)}
                        className={`py-1.5 px-2.5 rounded-md text-[11px] font-medium flex items-center gap-1 cursor-pointer ${
                          selectedSpeaker.muted
                            ? 'bg-red-500/80 text-white'
                            : 'bg-[#151a20] hover:bg-[#1e252e] text-[#cfd8e3] border border-white/10'
                        }`}
                      >
                        {selectedSpeaker.muted ? (
                          <VolumeX className="w-3.5 h-3.5" />
                        ) : (
                          <Volume2 className="w-3.5 h-3.5" />
                        )}
                        <span>Mute</span>
                      </button>
                      <button
                        type="button"
                        disabled={!activeBuffer || exportingSpeakerId === selectedSpeaker.id}
                        onClick={() => onDownloadSpeakerWav(selectedSpeaker.id)}
                        className="py-1.5 px-2.5 rounded-md bg-[#151a20] hover:bg-[#1e252e] border border-[#c8a642]/45 text-[11px] font-semibold text-[#f5dfa0] disabled:opacity-40 flex items-center gap-1 cursor-pointer"
                      >
                        <Download className="w-3.5 h-3.5 text-[#c8a642]" />
                        <span>
                          {exportingSpeakerId === selectedSpeaker.id ? '...' : 'WAV'}
                        </span>
                      </button>
                    </div>
                  </div>

                  {/* Studio Presence Harmonic Resynthesis (0-100%) */}
                  <div>
                    <div className="flex justify-between text-[11px] mb-0.5">
                      <span className="text-[#f5dfa0] font-medium">
                        Resíntesis Vocal (Studio Presence)
                      </span>
                      <span className="font-mono text-[#f5dfa0] tabular-nums">
                        {selectedSpeaker.studioPresence}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      value={selectedSpeaker.studioPresence}
                      onChange={(e) =>
                        onChangePresence(selectedSpeaker.id, Number(e.target.value))
                      }
                      className="w-full accent-[#c8a642] cursor-pointer"
                    />
                    <p className="text-[10px] text-[#7c8795] mt-0.5">
                      Reconstruye armónicos de aire (3.5–10 kHz) y cuerpo vocal (110–220 Hz).
                    </p>
                  </div>

                  {/* Separation Sliders */}
                  <div className="space-y-2.5 pt-2 border-t border-white/[0.06]">
                    <div>
                      <div className="flex justify-between text-[11px] mb-0.5">
                        <span className="text-[#9aa6b4]">Nivel / Ganancia</span>
                        <span className="font-mono text-[#e8ecf1] tabular-nums">
                          {Math.round(selectedSpeaker.gain * 100)}%
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1.5}
                        step={0.05}
                        value={selectedSpeaker.gain}
                        onChange={(e) => onChangeGain(selectedSpeaker.id, Number(e.target.value))}
                        className="w-full accent-[#c8a642] cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-[11px] mb-0.5">
                        <span className="text-[#9aa6b4]">Selectividad Vocal (STFT)</span>
                        <span className="font-mono text-[#f5dfa0] tabular-nums">
                          {selectedSpeaker.vocalSelectivity}%
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={100}
                        step={5}
                        value={selectedSpeaker.vocalSelectivity}
                        onChange={(e) =>
                          onChangeSelectivity(selectedSpeaker.id, Number(e.target.value))
                        }
                        className="w-full accent-[#c8a642] cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-[11px] mb-0.5">
                        <span className="text-[#9aa6b4]">Silencio Turnos Ajenos</span>
                        <span className="font-mono text-[#f5dfa0] tabular-nums">
                          {selectedSpeaker.otherTurnAttenuationDb <= -60
                            ? 'Silencio total (0.0)'
                            : `${selectedSpeaker.otherTurnAttenuationDb} dB`}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={-60}
                        max={-12}
                        step={1}
                        value={selectedSpeaker.otherTurnAttenuationDb}
                        onChange={(e) =>
                          onChangeAttenuationDb(selectedSpeaker.id, Number(e.target.value))
                        }
                        className="w-full accent-[#c8a642] cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-[11px] mb-0.5">
                        <span className="text-[#9aa6b4]">Crossfade / Release</span>
                        <span className="font-mono text-[#f5dfa0] tabular-nums">
                          {selectedSpeaker.releaseMs} ms
                        </span>
                      </div>
                      <input
                        type="range"
                        min={10}
                        max={200}
                        step={5}
                        value={selectedSpeaker.releaseMs}
                        onChange={(e) =>
                          onChangeReleaseMs(selectedSpeaker.id, Number(e.target.value))
                        }
                        className="w-full accent-[#c8a642] cursor-pointer"
                      />
                    </div>
                  </div>

                  {/* Optional Manual Soundcheck (Collapsed by default) */}
                  <div className="pt-2 border-t border-white/[0.06] space-y-2">
                    <button
                      type="button"
                      onClick={() => setSoundcheckOpen((v) => !v)}
                      className="w-full flex items-center justify-between gap-2 text-left text-[11px] text-[#9aa6b4] hover:text-white cursor-pointer"
                    >
                      <span className="flex items-center gap-1.5 font-medium">
                        {soundcheckOpen ? (
                          <ChevronDown className="w-3.5 h-3.5 text-[#c8a642]" />
                        ) : (
                          <ChevronRight className="w-3.5 h-3.5 text-[#c8a642]" />
                        )}
                        <span>Prueba de Sonido (Opcional)</span>
                      </span>
                      <span className="font-mono text-[10px] text-[#f5dfa0] flex items-center gap-1 tabular-nums shrink-0">
                        <AudioWaveform className="w-3 h-3 text-[#c8a642]" />
                        {selectedSpeaker.voicePrint
                          ? `${selectedSpeaker.voicePrint.source === 'auto' ? 'Auto ' : ''}${selectedSpeaker.voicePrint.f0} Hz`
                          : 'Auto F0'}
                      </span>
                    </button>

                    {soundcheckOpen && (
                      <div className="pt-1 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={Boolean(recordingId && recordingId !== selectedSpeaker.id)}
                            onClick={() => handleRecordMic5s(selectedSpeaker.id)}
                            className={`px-2 py-1 rounded text-[11px] font-medium flex items-center gap-1 cursor-pointer ${
                              recordingId === selectedSpeaker.id
                                ? 'bg-red-500 text-white'
                                : 'bg-[#151a20] hover:bg-[#222933] text-[#cfd8e3] border border-white/10'
                            }`}
                          >
                            <Mic className="w-3 h-3" />
                            <span>
                              {recordingId === selectedSpeaker.id
                                ? `${recordCountdown}s`
                                : 'Grabar 5s'}
                            </span>
                          </button>
                          <button
                            type="button"
                            disabled={!activeBuffer}
                            onClick={() => handleCaptureSlice3s(selectedSpeaker.id)}
                            className="px-2 py-1 rounded text-[11px] font-medium bg-[#151a20] hover:bg-[#222933] text-[#cfd8e3] border border-white/10 disabled:opacity-40 flex items-center gap-1 cursor-pointer"
                          >
                            <Scissors className="w-3 h-3" />
                            <span>Recalibrar 3s</span>
                          </button>
                        </div>
                        <span className="text-[10px] text-[#7c8795]">
                          Reemplaza huella automática F0+MFCC
                        </span>
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>
          )}
        </section>

        {/* ACCORDION CARD 3: MEZCLA ESPACIAL BINAURAL HRTF */}
        <section className="rounded-lg bg-[#0c0f12] border border-white/[0.08] overflow-hidden">
          <button
            type="button"
            onClick={() => toggleCard('binaural')}
            aria-expanded={openCards.binaural}
            className="w-full px-3.5 py-2.5 flex items-center justify-between gap-2 bg-[#11151b] hover:bg-[#171d25] transition-colors cursor-pointer text-left"
          >
            <span className="flex items-center gap-2 text-xs font-semibold text-[#e8ecf1]">
              <Compass className="w-3.5 h-3.5 text-[#c8a642]" />
              <span>Mezcla Espacial Binaural HRTF</span>
            </span>
            <span className="flex items-center gap-2">
              <span className="font-mono text-[10px] text-[#9aa6b4] tabular-nums">
                {binauralCount > 0 ? `${binauralCount} HRTF` : 'Estéreo'}
              </span>
              {openCards.binaural ? (
                <ChevronDown className="w-4 h-4 text-[#8f9baa]" />
              ) : (
                <ChevronRight className="w-4 h-4 text-[#8f9baa]" />
              )}
            </span>
          </button>

          {openCards.binaural && (
            <div className="p-3.5 space-y-3 border-t border-white/[0.06]">
              {!selectedSpeaker ? (
                <p className="text-xs text-[#8f9baa]">
                  Importa un audio para ubicar cada personaje en el radar binaural 3D.
                </p>
              ) : (
                <>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs text-[#cfd8e3] flex items-center gap-1.5">
                      <span
                        className="w-2.5 h-2.5 rounded-full"
                        style={{backgroundColor: selectedSpeaker.color}}
                      />
                      <span className="font-medium truncate">{selectedSpeaker.name}</span>
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        onChangeBinaural(selectedSpeaker.id, {
                          ...selectedSpeaker.binaural,
                          enabled: !selectedSpeaker.binaural.enabled,
                        })
                      }
                      className={`px-2.5 py-1 rounded font-mono text-[10px] font-semibold cursor-pointer ${
                        selectedSpeaker.binaural.enabled
                          ? 'bg-[#c8a642] text-[#0c0f12]'
                          : 'bg-white/5 text-[#8f9baa] hover:text-white'
                      }`}
                    >
                      {selectedSpeaker.binaural.enabled ? 'HRTF ON' : 'ACTIVAR HRTF'}
                    </button>
                  </div>

                  <BinauralRadar3D
                    value={selectedSpeaker.binaural}
                    activeColor={selectedSpeaker.color}
                    activeLabel={selectedSpeaker.name}
                    otherSources={mapSpeakersToOtherSources(speakers, selectedSpeaker.id)}
                    onChange={(next) => onChangeBinaural(selectedSpeaker.id, next)}
                  />

                  <button
                    type="button"
                    disabled={!activeBuffer || exportingBinaural}
                    onClick={onExportBinaural24Bit}
                    className="w-full py-2 px-3 rounded-lg bg-[#151a20] hover:bg-[#1e252e] border border-[#c8a642]/50 text-xs font-semibold text-[#f5dfa0] disabled:opacity-40 flex items-center justify-center gap-2 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5 text-[#c8a642]" />
                    <span>
                      {exportingBinaural
                        ? 'Renderizando HRTF 48 kHz...'
                        : 'Exportar Binaural WAV (24-bit / 48 kHz)'}
                    </span>
                  </button>
                </>
              )}
            </div>
          )}
        </section>
      </div>
    </aside>
  );
};
