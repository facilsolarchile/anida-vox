import React, {useRef, useState} from 'react';
import {
  ArrowDown,
  ArrowUp,
  AudioWaveform,
  Download,
  Headphones,
  Mic,
  Plus,
  Scissors,
  SlidersHorizontal,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import {SpeakerCharacter, VoiceFingerprint} from '../types';
import {extractVoiceFingerprintFromBuffer, getAudioContext} from '../utils/audioDsp';

interface SpeakersPanelProps {
  speakers: SpeakerCharacter[];
  activeBuffer: AudioBuffer | null;
  currentTime: number;
  selectedSpeakerId: string | null;
  exportingSpeakerId: string | null;
  onAddSpeaker: () => void;
  onRenameSpeaker: (id: string, name: string) => void;
  onReorderSpeaker: (id: string, direction: -1 | 1) => void;
  onRemoveSpeaker: (id: string) => void;
  onToggleMute: (id: string) => void;
  onToggleSolo: (id: string) => void;
  onChangeGain: (id: string, gain: number) => void;
  onChangeSelectivity: (id: string, val: number) => void;
  onChangeAttenuationDb: (id: string, db: number) => void;
  onChangeReleaseMs: (id: string, ms: number) => void;
  onSelectSpeakerColor: (id: string) => void;
  onUpdateVoicePrint: (id: string, vp: VoiceFingerprint) => void;
  onDownloadSpeakerWav: (id: string) => void;
}

export const SpeakersPanel: React.FC<SpeakersPanelProps> = ({
  speakers,
  activeBuffer,
  currentTime,
  selectedSpeakerId,
  exportingSpeakerId,
  onAddSpeaker,
  onRenameSpeaker,
  onReorderSpeaker,
  onRemoveSpeaker,
  onToggleMute,
  onToggleSolo,
  onChangeGain,
  onChangeSelectivity,
  onChangeAttenuationDb,
  onChangeReleaseMs,
  onSelectSpeakerColor,
  onUpdateVoicePrint,
  onDownloadSpeakerWav,
}) => {
  const [recordingId, setRecordingId] = useState<string | null>(null);
  const [recordCountdown, setRecordCountdown] = useState(0);
  const [micError, setMicError] = useState('');
  const [expandedDspIds, setExpandedDspIds] = useState<Record<string, boolean>>({});
  const timerRef = useRef<number | null>(null);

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
        if (left <= 0 && recorder.state === 'recording') {
          recorder.stop();
        }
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

  const toggleDspPanel = (id: string) => {
    setExpandedDspIds((prev) => ({...prev, [id]: !prev[id]}));
  };

  return (
    <div className="rounded-xl bg-[#151a20] border border-white/[0.08] p-4 flex flex-col gap-3">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[#e8ecf1]">
            Personajes y Aislamiento STFT
          </h2>
          <p className="text-xs text-[#8f9baa]">
            Aísla voces con máscara espectral y descarga pistas individuales.
          </p>
        </div>
        <button
          type="button"
          onClick={onAddSpeaker}
          className="px-3 py-1.5 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap shrink-0"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>Agregar Personaje</span>
        </button>
      </div>

      {micError && (
        <div className="text-xs text-amber-300 bg-amber-950/40 border border-amber-500/30 rounded-lg px-3 py-2">
          {micError}
        </div>
      )}

      <div className="space-y-2.5 max-h-[520px] overflow-y-auto pr-1">
        {speakers.map((sp, idx) => {
          const isSelected = selectedSpeakerId === sp.id;
          const isRecording = recordingId === sp.id;
          const isExporting = exportingSpeakerId === sp.id;
          const showFineDsp = Boolean(expandedDspIds[sp.id] || sp.solo || isSelected);
          const wienerP = (1 + (sp.vocalSelectivity / 100) * 3).toFixed(1);

          return (
            <div
              key={sp.id}
              className={`rounded-lg p-3 border transition-colors ${
                sp.solo
                  ? 'bg-[#1f262f] border-[#c8a642]'
                  : isSelected
                    ? 'bg-[#1d242d] border-[#c8a642]/70'
                    : 'bg-[#0c0f12] border-white/[0.07]'
              }`}
            >
              <div className="flex items-center gap-2">
                {/* Color Swatch Selector */}
                <button
                  type="button"
                  onClick={() => onSelectSpeakerColor(sp.id)}
                  title="Seleccionar constelación 3D de este personaje"
                  className="w-5 h-5 rounded-md shrink-0 border border-white/25 cursor-pointer transition-transform hover:scale-110"
                  style={{backgroundColor: sp.color}}
                  aria-label={`Seleccionar constelación de ${sp.name}`}
                />

                <input
                  type="text"
                  value={sp.name}
                  onChange={(e) => onRenameSpeaker(sp.id, e.target.value)}
                  className="flex-1 min-w-0 bg-transparent border-b border-transparent focus:border-[#c8a642] text-xs font-semibold text-[#e8ecf1] py-0.5 focus:outline-none"
                />

                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    onClick={() => onToggleSolo(sp.id)}
                    className={`w-6 h-6 rounded text-[11px] font-mono font-semibold cursor-pointer transition-colors ${
                      sp.solo
                        ? 'bg-[#c8a642] text-[#0c0f12]'
                        : 'bg-[#151a20] text-[#8f9baa] hover:text-white'
                    }`}
                    title="Escuchar solo este personaje"
                  >
                    S
                  </button>
                  <button
                    type="button"
                    onClick={() => onToggleMute(sp.id)}
                    className={`w-6 h-6 rounded flex items-center justify-center cursor-pointer transition-colors ${
                      sp.muted
                        ? 'bg-red-500/80 text-white'
                        : 'bg-[#151a20] text-[#8f9baa] hover:text-white'
                    }`}
                    title="Silenciar"
                  >
                    {sp.muted ? (
                      <VolumeX className="w-3.5 h-3.5" />
                    ) : (
                      <Volume2 className="w-3.5 h-3.5" />
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => onReorderSpeaker(sp.id, -1)}
                    disabled={idx === 0}
                    className="w-6 h-6 rounded bg-[#151a20] text-[#8f9baa] hover:text-white disabled:opacity-30 flex items-center justify-center cursor-pointer"
                    title="Subir"
                  >
                    <ArrowUp className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    onClick={() => onReorderSpeaker(sp.id, 1)}
                    disabled={idx === speakers.length - 1}
                    className="w-6 h-6 rounded bg-[#151a20] text-[#8f9baa] hover:text-white disabled:opacity-30 flex items-center justify-center cursor-pointer"
                    title="Bajar"
                  >
                    <ArrowDown className="w-3 h-3" />
                  </button>
                  {speakers.length > 1 && (
                    <button
                      type="button"
                      onClick={() => onRemoveSpeaker(sp.id)}
                      className="w-6 h-6 rounded bg-[#151a20] text-[#8f9baa] hover:text-red-400 flex items-center justify-center cursor-pointer"
                      title="Eliminar personaje"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  )}
                </div>
              </div>

              {/* Isolate Live & Individual WAV Export Actions */}
              <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  disabled={!activeBuffer}
                  onClick={() => onToggleSolo(sp.id)}
                  className={`flex-1 min-w-[130px] px-2.5 py-1.5 rounded-md text-[11px] font-semibold flex items-center justify-center gap-1.5 transition-colors cursor-pointer disabled:opacity-40 ${
                    sp.solo
                      ? 'bg-[#c8a642] text-[#0c0f12]'
                      : 'bg-[#151a20] hover:bg-[#222933] text-[#e8ecf1] border border-white/10'
                  }`}
                >
                  <Headphones className="w-3.5 h-3.5" />
                  <span>{sp.solo ? 'Aislado en Vivo' : 'Escuchar solo este'}</span>
                </button>
                <button
                  type="button"
                  disabled={!activeBuffer || isExporting}
                  onClick={() => onDownloadSpeakerWav(sp.id)}
                  title="Renderizar con máscara espectral + atenuación de turnos y descargar WAV"
                  className="px-2.5 py-1.5 rounded-md text-[11px] font-semibold bg-[#151a20] hover:bg-[#222933] text-[#f5dfa0] border border-[#c8a642]/40 disabled:opacity-40 flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5 text-[#c8a642]" />
                  <span>{isExporting ? 'Exportando...' : '.WAV Aislado'}</span>
                </button>
              </div>

              {/* Gain Slider */}
              <div className="mt-2.5 flex items-center gap-2">
                <span className="text-[11px] text-[#7c8795] w-10">Nivel</span>
                <input
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.05}
                  value={sp.gain}
                  onChange={(e) => onChangeGain(sp.id, Number(e.target.value))}
                  className="flex-1 accent-[#c8a642] cursor-pointer"
                />
                <span className="font-mono text-[11px] text-[#cfd8e3] w-10 text-right tabular-nums">
                  {Math.round(sp.gain * 100)}%
                </span>
              </div>

              {/* Voice Sound Check Controls & Fine DSP Toggle */}
              <div className="mt-2.5 pt-2 border-t border-white/[0.06] flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={Boolean(recordingId && !isRecording)}
                    onClick={() => handleRecordMic5s(sp.id)}
                    className={`px-2 py-1 rounded text-[11px] font-medium flex items-center gap-1 cursor-pointer transition-colors ${
                      isRecording
                        ? 'bg-red-500 text-white'
                        : 'bg-[#151a20] hover:bg-[#222933] text-[#cfd8e3] border border-white/10'
                    }`}
                  >
                    <Mic className="w-3 h-3" />
                    <span>{isRecording ? `${recordCountdown}s` : 'Grabar 5s'}</span>
                  </button>
                  <button
                    type="button"
                    disabled={!activeBuffer}
                    onClick={() => handleCaptureSlice3s(sp.id)}
                    title="Capturar 3 segundos limpios desde el cabezal actual"
                    className="px-2 py-1 rounded text-[11px] font-medium bg-[#151a20] hover:bg-[#222933] text-[#cfd8e3] border border-white/10 disabled:opacity-40 flex items-center gap-1 cursor-pointer transition-colors"
                  >
                    <Scissors className="w-3 h-3" />
                    <span>Muestra 3s</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => toggleDspPanel(sp.id)}
                    className={`px-2 py-1 rounded text-[11px] font-medium flex items-center gap-1 cursor-pointer transition-colors border ${
                      showFineDsp
                        ? 'bg-[#c8a642]/15 border-[#c8a642]/50 text-[#f5dfa0]'
                        : 'bg-[#151a20] border-white/10 text-[#9aa6b4] hover:text-white'
                    }`}
                  >
                    <SlidersHorizontal className="w-3 h-3" />
                    <span>Ajuste Fino</span>
                  </button>
                </div>

                <div className="flex items-center gap-1 text-[11px] font-mono text-[#8f9baa] tabular-nums">
                  <AudioWaveform className="w-3 h-3 text-[#c8a642]" />
                  <span>
                    {sp.voicePrint ? `F0 ${sp.voicePrint.f0} Hz` : 'Auto-diarización'}
                  </span>
                </div>
              </div>

              {/* 3 Real-Time Precision DSP Sliders */}
              {showFineDsp && (
                <div className="mt-2.5 pt-2.5 border-t border-white/[0.06] space-y-2 bg-[#151a20]/60 rounded-lg p-2.5">
                  <div>
                    <div className="flex items-center justify-between text-[11px] mb-0.5">
                      <span className="text-[#b8c2ce]">Selectividad Huella Vocal</span>
                      <span className="font-mono text-[#f5dfa0] tabular-nums">
                        {sp.vocalSelectivity}% (p={wienerP})
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      value={sp.vocalSelectivity}
                      onChange={(e) => onChangeSelectivity(sp.id, Number(e.target.value))}
                      className="w-full accent-[#c8a642] cursor-pointer"
                    />
                  </div>

                  <div>
                    <div className="flex items-center justify-between text-[11px] mb-0.5">
                      <span className="text-[#b8c2ce]">Atenuación Turnos Ajenos</span>
                      <span className="font-mono text-[#f5dfa0] tabular-nums">
                        {sp.otherTurnAttenuationDb <= -60
                          ? 'Silencio total (0.0)'
                          : `${sp.otherTurnAttenuationDb} dB`}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-60}
                      max={-12}
                      step={1}
                      value={sp.otherTurnAttenuationDb}
                      onChange={(e) => onChangeAttenuationDb(sp.id, Number(e.target.value))}
                      className="w-full accent-[#c8a642] cursor-pointer"
                    />
                  </div>

                  <div>
                    <div className="flex items-center justify-between text-[11px] mb-0.5">
                      <span className="text-[#b8c2ce]">Suavizado / Release</span>
                      <span className="font-mono text-[#f5dfa0] tabular-nums">
                        {sp.releaseMs} ms
                      </span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={200}
                      step={5}
                      value={sp.releaseMs}
                      onChange={(e) => onChangeReleaseMs(sp.id, Number(e.target.value))}
                      className="w-full accent-[#c8a642] cursor-pointer"
                    />
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
