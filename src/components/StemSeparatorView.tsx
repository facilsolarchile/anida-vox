import React, {useEffect, useRef, useState} from 'react';
import {Compass, Download, Music4, Pause, Play, Sparkles, Volume2, VolumeX} from 'lucide-react';
import {BinauralPosition, StemTrack} from '../types';
import {
  audioBufferToWavBlob,
  createDemoMusicMixBuffer,
  getAudioContext,
  getNeuralTelemetrySnapshot,
  NeuralTelemetrySnapshot,
  renderBinauralStemsBuffer,
  separateMusicStems,
  subscribeNeuralTelemetry,
  triggerBlobDownload,
} from '../utils/audioDsp';
import {BinauralRadar3D} from './BinauralRadar3D';
import {StemStage3D} from './StemStage3D';

const DEFAULT_STEM_BINAURAL: Record<StemTrack['id'], BinauralPosition> = {
  voz: {enabled: false, azimuthDeg: 0, elevationDeg: 8, distanceM: 1.2},
  percusion: {enabled: false, azimuthDeg: -38, elevationDeg: -6, distanceM: 2.1},
  bajo: {enabled: false, azimuthDeg: 18, elevationDeg: -14, distanceM: 2.4},
  instrumental: {enabled: false, azimuthDeg: 48, elevationDeg: 6, distanceM: 2.8},
};

interface StemSeparatorViewProps {
  activeBuffer: AudioBuffer | null;
  onLogProject: (herramienta: string, duracion: number) => void;
}

export const StemSeparatorView: React.FC<StemSeparatorViewProps> = ({
  activeBuffer,
  onLogProject,
}) => {
  const [stems, setStems] = useState<StemTrack[]>([]);
  const [processing, setProcessing] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [sourceLabel, setSourceLabel] = useState('');
  const [binauralMap, setBinauralMap] = useState<Record<StemTrack['id'], BinauralPosition>>(
    DEFAULT_STEM_BINAURAL,
  );
  const [selectedStemId, setSelectedStemId] = useState<StemTrack['id']>('voz');
  const [exportingBinaural, setExportingBinaural] = useState(false);
  const [neuralTelemetry, setNeuralTelemetry] = useState<NeuralTelemetrySnapshot>(() =>
    getNeuralTelemetrySnapshot(),
  );

  const audioCtxRef = useRef<AudioContext | null>(null);
  const nodesRef = useRef<Array<{src: AudioBufferSourceNode; gain: GainNode}>>([]);

  const stopPlayback = () => {
    for (const n of nodesRef.current) {
      try {
        n.src.stop();
        n.src.disconnect();
        n.gain.disconnect();
      } catch {
        // Ignore already stopped
      }
    }
    nodesRef.current = [];
    setIsPlaying(false);
  };

  useEffect(() => {
    const unsub = subscribeNeuralTelemetry(setNeuralTelemetry);
    return () => {
      unsub();
      stopPlayback();
      audioCtxRef.current?.close().catch(() => {});
    };
  }, []);

  const musicSlot = neuralTelemetry.slots.music_sep;

  const runSeparation = async (buf: AudioBuffer, label: string) => {
    stopPlayback();
    setProcessing(true);
    setSourceLabel(label);
    try {
      const separated = await separateMusicStems(buf);
      setStems(separated);
      onLogProject('Separador Musical 3D (Stems)', buf.duration);
    } finally {
      setProcessing(false);
    }
  };

  const handleLoadDemoMusic = async () => {
    const ctx = getAudioContext();
    const demoBuf = createDemoMusicMixBuffer(ctx);
    await ctx.close();
    await runSeparation(demoBuf, 'Mezcla Musical Demo (110 BPM)');
  };

  const handleUseCurrentAudio = async () => {
    if (!activeBuffer) return;
    await runSeparation(activeBuffer, 'Audio cargado en estudio');
  };

  const updateStemGains = (updatedStems: StemTrack[]) => {
    const anySolo = updatedStems.some((s) => s.solo);
    nodesRef.current.forEach((node, idx) => {
      const st = updatedStems[idx];
      if (!st) return;
      const effective = st.muted || (anySolo && !st.solo) ? 0 : st.volume;
      node.gain.gain.setTargetAtTime(effective, audioCtxRef.current?.currentTime || 0, 0.02);
    });
  };

  const togglePlay = async () => {
    if (stems.length === 0) return;
    if (isPlaying) {
      stopPlayback();
      return;
    }

    const ctx = audioCtxRef.current || getAudioContext();
    audioCtxRef.current = ctx;
    if (ctx.state === 'suspended') await ctx.resume();

    const anySolo = stems.some((s) => s.solo);
    const created: Array<{src: AudioBufferSourceNode; gain: GainNode}> = [];
    const startAt = ctx.currentTime + 0.03;

    for (const stem of stems) {
      const src = ctx.createBufferSource();
      src.buffer = stem.buffer;
      src.loop = true;
      const gain = ctx.createGain();
      const effective = stem.muted || (anySolo && !stem.solo) ? 0 : stem.volume;
      gain.gain.value = effective;
      src.connect(gain);
      gain.connect(ctx.destination);
      src.start(startAt);
      created.push({src, gain});
    }

    nodesRef.current = created;
    setIsPlaying(true);
  };

  const handleUpdateStem = (id: StemTrack['id'], patch: Partial<StemTrack>) => {
    setStems((prev) => {
      const next = prev.map((s) => (s.id === id ? {...s, ...patch} : s));
      updateStemGains(next);
      return next;
    });
  };

  const handleDownloadStem = (stem: StemTrack) => {
    const blob = audioBufferToWavBlob(stem.buffer, 24);
    triggerBlobDownload(blob, `ANIDA_Stem_${stem.id}_24bit.wav`);
    onLogProject(`Descarga Stem: ${stem.name}`, stem.buffer.duration);
  };

  const handleExportBinauralMix = async () => {
    if (stems.length === 0) return;
    setExportingBinaural(true);
    try {
      const enabledMap = {
        ...binauralMap,
        voz: {...binauralMap.voz, enabled: true},
        percusion: {...binauralMap.percusion, enabled: true},
        bajo: {...binauralMap.bajo, enabled: true},
        instrumental: {...binauralMap.instrumental, enabled: true},
      };
      const mix = await renderBinauralStemsBuffer(stems, enabledMap, 48000);
      if (mix) {
        const blob = audioBufferToWavBlob(mix, 24);
        triggerBlobDownload(blob, 'ANIDA_Stems_Binaural_HRTF_24bit_48k.wav');
        onLogProject('Mezcla Binaural Stems HRTF 24-bit', mix.duration);
      }
    } finally {
      setExportingBinaural(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Top Action Bar */}
      <div className="rounded-xl bg-[#151a20] border border-white/[0.08] p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-[#e8ecf1]">
            Separador Musical 3D (4 Stems)
          </h2>
          <p className="text-xs text-[#8f9baa] mt-0.5">
            Descompone música mezclada en Voz Principal / Coros (diferencia de fase), Percusión,
            Bajo e Instrumental. Motor:{' '}
            <span className="font-mono text-[#c8a642]">
              {musicSlot.status === 'local'
                ? `UVR-MDX-NET Local (${musicSlot.fileName || '.onnx'})`
                : musicSlot.status === 'active'
                  ? 'UVR-MDX-NET-Inst_HQ_5 (R2 WASM)'
                  : 'DSP Mid/Side + Transientes (Respaldo)'}
            </span>
            {sourceLabel ? ` · Fuente activa: ${sourceLabel}` : ''}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {activeBuffer && (
            <button
              type="button"
              onClick={handleUseCurrentAudio}
              disabled={processing}
              className="px-3.5 py-2 rounded-lg bg-[#0c0f12] hover:bg-[#1c232b] border border-white/15 text-xs font-medium text-[#e8ecf1] flex items-center gap-2 cursor-pointer transition-colors disabled:opacity-50"
            >
              <Music4 className="w-4 h-4 text-[#c8a642]" />
              <span>Separar audio del estudio</span>
            </button>
          )}
          <button
            type="button"
            onClick={handleLoadDemoMusic}
            disabled={processing}
            className="px-4 py-2 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-semibold flex items-center gap-2 cursor-pointer transition-colors disabled:opacity-50"
          >
            <Sparkles className="w-4 h-4" />
            <span>{processing ? 'Separando pistas...' : 'Cargar Mezcla Musical Demo'}</span>
          </button>
        </div>
      </div>

      {/* 3D Stem Stage */}
      <StemStage3D stems={stems} isPlaying={isPlaying} />

      {/* Mixer & Download Cards */}
      {stems.length === 0 ? (
        <div className="rounded-xl bg-[#151a20] border border-white/[0.08] p-8 text-center">
          <p className="text-sm text-[#cfd8e3]">
            Carga una mezcla musical o utiliza la Mezcla Musical Demo para generar las 4 pistas
            separadas en 3D.
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <button
              type="button"
              onClick={togglePlay}
              className="px-4 py-2 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-semibold flex items-center gap-2 cursor-pointer"
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              <span>{isPlaying ? 'Detener Preescucha Stems' : 'Reproducir Mezcla de Stems'}</span>
            </button>
            <span className="font-mono text-xs text-[#8f9baa] tabular-nums">
              4 pistas · PCM 16-bit WAV
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {stems.map((stem) => (
              <div
                key={stem.id}
                className="rounded-xl bg-[#151a20] border border-white/[0.08] p-4 flex flex-col gap-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className="w-3 h-3 rounded-sm shrink-0"
                      style={{backgroundColor: stem.color}}
                    />
                    <span className="text-sm font-semibold text-[#e8ecf1] truncate">
                      {stem.name}
                    </span>
                  </div>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => handleUpdateStem(stem.id, {solo: !stem.solo})}
                      className={`w-7 h-7 rounded text-xs font-mono font-semibold cursor-pointer ${
                        stem.solo
                          ? 'bg-[#c8a642] text-[#0c0f12]'
                          : 'bg-[#0c0f12] text-[#8f9baa] hover:text-white'
                      }`}
                    >
                      S
                    </button>
                    <button
                      type="button"
                      onClick={() => handleUpdateStem(stem.id, {muted: !stem.muted})}
                      className={`w-7 h-7 rounded flex items-center justify-center cursor-pointer ${
                        stem.muted
                          ? 'bg-red-500/80 text-white'
                          : 'bg-[#0c0f12] text-[#8f9baa] hover:text-white'
                      }`}
                    >
                      {stem.muted ? (
                        <VolumeX className="w-3.5 h-3.5" />
                      ) : (
                        <Volume2 className="w-3.5 h-3.5" />
                      )}
                    </button>
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-xs text-[#8f9baa] mb-1">
                    <span>Volumen</span>
                    <span className="font-mono tabular-nums text-[#e8ecf1]">
                      {Math.round(stem.volume * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={stem.volume}
                    onChange={(e) => handleUpdateStem(stem.id, {volume: Number(e.target.value)})}
                    className="w-full accent-[#c8a642] cursor-pointer"
                  />
                </div>

                <button
                  type="button"
                  onClick={() => handleDownloadStem(stem)}
                  className="mt-auto py-2 px-3 rounded-lg bg-[#0c0f12] hover:bg-[#1e252e] border border-white/10 text-xs font-medium text-[#e8ecf1] flex items-center justify-center gap-1.5 cursor-pointer transition-colors"
                >
                  <Download className="w-3.5 h-3.5 text-[#c8a642]" />
                  <span>Descargar WAV</span>
                </button>
              </div>
            ))}
          </div>

          {/* 3D Binaural HRTF Stem Spatialization Radar */}
          <div className="rounded-xl bg-[#151a20] border border-white/[0.08] p-4 grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
            <div className="lg:col-span-5 space-y-2.5">
              <div className="flex items-center gap-2 text-sm font-semibold text-[#e8ecf1]">
                <Compass className="w-4 h-4 text-[#c8a642]" />
                <span>Espacializador Binaural 3D de Stems (HRTF)</span>
              </div>
              <p className="text-xs text-[#8f9baa]">
                Selecciona un stem y arrástralo en el radar para posicionar la mezcla en 360° con{' '}
                <span className="font-mono text-[#cfd8e3]">panningModel: HRTF</span>.
              </p>
              <div className="flex flex-wrap gap-1.5">
                {stems.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => setSelectedStemId(s.id)}
                    className={`px-2.5 py-1 rounded-md text-xs font-medium flex items-center gap-1.5 cursor-pointer border ${
                      selectedStemId === s.id
                        ? 'bg-[#1e252e] border-[#c8a642] text-[#f5dfa0]'
                        : 'bg-[#0c0f12] border-white/10 text-[#9aa6b4] hover:text-white'
                    }`}
                  >
                    <span className="w-2 h-2 rounded-full" style={{backgroundColor: s.color}} />
                    <span>{s.name}</span>
                  </button>
                ))}
              </div>
              <button
                type="button"
                disabled={exportingBinaural}
                onClick={handleExportBinauralMix}
                className="px-3.5 py-2 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-semibold flex items-center gap-2 cursor-pointer disabled:opacity-50"
              >
                <Download className="w-4 h-4" />
                <span>
                  {exportingBinaural
                    ? 'Renderizando Binaural 48 kHz...'
                    : 'Exportar Mezcla Stems Binaural (24-bit / 48 kHz)'}
                </span>
              </button>
            </div>

            <div className="lg:col-span-7">
              {(() => {
                const activeStem = stems.find((s) => s.id === selectedStemId) || stems[0];
                if (!activeStem) return null;
                return (
                  <BinauralRadar3D
                    value={binauralMap[activeStem.id]}
                    activeColor={activeStem.color}
                    activeLabel={activeStem.name}
                    otherSources={stems
                      .filter((s) => s.id !== activeStem.id)
                      .map((s) => ({
                        id: s.id,
                        name: s.name,
                        color: s.color,
                        binaural: {...binauralMap[s.id], enabled: true},
                      }))}
                    onChange={(next) =>
                      setBinauralMap((prev) => ({...prev, [activeStem.id]: next}))
                    }
                  />
                );
              })()}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
