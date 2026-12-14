import React, {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Download,
  ExternalLink,
  Film,
  FolderUp,
  Pause,
  Play,
  Save,
  Sliders,
  Sparkles,
  Square,
  Upload,
} from 'lucide-react';
import {AdminModal} from './components/AdminModal';
import {ManualModal} from './components/ManualModal';
import {SpeakersPanel} from './components/SpeakersPanel';
import {StemSeparatorView} from './components/StemSeparatorView';
import {SurgicalTimeline} from './components/SurgicalTimeline';
import {ToolsSuiteView} from './components/ToolsSuiteView';
import {VolumetricCloud3D} from './components/VolumetricCloud3D';
import {WelcomeModal} from './components/WelcomeModal';
import {
  AudioPoint3D,
  CleanupSettings,
  EcosystemConfig,
  ENVIRONMENT_OPTIONS,
  EnvironmentType,
  FPS_OPTIONS,
  FpsOption,
  MonitorMode,
  SpeakerCharacter,
  StudioTab,
  ToolMode3D,
  UserSession,
  VoiceFingerprint,
} from './types';
import {
  DEFAULT_ECOSYSTEM_LINKS,
  fetchEcosystemConfig,
  getSavedUserSession,
  logProjectMetricSilently,
} from './utils/api';
import {
  audioBufferToWavBlob,
  createDemoMultispeakerBuffer,
  decodeMediaFileToAudioBuffer,
  extractAudioPoints3D,
  extractAudioPoints3DWithNeural,
  getAudioContext,
  getNeuralTelemetrySnapshot,
  loadLocalOnnxModel,
  NeuralSlotKey,
  NeuralTelemetrySnapshot,
  probeR2NeuralModels,
  renderCleanedAudioBuffer,
  renderIsolatedSpeakerBuffer,
  SPEAKER_PALETTE,
  subscribeNeuralTelemetry,
  triggerBlobDownload,
} from './utils/audioDsp';
import {ManualKind} from './utils/pdfManual';
import {formatTimecode, stepByFrames} from './utils/timecode';

const INITIAL_SPEAKERS: SpeakerCharacter[] = [
  {
    id: 'spk-1',
    name: 'Hablante 1 (Moderador)',
    color: SPEAKER_PALETTE[0],
    muted: false,
    solo: false,
    gain: 1.0,
    vocalSelectivity: 55,
    otherTurnAttenuationDb: -48,
    releaseMs: 50,
    voicePrint: null,
  },
  {
    id: 'spk-2',
    name: 'Hablante 2 (Invitada)',
    color: SPEAKER_PALETTE[1],
    muted: false,
    solo: false,
    gain: 1.0,
    vocalSelectivity: 55,
    otherTurnAttenuationDb: -48,
    releaseMs: 50,
    voicePrint: null,
  },
  {
    id: 'spk-3',
    name: 'Hablante 3 (Panelista)',
    color: SPEAKER_PALETTE[2],
    muted: false,
    solo: false,
    gain: 1.0,
    vocalSelectivity: 55,
    otherTurnAttenuationDb: -48,
    releaseMs: 50,
    voicePrint: null,
  },
];

export default function App() {
  // User session & Ecosystem links
  const [userSession, setUserSession] = useState<UserSession | null>(() => getSavedUserSession());
  const [ecosystemConfig, setEcosystemConfig] = useState<EcosystemConfig>({
    links: DEFAULT_ECOSYSTEM_LINKS,
  });

  // Modals (hidden admin trigger via triple click or 3s hold on logo)
  const [manualOpen, setManualOpen] = useState(false);
  const [manualKind, setManualKind] = useState<ManualKind>('rapido');
  const [adminOpen, setAdminOpen] = useState(false);
  const logoHoldTimerRef = useRef<number | null>(null);
  const logoClickTimestampsRef = useRef<number[]>([]);

  // Studio Tab & Project Metadata
  const [activeTab, setActiveTab] = useState<StudioTab>('vox3d');
  const [projectTitle, setProjectTitle] = useState('Escena');
  const [fps, setFps] = useState<FpsOption>('24');
  const [environment, setEnvironment] = useState<EnvironmentType>('Estudio / Set');
  const [cleanup, setCleanup] = useState<CleanupSettings>({
    boomThump: true,
    lavalierRustle: true,
    windPop: false,
    electricalHum: true,
    deReverb: true,
  });

  // Media & Buffers
  const [mediaFileName, setMediaFileName] = useState('');
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [originalBuffer, setOriginalBuffer] = useState<AudioBuffer | null>(null);
  const [cleanedBuffer, setCleanedBuffer] = useState<AudioBuffer | null>(null);
  const [abMode, setAbMode] = useState<'limpio' | 'original'>('limpio');
  const [monitorMode, setMonitorMode] = useState<MonitorMode>('audifonos');
  const [processingDsp, setProcessingDsp] = useState(false);
  const [statusNotice, setStatusNotice] = useState('');

  // Transport State
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const playbackCtxRef = useRef<AudioContext | null>(null);
  const playbackSrcRef = useRef<AudioBufferSourceNode | null>(null);
  const playbackStartCtxTimeRef = useRef(0);
  const playbackOffsetRef = useRef(0);
  const rafTransportRef = useRef(0);

  // Speakers, 3D Points & Undo History
  const [speakers, setSpeakers] = useState<SpeakerCharacter[]>(INITIAL_SPEAKERS);
  const [points, setPoints] = useState<AudioPoint3D[]>([]);
  const [undoStack, setUndoStack] = useState<AudioPoint3D[][]>([]);
  const [selectedPointIds, setSelectedPointIds] = useState<Set<number>>(new Set());
  const [selectedSpeakerId, setSelectedSpeakerId] = useState<string | null>(null);
  const [exportingSpeakerId, setExportingSpeakerId] = useState<string | null>(null);
  const [toolMode, setToolMode] = useState<ToolMode3D>('orbit');
  const [lifetimeSeconds, setLifetimeSeconds] = useState(2.2);

  // Neural ONNX R2 / Local WASM Engine Telemetry
  const [neuralTelemetry, setNeuralTelemetry] = useState<NeuralTelemetrySnapshot>(() =>
    getNeuralTelemetrySnapshot(),
  );
  const [onnxLoaderOpen, setOnnxLoaderOpen] = useState(false);
  const [onnxTargetSlot, setOnnxTargetSlot] = useState<NeuralSlotKey>('speech_sep');
  const [onnxLoadingLocal, setOnnxLoadingLocal] = useState(false);

  // Fetch dynamic ANIDA Web & ANIDA 360 URLs + probe ONNX R2 models on mount
  useEffect(() => {
    fetchEcosystemConfig().then(setEcosystemConfig);
    const unsubscribe = subscribeNeuralTelemetry(setNeuralTelemetry);
    probeR2NeuralModels();
    return unsubscribe;
  }, []);

  // Re-extract 3D points whenever originalBuffer or speaker voiceprints change
  const voicePrintSignature = useMemo(
    () =>
      speakers
        .map((s) => `${s.id}:${s.voicePrint ? `${s.voicePrint.f0}-${s.voicePrint.centroid}` : 'auto'}`)
        .join('|'),
    [speakers],
  );

  const neuralAnalysisVersion = `${neuralTelemetry.slots.denoise.status}:${neuralTelemetry.slots.denoise.fileName || ''}|${neuralTelemetry.slots.vad.status}:${neuralTelemetry.slots.vad.fileName || ''}`;

  useEffect(() => {
    if (!originalBuffer) {
      setPoints([]);
      return;
    }
    let cancelled = false;
    // Instant sync extraction so 3D stage paints immediately
    const syncExtracted = extractAudioPoints3D(originalBuffer, speakers);
    setPoints(syncExtracted);
    setUndoStack([]);
    setSelectedPointIds(new Set());

    // Upgrade with ONNX Denoise + Silero VAD if available in R2 or loaded locally
    extractAudioPoints3DWithNeural(originalBuffer, speakers).then((neuralPts) => {
      if (!cancelled && neuralPts.length > 0) {
        setPoints(neuralPts);
      }
    });

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [originalBuffer, voicePrintSignature, neuralAnalysisVersion]);

  const neuralSpeechVersion = `${neuralTelemetry.slots.speech_sep.status}:${neuralTelemetry.slots.speech_sep.fileName || ''}|${neuralTelemetry.slots.denoise.status}:${neuralTelemetry.slots.denoise.fileName || ''}`;

  // Re-render cleaned Web Audio DSP / Neural buffer (debounced 120ms for smooth slider interaction)
  useEffect(() => {
    if (!originalBuffer) {
      setCleanedBuffer(null);
      return;
    }
    let cancelled = false;
    setProcessingDsp(true);
    const timer = window.setTimeout(() => {
      renderCleanedAudioBuffer(originalBuffer, environment, cleanup, points, speakers)
        .then((buf) => {
          if (!cancelled) setCleanedBuffer(buf);
        })
        .finally(() => {
          if (!cancelled) setProcessingDsp(false);
        });
    }, 120);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [originalBuffer, environment, cleanup, points, speakers, neuralSpeechVersion]);

  // Playback Transport Control
  const stopAudioEngine = useCallback(() => {
    cancelAnimationFrame(rafTransportRef.current);
    if (playbackSrcRef.current) {
      try {
        playbackSrcRef.current.stop();
        playbackSrcRef.current.disconnect();
      } catch {
        // Ignore
      }
      playbackSrcRef.current = null;
    }
    if (videoRef.current && !videoRef.current.paused) {
      videoRef.current.pause();
    }
    setIsPlaying(false);
  }, []);

  const startPlaybackFrom = useCallback(
    async (startOffset: number) => {
      const targetBuf =
        abMode === 'original' ? originalBuffer : cleanedBuffer || originalBuffer;
      if (!targetBuf) return;

      stopAudioEngine();
      const ctx = playbackCtxRef.current || getAudioContext();
      playbackCtxRef.current = ctx;
      if (ctx.state === 'suspended') await ctx.resume();

      const clampedOffset = Math.max(0, Math.min(targetBuf.duration - 0.05, startOffset));
      const src = ctx.createBufferSource();
      src.buffer = targetBuf;

      // Monitor Check filter chain
      let node: AudioNode = src;
      if (monitorMode === 'celular') {
        const hp = ctx.createBiquadFilter();
        hp.type = 'highpass';
        hp.frequency.value = 340;
        const lp = ctx.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.value = 3400;
        node.connect(hp);
        hp.connect(lp);
        node = lp;
      } else if (monitorMode === 'televisor') {
        const hp = ctx.createBiquadFilter();
        hp.type = 'highpass';
        hp.frequency.value = 120;
        const lp = ctx.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.value = 10000;
        node.connect(hp);
        hp.connect(lp);
        node = lp;
      } else if (monitorMode === 'mono') {
        const splitter = ctx.createChannelSplitter(2);
        const merger = ctx.createChannelMerger(2);
        const gainL = ctx.createGain();
        const gainR = ctx.createGain();
        gainL.gain.value = 0.5;
        gainR.gain.value = 0.5;
        node.connect(splitter);
        splitter.connect(gainL, 0);
        splitter.connect(gainR, 1);
        gainL.connect(merger, 0, 0);
        gainL.connect(merger, 0, 1);
        gainR.connect(merger, 0, 0);
        gainR.connect(merger, 0, 1);
        node = merger;
      }

      node.connect(ctx.destination);
      playbackSrcRef.current = src;
      playbackStartCtxTimeRef.current = ctx.currentTime;
      playbackOffsetRef.current = clampedOffset;

      src.onended = () => {
        // Only reset if reached natural end
        if (playbackSrcRef.current === src) {
          cancelAnimationFrame(rafTransportRef.current);
          setIsPlaying(false);
          setCurrentTime(0);
          if (videoRef.current) {
            videoRef.current.pause();
            videoRef.current.currentTime = 0;
          }
        }
      };

      src.start(0, clampedOffset);
      if (videoRef.current) {
        videoRef.current.muted = true; // Web Audio handles A/B & Monitor Check
        videoRef.current.currentTime = clampedOffset;
        videoRef.current.play().catch(() => {});
      }
      setIsPlaying(true);

      const updateTick = () => {
        if (!playbackCtxRef.current || !playbackSrcRef.current) return;
        const elapsed = playbackCtxRef.current.currentTime - playbackStartCtxTimeRef.current;
        const t = playbackOffsetRef.current + elapsed;
        if (t >= targetBuf.duration) {
          stopAudioEngine();
          setCurrentTime(0);
          return;
        }
        setCurrentTime(t);
        rafTransportRef.current = requestAnimationFrame(updateTick);
      };
      rafTransportRef.current = requestAnimationFrame(updateTick);
    },
    [abMode, cleanedBuffer, monitorMode, originalBuffer, stopAudioEngine],
  );

  // Hot-swap audio when A/B mode, Monitor Mode, or newly isolated cleanedBuffer updates while playing
  useEffect(() => {
    if (isPlaying) {
      startPlaybackFrom(currentTime);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [abMode, monitorMode, cleanedBuffer]);

  useEffect(() => {
    return () => {
      stopAudioEngine();
      playbackCtxRef.current?.close().catch(() => {});
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [stopAudioEngine, videoUrl]);

  const handleSeek = (newTime: number) => {
    const dur = originalBuffer?.duration || 0;
    const clamped = Math.max(0, Math.min(dur, newTime));
    setCurrentTime(clamped);
    if (videoRef.current) videoRef.current.currentTime = clamped;
    if (isPlaying) startPlaybackFrom(clamped);
  };

  // Load local video or audio file
  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopAudioEngine();
    setStatusNotice(`Decodificando ${file.name}...`);

    try {
      const ctx = getAudioContext();
      const decoded = await decodeMediaFileToAudioBuffer(file, ctx);
      await ctx.close();

      if (videoUrl) URL.revokeObjectURL(videoUrl);
      const isVideo = /\.(mp4|mov|webm|mkv)$/i.test(file.name) || file.type.startsWith('video/');
      setVideoUrl(isVideo ? URL.createObjectURL(file) : null);

      setMediaFileName(file.name);
      setProjectTitle(file.name.replace(/\.[^/.]+$/, ''));
      setOriginalBuffer(decoded);
      setCurrentTime(0);
      setStatusNotice(`Cargado: ${file.name} (${decoded.duration.toFixed(1)}s)`);
    } catch {
      setStatusNotice('No se pudo decodificar el archivo multimedia. Prueba con WAV, MP3 o MP4.');
    }
  };

  // Load built-in multi-speaker demo scene
  const handleLoadDemoScene = async () => {
    stopAudioEngine();
    const ctx = getAudioContext();
    const demo = createDemoMultispeakerBuffer(ctx);
    await ctx.close();

    if (videoUrl) {
      URL.revokeObjectURL(videoUrl);
      setVideoUrl(null);
    }
    setMediaFileName('Escena_Demo_44kHz.wav');
    setProjectTitle('Escena');
    setSpeakers(INITIAL_SPEAKERS);
    setOriginalBuffer(demo);
    setCurrentTime(0);
    setStatusNotice('Escena demo de 3 hablantes con artefactos de rodaje cargada.');
  };

  // Speaker Management (Unlimited characters)
  const handleAddSpeaker = () => {
    const idx = speakers.length;
    const next: SpeakerCharacter = {
      id: `spk-${Date.now()}`,
      name: `Personaje ${idx + 1}`,
      color: SPEAKER_PALETTE[idx % SPEAKER_PALETTE.length],
      muted: false,
      solo: false,
      gain: 1.0,
      vocalSelectivity: 55,
      otherTurnAttenuationDb: -48,
      releaseMs: 50,
      voicePrint: null,
    };
    setSpeakers((prev) => [...prev, next]);
  };

  const handleRenameSpeaker = (id: string, name: string) => {
    setSpeakers((prev) => prev.map((s) => (s.id === id ? {...s, name} : s)));
  };

  const handleReorderSpeaker = (id: string, dir: -1 | 1) => {
    setSpeakers((prev) => {
      const idx = prev.findIndex((s) => s.id === id);
      const target = idx + dir;
      if (idx < 0 || target < 0 || target >= prev.length) return prev;
      const copy = [...prev];
      const [item] = copy.splice(idx, 1);
      copy.splice(target, 0, item);
      return copy;
    });
  };

  const handleRemoveSpeaker = (id: string) => {
    if (speakers.length <= 1) return;
    const fallbackId = speakers.find((s) => s.id !== id)?.id || '';
    setSpeakers((prev) => prev.filter((s) => s.id !== id));
    setPoints((prev) =>
      prev.map((p) => (p.speakerId === id ? {...p, speakerId: fallbackId} : p)),
    );
  };

  const handleSelectSpeakerColor = (speakerId: string) => {
    setSelectedSpeakerId((prev) => (prev === speakerId ? null : speakerId));
    const matching = new Set(
      points.filter((p) => p.speakerId === speakerId && !p.erased).map((p) => p.id),
    );
    setSelectedPointIds(matching);
  };

  const handleUpdateVoicePrint = (id: string, vp: VoiceFingerprint) => {
    setSpeakers((prev) => prev.map((s) => (s.id === id ? {...s, voicePrint: vp} : s)));
    setStatusNotice(`Huella vocal F0=${vp.f0} Hz registrada (${vp.source}).`);
  };

  // Undo & Point Editing (Reassign / Erase)
  const pushUndoSnapshot = useCallback((snapshot: AudioPoint3D[]) => {
    setUndoStack((prev) => [...prev.slice(-24), snapshot]);
  }, []);

  const handleUndo = useCallback(() => {
    setUndoStack((prev) => {
      if (prev.length === 0) return prev;
      const last = prev[prev.length - 1];
      setPoints(last);
      return prev.slice(0, -1);
    });
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        handleUndo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo]);

  const handleErasePoints = (ids: number[]) => {
    if (ids.length === 0) return;
    const idSet = new Set(ids);
    pushUndoSnapshot(points);
    setPoints((prev) => prev.map((p) => (idSet.has(p.id) ? {...p, erased: true} : p)));
    setSelectedPointIds((prev) => {
      const next = new Set(prev);
      ids.forEach((id) => next.delete(id));
      return next;
    });
  };

  const handleReassignPoints = (targetSpeakerId: string) => {
    if (selectedPointIds.size === 0) return;
    pushUndoSnapshot(points);
    setPoints((prev) =>
      prev.map((p) =>
        selectedPointIds.has(p.id) ? {...p, speakerId: targetSpeakerId, erased: false} : p,
      ),
    );
    const sp = speakers.find((s) => s.id === targetSpeakerId);
    setStatusNotice(
      `${selectedPointIds.size} puntos reasignados a ${sp?.name || 'personaje'}.`,
    );
    setSelectedPointIds(new Set());
  };

  // Log metric helper with active DSP filters
  const logMetric = useCallback(
    (herramienta: string, duracionSec?: number) => {
      const activeFilters: string[] = [];
      if (cleanup.boomThump) activeFilters.push('Golpes de Boom');
      if (cleanup.lavalierRustle) activeFilters.push('Roce Lavalier');
      if (cleanup.windPop) activeFilters.push('Viento / Popping');
      if (cleanup.electricalHum) activeFilters.push('Zumbido 50/60 Hz');
      if (cleanup.deReverb) activeFilters.push('De-Reverb');

      logProjectMetricSilently({
        titulo: projectTitle,
        duracion_segundos: duracionSec ?? (originalBuffer?.duration || 0),
        fps,
        cantidad_personajes: speakers.length,
        herramienta_usada: herramienta,
        filtros_activos: activeFilters,
        entorno: environment,
        correo_usuario: userSession?.correo || 'invitado@anida.cl',
      });
    },
    [cleanup, environment, fps, originalBuffer, projectTitle, speakers.length, userSession],
  );

  const handleExportCleanWav = () => {
    const buf = cleanedBuffer || originalBuffer;
    if (!buf) return;
    const blob = audioBufferToWavBlob(buf);
    triggerBlobDownload(blob, `${projectTitle.replace(/\s+/g, '_')}_Limpio_ANIDA.wav`);
    logMetric('Exportación Limpia WAV 3DX', buf.duration);
    setStatusNotice('Proyecto limpio exportado en WAV 16-bit y registrado en bitácora.');
  };

  const handleDownloadSpeakerWav = async (speakerId: string) => {
    if (!originalBuffer) return;
    const sp = speakers.find((s) => s.id === speakerId);
    if (!sp) return;
    setExportingSpeakerId(speakerId);
    setStatusNotice(`Aislando a ${sp.name} con máscara espectral STFT...`);
    try {
      const isolatedBuf = await renderIsolatedSpeakerBuffer(
        originalBuffer,
        speakerId,
        environment,
        cleanup,
        points,
        speakers,
      );
      const blob = audioBufferToWavBlob(isolatedBuf);
      const safeName = sp.name.replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '_');
      triggerBlobDownload(blob, `${projectTitle.replace(/\s+/g, '_')}_${safeName}_Aislado.wav`);
      logMetric(`Aislamiento WAV (${sp.name})`, isolatedBuf.duration);
      setStatusNotice(`Pista aislada de ${sp.name} descargada en WAV.`);
    } finally {
      setExportingSpeakerId(null);
    }
  };

  const handleSaveSession = () => {
    logMetric('Sesión Guardada 3DX', originalBuffer?.duration || 0);
    setStatusNotice('Sesión registrada en la bitácora académica ANIDA.');
  };

  const handleUploadLocalOnnx = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setOnnxLoadingLocal(true);
    setStatusNotice(`Cargando ${file.name} en runtime ONNX WASM...`);
    try {
      const res = await loadLocalOnnxModel(onnxTargetSlot, file);
      setStatusNotice(res.message);
      if (res.ok) setOnnxLoaderOpen(false);
    } finally {
      setOnnxLoadingLocal(false);
    }
  };

  // Hidden Admin Trigger (Triple Click OR 3s press-and-hold on Logo)
  const handleLogoTripleClick = () => {
    const now = Date.now();
    const recent = logoClickTimestampsRef.current.filter((t) => now - t <= 650);
    recent.push(now);
    logoClickTimestampsRef.current = recent;
    if (recent.length >= 3) {
      logoClickTimestampsRef.current = [];
      setAdminOpen(true);
    }
  };

  const startLogoHold = () => {
    if (logoHoldTimerRef.current) window.clearTimeout(logoHoldTimerRef.current);
    logoHoldTimerRef.current = window.setTimeout(() => {
      setAdminOpen(true);
    }, 3000);
  };

  const cancelLogoHold = () => {
    if (logoHoldTimerRef.current) {
      window.clearTimeout(logoHoldTimerRef.current);
      logoHoldTimerRef.current = null;
    }
  };

  const duration = originalBuffer?.duration || 0;

  return (
    <div className="min-h-screen bg-[#0c0f12] text-[#e8ecf1] flex flex-col">
      {/* Mandatory Onboarding / Student & Autodidact Registration Modal */}
      {!userSession && (
        <WelcomeModal
          onComplete={(s) => setUserSession(s)}
          onOpenAdmin={() => setAdminOpen(true)}
        />
      )}

      {/* Top Navigation Bar (Strict 3-Zone Contract with Contextual Hover Tooltips) */}
      <header className="relative z-30 border-b border-white/[0.08] bg-[#0c0f12] px-6 py-3.5 flex items-center justify-between gap-8">
        {/* Zone 1: Brand Wordmark with Hidden Triple-Click / 3s-Hold Admin Access */}
        <button
          type="button"
          onClick={handleLogoTripleClick}
          onMouseDown={startLogoHold}
          onMouseUp={cancelLogoHold}
          onMouseLeave={cancelLogoHold}
          onTouchStart={startLogoHold}
          onTouchEnd={cancelLogoHold}
          className="text-lg font-bold tracking-tight text-[#e8ecf1] whitespace-nowrap shrink-0 cursor-default select-none"
        >
          ANIDA <span className="text-[#c8a642]">VOX 3DX</span>
        </button>

        {/* Zone 2: Clean Single-Line Nav Links + Dynamic Ecosystem Links with Floating Explanations */}
        <nav className="flex items-center gap-6 text-sm font-medium text-[#9aa6b4]">
          {[
            {
              id: 'vox3d' as StudioTab,
              label: 'Laboratorio 3DX',
              tip: 'Limpieza quirúrgica de voces en 3D, diarización y aislamiento por hablante.',
            },
            {
              id: 'stems' as StudioTab,
              label: 'Separador Musical',
              tip: 'Descomposición espacial en 4 stems: voz principal, percusión, bajo e instrumental.',
            },
            {
              id: 'herramientas' as StudioTab,
              label: 'Herramientas',
              tip: 'Medidor LUFS, relleno de Room Tone, sincronizador por claqueta y monitor check.',
            },
          ].map((navItem) => (
            <div key={navItem.id} className="relative group/nav">
              <button
                type="button"
                onClick={() => setActiveTab(navItem.id)}
                className={`whitespace-nowrap shrink-0 cursor-pointer transition-colors pb-0.5 border-b ${
                  activeTab === navItem.id
                    ? 'text-[#f5dfa0] border-[#c8a642]'
                    : 'border-transparent hover:text-white'
                }`}
              >
                {navItem.label}
              </button>
              <div className="pointer-events-none opacity-0 translate-y-1 group-hover/nav:opacity-100 group-hover/nav:translate-y-0 group-focus-within/nav:opacity-100 group-focus-within/nav:translate-y-0 transition-all duration-150 absolute left-0 top-full mt-2.5 w-64 rounded-xl bg-[#151a20] border border-white/15 p-3 shadow-xl z-40">
                <div className="text-xs font-semibold text-[#f5dfa0] mb-1">
                  {navItem.label}
                </div>
                <p className="text-[11px] text-[#b8c2ce] leading-relaxed">{navItem.tip}</p>
              </div>
            </div>
          ))}

          {ecosystemConfig.links.map((ext) => (
            <div key={ext.id} className="relative group/nav">
              <a
                href={ext.url}
                target="_blank"
                rel="noopener noreferrer"
                className="whitespace-nowrap shrink-0 hover:text-white transition-colors flex items-center gap-1"
              >
                <span>{ext.nombre}</span>
                <ExternalLink className="w-3 h-3 text-[#c8a642]" />
              </a>
              <div className="pointer-events-none opacity-0 translate-y-1 group-hover/nav:opacity-100 group-hover/nav:translate-y-0 group-focus-within/nav:opacity-100 group-focus-within/nav:translate-y-0 transition-all duration-150 absolute left-0 top-full mt-2.5 w-64 rounded-xl bg-[#151a20] border border-white/15 p-3 shadow-xl z-40">
                <div className="text-xs font-semibold text-[#f5dfa0] mb-1">{ext.nombre}</div>
                <p className="text-[11px] text-[#b8c2ce] leading-relaxed">
                  {ext.descripcion ||
                    'Abrir página asociada del ecosistema ANIDA en una nueva pestaña.'}
                </p>
              </div>
            </div>
          ))}
        </nav>

        {/* Zone 3: Dual Independent Manual Access */}
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => {
              setManualKind('rapido');
              setManualOpen(true);
            }}
            className="px-3 py-2 rounded-lg bg-[#151a20] hover:bg-[#1e252e] border border-white/15 text-[#e8ecf1] text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <BookOpen className="w-3.5 h-3.5 text-[#c8a642]" />
            <span>Manual Rápido</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setManualKind('avanzado');
              setManualOpen(true);
            }}
            className="px-3 py-2 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <BookOpen className="w-3.5 h-3.5" />
            <span>Manual Avanzado</span>
          </button>
        </div>
      </header>

      {/* Studio Transport & Multi-FPS Toolbar */}
      <div className="border-b border-white/[0.08] bg-[#151a20] px-6 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <input
            type="text"
            value={projectTitle}
            onChange={(e) => setProjectTitle(e.target.value)}
            aria-label="Título de la escena"
            className="bg-[#0c0f12] border border-white/10 rounded-lg px-3 py-1.5 text-sm font-semibold text-[#e8ecf1] w-52 focus:outline-none focus:border-[#c8a642]"
          />

          <label className="px-3 py-1.5 rounded-lg bg-[#0c0f12] hover:bg-[#1c232b] border border-white/15 text-xs font-medium text-[#cfd8e3] flex items-center gap-1.5 cursor-pointer transition-colors whitespace-nowrap shrink-0">
            <FolderUp className="w-4 h-4 text-[#c8a642]" />
            <span>Cargar Video / Audio</span>
            <input
              type="file"
              accept=".mp4,.mov,.webm,.mkv,.wav,.mp3,.m4a,video/*,audio/*"
              onChange={handleFileUpload}
              className="hidden"
            />
          </label>

          <button
            type="button"
            onClick={handleLoadDemoScene}
            className="px-3 py-1.5 rounded-lg bg-[#0c0f12] hover:bg-[#1c232b] border border-[#c8a642]/40 text-xs font-medium text-[#f5dfa0] flex items-center gap-1.5 cursor-pointer transition-colors whitespace-nowrap shrink-0"
          >
            <Sparkles className="w-3.5 h-3.5 text-[#c8a642]" />
            <span>Cargar Escena Demo</span>
          </button>
        </div>

        {/* Multi-FPS & Timecode Transport */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5 bg-[#0c0f12] border border-white/10 rounded-lg px-2.5 py-1">
            <span className="text-[11px] text-[#8f9baa]">FPS</span>
            <select
              value={fps}
              onChange={(e) => setFps(e.target.value as FpsOption)}
              aria-label="Cuadros por segundo"
              className="bg-transparent font-mono text-xs font-semibold text-[#c8a642] focus:outline-none cursor-pointer"
            >
              {FPS_OPTIONS.map((f) => (
                <option key={f} value={f} className="bg-[#151a20] text-[#e8ecf1]">
                  {f} fps
                </option>
              ))}
            </select>
          </div>

          <div className="font-mono text-base font-semibold text-[#e8ecf1] bg-[#0c0f12] border border-white/10 rounded-lg px-3 py-1 tabular-nums tracking-wider">
            {formatTimecode(currentTime, fps)}
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={!originalBuffer}
              onClick={() => handleSeek(stepByFrames(currentTime, -1, fps))}
              title="Retroceder 1 cuadro"
              className="p-2 rounded-lg bg-[#0c0f12] border border-white/10 text-[#cfd8e3] hover:text-white disabled:opacity-35 cursor-pointer"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <button
              type="button"
              disabled={!originalBuffer}
              onClick={() =>
                isPlaying ? stopAudioEngine() : startPlaybackFrom(currentTime)
              }
              className="px-3.5 py-2 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] font-semibold text-xs flex items-center gap-1.5 disabled:opacity-35 cursor-pointer"
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              <span>{isPlaying ? 'Pausa' : 'Reproducir'}</span>
            </button>
            <button
              type="button"
              disabled={!originalBuffer}
              onClick={() => {
                stopAudioEngine();
                handleSeek(0);
              }}
              title="Detener"
              className="p-2 rounded-lg bg-[#0c0f12] border border-white/10 text-[#cfd8e3] hover:text-white disabled:opacity-35 cursor-pointer"
            >
              <Square className="w-4 h-4" />
            </button>
            <button
              type="button"
              disabled={!originalBuffer}
              onClick={() => handleSeek(stepByFrames(currentTime, 1, fps))}
              title="Avanzar 1 cuadro"
              className="p-2 rounded-lg bg-[#0c0f12] border border-white/10 text-[#cfd8e3] hover:text-white disabled:opacity-35 cursor-pointer"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>

          {/* Comparador A/B */}
          <div className="flex items-center p-0.5 rounded-lg bg-[#0c0f12] border border-white/10">
            <button
              type="button"
              onClick={() => setAbMode('original')}
              className={`px-2.5 py-1 rounded-md text-xs font-medium cursor-pointer transition-colors ${
                abMode === 'original'
                  ? 'bg-white/15 text-white'
                  : 'text-[#8f9baa] hover:text-white'
              }`}
            >
              A · Original
            </button>
            <button
              type="button"
              onClick={() => setAbMode('limpio')}
              className={`px-2.5 py-1 rounded-md text-xs font-medium cursor-pointer transition-colors ${
                abMode === 'limpio'
                  ? 'bg-[#c8a642] text-[#0c0f12] font-semibold'
                  : 'text-[#8f9baa] hover:text-white'
              }`}
            >
              B · Limpio
            </button>
          </div>
        </div>
      </div>

      {/* Main Content Area */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto p-6 space-y-5">
        {/* Contextual User, ONNX Neural Telemetry & Export Strip */}
        <div className="flex flex-wrap items-center justify-between gap-4 text-xs text-[#8f9baa]">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[#e8ecf1] font-medium">
              {userSession ? userSession.nombre_completo : 'Invitado'}
            </span>
            <span aria-hidden="true">·</span>
            <span>
              {userSession?.perfil === 'estudiante'
                ? userSession.institucion || 'Estudiante / Docente'
                : 'Autodidacta / Independiente'}
            </span>
            {mediaFileName && (
              <>
                <span aria-hidden="true">·</span>
                <span className="font-mono text-[#cfd8e3]">{mediaFileName}</span>
              </>
            )}
            <span aria-hidden="true">·</span>
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-[#cfd8e3]">
              <Cpu className="w-3.5 h-3.5 text-[#c8a642]" />
              <span>ONNX WASM:</span>
              {(['speech_sep', 'denoise', 'vad', 'music_sep'] as NeuralSlotKey[]).map((key) => {
                const slot = neuralTelemetry.slots[key];
                const isNeural = slot.status === 'active' || slot.status === 'local';
                const isLoading = slot.status === 'loading';
                return (
                  <span
                    key={key}
                    title={`${slot.modelName} (${slot.r2Url}) — ${slot.detail}`}
                    className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[10px] ${
                      slot.status === 'local'
                        ? 'border-sky-400/40 bg-sky-400/10 text-sky-300'
                        : isNeural
                          ? 'border-emerald-400/40 bg-emerald-400/10 text-emerald-300'
                          : isLoading
                            ? 'border-[#c8a642]/40 bg-[#c8a642]/10 text-[#f5dfa0]'
                            : 'border-white/10 bg-white/[0.03] text-[#8f9baa]'
                    }`}
                  >
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        slot.status === 'local'
                          ? 'bg-sky-400'
                          : isNeural
                            ? 'bg-emerald-400'
                            : isLoading
                              ? 'bg-[#c8a642]'
                              : 'bg-[#5c6672]'
                      }`}
                    />
                    <span>{slot.label}</span>
                    <span className="opacity-70">
                      {slot.status === 'local'
                        ? 'Local'
                        : isNeural
                          ? 'R2'
                          : isLoading
                            ? '...'
                            : 'DSP'}
                    </span>
                  </span>
                );
              })}
            </span>
            {processingDsp && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-[#c8a642]">Procesando DSP...</span>
              </>
            )}
            {statusNotice && !processingDsp && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-[#c8a642]">{statusNotice}</span>
              </>
            )}
          </div>

          <div className="relative flex items-center gap-2">
            <button
              type="button"
              onClick={() => setOnnxLoaderOpen((prev) => !prev)}
              className="px-3 py-1.5 rounded-lg bg-[#151a20] hover:bg-[#1e252e] border border-white/10 text-xs font-medium text-[#cfd8e3] flex items-center gap-1.5 cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5 text-[#c8a642]" />
              <span>Cargar Modelo ONNX Local</span>
            </button>

            {onnxLoaderOpen && (
              <div className="absolute right-0 top-full mt-2 w-80 rounded-xl bg-[#151a20] border border-white/15 p-4 shadow-2xl z-40 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#f5dfa0]">
                    Cargar Pesos .ONNX en Memoria WASM
                  </span>
                  <button
                    type="button"
                    onClick={() => setOnnxLoaderOpen(false)}
                    className="text-[11px] text-[#8f9baa] hover:text-white cursor-pointer"
                  >
                    Cerrar
                  </button>
                </div>
                <p className="text-[11px] text-[#8f9baa] leading-relaxed">
                  Vincula un archivo <span className="font-mono text-[#cfd8e3]">.onnx</span> local
                  al runtime <span className="font-mono text-[#cfd8e3]">wasm (1 hilo)</span> para
                  probar modelos sin esperar descarga desde R2.
                </p>
                <div className="space-y-1.5">
                  <label className="block text-[11px] text-[#8f9baa]">Motor destino</label>
                  <select
                    value={onnxTargetSlot}
                    onChange={(e) => setOnnxTargetSlot(e.target.value as NeuralSlotKey)}
                    className="w-full rounded-lg bg-[#0c0f12] border border-white/15 px-2.5 py-1.5 text-xs text-[#e8ecf1] focus:outline-none focus:border-[#c8a642]"
                  >
                    <option value="speech_sep">SpeechSep · MossFormer2 (speech_sep.onnx)</option>
                    <option value="denoise">Denoise · Ruido y Eco (denoise.onnx)</option>
                    <option value="vad">VAD · Silero 16kHz (vad.onnx)</option>
                    <option value="music_sep">MusicSep · UVR-MDX-NET (music_sep.onnx)</option>
                  </select>
                </div>
                <label className="w-full py-2 px-3 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer">
                  <Upload className="w-3.5 h-3.5" />
                  <span>{onnxLoadingLocal ? 'Inicializando WASM...' : 'Seleccionar archivo .onnx'}</span>
                  <input
                    type="file"
                    accept=".onnx"
                    disabled={onnxLoadingLocal}
                    onChange={handleUploadLocalOnnx}
                    className="hidden"
                  />
                </label>
              </div>
            )}

            <button
              type="button"
              onClick={handleSaveSession}
              className="px-3 py-1.5 rounded-lg bg-[#151a20] hover:bg-[#1e252e] border border-white/10 text-xs font-medium text-[#cfd8e3] flex items-center gap-1.5 cursor-pointer"
            >
              <Save className="w-3.5 h-3.5 text-[#c8a642]" />
              <span>Guardar Sesión</span>
            </button>
            <button
              type="button"
              disabled={!originalBuffer}
              onClick={handleExportCleanWav}
              className="px-3.5 py-1.5 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-semibold flex items-center gap-1.5 disabled:opacity-40 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Exportar Limpio (.WAV)</span>
            </button>
          </div>
        </div>

        {/* TAB 1: LABORATORIO VOLUMÉTRICO 3DX */}
        {activeTab === 'vox3d' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* Left Sidebar Controls (4 cols) */}
            <div className="lg:col-span-4 space-y-4">
              {/* Video / Waveform Reference Monitor */}
              <div className="rounded-xl bg-[#151a20] border border-white/[0.08] p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-[#e8ecf1] flex items-center gap-2">
                    <Film className="w-4 h-4 text-[#c8a642]" />
                    <span>Monitor Sincronizado ({fps} fps)</span>
                  </h2>
                  <span className="font-mono text-xs text-[#8f9baa] tabular-nums">
                    {duration > 0 ? `${duration.toFixed(1)}s` : 'Sin medio'}
                  </span>
                </div>

                {videoUrl ? (
                  <video
                    ref={videoRef}
                    src={videoUrl}
                    playsInline
                    className="w-full aspect-video rounded-lg bg-black object-contain border border-white/10"
                  />
                ) : (
                  <div className="w-full aspect-video rounded-lg bg-[#0c0f12] border border-white/[0.06] flex flex-col items-center justify-center p-4 text-center">
                    <p className="text-xs text-[#8f9baa]">
                      {originalBuffer
                        ? 'Modo Audio / Escena Demo activo. El visor 3D y código de tiempo operan sincronizados.'
                        : 'Carga un archivo .mp4, .mov, .webm, .wav o inicia la Escena Debate Demo.'}
                    </p>
                  </div>
                )}
              </div>

              {/* Environment Selector & 5 Surgical Artifact Toggles */}
              <div className="rounded-xl bg-[#151a20] border border-white/[0.08] p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-[#e8ecf1] flex items-center gap-2">
                    <Sliders className="w-4 h-4 text-[#c8a642]" />
                    <span>Limpieza de Artefactos de Rodaje</span>
                  </h2>
                </div>

                <div>
                  <label
                    htmlFor="env-select"
                    className="block text-xs text-[#8f9baa] mb-1"
                  >
                    Ambiente Acústico de Grabación
                  </label>
                  <select
                    id="env-select"
                    value={environment}
                    onChange={(e) => setEnvironment(e.target.value as EnvironmentType)}
                    className="w-full rounded-lg bg-[#0c0f12] border border-white/12 px-3 py-2 text-xs text-[#e8ecf1] focus:outline-none focus:border-[#c8a642]"
                  >
                    {ENVIRONMENT_OPTIONS.map((env) => (
                      <option key={env} value={env}>
                        {env}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="space-y-2 pt-1">
                  {[
                    {
                      key: 'boomThump' as const,
                      label: 'Golpes de Micrófono / Boom',
                      hint: 'Corte quirúrgico de transientes < 120 Hz',
                    },
                    {
                      key: 'lavalierRustle' as const,
                      label: 'Roce de Ropa / Lavalier',
                      hint: 'Atenuación adaptativa de fricción 2–8 kHz',
                    },
                    {
                      key: 'windPop' as const,
                      label: 'Viento / Popping',
                      hint: 'Pasa-altos 95 Hz + suavizado de explosivas',
                    },
                    {
                      key: 'electricalHum' as const,
                      label: 'Zumbido Eléctrico / Aire Acond.',
                      hint: 'Notch 50 Hz (Chile/Europa) y 60 Hz',
                    },
                    {
                      key: 'deReverb' as const,
                      label: 'Cola de Reverberación (De-Reverb)',
                      hint: 'Expansión descendente de reflexiones tardías',
                    },
                  ].map((item) => {
                    const active = cleanup[item.key];
                    return (
                      <button
                        key={item.key}
                        type="button"
                        onClick={() =>
                          setCleanup((prev) => ({...prev, [item.key]: !prev[item.key]}))
                        }
                        className={`w-full rounded-lg p-2.5 border text-left flex items-center justify-between gap-3 transition-colors cursor-pointer ${
                          active
                            ? 'bg-[#1a2028] border-[#c8a642]/50'
                            : 'bg-[#0c0f12] border-white/[0.06] hover:border-white/15'
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="text-xs font-medium text-[#e8ecf1]">
                            {item.label}
                          </div>
                          <div className="text-[11px] text-[#7c8795] truncate">
                            {item.hint}
                          </div>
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
              </div>

              {/* Unlimited Characters, Isolation & Precision DSP Sliders */}
              <SpeakersPanel
                speakers={speakers}
                activeBuffer={originalBuffer}
                currentTime={currentTime}
                selectedSpeakerId={selectedSpeakerId}
                exportingSpeakerId={exportingSpeakerId}
                onAddSpeaker={handleAddSpeaker}
                onRenameSpeaker={handleRenameSpeaker}
                onReorderSpeaker={handleReorderSpeaker}
                onRemoveSpeaker={handleRemoveSpeaker}
                onToggleMute={(id) =>
                  setSpeakers((prev) =>
                    prev.map((s) => (s.id === id ? {...s, muted: !s.muted} : s)),
                  )
                }
                onToggleSolo={(id) =>
                  setSpeakers((prev) => {
                    const target = prev.find((s) => s.id === id);
                    const nextSolo = !(target?.solo ?? false);
                    return prev.map((s) => ({
                      ...s,
                      solo: s.id === id ? nextSolo : false,
                      muted: s.id === id && nextSolo ? false : s.muted,
                    }));
                  })
                }
                onChangeGain={(id, gain) =>
                  setSpeakers((prev) =>
                    prev.map((s) => (s.id === id ? {...s, gain} : s)),
                  )
                }
                onChangeSelectivity={(id, vocalSelectivity) =>
                  setSpeakers((prev) =>
                    prev.map((s) => (s.id === id ? {...s, vocalSelectivity} : s)),
                  )
                }
                onChangeAttenuationDb={(id, otherTurnAttenuationDb) =>
                  setSpeakers((prev) =>
                    prev.map((s) => (s.id === id ? {...s, otherTurnAttenuationDb} : s)),
                  )
                }
                onChangeReleaseMs={(id, releaseMs) =>
                  setSpeakers((prev) =>
                    prev.map((s) => (s.id === id ? {...s, releaseMs} : s)),
                  )
                }
                onSelectSpeakerColor={handleSelectSpeakerColor}
                onUpdateVoicePrint={handleUpdateVoicePrint}
                onDownloadSpeakerWav={handleDownloadSpeakerWav}
              />
            </div>

            {/* Right Main 3D Stage & Surgical Millisecond/Frame Timeline (8 cols) */}
            <div className="lg:col-span-8 space-y-4">
              <div className="h-[540px]">
                <VolumetricCloud3D
                  points={points}
                  speakers={speakers}
                  currentTime={currentTime}
                  isPlaying={isPlaying}
                  lifetimeSeconds={lifetimeSeconds}
                  onLifetimeChange={setLifetimeSeconds}
                  toolMode={toolMode}
                  onToolModeChange={setToolMode}
                  selectedPointIds={selectedPointIds}
                  onSelectPoints={setSelectedPointIds}
                  onErasePoints={handleErasePoints}
                  onReassignPoints={handleReassignPoints}
                  onUndo={handleUndo}
                  canUndo={undoStack.length > 0}
                  onSeekTime={handleSeek}
                />
              </div>

              <SurgicalTimeline
                points={points}
                speakers={speakers}
                duration={duration}
                currentTime={currentTime}
                fps={fps}
                selectedPointIds={selectedPointIds}
                onSeek={handleSeek}
                onSelectPoints={setSelectedPointIds}
              />
            </div>
          </div>
        )}

        {/* TAB 2: SEPARADOR DE PISTAS MUSICALES 3D */}
        {activeTab === 'stems' && (
          <StemSeparatorView
            activeBuffer={originalBuffer}
            onLogProject={(herramienta, dur) => logMetric(herramienta, dur)}
          />
        )}

        {/* TAB 3: SUITE DE HERRAMIENTAS AUDIOVISUALES */}
        {activeTab === 'herramientas' && (
          <ToolsSuiteView
            activeBuffer={cleanedBuffer || originalBuffer}
            currentTime={currentTime}
            fps={fps}
            monitorMode={monitorMode}
            onMonitorModeChange={setMonitorMode}
            onApplyProcessedBuffer={(buf, label) => {
              setOriginalBuffer(buf);
              setStatusNotice(label);
            }}
            onLogProject={(herramienta, dur) => logMetric(herramienta, dur)}
          />
        )}
      </main>

      {/* Modals */}
      <ManualModal
        open={manualOpen}
        initialKind={manualKind}
        onClose={() => setManualOpen(false)}
        userName={userSession?.nombre_completo}
      />

      <AdminModal
        open={adminOpen}
        onClose={() => setAdminOpen(false)}
        onConfigUpdated={(cfg) => setEcosystemConfig(cfg)}
        onAdminAuthenticated={() => {
          if (!userSession) {
            setUserSession({
              nombre_completo: 'Administrador ANIDA',
              correo: 'admin@anida.cl',
              perfil: 'autodidacta',
              institucion: 'Administración ANIDA',
            });
          }
        }}
      />
    </div>
  );
}
