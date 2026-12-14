import React, {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  Eraser,
  ExternalLink,
  Film,
  FolderUp,
  Lasso,
  MousePointerClick,
  Orbit,
  Save,
  Sparkles,
  Undo2,
  Upload,
  UserCheck,
} from 'lucide-react';
import {AdminModal} from './components/AdminModal';
import {EssentialSoundPanel} from './components/EssentialSoundPanel';
import {ManualModal} from './components/ManualModal';
import {MultitrackTimeline} from './components/MultitrackTimeline';
import {StemSeparatorView} from './components/StemSeparatorView';
import {ToolsSuiteView} from './components/ToolsSuiteView';
import {VolumetricCloud3D} from './components/VolumetricCloud3D';
import {WelcomeModal} from './components/WelcomeModal';
import {
  AudioPoint3D,
  BinauralPosition,
  CleanupSettings,
  EcosystemConfig,
  EnvironmentType,
  EssentialSoundTarget,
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
  attenuateBufferRangeWithCrossfade,
  audioBufferToWavBlob,
  autoAnalyzeImportedAudio,
  buildChunkRanges16k,
  computeGainReductionTelemetry,
  computeOverlapBlockRangesSec,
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
  renderAllSpeakerIsolatedBuffers,
  renderBinauralMaster48k,
  renderCleanedAudioBuffer,
  renderIsolatedSpeakerBuffer,
  runNeuralSpeechSeparation,
  SPEAKER_PALETTE,
  subscribeNeuralTelemetry,
  triggerBlobDownload,
} from './utils/audioDsp';
import {ManualKind} from './utils/pdfManual';
import {formatTimecode} from './utils/timecode';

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

  // Studio Tab State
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
  const [speakerBuffers, setSpeakerBuffers] = useState<Map<string, AudioBuffer>>(
    () => new Map(),
  );
  const [importStage, setImportStage] = useState<{
    step: 0 | 1 | 2 | 3;
    pct: number;
    label: string;
  }>({
    step: 0,
    pct: 0,
    label: 'Sube un video o audio para separar personajes automáticamente',
  });
  const [abMode, setAbMode] = useState<'limpio' | 'original'>('limpio');
  const [monitorMode, setMonitorMode] = useState<MonitorMode>('audifonos');
  const [monitorCollapsed, setMonitorCollapsed] = useState(false);
  const [processingDsp, setProcessingDsp] = useState(false);
  const [statusNotice, setStatusNotice] = useState('');

  // Transport State (Play/Pause/Loop + Spacebar shortcut)
  const [isPlaying, setIsPlaying] = useState(false);
  const [loopEnabled, setLoopEnabled] = useState(false);
  const loopEnabledRef = useRef(false);
  loopEnabledRef.current = loopEnabled;
  const [currentTime, setCurrentTime] = useState(0);
  const playbackCtxRef = useRef<AudioContext | null>(null);
  const playbackSrcRef = useRef<AudioBufferSourceNode | null>(null);
  const playbackStartCtxTimeRef = useRef(0);
  const playbackOffsetRef = useRef(0);
  const rafTransportRef = useRef(0);

  // Speakers, Essential Sound Inspector & 3D Tooling (auto-generated on import)
  const [speakers, setSpeakers] = useState<SpeakerCharacter[]>([]);
  const [essentialTarget, setEssentialTarget] = useState<EssentialSoundTarget>({kind: 'scene'});
  const [points, setPoints] = useState<AudioPoint3D[]>([]);
  const [undoStack, setUndoStack] = useState<AudioPoint3D[][]>([]);
  const [selectedPointIds, setSelectedPointIds] = useState<Set<number>>(new Set());
  const [exportingSpeakerId, setExportingSpeakerId] = useState<string | null>(null);
  const [exportingBinaural, setExportingBinaural] = useState(false);
  const [toolMode, setToolMode] = useState<ToolMode3D>('orbit');
  const [lifetimeSeconds, setLifetimeSeconds] = useState(2.2);
  const [nodeSizeScale, setNodeSizeScale] = useState(1.0);
  const [brushRadiusPx, setBrushRadiusPx] = useState(24);
  const [reassignTarget, setReassignTarget] = useState<string>('');
  const cachedNeuralStreamsRef = useRef<Map<string, Float32Array> | null>(null);
  const lastSpeechSepKeyRef = useRef<string>('');
  const skipNextAutoExtractRef = useRef(false);
  const skipNextAutoDspKeyRef = useRef<string | null>(null);
  const importJobIdRef = useRef(0);

  // Neural ONNX R2 / Local WASM Engine Telemetry
  const [neuralTelemetry, setNeuralTelemetry] = useState<NeuralTelemetrySnapshot>(() =>
    getNeuralTelemetrySnapshot(),
  );
  const [onnxLoaderOpen, setOnnxLoaderOpen] = useState(false);
  const [onnxTargetSlot, setOnnxTargetSlot] = useState<NeuralSlotKey>('speech_sep');
  const [onnxLoadingLocal, setOnnxLoadingLocal] = useState(false);
  const [refiningOverlaps, setRefiningOverlaps] = useState(false);
  const [overlapRefineLabel, setOverlapRefineLabel] = useState('');

  // Fetch dynamic ANIDA Web & ANIDA 360 URLs + probe ONNX R2 models on mount
  useEffect(() => {
    fetchEcosystemConfig().then(setEcosystemConfig);
    const unsubscribe = subscribeNeuralTelemetry(setNeuralTelemetry);
    probeR2NeuralModels();
    return unsubscribe;
  }, []);

  // Keep reassignTarget valid when speakers list mutates
  useEffect(() => {
    if (speakers.length > 0 && !speakers.some((s) => s.id === reassignTarget)) {
      setReassignTarget(speakers[0].id);
    }
  }, [speakers, reassignTarget]);

  // Re-extract 3D points whenever originalBuffer or speaker voiceprints change
  const voicePrintSignature = useMemo(
    () =>
      speakers
        .map((s) => `${s.id}:${s.voicePrint ? `${s.voicePrint.f0}-${s.voicePrint.centroid}` : 'auto'}`)
        .join('|'),
    [speakers],
  );

  const neuralAnalysisVersion = `${neuralTelemetry.slots.denoise.status === 'local' ? neuralTelemetry.slots.denoise.fileName || 'local' : 'r2'}|${neuralTelemetry.slots.vad.status === 'local' ? neuralTelemetry.slots.vad.fileName || 'local' : 'r2'}`;

  useEffect(() => {
    if (!originalBuffer) {
      setPoints([]);
      return;
    }
    if (skipNextAutoExtractRef.current) {
      skipNextAutoExtractRef.current = false;
      return;
    }
    if (speakers.length === 0) return;

    let cancelled = false;
    const syncExtracted = extractAudioPoints3D(originalBuffer, speakers);
    setPoints(syncExtracted);
    setUndoStack([]);
    setSelectedPointIds(new Set());

    extractAudioPoints3DWithNeural(originalBuffer, speakers, environment).then((neuralPts) => {
      if (!cancelled && neuralPts.length > 0) {
        setPoints(neuralPts);
      }
    });

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [originalBuffer, voicePrintSignature, neuralAnalysisVersion]);

  // Re-render cleaned Web Audio DSP / Studio Presence / Binaural HRTF buffer & per-speaker isolated buffers
  // (Uses MossFormer2 streams ONLY when refined on demand via "Refinar Overlaps con MossFormer2 R2")
  useEffect(() => {
    if (!originalBuffer) {
      setCleanedBuffer(null);
      setSpeakerBuffers(new Map());
      return;
    }

    const speechSepKey = `${neuralTelemetry.slots.speech_sep.status}:${neuralTelemetry.slots.speech_sep.fileName || ''}`;
    if (speechSepKey !== lastSpeechSepKeyRef.current) {
      lastSpeechSepKeyRef.current = speechSepKey;
      if (neuralTelemetry.slots.speech_sep.status === 'local') {
        cachedNeuralStreamsRef.current = null;
      }
    }

    const dspKey = `${environment}|${JSON.stringify(cleanup)}`;
    if (skipNextAutoDspKeyRef.current === dspKey) {
      skipNextAutoDspKeyRef.current = null;
      return;
    }

    let cancelled = false;
    setProcessingDsp(true);
    const timer = window.setTimeout(async () => {
      try {
        const [buf, spMap] = await Promise.all([
          renderCleanedAudioBuffer(originalBuffer, environment, cleanup, points, speakers, {
            cachedNeuralStreams: cachedNeuralStreamsRef.current,
          }),
          renderAllSpeakerIsolatedBuffers(
            originalBuffer,
            environment,
            cleanup,
            points,
            speakers,
            cachedNeuralStreamsRef.current,
          ),
        ]);
        if (!cancelled) {
          setCleanedBuffer(buf);
          setSpeakerBuffers(spMap);
        }
      } finally {
        if (!cancelled) setProcessingDsp(false);
      }
    }, 90);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [originalBuffer, environment, cleanup, points, speakers]);

  const gainTelemetry = useMemo(
    () => computeGainReductionTelemetry(originalBuffer, cleanedBuffer, speakers),
    [originalBuffer, cleanedBuffer, speakers],
  );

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
      if (!originalBuffer) return;

      const activeSoloSpeaker = speakers.find((s) => s.solo && !s.muted) || null;
      const anySoloOrMuted = speakers.some((s) => s.solo || s.muted);

      let targetBuf: AudioBuffer | null = null;
      if (abMode === 'original') {
        targetBuf = originalBuffer;
      } else if (
        activeSoloSpeaker &&
        !activeSoloSpeaker.binaural?.enabled &&
        !processingDsp &&
        speakerBuffers.get(activeSoloSpeaker.id)
      ) {
        targetBuf = speakerBuffers.get(activeSoloSpeaker.id) || null;
      } else if (anySoloOrMuted && (processingDsp || !cleanedBuffer)) {
        // Guarantee Solo/Mute playback NEVER falls back to unprocessed originalBuffer
        targetBuf = activeSoloSpeaker && !activeSoloSpeaker.binaural?.enabled
          ? await renderIsolatedSpeakerBuffer(
              originalBuffer,
              activeSoloSpeaker.id,
              environment,
              cleanup,
              points,
              speakers,
              {cachedNeuralStreams: cachedNeuralStreamsRef.current},
            )
          : await renderCleanedAudioBuffer(
              originalBuffer,
              environment,
              cleanup,
              points,
              speakers,
              {cachedNeuralStreams: cachedNeuralStreamsRef.current},
            );
      } else {
        targetBuf = cleanedBuffer || originalBuffer;
      }

      if (!targetBuf) return;

      stopAudioEngine();
      const ctx = playbackCtxRef.current || getAudioContext();
      playbackCtxRef.current = ctx;
      if (ctx.state === 'suspended') await ctx.resume();

      const clampedOffset = Math.max(0, Math.min(targetBuf.duration - 0.05, startOffset));
      const src = ctx.createBufferSource();
      src.buffer = targetBuf;
      src.loop = loopEnabledRef.current;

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
        if (playbackSrcRef.current === src && !loopEnabledRef.current) {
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
        videoRef.current.muted = true;
        videoRef.current.loop = loopEnabledRef.current;
        videoRef.current.currentTime = clampedOffset;
        videoRef.current.play().catch(() => {});
      }
      setIsPlaying(true);

      const updateTick = () => {
        if (!playbackCtxRef.current || !playbackSrcRef.current) return;
        const elapsed = playbackCtxRef.current.currentTime - playbackStartCtxTimeRef.current;
        const rawT = playbackOffsetRef.current + elapsed;
        if (!loopEnabledRef.current && rawT >= targetBuf.duration) {
          stopAudioEngine();
          setCurrentTime(0);
          return;
        }
        const t = loopEnabledRef.current ? rawT % targetBuf.duration : rawT;
        setCurrentTime(t);
        rafTransportRef.current = requestAnimationFrame(updateTick);
      };
      rafTransportRef.current = requestAnimationFrame(updateTick);
    },
    [
      abMode,
      cleanedBuffer,
      cleanup,
      environment,
      monitorMode,
      originalBuffer,
      points,
      processingDsp,
      speakerBuffers,
      speakers,
      stopAudioEngine,
    ],
  );

  // Hot-swap audio when A/B mode, Monitor Mode, Loop, or processed buffers change during playback
  useEffect(() => {
    if (isPlaying) {
      startPlaybackFrom(currentTime);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [abMode, monitorMode, loopEnabled, cleanedBuffer, speakerBuffers]);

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

  const handleTogglePlay = useCallback(() => {
    if (!originalBuffer) return;
    if (isPlaying) stopAudioEngine();
    else startPlaybackFrom(currentTime);
  }, [currentTime, isPlaying, originalBuffer, startPlaybackFrom, stopAudioEngine]);

  // 100% Automatic VAD + SpeechSep + F0/MFCC Diarization + Isolated Track Pre-Render
  const runAutomaticImportPipeline = useCallback(
    async (decoded: AudioBuffer, displayLabel: string) => {
      const jobId = ++importJobIdRef.current;
      cachedNeuralStreamsRef.current = null;
      setProcessingDsp(true);
      setImportStage({
        step: 1,
        pct: 28,
        label: `1. Analizando voces en "${displayLabel}"...`,
      });
      setStatusNotice(`Analizando "${displayLabel}": detectando voz (vad.onnx)...`);

      try {
        const result = await autoAnalyzeImportedAudio(decoded, SPEAKER_PALETTE, (stage) => {
          if (importJobIdRef.current !== jobId) return;
          setStatusNotice(stage);
          if (/separando|speech_sep|wiener|personaje/i.test(stage)) {
            setImportStage({
              step: 2,
              pct: 62,
              label: '2. Separando personajes...',
            });
          }
        });
        if (importJobIdRef.current !== jobId) return;

        setImportStage({
          step: 2,
          pct: 82,
          label: '2. Renderizando pistas aisladas (silencio digital en turnos ajenos)...',
        });

        const [cleaned, isolatedMap] = await Promise.all([
          renderCleanedAudioBuffer(decoded, environment, cleanup, result.points, result.speakers, {
            cachedNeuralStreams: result.cachedNeuralStreams,
            skipNeuralDenoise: true,
          }),
          renderAllSpeakerIsolatedBuffers(
            decoded,
            environment,
            cleanup,
            result.points,
            result.speakers,
            result.cachedNeuralStreams,
            true,
          ),
        ]);
        if (importJobIdRef.current !== jobId) return;

        cachedNeuralStreamsRef.current = result.cachedNeuralStreams;
        skipNextAutoExtractRef.current = true;
        skipNextAutoDspKeyRef.current = `${environment}|${JSON.stringify(cleanup)}`;
        setSpeakers(result.speakers);
        setPoints(result.points);
        setCleanedBuffer(cleaned);
        setSpeakerBuffers(isolatedMap);
        setAbMode('limpio');
        setUndoStack([]);
        setSelectedPointIds(new Set());
        setEssentialTarget({kind: 'scene'});
        setOriginalBuffer(decoded);
        setCurrentTime(0);

        const enginesUsed = [
          result.usedVadOnnx ? 'vad.onnx' : 'VAD-DSP',
          result.usedSpeechSepOnnx ? 'speech_sep.onnx' : 'STFT-Wiener',
          'F0+MFCC',
        ].join(' · ');

        setImportStage({
          step: 3,
          pct: 100,
          label: `3. Listo · ${result.speakers.length} ${
            result.speakers.length === 1 ? 'personaje separado' : 'personajes separados'
          }`,
        });
        setStatusNotice(
          `${result.speakers.length} ${result.speakers.length === 1 ? 'personaje detectado' : 'personajes detectados'} (${enginesUsed}) · Listos para aislar y exportar.`,
        );

        // Automatic non-blocking background MossFormer2 R2 refinement strictly on overlap blocks
        const autoOverlaps = computeOverlapBlockRangesSec(result.points);
        const speechSepSlot = getNeuralTelemetrySnapshot().slots.speech_sep;
        if (
          !result.usedSpeechSepOnnx &&
          result.speakers.length >= 2 &&
          autoOverlaps.length > 0 &&
          speechSepSlot.status !== 'fallback'
        ) {
          void (async () => {
            if (importJobIdRef.current !== jobId) return;
            setRefiningOverlaps(true);
            setOverlapRefineLabel('MossFormer2 R2 (auto)...');
            try {
              const ch0 = decoded.getChannelData(0);
              const ch1 =
                decoded.numberOfChannels > 1 ? decoded.getChannelData(1) : ch0;
              const mono = new Float32Array(decoded.length);
              for (let i = 0; i < mono.length; i++) mono[i] = 0.5 * (ch0[i] + ch1[i]);

              const neuralSep = await runNeuralSpeechSeparation(
                mono,
                decoded.sampleRate,
                result.speakers,
                result.points,
                {
                  overlapRangesSec: autoOverlaps,
                  onProgress: (done, total, msg) => {
                    if (importJobIdRef.current !== jobId) return;
                    setOverlapRefineLabel(
                      done < total ? `MossFormer2 ${done + 1}/${total}` : 'Actualizando...',
                    );
                    setStatusNotice(msg);
                  },
                },
              );

              if (
                importJobIdRef.current !== jobId ||
                !neuralSep?.usedNeural ||
                neuralSep.streamsBySpeakerId.size === 0
              ) {
                return;
              }

              cachedNeuralStreamsRef.current = neuralSep.streamsBySpeakerId;
              const [refinedCleaned, refinedIsolated] = await Promise.all([
                renderCleanedAudioBuffer(decoded, environment, cleanup, result.points, result.speakers, {
                  cachedNeuralStreams: neuralSep.streamsBySpeakerId,
                  skipNeuralDenoise: true,
                }),
                renderAllSpeakerIsolatedBuffers(
                  decoded,
                  environment,
                  cleanup,
                  result.points,
                  result.speakers,
                  neuralSep.streamsBySpeakerId,
                  true,
                ),
              ]);
              if (importJobIdRef.current !== jobId) return;

              setCleanedBuffer(refinedCleaned);
              setSpeakerBuffers(refinedIsolated);
              setStatusNotice(
                `Overlaps separados automáticamente con MossFormer2 R2 (${neuralSep.blocksProcessed} bloque(s) de 4s) · Turnos en silencio 0.0.`,
              );
            } finally {
              if (importJobIdRef.current === jobId) {
                setRefiningOverlaps(false);
                setOverlapRefineLabel('');
              }
            }
          })();
        }
      } finally {
        if (importJobIdRef.current === jobId) setProcessingDsp(false);
      }
    },
    [cleanup, environment],
  );

  // Load local video or audio file -> triggers 100% automatic pipeline immediately
  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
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
      await runAutomaticImportPipeline(decoded, file.name);
    } catch {
      setStatusNotice('No se pudo decodificar el archivo multimedia. Prueba con WAV, MP3 o MP4.');
    }
  };

  // Load built-in multi-speaker demo scene -> runs exact same automatic pipeline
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
    await runAutomaticImportPipeline(demo, 'Escena Demo');
  };

  // Speaker Management
  const handleAddSpeaker = () => {
    const idx = speakers.length;
    const azimuthPresets = [-35, 35, 0, -65, 65, -110, 110];
    const next: SpeakerCharacter = {
      id: `spk-${Date.now()}`,
      name: `Personaje ${idx + 1}`,
      color: SPEAKER_PALETTE[idx % SPEAKER_PALETTE.length],
      muted: false,
      solo: false,
      gain: 1.0,
      vocalSelectivity: 68,
      otherTurnAttenuationDb: -60,
      releaseMs: 20,
      studioPresence: 0,
      binaural: {
        enabled: false,
        azimuthDeg: azimuthPresets[idx % azimuthPresets.length],
        elevationDeg: 0,
        distanceM: 1.5,
      },
      voicePrint: null,
    };
    setSpeakers((prev) => [...prev, next]);
    setEssentialTarget({kind: 'speaker', speakerId: next.id});
  };

  const handleRenameSpeaker = (id: string, name: string) => {
    setSpeakers((prev) => prev.map((s) => (s.id === id ? {...s, name} : s)));
  };

  const handleRemoveSpeaker = (id: string) => {
    if (speakers.length <= 1) return;
    const fallbackId = speakers.find((s) => s.id !== id)?.id || '';
    setSpeakers((prev) => prev.filter((s) => s.id !== id));
    setPoints((prev) =>
      prev.map((p) => (p.speakerId === id ? {...p, speakerId: fallbackId} : p)),
    );
    if (essentialTarget.kind === 'speaker' && essentialTarget.speakerId === id) {
      setEssentialTarget({kind: 'scene'});
    }
  };

  const handleSelectSpeakerColor = (speakerId: string) => {
    setEssentialTarget({kind: 'speaker', speakerId});
    const matching = new Set(
      points.filter((p) => p.speakerId === speakerId && !p.erased).map((p) => p.id),
    );
    setSelectedPointIds(matching);
  };

  const handleUpdateVoicePrint = (id: string, vp: VoiceFingerprint) => {
    setSpeakers((prev) => prev.map((s) => (s.id === id ? {...s, voicePrint: vp} : s)));
    setStatusNotice(`Huella vocal F0=${vp.f0} Hz registrada (${vp.source}).`);
  };

  const handleChangePresence = (id: string, studioPresence: number) => {
    setSpeakers((prev) => prev.map((s) => (s.id === id ? {...s, studioPresence} : s)));
  };

  const handleChangeBinaural = (id: string, binaural: BinauralPosition) => {
    setSpeakers((prev) => prev.map((s) => (s.id === id ? {...s, binaural} : s)));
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

  // Global Keyboard Shortcuts (Ctrl/Cmd+Z for Undo, Spacebar for Play/Pause)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const targetEl = e.target as HTMLElement | null;
      const isTyping =
        targetEl &&
        (targetEl.tagName === 'INPUT' ||
          targetEl.tagName === 'TEXTAREA' ||
          targetEl.tagName === 'SELECT' ||
          targetEl.isContentEditable);

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        handleUndo();
        return;
      }

      if (e.code === 'Space' && !isTyping && activeTab === 'vox3d' && originalBuffer) {
        e.preventDefault();
        handleTogglePlay();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeTab, handleTogglePlay, handleUndo, originalBuffer]);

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
      if (speakers.some((s) => (s.studioPresence ?? 0) > 0)) {
        activeFilters.push('Studio Presence');
      }
      if (speakers.some((s) => s.binaural?.enabled)) {
        activeFilters.push('Binaural HRTF');
      }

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
    [cleanup, environment, fps, originalBuffer, projectTitle, speakers, userSession],
  );

  const handleExportCleanWav = async () => {
    if (!originalBuffer) return;
    const anyBinaural = speakers.some((s) => s.binaural?.enabled);
    if (anyBinaural) {
      await handleExportBinaural24Bit();
      return;
    }
    const buf = cleanedBuffer || originalBuffer;
    const blob = audioBufferToWavBlob(buf, 16);
    triggerBlobDownload(blob, `${projectTitle.replace(/\s+/g, '_')}_Limpio_ANIDA.wav`);
    logMetric('Exportación Limpia WAV 3DX', buf.duration);
    setStatusNotice('Master limpio exportado en WAV 16-bit y registrado en bitácora.');
  };

  const handleExportBinaural24Bit = async () => {
    if (!originalBuffer) return;
    setExportingBinaural(true);
    setStatusNotice('Renderizando mezcla espacial HRTF en 24-bit / 48 kHz...');
    try {
      const spList = speakers.some((s) => s.binaural?.enabled)
        ? speakers
        : speakers.map((s) => ({...s, binaural: {...s.binaural, enabled: true}}));
      const rendered = await renderBinauralMaster48k(
        originalBuffer,
        environment,
        cleanup,
        points,
        spList,
        cachedNeuralStreamsRef.current,
      );
      const blob = audioBufferToWavBlob(rendered, 24);
      triggerBlobDownload(blob, `${projectTitle.replace(/\s+/g, '_')}_Binaural_24bit_48kHz.wav`);
      logMetric('Exportación Binaural HRTF 24-bit/48kHz', rendered.duration);
      setStatusNotice('Master Binaural HRTF exportado en WAV 24-bit / 48 kHz.');
    } finally {
      setExportingBinaural(false);
    }
  };

  const handleToggleSoloSpeaker = useCallback((id: string) => {
    setAbMode('limpio');
    setSpeakers((prev) => {
      const target = prev.find((s) => s.id === id);
      const nextSolo = !(target?.solo ?? false);
      return prev.map((s) => ({
        ...s,
        solo: s.id === id ? nextSolo : false,
        muted: s.id === id && nextSolo ? false : s.muted,
      }));
    });
  }, []);

  const handleToggleMuteSpeaker = useCallback((id: string) => {
    setAbMode('limpio');
    setSpeakers((prev) =>
      prev.map((s) => (s.id === id ? {...s, muted: !s.muted} : s)),
    );
  }, []);

  const handleDownloadSpeakerWav = async (speakerId: string) => {
    if (!originalBuffer) return;
    const sp = speakers.find((s) => s.id === speakerId);
    if (!sp) return;
    setExportingSpeakerId(speakerId);
    setStatusNotice(`Exportando pista aislada de ${sp.name}...`);
    try {
      const bitDepth: 16 | 24 = sp.binaural?.enabled ? 24 : 16;
      const preRendered =
        !sp.binaural?.enabled && !processingDsp ? speakerBuffers.get(speakerId) : undefined;
      const isolatedBuf =
        preRendered ||
        (await renderIsolatedSpeakerBuffer(
          originalBuffer,
          speakerId,
          environment,
          cleanup,
          points,
          speakers,
          {
            targetSampleRate: sp.binaural?.enabled ? 48000 : undefined,
            cachedNeuralStreams: cachedNeuralStreamsRef.current,
          },
        ));
      const blob = audioBufferToWavBlob(isolatedBuf, bitDepth);
      const safeName = sp.name.replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '_');
      triggerBlobDownload(
        blob,
        `${projectTitle.replace(/\s+/g, '_')}_${safeName}_${bitDepth}bit.wav`,
      );
      logMetric(`Aislamiento WAV ${bitDepth}-bit (${sp.name})`, isolatedBuf.duration);
      setStatusNotice(`Pista aislada de ${sp.name} descargada en WAV (${bitDepth}-bit).`);
    } finally {
      setExportingSpeakerId(null);
    }
  };

  const handleSaveSession = () => {
    logMetric('Sesión Guardada 3DX', originalBuffer?.duration || 0);
    setStatusNotice('Sesión registrada en la bitácora académica ANIDA.');
  };

  const handleAttenuateTimeRange = useCallback(
    (startSec: number, endSec: number, mode: 'silence' | 'roomtone') => {
      if (!originalBuffer) return;
      const updated = attenuateBufferRangeWithCrossfade(
        originalBuffer,
        startSec,
        endSec,
        mode,
        15,
      );

      // Apply exact same 15ms Hann fade to any cached MossFormer2 streams so separation stays aligned
      if (cachedNeuralStreamsRef.current) {
        const sr = originalBuffer.sampleRate;
        const s0 = Math.max(0, Math.floor(startSec * sr));
        const s1 = Math.min(originalBuffer.length, Math.ceil(endSec * sr));
        const fadeSamples = Math.min(
          Math.floor((15 / 1000) * sr),
          Math.max(1, Math.floor((s1 - s0) * 0.45)),
        );
        const attGain = mode === 'roomtone' ? 0.002 : 0.004;
        cachedNeuralStreamsRef.current.forEach((stream) => {
          for (let i = s0; i < s1 && i < stream.length; i++) {
            let w = 1.0;
            const dIn = i - s0;
            const dOut = s1 - 1 - i;
            if (dIn < fadeSamples) {
              w = 0.5 * (1 - Math.cos((Math.PI * dIn) / fadeSamples));
            } else if (dOut < fadeSamples) {
              w = 0.5 * (1 - Math.cos((Math.PI * dOut) / fadeSamples));
            }
            stream[i] = stream[i] * ((1 - w) + w * attGain);
          }
        });
      }

      skipNextAutoExtractRef.current = true;
      setOriginalBuffer(updated);
      const ms = Math.round(Math.max(0, endSec - startSec) * 1000);
      setStatusNotice(
        mode === 'roomtone'
          ? `Tramo (${ms} ms) reemplazado por Room Tone natural (crossfade 15 ms).`
          : `Golpe atenuado a -48 dB (${ms} ms, crossfade Hann 15 ms).`,
      );
    },
    [originalBuffer],
  );

  const overlapRanges = useMemo(() => computeOverlapBlockRangesSec(points), [points]);
  const overlapBlockCount = useMemo(() => {
    if (!originalBuffer || overlapRanges.length === 0) return 0;
    const total16k = Math.max(1, Math.round(originalBuffer.duration * 16000));
    const ranges16k = buildChunkRanges16k(total16k, 64000, 16000);
    return ranges16k.filter((r) => {
      const rStart = r.start / 16000;
      const rEnd = (r.start + r.validLen) / 16000;
      return overlapRanges.some((ov) => ov.endSec > rStart && ov.startSec < rEnd);
    }).length;
  }, [originalBuffer, overlapRanges]);

  const handleRefineOverlapsWithMossFormer2 = async () => {
    if (!originalBuffer || speakers.length < 2 || refiningOverlaps) return;
    if (overlapRanges.length === 0) {
      setStatusNotice(
        'No se detectaron superposiciones simultáneas; los turnos alternados ya operan en silencio total (0.0).',
      );
      return;
    }

    setRefiningOverlaps(true);
    setOverlapRefineLabel(`Preparando ${overlapBlockCount} bloque(s) overlap...`);
    setStatusNotice(
      `Refinando ${overlapBlockCount} bloque(s) de superposición (4s) con MossFormer2 R2...`,
    );

    try {
      const ch0 = originalBuffer.getChannelData(0);
      const ch1 =
        originalBuffer.numberOfChannels > 1 ? originalBuffer.getChannelData(1) : ch0;
      const mono = new Float32Array(originalBuffer.length);
      for (let i = 0; i < mono.length; i++) mono[i] = 0.5 * (ch0[i] + ch1[i]);

      const neuralSep = await runNeuralSpeechSeparation(
        mono,
        originalBuffer.sampleRate,
        speakers,
        points,
        {
          overlapRangesSec: overlapRanges,
          onProgress: (done, total, msg) => {
            setOverlapRefineLabel(
              done < total ? `Bloque ${done + 1}/${total}` : 'Renderizando pistas...',
            );
            setStatusNotice(msg);
          },
        },
      );

      if (!neuralSep?.usedNeural || neuralSep.streamsBySpeakerId.size === 0) {
        setStatusNotice(
          'No se pudo obtener separación adicional de MossFormer2 R2; se mantiene máscara espectral STFT Wiener.',
        );
        return;
      }

      cachedNeuralStreamsRef.current = neuralSep.streamsBySpeakerId;
      const [cleaned, isolatedMap] = await Promise.all([
        renderCleanedAudioBuffer(originalBuffer, environment, cleanup, points, speakers, {
          cachedNeuralStreams: neuralSep.streamsBySpeakerId,
          skipNeuralDenoise: true,
        }),
        renderAllSpeakerIsolatedBuffers(
          originalBuffer,
          environment,
          cleanup,
          points,
          speakers,
          neuralSep.streamsBySpeakerId,
          true,
        ),
      ]);
      setCleanedBuffer(cleaned);
      setSpeakerBuffers(isolatedMap);
      setStatusNotice(
        `Overlaps refinados con MossFormer2 R2 (${neuralSep.blocksProcessed} bloque(s) de 4s) · Turnos ajenos en silencio total (0.0).`,
      );
    } finally {
      setRefiningOverlaps(false);
      setOverlapRefineLabel('');
    }
  };

  const handleUploadLocalOnnx = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setOnnxLoadingLocal(true);
    setStatusNotice(`Cargando ${file.name} en runtime ONNX WASM...`);
    try {
      const res = await loadLocalOnnxModel(onnxTargetSlot, file);
      if (res.ok && onnxTargetSlot === 'speech_sep') {
        cachedNeuralStreamsRef.current = null;
      }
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
      <header className="relative z-30 border-b border-white/[0.08] bg-[#0c0f12] px-6 py-3 flex items-center justify-between gap-6">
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

        {/* Zone 2: Clean Single-Line Nav Links + Dynamic Ecosystem Links */}
        <nav className="flex items-center gap-6 text-sm font-medium text-[#9aa6b4]">
          {[
            {
              id: 'vox3d' as StudioTab,
              label: 'Laboratorio 3DX',
              tip: 'Estudio multipista con Bóveda 3DX, Sonido Esencial, Resíntesis Vocal y Mezcla Binaural HRTF.',
            },
            {
              id: 'stems' as StudioTab,
              label: 'Separador Musical',
              tip: 'Descomposición neuronal UVR-MDX-NET en 4 stems con espacialización binaural 24-bit.',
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

      {/* Paso 1: Subir Video o Audio + Barra de Progreso + Timecode y Exportación */}
      <div className="border-b border-white/[0.08] bg-[#13181e] px-6 py-3 flex flex-wrap items-center justify-between gap-3">
        {/* Left: Primary Upload CTA, Demo & 3-Stage Auto-Separation Progress */}
        <div className="flex flex-wrap items-center gap-3">
          <label className="px-4 py-2 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-bold flex items-center gap-2 cursor-pointer transition-colors whitespace-nowrap shrink-0 shadow-sm">
            <FolderUp className="w-4 h-4" />
            <span>Subir Video o Audio</span>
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
            className="px-3 py-2 rounded-lg bg-[#0c0f12] hover:bg-[#1c232b] border border-[#c8a642]/40 text-xs font-medium text-[#f5dfa0] flex items-center gap-1.5 cursor-pointer transition-colors whitespace-nowrap shrink-0"
          >
            <Sparkles className="w-3.5 h-3.5 text-[#c8a642]" />
            <span>Escena Demo</span>
          </button>

          <input
            type="text"
            value={projectTitle}
            onChange={(e) => setProjectTitle(e.target.value)}
            aria-label="Título de la escena"
            className="bg-[#0c0f12] border border-white/10 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-[#e8ecf1] w-32 focus:outline-none focus:border-[#c8a642]"
          />

          {/* 3-Stage Progress Bar: Analizando voces → Separando personajes → Listo */}
          <div className="flex flex-col gap-1 min-w-[270px] sm:min-w-[320px] pl-2 border-l border-white/10">
            <div className="flex items-center justify-between text-[11px] gap-2">
              <div className="flex items-center gap-2 font-medium">
                <span
                  className={
                    importStage.step >= 1
                      ? importStage.step === 1
                        ? 'text-[#f5dfa0]'
                        : 'text-emerald-300'
                      : 'text-[#7c8795]'
                  }
                >
                  Analizando voces
                </span>
                <span className="text-[#4a5564]">→</span>
                <span
                  className={
                    importStage.step >= 2
                      ? importStage.step === 2
                        ? 'text-[#f5dfa0]'
                        : 'text-emerald-300'
                      : 'text-[#7c8795]'
                  }
                >
                  Separando personajes
                </span>
                <span className="text-[#4a5564]">→</span>
                <span
                  className={`inline-flex items-center gap-1 ${
                    importStage.step === 3 ? 'text-emerald-300 font-semibold' : 'text-[#7c8795]'
                  }`}
                >
                  {importStage.step === 3 && <CheckCircle2 className="w-3 h-3 text-emerald-400" />}
                  <span>Listo</span>
                </span>
              </div>
              <span className="font-mono text-[10px] text-[#9aa6b4] tabular-nums">
                {importStage.pct}%
              </span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-[#0c0f12] overflow-hidden border border-white/[0.06]">
              <div
                className={`h-full transition-all duration-300 ${
                  importStage.step === 3 ? 'bg-emerald-400' : 'bg-[#c8a642]'
                }`}
                style={{width: `${importStage.pct}%`}}
              />
            </div>
          </div>
        </div>

        {/* Right: Multi-FPS, Timecode, Session & Master Export */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 bg-[#0c0f12] border border-white/10 rounded-lg px-2 py-1">
            <span className="text-[11px] text-[#8f9baa]">FPS</span>
            <select
              value={fps}
              onChange={(e) => setFps(e.target.value as FpsOption)}
              aria-label="Cuadros por segundo"
              className="bg-transparent font-mono text-xs font-semibold text-[#c8a642] focus:outline-none cursor-pointer"
            >
              {FPS_OPTIONS.map((f) => (
                <option key={f} value={f} className="bg-[#151a20] text-[#e8ecf1]">
                  {f}
                </option>
              ))}
            </select>
          </div>

          <div className="font-mono text-sm font-semibold text-[#e8ecf1] bg-[#0c0f12] border border-white/10 rounded-lg px-2.5 py-1 tabular-nums tracking-wider">
            {formatTimecode(currentTime, fps)}
          </div>

          <button
            type="button"
            onClick={handleSaveSession}
            className="px-2.5 py-1.5 rounded-lg bg-[#0c0f12] hover:bg-[#1e252e] border border-white/10 text-xs font-medium text-[#cfd8e3] flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
          >
            <Save className="w-3.5 h-3.5 text-[#c8a642]" />
            <span>Guardar</span>
          </button>

          <button
            type="button"
            disabled={!originalBuffer || exportingBinaural}
            onClick={handleExportCleanWav}
            className="px-3 py-1.5 rounded-lg bg-[#1c232b] hover:bg-[#252e39] border border-[#c8a642]/55 text-[#f5dfa0] text-xs font-semibold flex items-center gap-1.5 disabled:opacity-40 cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5 text-[#c8a642]" />
            <span>
              {gainTelemetry.binauralActive
                ? 'Exportar Binaural (24-bit)'
                : 'Exportar Master (.WAV)'}
            </span>
          </button>
        </div>
      </div>

      {/* Main DAW Workspace */}
      <main className="flex-1 max-w-[1600px] w-full mx-auto px-5 py-4 space-y-3.5">
        {/* Contextual User, Clean Inline ONNX Telemetry & Local .onnx Loader */}
        <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-[#8f9baa]">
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
            <span className="inline-flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-[11px] text-[#9aa6b4]">
              <Cpu className="w-3.5 h-3.5 text-[#c8a642]" />
              {(['speech_sep', 'denoise', 'vad', 'music_sep'] as NeuralSlotKey[]).map((key, i) => {
                const slot = neuralTelemetry.slots[key];
                const isNeural = slot.status === 'active' || slot.status === 'local';
                const isLoading = slot.status === 'loading';
                const pct = slot.progressPct;
                return (
                  <React.Fragment key={key}>
                    {i > 0 && <span className="text-[#4a5564]">·</span>}
                    <span
                      title={`${slot.modelName} (${slot.r2Url}) — ${slot.detail}`}
                      className={`inline-flex items-center gap-1.5 tabular-nums ${
                        slot.status === 'local'
                          ? 'text-sky-300'
                          : isNeural
                            ? 'text-emerald-300'
                            : isLoading
                              ? 'text-[#f5dfa0]'
                              : 'text-[#8f9baa]'
                      }`}
                    >
                      <span>
                        {slot.label}:{' '}
                        {slot.status === 'local'
                          ? 'Local'
                          : isNeural
                            ? 'R2'
                            : isLoading
                              ? pct !== undefined
                                ? `${pct}%`
                                : slot.loadedMb
                                  ? `${slot.loadedMb}MB`
                                  : '...'
                              : 'DSP'}
                      </span>
                      {isLoading && (
                        <span className="inline-block w-12 h-1.5 rounded-full bg-[#0c0f12] border border-white/10 overflow-hidden">
                          <span
                            className="block h-full bg-[#c8a642] transition-all duration-150"
                            style={{width: `${pct !== undefined ? Math.max(8, pct) : 45}%`}}
                          />
                        </span>
                      )}
                    </span>
                  </React.Fragment>
                );
              })}
            </span>
            {processingDsp && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-[#c8a642]">Actualizando pistas aisladas...</span>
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
            {originalBuffer && speakers.length >= 2 && (
              <button
                type="button"
                disabled={refiningOverlaps || processingDsp}
                onClick={handleRefineOverlapsWithMossFormer2}
                title="Ejecuta speech_sep.onnx (MossFormer2 R2) únicamente en los bloques de 4s donde dos voces hablan a la vez"
                className="px-2.5 py-1 rounded-lg bg-[#1c232b] hover:bg-[#26303b] border border-[#c8a642]/50 text-[11px] font-semibold text-[#f5dfa0] flex items-center gap-1.5 cursor-pointer disabled:opacity-45 whitespace-nowrap"
              >
                <Sparkles className="w-3.5 h-3.5 text-[#c8a642]" />
                <span>
                  {refiningOverlaps
                    ? overlapRefineLabel || 'Refinando Overlaps...'
                    : overlapBlockCount > 0
                      ? `Refinar Overlaps con MossFormer2 R2 (${overlapBlockCount})`
                      : 'Refinar Overlaps con MossFormer2 R2'}
                </span>
              </button>
            )}

            <button
              type="button"
              onClick={() => setOnnxLoaderOpen((prev) => !prev)}
              className="px-2.5 py-1 rounded-lg bg-[#151a20] hover:bg-[#1e252e] border border-white/10 text-[11px] font-medium text-[#cfd8e3] flex items-center gap-1.5 cursor-pointer"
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
          </div>
        </div>

        {/* TAB 1: ADOBE-STYLE 3-ZONE DAW WORKSPACE */}
        {activeTab === 'vox3d' && (
          <div className="space-y-2.5">
            {/* ZONES 1 & 2: Protagonist 3DX Vault (>=75% central area) + Right Lateral "Sonido Esencial" Inspector */}
            <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_310px] xl:grid-cols-[minmax(0,1fr)_340px] gap-4 items-stretch">
              {/* Upper-Center Zone: Compact Floating 4-Tool Bar + Full-Scale 3DX Volumetric Viewport */}
              <div className="min-w-0 flex flex-col gap-2.5 h-full">
                {/* Compact Floating Toolbar above 3DX Viewport */}
                <div className="rounded-xl bg-[#151a20] border border-white/[0.08] px-3 py-2 flex flex-wrap items-center justify-between gap-2.5">
                  {/* 4 Spatial Editing Tools */}
                  <div className="flex items-center gap-1 p-1 rounded-lg bg-[#0c0f12] border border-white/[0.06]">
                    {[
                      {id: 'orbit' as ToolMode3D, label: 'Cursor · Órbita', icon: Orbit},
                      {id: 'click' as ToolMode3D, label: 'Clic', icon: MousePointerClick},
                      {id: 'lasso' as ToolMode3D, label: 'Lazo', icon: Lasso},
                      {id: 'eraser' as ToolMode3D, label: 'Borrador', icon: Eraser},
                    ].map((t) => {
                      const Icon = t.icon;
                      const active = toolMode === t.id;
                      return (
                        <button
                          key={t.id}
                          type="button"
                          onClick={() => setToolMode(t.id)}
                          className={`px-2.5 py-1 rounded-md text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                            active
                              ? 'bg-[#c8a642] text-[#0c0f12] font-semibold'
                              : 'text-[#9aa6b4] hover:text-white hover:bg-white/5'
                          }`}
                        >
                          <Icon className="w-3.5 h-3.5" />
                          <span>{t.label}</span>
                        </button>
                      );
                    })}
                  </div>

                  {/* Compact Estela / Nodo / Radio Sliders */}
                  <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#9aa6b4]">
                    <label className="flex items-center gap-1.5">
                      <span>Estela</span>
                      <input
                        type="range"
                        min={0.1}
                        max={5.0}
                        step={0.1}
                        value={lifetimeSeconds}
                        onChange={(e) => setLifetimeSeconds(Number(e.target.value))}
                        className="w-14 accent-[#c8a642] cursor-pointer"
                      />
                      <span className="font-mono text-[#e8ecf1] w-7 tabular-nums">
                        {lifetimeSeconds.toFixed(1)}s
                      </span>
                    </label>
                    <label className="flex items-center gap-1.5">
                      <span>Nodo</span>
                      <input
                        type="range"
                        min={0.3}
                        max={2.4}
                        step={0.1}
                        value={nodeSizeScale}
                        onChange={(e) => setNodeSizeScale(Number(e.target.value))}
                        className="w-14 accent-[#c8a642] cursor-pointer"
                      />
                      <span className="font-mono text-[#e8ecf1] w-7 tabular-nums">
                        {nodeSizeScale.toFixed(1)}x
                      </span>
                    </label>
                    <label className="flex items-center gap-1.5">
                      <span>Radio</span>
                      <input
                        type="range"
                        min={6}
                        max={64}
                        step={2}
                        value={brushRadiusPx}
                        onChange={(e) => setBrushRadiusPx(Number(e.target.value))}
                        className="w-14 accent-[#c8a642] cursor-pointer"
                      />
                      <span className="font-mono text-[#e8ecf1] w-8 tabular-nums">
                        {brushRadiusPx}px
                      </span>
                    </label>
                  </div>

                  {/* Reassign Selected Points to Speaker + Undo */}
                  <div className="flex items-center gap-1.5">
                    {selectedPointIds.size > 0 && speakers.length > 0 && (
                      <>
                        <select
                          value={reassignTarget}
                          onChange={(e) => setReassignTarget(e.target.value)}
                          aria-label="Reasignar selección a personaje"
                          className="bg-[#0c0f12] border border-white/15 rounded-md px-2 py-1 text-xs text-[#e8ecf1] focus:outline-none focus:border-[#c8a642] max-w-[140px]"
                        >
                          {speakers.map((sp) => (
                            <option key={sp.id} value={sp.id}>
                              {sp.name}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          onClick={() => handleReassignPoints(reassignTarget)}
                          className="px-2.5 py-1 rounded-md bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] font-semibold text-xs flex items-center gap-1 cursor-pointer whitespace-nowrap shrink-0"
                        >
                          <UserCheck className="w-3.5 h-3.5" />
                          <span>Reasignar ({selectedPointIds.size})</span>
                        </button>
                      </>
                    )}
                    <button
                      type="button"
                      onClick={handleUndo}
                      disabled={undoStack.length === 0}
                      title="Deshacer último cambio (Ctrl+Z)"
                      className="px-2.5 py-1 rounded-md bg-[#0c0f12] border border-white/10 text-xs text-[#cfd8e3] hover:text-white disabled:opacity-35 flex items-center gap-1 cursor-pointer whitespace-nowrap shrink-0"
                    >
                      <Undo2 className="w-3.5 h-3.5" />
                      <span>Deshacer</span>
                    </button>
                  </div>
                </div>

                {/* Protagonist 3DX Volumetric Viewport with Compact Collapsible Floating Monitor (Top-Left, <=280px) */}
                <div className="relative w-full flex-1 min-h-[380px] flex flex-col">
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
                    nodeSizeScale={nodeSizeScale}
                    brushRadiusPx={brushRadiusPx}
                    hideBottomDock
                    audioBuffer={
                      abMode === 'original' ? originalBuffer : cleanedBuffer || originalBuffer
                    }
                  />

                  {/* Compact Collapsible Floating Monitor de Escena (Max 280px) */}
                  <div className="absolute top-3 left-3 z-20 w-[264px] max-w-[280px] rounded-xl bg-[#11151b]/95 border border-white/15 shadow-2xl overflow-hidden">
                    <div className="px-2.5 py-1.5 flex items-center justify-between gap-1.5 border-b border-white/[0.08] bg-[#151a20]/90">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <Film className="w-3.5 h-3.5 text-[#c8a642] shrink-0" />
                        <span className="text-[11px] font-semibold text-[#e8ecf1] truncate">
                          Monitor ({fps} fps)
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <span className="font-mono text-[10px] text-[#8f9baa] tabular-nums">
                          {duration > 0 ? `${duration.toFixed(1)}s` : 'Vacío'}
                        </span>
                        <button
                          type="button"
                          onClick={() => setMonitorCollapsed((prev) => !prev)}
                          title={monitorCollapsed ? 'Expandir Monitor de Escena' : 'Colapsar Monitor de Escena'}
                          aria-label={monitorCollapsed ? 'Expandir Monitor de Escena' : 'Colapsar Monitor de Escena'}
                          className="p-0.5 rounded hover:bg-white/10 text-[#9aa6b4] hover:text-white cursor-pointer"
                        >
                          {monitorCollapsed ? (
                            <ChevronDown className="w-3.5 h-3.5" />
                          ) : (
                            <ChevronUp className="w-3.5 h-3.5" />
                          )}
                        </button>
                      </div>
                    </div>

                    <div className={monitorCollapsed ? 'hidden' : 'p-2 space-y-2'}>
                      {videoUrl ? (
                        <video
                          ref={videoRef}
                          src={videoUrl}
                          playsInline
                          className="w-full h-[132px] rounded-lg bg-black object-contain border border-white/10"
                        />
                      ) : (
                        <div className="w-full h-[94px] rounded-lg bg-[#0c0f12] border border-white/[0.06] flex flex-col items-center justify-center p-2.5 text-center gap-1.5">
                          <p className="text-[10px] text-[#9aa6b4] leading-snug">
                            {originalBuffer
                              ? 'Audio y timecode sincronizados con Bóveda 3DX.'
                              : 'Sube video/audio o prueba la Escena Demo.'}
                          </p>
                          {!originalBuffer && (
                            <button
                              type="button"
                              onClick={handleLoadDemoScene}
                              className="px-2.5 py-1 rounded-md bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-[11px] font-semibold flex items-center gap-1 cursor-pointer whitespace-nowrap"
                            >
                              <Sparkles className="w-3 h-3" />
                              <span>Escena Demo</span>
                            </button>
                          )}
                        </div>
                      )}

                      <div className="flex items-center justify-between gap-1 text-[10px] text-[#7c8795] border-t border-white/[0.06] pt-1.5">
                        {(['audifonos', 'celular', 'televisor', 'mono'] as MonitorMode[]).map(
                          (m) => (
                            <button
                              key={m}
                              type="button"
                              onClick={() => setMonitorMode(m)}
                              className={`px-1.5 py-0.5 rounded capitalize cursor-pointer whitespace-nowrap ${
                                monitorMode === m
                                  ? 'bg-[#c8a642]/20 text-[#f5dfa0] border border-[#c8a642]/45'
                                  : 'text-[#8f9baa] hover:text-white'
                              }`}
                            >
                              {m === 'audifonos' ? 'Audíf.' : m === 'celular' ? 'Cel.' : m}
                            </button>
                          ),
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Right Lateral Zone: Contextual "Sonido Esencial" Inspector */}
              <div className="min-w-0">
                <EssentialSoundPanel
                  target={essentialTarget}
                  onChangeTarget={setEssentialTarget}
                  speakers={speakers}
                  activeBuffer={originalBuffer}
                  cleanedBuffer={cleanedBuffer}
                  currentTime={currentTime}
                  environment={environment}
                  onChangeEnvironment={setEnvironment}
                  cleanup={cleanup}
                  onToggleCleanup={(key) =>
                    setCleanup((prev) => ({...prev, [key]: !prev[key]}))
                  }
                  gainTelemetry={gainTelemetry}
                  exportingSpeakerId={exportingSpeakerId}
                  exportingBinaural={exportingBinaural}
                  onAddSpeaker={handleAddSpeaker}
                  onRenameSpeaker={handleRenameSpeaker}
                  onRemoveSpeaker={handleRemoveSpeaker}
                  onToggleMute={handleToggleMuteSpeaker}
                  onToggleSolo={handleToggleSoloSpeaker}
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
                      prev.map((s) =>
                        s.id === id ? {...s, otherTurnAttenuationDb} : s,
                      ),
                    )
                  }
                  onChangeReleaseMs={(id, releaseMs) =>
                    setSpeakers((prev) =>
                      prev.map((s) => (s.id === id ? {...s, releaseMs} : s)),
                    )
                  }
                  onChangePresence={handleChangePresence}
                  onChangeBinaural={handleChangeBinaural}
                  onSelectSpeakerColor={handleSelectSpeakerColor}
                  onUpdateVoicePrint={handleUpdateVoicePrint}
                  onDownloadSpeakerWav={handleDownloadSpeakerWav}
                  onExportBinaural24Bit={handleExportBinaural24Bit}
                  onApplyProcessedBuffer={(buf, label) => {
                    cachedNeuralStreamsRef.current = null;
                    setOriginalBuffer(buf);
                    setStatusNotice(label);
                  }}
                />
              </div>
            </div>

            {/* Paso 2: Línea de Tiempo Multipista Real con Ondas Reales y Botones S / M / WAV */}
            <MultitrackTimeline
              originalBuffer={originalBuffer}
              cleanedBuffer={cleanedBuffer}
              speakerBuffers={speakerBuffers}
              points={points}
              speakers={speakers}
              duration={duration}
              currentTime={currentTime}
              fps={fps}
              isPlaying={isPlaying}
              loopEnabled={loopEnabled}
              abMode={abMode}
              essentialTarget={essentialTarget}
              selectedPointIds={selectedPointIds}
              exportingSpeakerId={exportingSpeakerId}
              onSelectTarget={setEssentialTarget}
              onTogglePlay={handleTogglePlay}
              onSeek={handleSeek}
              onToggleLoop={() => setLoopEnabled((v) => !v)}
              onChangeAbMode={setAbMode}
              onToggleSolo={handleToggleSoloSpeaker}
              onToggleMute={handleToggleMuteSpeaker}
              onDownloadSpeakerWav={handleDownloadSpeakerWav}
              onAddSpeaker={handleAddSpeaker}
              onSelectPoints={setSelectedPointIds}
              onAttenuateTimeRange={handleAttenuateTimeRange}
            />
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
