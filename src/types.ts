export type UserProfileType = 'estudiante' | 'autodidacta';

export interface UserSession {
  nombre_completo: string;
  correo: string;
  perfil: UserProfileType;
  institucion: string;
}

export interface EcosystemLink {
  id: string;
  nombre: string;
  url: string;
  descripcion?: string;
}

export interface EcosystemConfig {
  links: EcosystemLink[];
}

export type FpsOption =
  | '23.976'
  | '24'
  | '25'
  | '29.97'
  | '30'
  | '50'
  | '59.94'
  | '60'
  | '120';

export const FPS_OPTIONS: FpsOption[] = [
  '23.976',
  '24',
  '25',
  '29.97',
  '30',
  '50',
  '59.94',
  '60',
  '120',
];

export type EnvironmentType =
  | 'Estudio / Set'
  | 'Calle / Exterior'
  | 'Oficina / Interior'
  | 'Pieza con Eco / Reverberación';

export const ENVIRONMENT_OPTIONS: EnvironmentType[] = [
  'Estudio / Set',
  'Calle / Exterior',
  'Oficina / Interior',
  'Pieza con Eco / Reverberación',
];

export interface CleanupSettings {
  boomThump: boolean;
  lavalierRustle: boolean;
  windPop: boolean;
  electricalHum: boolean;
  deReverb: boolean;
}

export interface VoiceFingerprint {
  f0: number;
  centroid: number;
  formantRatio: number;
  formant1?: number;
  formant2?: number;
  spectralEnvelope?: number[];
  mfcc?: number[];
  sampleDuration: number;
  source: 'auto' | 'microfono' | 'fragmento';
}

export interface BinauralPosition {
  enabled: boolean;
  azimuthDeg: number; // -180 to +180 deg
  elevationDeg: number; // -45 to +45 deg
  distanceM: number; // 0.5 to 5.0 m
}

export interface SpeakerCharacter {
  id: string;
  name: string;
  color: string;
  muted: boolean;
  solo: boolean;
  gain: number;
  vocalSelectivity: number; // 0..100 -> Wiener mask exponent p = 1.0..4.0
  otherTurnAttenuationDb: number; // -12..-60 dB (at -60 = total silence)
  releaseMs: number; // 10..200 ms gate release
  studioPresence: number; // 0..100% harmonic resynthesis (3.5-10 kHz) + warmth (110-220 Hz)
  binaural: BinauralPosition;
  voicePrint: VoiceFingerprint | null;
}

export interface AudioPoint3D {
  id: number;
  time: number;
  duration: number;
  x: number;
  y: number;
  z: number;
  rms: number;
  f0: number;
  centroid: number;
  formantRatio: number;
  pan: number;
  speakerId: string;
  secondarySpeakerId?: string | null;
  overlapRatio?: number;
  erased: boolean;
}

export type ToolMode3D = 'orbit' | 'click' | 'lasso' | 'eraser';

export type StudioTab = 'vox3d' | 'stems' | 'herramientas';

export type MonitorMode = 'audifonos' | 'celular' | 'televisor' | 'mono';

export type LufsPreset = -14 | -23 | -24;

export type WorkflowStep = 1 | 2 | 3;

export type EssentialSoundTarget =
  | {kind: 'scene'}
  | {kind: 'speaker'; speakerId: string};

export interface GainReductionTelemetry {
  peakReductionDb: number;
  turnGateReductionDb: number;
  outputPeakDb: number;
  binauralActive: boolean;
  presenceActivePct: number;
}

export interface LoudnessMetrics {
  integratedLufs: number;
  truePeakDb: number;
  shortTermMaxLufs: number;
  dynamicRangeLu: number;
}

export interface StemTrack {
  id: 'voz' | 'percusion' | 'bajo' | 'instrumental';
  name: string;
  color: string;
  buffer: AudioBuffer;
  volume: number;
  muted: boolean;
  solo: boolean;
  energy: number;
}

export interface AdminUserRecord {
  id: number;
  nombre_completo: string;
  correo: string;
  perfil: UserProfileType;
  institucion: string;
  fecha_registro: string;
  ultima_actividad: string;
  proyectos_count: number;
}

export interface AdminProjectRecord {
  id: number;
  titulo: string;
  duracion_segundos: number;
  fps: string;
  cantidad_personajes: number;
  herramienta_usada: string;
  filtros_activos: string;
  entorno: string;
  correo_usuario: string;
  fecha_creacion: string;
}

export interface ToolFilterUsageStat {
  nombre: string;
  categoria: 'herramienta' | 'filtro';
  usos: number;
  porcentaje: number;
}

export interface AdminDashboardData {
  config: EcosystemConfig;
  usuarios: AdminUserRecord[];
  proyectos: AdminProjectRecord[];
  analytics: ToolFilterUsageStat[];
  stats: {
    totalUsuarios: number;
    estudiantesCount: number;
    autodidactasCount: number;
    totalProyectos: number;
    duracionTotalSegundos: number;
  };
}
