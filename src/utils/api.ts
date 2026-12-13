import {
  AdminDashboardData,
  EcosystemConfig,
  EcosystemLink,
  UserProfileType,
  UserSession,
} from '../types';

const SESSION_STORAGE_KEY = 'anida_vox_session_v1';

export const DEFAULT_ECOSYSTEM_LINKS: EcosystemLink[] = [
  {
    id: 'anida-web',
    nombre: 'ANIDA Web',
    url: 'https://anida.cl',
    descripcion: 'Portal central del ecosistema audiovisual, catálogo formativo y comunidad ANIDA.',
  },
  {
    id: 'anida-360',
    nombre: 'ANIDA 360°',
    url: 'https://anida-360.anida-pichilemu.workers.dev',
    descripcion: 'Entorno inmersivo 360°, recorridos espaciales y proyectos interactivos ANIDA.',
  },
];

export function getSavedUserSession(): UserSession | null {
  try {
    const raw = localStorage.getItem(SESSION_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<UserSession>;
    if (!parsed.nombre_completo || !parsed.correo) return null;
    return {
      nombre_completo: parsed.nombre_completo,
      correo: parsed.correo,
      perfil: parsed.perfil === 'estudiante' ? 'estudiante' : 'autodidacta',
      institucion: parsed.institucion || '',
    };
  } catch {
    return null;
  }
}

export function saveUserSessionLocal(session: UserSession): void {
  try {
    localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(session));
  } catch {
    // Ignore storage quota errors
  }
}

export function clearUserSessionLocal(): void {
  try {
    localStorage.removeItem(SESSION_STORAGE_KEY);
  } catch {
    // Ignore
  }
}

export async function registerUserSilently(payload: {
  nombre_completo: string;
  correo: string;
  perfil: UserProfileType;
  institucion: string;
}): Promise<void> {
  try {
    await fetch('/api/usuarios', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
  } catch {
    // Do not block local workspace if D1/network is unreachable
  }
}

export async function logProjectMetricSilently(payload: {
  titulo: string;
  duracion_segundos: number;
  fps: string;
  cantidad_personajes: number;
  herramienta_usada: string;
  filtros_activos: string[];
  entorno: string;
  correo_usuario: string;
}): Promise<void> {
  try {
    await fetch('/api/proyectos', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        ...payload,
        filtros_activos: payload.filtros_activos.join(', '),
      }),
    });
  } catch {
    // Non-blocking telemetry
  }
}

export async function uploadMediaToR2Silently(file: File): Promise<string | null> {
  try {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch('/api/upload', {
      method: 'POST',
      body: form,
    });
    if (!res.ok) return null;
    const data = (await res.json()) as {url?: string};
    return data.url || null;
  } catch {
    return null;
  }
}

export async function fetchEcosystemConfig(): Promise<EcosystemConfig> {
  try {
    const res = await fetch('/api/config-ecosistema');
    if (!res.ok) throw new Error('Config unavailable');
    const data = (await res.json()) as Partial<EcosystemConfig>;
    if (Array.isArray(data.links) && data.links.length > 0) {
      return {links: data.links};
    }
    return {links: DEFAULT_ECOSYSTEM_LINKS};
  } catch {
    return {links: DEFAULT_ECOSYSTEM_LINKS};
  }
}

export async function fetchAdminStatus(): Promise<{
  configuredViaEnv: boolean;
  hasClaimedHash: boolean;
}> {
  const res = await fetch('/api/admin/status');
  if (!res.ok) {
    throw new Error('No se pudo consultar el estado de administrador.');
  }
  return res.json();
}

export async function bootstrapAdminPassword(password: string): Promise<string> {
  const res = await fetch('/api/admin/bootstrap', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({password}),
  });
  const data = (await res.json()) as {token?: string; error?: string};
  if (!res.ok || !data.token) {
    throw new Error(data.error || 'No se pudo configurar la clave inicial.');
  }
  return data.token;
}

export async function loginAdmin(password: string): Promise<string> {
  const res = await fetch('/api/admin/login', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({password}),
  });
  const data = (await res.json()) as {token?: string; error?: string};
  if (!res.ok || !data.token) {
    throw new Error(data.error || 'Error de autenticación.');
  }
  return data.token;
}

export async function fetchAdminDashboard(token: string): Promise<AdminDashboardData> {
  const res = await fetch('/api/admin/dashboard', {
    headers: {Authorization: `Bearer ${token}`},
  });
  const data = (await res.json()) as AdminDashboardData & {error?: string};
  if (!res.ok) {
    throw new Error(data.error || 'Error al cargar el panel de administrador.');
  }
  return data;
}

export async function updateEcosystemConfig(
  token: string,
  config: EcosystemConfig,
): Promise<EcosystemConfig> {
  const res = await fetch('/api/admin/config-ecosistema', {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(config),
  });
  const data = (await res.json()) as {config?: EcosystemConfig; error?: string};
  if (!res.ok || !data.config) {
    throw new Error(data.error || 'Error al actualizar enlaces del ecosistema.');
  }
  return data.config;
}
