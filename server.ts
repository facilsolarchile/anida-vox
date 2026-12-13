import crypto from 'crypto';
import dotenv from 'dotenv';
import express, {NextFunction, Request, Response} from 'express';
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;
const DATA_DIR = path.resolve(__dirname, 'data');
const UPLOADS_DIR = path.resolve(DATA_DIR, 'uploads');
const STORE_PATH = path.resolve(DATA_DIR, 'anida_vox_store.json');

interface EcosystemLink {
  id: string;
  nombre: string;
  url: string;
  descripcion?: string;
}

interface UsuarioVox {
  id: number;
  nombre_completo: string;
  correo: string;
  perfil: 'estudiante' | 'autodidacta';
  institucion: string;
  fecha_registro: string;
  ultima_actividad: string;
}

interface ProyectoRealizado {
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

interface LocalStore {
  nextUsuarioId: number;
  nextProyectoId: number;
  usuarios_vox: UsuarioVox[];
  proyectos_realizados: ProyectoRealizado[];
  ecosystem_links: EcosystemLink[];
  admin_password_hash: string | null;
}

const DEFAULT_LINKS: EcosystemLink[] = [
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

function ensureStore(): LocalStore {
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, {recursive: true});
  }
  if (!fs.existsSync(UPLOADS_DIR)) {
    fs.mkdirSync(UPLOADS_DIR, {recursive: true});
  }
  if (!STORE_PATH.startsWith(DATA_DIR + path.sep)) {
    throw new Error('Ruta de almacenamiento inválida');
  }
  if (!fs.existsSync(STORE_PATH)) {
    const initial: LocalStore = {
      nextUsuarioId: 1,
      nextProyectoId: 1,
      usuarios_vox: [],
      proyectos_realizados: [],
      ecosystem_links: DEFAULT_LINKS.map((l) => ({...l})),
      admin_password_hash: null,
    };
    fs.writeFileSync(STORE_PATH, JSON.stringify(initial, null, 2), 'utf-8');
    return initial;
  }

  const raw = fs.readFileSync(STORE_PATH, 'utf-8');
  const parsed = JSON.parse(raw) as Partial<LocalStore> & {
    config_ecosistema?: {anida_web_url?: string; anida_360_url?: string};
  };

  let links: EcosystemLink[] = [];
  if (Array.isArray(parsed.ecosystem_links) && parsed.ecosystem_links.length > 0) {
    links = parsed.ecosystem_links;
  } else if (parsed.config_ecosistema) {
    links = [
      {
        id: 'anida-web',
        nombre: 'ANIDA Web',
        url: parsed.config_ecosistema.anida_web_url || 'https://anida.cl',
        descripcion: DEFAULT_LINKS[0].descripcion,
      },
      {
        id: 'anida-360',
        nombre: 'ANIDA 360°',
        url:
          parsed.config_ecosistema.anida_360_url ||
          'https://anida-360.anida-pichilemu.workers.dev',
        descripcion: DEFAULT_LINKS[1].descripcion,
      },
    ];
  } else {
    links = DEFAULT_LINKS.map((l) => ({...l}));
  }

  return {
    nextUsuarioId: parsed.nextUsuarioId ?? 1,
    nextProyectoId: parsed.nextProyectoId ?? 1,
    usuarios_vox: Array.isArray(parsed.usuarios_vox) ? parsed.usuarios_vox : [],
    proyectos_realizados: Array.isArray(parsed.proyectos_realizados)
      ? parsed.proyectos_realizados.map((p) => ({
          ...p,
          filtros_activos: p.filtros_activos || '',
        }))
      : [],
    ecosystem_links: links,
    admin_password_hash: parsed.admin_password_hash ?? null,
  };
}

function saveStore(store: LocalStore): void {
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, {recursive: true});
  }
  const tmpPath = `${STORE_PATH}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify(store, null, 2), 'utf-8');
  fs.renameSync(tmpPath, STORE_PATH);
}

const TOKEN_SECRET =
  process.env.SESSION_SECRET && process.env.SESSION_SECRET.length >= 16
    ? Buffer.from(process.env.SESSION_SECRET, 'utf-8')
    : crypto.randomBytes(32);

function hashPasswordScrypt(password: string): string {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return `${salt}:${derived}`;
}

function verifyPasswordScrypt(password: string, stored: string): boolean {
  const parts = stored.split(':');
  if (parts.length !== 2) return false;
  const [salt, hashHex] = parts;
  if (!salt || !hashHex) return false;
  const derived = crypto.scryptSync(password, salt, 64);
  const expected = Buffer.from(hashHex, 'hex');
  if (derived.length !== expected.length) return false;
  return crypto.timingSafeEqual(derived, expected);
}

function constantTimeCompareString(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'utf-8');
  const bufB = Buffer.from(b, 'utf-8');
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

function signAdminToken(): string {
  const payload = Buffer.from(
    JSON.stringify({
      role: 'admin',
      exp: Date.now() + 4 * 60 * 60 * 1000,
      nonce: crypto.randomBytes(8).toString('hex'),
    }),
  ).toString('base64url');
  const sig = crypto
    .createHmac('sha256', TOKEN_SECRET)
    .update(payload)
    .digest('base64url');
  return `${payload}.${sig}`;
}

function verifyAdminToken(token: string | undefined): boolean {
  if (!token) return false;
  const parts = token.split('.');
  if (parts.length !== 2) return false;
  const [payload, sig] = parts;
  const expectedSig = crypto
    .createHmac('sha256', TOKEN_SECRET)
    .update(payload)
    .digest('base64url');
  if (!constantTimeCompareString(sig, expectedSig)) return false;
  try {
    const parsed = JSON.parse(Buffer.from(payload, 'base64url').toString('utf-8')) as {
      role?: string;
      exp?: number;
    };
    return parsed.role === 'admin' && typeof parsed.exp === 'number' && parsed.exp > Date.now();
  } catch {
    return false;
  }
}

function requireAdmin(req: Request, res: Response, next: NextFunction): void {
  const auth = req.headers.authorization;
  const token = auth && auth.startsWith('Bearer ') ? auth.slice(7).trim() : undefined;
  if (!verifyAdminToken(token)) {
    res.status(401).json({error: 'Sesión de administrador no autorizada o expirada.'});
    return;
  }
  next();
}

function isValidHttpUrl(value: string): boolean {
  try {
    const parsed = new URL(value);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

function sanitizeText(input: unknown, maxLen = 160): string {
  if (typeof input !== 'string') return '';
  return input.replace(/[\u0000-\u001F\u007F]/g, '').trim().slice(0, maxLen);
}

function computeUsageAnalytics(proyectos: ProyectoRealizado[]) {
  const total = proyectos.length;
  const toolCounts = new Map<string, number>();
  const filterCounts = new Map<string, number>();

  for (const p of proyectos) {
    const tool = p.herramienta_usada || 'Limpieza 3DX';
    toolCounts.set(tool, (toolCounts.get(tool) || 0) + 1);

    if (p.filtros_activos) {
      const parts = p.filtros_activos
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      for (const f of parts) {
        filterCounts.set(f, (filterCounts.get(f) || 0) + 1);
      }
    }
  }

  const stats: Array<{
    nombre: string;
    categoria: 'herramienta' | 'filtro';
    usos: number;
    porcentaje: number;
  }> = [];

  for (const [nombre, usos] of toolCounts.entries()) {
    stats.push({
      nombre,
      categoria: 'herramienta',
      usos,
      porcentaje: total > 0 ? Math.round((usos / total) * 100) : 0,
    });
  }
  for (const [nombre, usos] of filterCounts.entries()) {
    stats.push({
      nombre,
      categoria: 'filtro',
      usos,
      porcentaje: total > 0 ? Math.round((usos / total) * 100) : 0,
    });
  }

  return stats.sort((a, b) => b.usos - a.usos);
}

const ALLOWED_MEDIA_EXTS = new Set(['.mp4', '.mov', '.webm', '.mkv', '.wav', '.mp3', '.m4a']);

async function startServer() {
  const app = express();
  app.use(express.json({limit: '1mb'}));

  // Public ecosystem links
  app.get('/api/config-ecosistema', (_req: Request, res: Response) => {
    const store = ensureStore();
    res.json({links: store.ecosystem_links});
  });

  // Register or update student / independent filmmaker profile
  app.post('/api/usuarios', (req: Request, res: Response) => {
    const nombre_completo = sanitizeText(req.body?.nombre_completo, 120);
    const correo = sanitizeText(req.body?.correo, 160).toLowerCase();
    const perfilRaw = req.body?.perfil;
    const institucion = sanitizeText(req.body?.institucion, 160);

    if (!nombre_completo || nombre_completo.length < 2) {
      res.status(400).json({error: 'Ingresa tu nombre completo.'});
      return;
    }
    if (!correo || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(correo)) {
      res.status(400).json({error: 'Ingresa un correo electrónico válido.'});
      return;
    }
    const perfil: 'estudiante' | 'autodidacta' =
      perfilRaw === 'estudiante' ? 'estudiante' : 'autodidacta';

    const store = ensureStore();
    const now = new Date().toISOString();
    const existing = store.usuarios_vox.find((u) => u.correo === correo);
    if (existing) {
      existing.nombre_completo = nombre_completo;
      existing.perfil = perfil;
      existing.institucion = perfil === 'estudiante' ? institucion : '';
      existing.ultima_actividad = now;
      saveStore(store);
      res.json({ok: true, usuario: existing});
      return;
    }

    const nuevo: UsuarioVox = {
      id: store.nextUsuarioId++,
      nombre_completo,
      correo,
      perfil,
      institucion: perfil === 'estudiante' ? institucion : '',
      fecha_registro: now,
      ultima_actividad: now,
    };
    store.usuarios_vox.push(nuevo);
    saveStore(store);
    res.status(201).json({ok: true, usuario: nuevo});
  });

  // Log completed/saved project metrics
  app.post('/api/proyectos', (req: Request, res: Response) => {
    const titulo = sanitizeText(req.body?.titulo, 160) || 'Escena';
    const duracionRaw = Number(req.body?.duracion_segundos);
    const duracion_segundos = Number.isFinite(duracionRaw) && duracionRaw >= 0 ? duracionRaw : 0;
    const fps = sanitizeText(req.body?.fps, 16) || '24';
    const charsRaw = Number(req.body?.cantidad_personajes);
    const cantidad_personajes =
      Number.isFinite(charsRaw) && charsRaw >= 0 ? Math.min(Math.round(charsRaw), 128) : 1;
    const herramienta_usada = sanitizeText(req.body?.herramienta_usada, 80) || 'Limpieza 3DX';
    const filtros_activos = sanitizeText(req.body?.filtros_activos, 240);
    const entorno = sanitizeText(req.body?.entorno, 60) || 'Estudio / Set';
    const correo_usuario =
      sanitizeText(req.body?.correo_usuario, 160).toLowerCase() || 'invitado@anida.cl';

    const store = ensureStore();
    const now = new Date().toISOString();
    const user = store.usuarios_vox.find((u) => u.correo === correo_usuario);
    if (user) {
      user.ultima_actividad = now;
    }

    const proyecto: ProyectoRealizado = {
      id: store.nextProyectoId++,
      titulo,
      duracion_segundos: Number(duracion_segundos.toFixed(2)),
      fps,
      cantidad_personajes,
      herramienta_usada,
      filtros_activos,
      entorno,
      correo_usuario,
      fecha_creacion: now,
    };
    store.proyectos_realizados.unshift(proyecto);
    saveStore(store);
    res.status(201).json({ok: true, proyecto});
  });

  // Local media upload mirror for R2 (/api/upload & /api/media/:key)
  app.post(
    '/api/upload',
    express.raw({type: '*/*', limit: '50mb'}),
    (req: Request, res: Response) => {
      ensureStore();
      const rawName = sanitizeText(req.headers['x-file-name'] || 'audio.wav', 100);
      const ext = path.extname(rawName).toLowerCase() || '.wav';
      if (!ALLOWED_MEDIA_EXTS.has(ext)) {
        res.status(400).json({error: 'Formato de medio no permitido.'});
        return;
      }
      if (!Buffer.isBuffer(req.body) || req.body.length === 0) {
        res.status(400).json({error: 'Archivo vacío.'});
        return;
      }
      const key = `${crypto.randomUUID()}${ext}`;
      const dest = path.resolve(UPLOADS_DIR, key);
      if (!dest.startsWith(UPLOADS_DIR + path.sep)) {
        res.status(400).json({error: 'Ruta inválida.'});
        return;
      }
      fs.writeFileSync(dest, req.body);
      res.status(201).json({ok: true, key, url: `/api/media/${key}`});
    },
  );

  app.get('/api/media/:key', (req: Request, res: Response) => {
    const key = String(req.params.key || '');
    if (!/^[a-zA-Z0-9._-]+$/.test(key)) {
      res.status(400).json({error: 'Identificador inválido.'});
      return;
    }
    const target = path.resolve(UPLOADS_DIR, key);
    if (!target.startsWith(UPLOADS_DIR + path.sep) || !fs.existsSync(target)) {
      res.status(404).json({error: 'Archivo no encontrado.'});
      return;
    }
    res.sendFile(target);
  });

  // Admin auth status
  app.get('/api/admin/status', (_req: Request, res: Response) => {
    const envPassword = (process.env.ADMIN_PASSWORD || '').trim();
    const store = ensureStore();
    res.json({
      configuredViaEnv: envPassword.length > 0,
      hasClaimedHash: Boolean(store.admin_password_hash),
    });
  });

  // First-run atomic admin password claim when ADMIN_PASSWORD env is unset
  app.post('/api/admin/bootstrap', (req: Request, res: Response) => {
    const envPassword = (process.env.ADMIN_PASSWORD || '').trim();
    if (envPassword.length > 0) {
      res.status(409).json({
        error: 'La clave de administrador ya está definida en las variables de entorno.',
      });
      return;
    }
    const store = ensureStore();
    if (store.admin_password_hash) {
      res.status(409).json({
        error: 'La clave de administrador ya fue configurada.',
      });
      return;
    }
    const password = typeof req.body?.password === 'string' ? req.body.password.trim() : '';
    if (password.length < 6) {
      res.status(400).json({error: 'La clave debe tener al menos 6 caracteres.'});
      return;
    }
    store.admin_password_hash = hashPasswordScrypt(password);
    saveStore(store);
    res.json({ok: true, token: signAdminToken()});
  });

  // Admin login
  app.post('/api/admin/login', (req: Request, res: Response) => {
    const password = typeof req.body?.password === 'string' ? req.body.password.trim() : '';
    if (!password) {
      res.status(400).json({error: 'Ingresa la clave de administrador.'});
      return;
    }
    const envPassword = (process.env.ADMIN_PASSWORD || '').trim();
    const store = ensureStore();

    let valid = false;
    if (envPassword.length > 0) {
      valid = constantTimeCompareString(password, envPassword);
    } else if (store.admin_password_hash) {
      valid = verifyPasswordScrypt(password, store.admin_password_hash);
    } else {
      res.status(412).json({
        error: 'Configura la clave de administrador inicial antes de ingresar.',
      });
      return;
    }

    if (!valid) {
      res.status(401).json({error: 'Clave de administrador incorrecta.'});
      return;
    }

    res.json({ok: true, token: signAdminToken()});
  });

  // Admin dashboard data with analytics
  app.get('/api/admin/dashboard', requireAdmin, (_req: Request, res: Response) => {
    const store = ensureStore();
    const projectCounts = new Map<string, number>();
    for (const p of store.proyectos_realizados) {
      projectCounts.set(p.correo_usuario, (projectCounts.get(p.correo_usuario) || 0) + 1);
    }
    const usuarios = store.usuarios_vox.map((u) => ({
      ...u,
      proyectos_count: projectCounts.get(u.correo) || 0,
    }));

    const estudiantesCount = usuarios.filter((u) => u.perfil === 'estudiante').length;
    const autodidactasCount = usuarios.filter((u) => u.perfil === 'autodidacta').length;
    const duracionTotal = store.proyectos_realizados.reduce(
      (acc, p) => acc + (p.duracion_segundos || 0),
      0,
    );

    res.json({
      config: {links: store.ecosystem_links},
      usuarios,
      proyectos: store.proyectos_realizados,
      analytics: computeUsageAnalytics(store.proyectos_realizados),
      stats: {
        totalUsuarios: usuarios.length,
        estudiantesCount,
        autodidactasCount,
        totalProyectos: store.proyectos_realizados.length,
        duracionTotalSegundos: Number(duracionTotal.toFixed(1)),
      },
    });
  });

  // Admin update dynamic ecosystem links
  app.put('/api/admin/config-ecosistema', requireAdmin, (req: Request, res: Response) => {
    const rawLinks = req.body?.links;
    if (!Array.isArray(rawLinks)) {
      res.status(400).json({error: 'Formato de lista de páginas inválido.'});
      return;
    }

    const sanitized: EcosystemLink[] = [];
    for (const item of rawLinks.slice(0, 16)) {
      const nombre = sanitizeText(item?.nombre, 60);
      const url = sanitizeText(item?.url, 300);
      const descripcion = sanitizeText(item?.descripcion, 180);
      if (!nombre || !isValidHttpUrl(url)) {
        res.status(400).json({
          error: `Verifica que "${nombre || 'la página'}" tenga nombre y URL válida (https:// o http://).`,
        });
        return;
      }
      sanitized.push({
        id: sanitizeText(item?.id, 60) || `link-${sanitized.length + 1}`,
        nombre,
        url,
        descripcion,
      });
    }

    const store = ensureStore();
    store.ecosystem_links = sanitized;
    saveStore(store);
    res.json({ok: true, config: {links: sanitized}});
  });

  if (process.env.NODE_ENV !== 'production') {
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {middlewareMode: true},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ANIDA VOX 3DX escuchando en http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Error iniciando servidor ANIDA VOX 3DX:', err);
  process.exit(1);
});
