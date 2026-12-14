// Cloudflare Worker entry point for ANIDA VOX 3DX + D1 Database + R2 Media Bucket

interface D1PreparedStatement {
  bind(...values: unknown[]): D1PreparedStatement;
  first<T = Record<string, unknown>>(colName?: string): Promise<T | null>;
  all<T = Record<string, unknown>>(): Promise<{results: T[]; success: boolean}>;
  run(): Promise<{success: boolean; meta: Record<string, unknown>}>;
}

interface D1Database {
  prepare(query: string): D1PreparedStatement;
  batch(statements: D1PreparedStatement[]): Promise<unknown[]>;
}

interface R2ObjectBody {
  body: ReadableStream;
  size: number;
  httpMetadata?: {contentType?: string};
}

interface R2Bucket {
  put(
    key: string,
    value: ReadableStream | ArrayBuffer | ArrayBufferView | string | Blob,
    options?: {httpMetadata?: {contentType?: string}},
  ): Promise<unknown>;
  get(key: string): Promise<R2ObjectBody | null>;
}

interface AssetsFetcher {
  fetch(request: Request): Promise<Response>;
}

export interface Env {
  DB: D1Database;
  BUCKET?: R2Bucket;
  ASSETS: AssetsFetcher;
  ADMIN_PASSWORD?: string;
  SESSION_SECRET?: string;
}

interface EcosystemLink {
  id: string;
  nombre: string;
  url: string;
  descripcion?: string;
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

let schemaPromise: Promise<void> | null = null;

async function ensureD1Schema(db: D1Database): Promise<void> {
  if (!schemaPromise) {
    schemaPromise = db
      .batch([
        db.prepare(`CREATE TABLE IF NOT EXISTS usuarios_vox (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          nombre_completo TEXT NOT NULL,
          correo TEXT NOT NULL UNIQUE,
          perfil TEXT NOT NULL CHECK (perfil IN ('estudiante', 'autodidacta')),
          institucion TEXT DEFAULT '',
          fecha_registro TEXT NOT NULL DEFAULT (datetime('now')),
          ultima_actividad TEXT NOT NULL DEFAULT (datetime('now'))
        )`),
        db.prepare(`CREATE INDEX IF NOT EXISTS idx_usuarios_correo ON usuarios_vox (correo)`),
        db.prepare(`CREATE INDEX IF NOT EXISTS idx_usuarios_perfil ON usuarios_vox (perfil)`),
        db.prepare(`CREATE TABLE IF NOT EXISTS proyectos_realizados (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          titulo TEXT NOT NULL,
          duracion_segundos REAL NOT NULL DEFAULT 0,
          fps TEXT NOT NULL DEFAULT '24',
          cantidad_personajes INTEGER NOT NULL DEFAULT 1,
          herramienta_usada TEXT NOT NULL,
          filtros_activos TEXT DEFAULT '',
          entorno TEXT DEFAULT 'Estudio / Set',
          correo_usuario TEXT NOT NULL,
          fecha_creacion TEXT NOT NULL DEFAULT (datetime('now'))
        )`),
        db.prepare(`CREATE INDEX IF NOT EXISTS idx_proyectos_correo ON proyectos_realizados (correo_usuario)`),
        db.prepare(`CREATE INDEX IF NOT EXISTS idx_proyectos_fecha ON proyectos_realizados (fecha_creacion)`),
        db.prepare(`CREATE TABLE IF NOT EXISTS config_ecosistema (
          clave TEXT PRIMARY KEY,
          valor TEXT NOT NULL,
          actualizado_en TEXT NOT NULL DEFAULT (datetime('now'))
        )`),
        db.prepare(`CREATE TABLE IF NOT EXISTS admin_config (
          clave TEXT PRIMARY KEY,
          valor_hash TEXT NOT NULL,
          actualizado_en TEXT NOT NULL DEFAULT (datetime('now'))
        )`),
        db.prepare(
          `INSERT OR IGNORE INTO config_ecosistema (clave, valor) VALUES (?, ?)`,
        ).bind('ecosystem_links', JSON.stringify(DEFAULT_LINKS)),
      ])
      .then(() => undefined)
      .catch((err) => {
        schemaPromise = null;
        throw err;
      });
  }
  return schemaPromise;
}

function jsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
    },
  });
}

function sanitizeText(input: unknown, maxLen = 160): string {
  if (typeof input !== 'string') return '';
  return input.replace(/[\u0000-\u001F\u007F]/g, '').trim().slice(0, maxLen);
}

function isValidHttpUrl(value: string): boolean {
  try {
    const parsed = new URL(value);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

function toBase64Url(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64Url(str: string): Uint8Array {
  const padded = str.replace(/-/g, '+').replace(/_/g, '/') + '==='.slice((str.length + 3) % 4);
  const binary = atob(padded);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

function constantTimeEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) {
    diff |= a[i] ^ b[i];
  }
  return diff === 0;
}

async function hashPasswordPbkdf2(password: string): Promise<string> {
  const salt = crypto.getRandomValues(new Uint8Array(16));
  const key = await crypto.subtle.importKey(
    'raw',
    new TextEncoder().encode(password),
    'PBKDF2',
    false,
    ['deriveBits'],
  );
  const bits = await crypto.subtle.deriveBits(
    {name: 'PBKDF2', salt, iterations: 100_000, hash: 'SHA-256'},
    key,
    256,
  );
  return `${toBase64Url(salt)}:${toBase64Url(new Uint8Array(bits))}`;
}

async function verifyPasswordPbkdf2(password: string, stored: string): Promise<boolean> {
  const [saltStr, hashStr] = stored.split(':');
  if (!saltStr || !hashStr) return false;
  const salt = fromBase64Url(saltStr);
  const expected = fromBase64Url(hashStr);
  const key = await crypto.subtle.importKey(
    'raw',
    new TextEncoder().encode(password),
    'PBKDF2',
    false,
    ['deriveBits'],
  );
  const bits = await crypto.subtle.deriveBits(
    {name: 'PBKDF2', salt: salt as BufferSource, iterations: 100_000, hash: 'SHA-256'},
    key,
    256,
  );
  return constantTimeEqual(new Uint8Array(bits), expected);
}

let cachedEphemeralSecret: string | null = null;

async function getSigningKey(env: Env): Promise<CryptoKey> {
  let secret = env.SESSION_SECRET && env.SESSION_SECRET.length >= 16 ? env.SESSION_SECRET : '';
  if (!secret) {
    if (!cachedEphemeralSecret) {
      try {
        const row = await env.DB.prepare('SELECT valor_hash FROM admin_config WHERE clave = ?')
          .bind('session_secret')
          .first<{valor_hash: string}>();
        if (row?.valor_hash) {
          cachedEphemeralSecret = row.valor_hash;
        } else {
          const generated = toBase64Url(crypto.getRandomValues(new Uint8Array(32)));
          await env.DB.prepare(
            `INSERT OR IGNORE INTO admin_config (clave, valor_hash, actualizado_en) VALUES (?, ?, datetime('now'))`,
          )
            .bind('session_secret', generated)
            .run();
          const saved = await env.DB.prepare('SELECT valor_hash FROM admin_config WHERE clave = ?')
            .bind('session_secret')
            .first<{valor_hash: string}>();
          cachedEphemeralSecret = saved?.valor_hash || generated;
        }
      } catch {
        cachedEphemeralSecret = toBase64Url(crypto.getRandomValues(new Uint8Array(32)));
      }
    }
    secret = cachedEphemeralSecret;
  }
  return crypto.subtle.importKey(
    'raw',
    new TextEncoder().encode(secret),
    {name: 'HMAC', hash: 'SHA-256'},
    false,
    ['sign', 'verify'],
  );
}

async function signAdminToken(env: Env): Promise<string> {
  const payloadBytes = new TextEncoder().encode(
    JSON.stringify({
      role: 'admin',
      exp: Date.now() + 4 * 60 * 60 * 1000,
      nonce: toBase64Url(crypto.getRandomValues(new Uint8Array(8))),
    }),
  );
  const payload = toBase64Url(payloadBytes);
  const key = await getSigningKey(env);
  const sig = await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(payload));
  return `${payload}.${toBase64Url(new Uint8Array(sig))}`;
}

async function verifyAdminToken(request: Request, env: Env): Promise<boolean> {
  const auth = request.headers.get('Authorization') || '';
  if (!auth.startsWith('Bearer ')) return false;
  const token = auth.slice(7).trim();
  const [payload, sig] = token.split('.');
  if (!payload || !sig) return false;
  const key = await getSigningKey(env);
  const validSig = await crypto.subtle.verify(
    'HMAC',
    key,
    fromBase64Url(sig) as BufferSource,
    new TextEncoder().encode(payload),
  );
  if (!validSig) return false;
  try {
    const decoded = JSON.parse(new TextDecoder().decode(fromBase64Url(payload))) as {
      role?: string;
      exp?: number;
    };
    return decoded.role === 'admin' && typeof decoded.exp === 'number' && decoded.exp > Date.now();
  } catch {
    return false;
  }
}

async function getEcosystemLinksFromD1(db: D1Database): Promise<EcosystemLink[]> {
  const row = await db
    .prepare('SELECT valor FROM config_ecosistema WHERE clave = ?')
    .bind('ecosystem_links')
    .first<{valor: string}>();
  if (row?.valor) {
    try {
      const parsed = JSON.parse(row.valor) as EcosystemLink[];
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    } catch {
      // Fallback below
    }
  }
  return DEFAULT_LINKS;
}

const ALLOWED_R2_EXTS = new Set(['.mp4', '.mov', '.webm', '.mkv', '.wav', '.mp3', '.m4a']);

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const {pathname} = url;

    try {
      if (pathname.startsWith('/api/')) {
        await ensureD1Schema(env.DB);
      }

      if (pathname === '/api/config-ecosistema' && request.method === 'GET') {
        const links = await getEcosystemLinksFromD1(env.DB);
        return jsonResponse({links});
      }

      if (pathname === '/api/usuarios' && request.method === 'POST') {
        const body = (await request.json()) as Record<string, unknown>;
        const nombre_completo = sanitizeText(body.nombre_completo, 120);
        const correo = sanitizeText(body.correo, 160).toLowerCase();
        const perfil = body.perfil === 'estudiante' ? 'estudiante' : 'autodidacta';
        const institucion = perfil === 'estudiante' ? sanitizeText(body.institucion, 160) : '';

        if (!nombre_completo || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(correo)) {
          return jsonResponse({error: 'Datos de usuario inválidos.'}, 400);
        }

        await env.DB.prepare(
          `INSERT INTO usuarios_vox (nombre_completo, correo, perfil, institucion, fecha_registro, ultima_actividad)
           VALUES (?, ?, ?, ?, datetime('now'), datetime('now'))
           ON CONFLICT(correo) DO UPDATE SET
             nombre_completo = excluded.nombre_completo,
             perfil = excluded.perfil,
             institucion = excluded.institucion,
             ultima_actividad = datetime('now')`,
        )
          .bind(nombre_completo, correo, perfil, institucion)
          .run();

        return jsonResponse({ok: true}, 201);
      }

      if (pathname === '/api/proyectos' && request.method === 'POST') {
        const body = (await request.json()) as Record<string, unknown>;
        const titulo = sanitizeText(body.titulo, 160) || 'Escena';
        const duracion = Math.max(0, Number(body.duracion_segundos) || 0);
        const fps = sanitizeText(body.fps, 16) || '24';
        const chars = Math.max(1, Math.min(128, Math.round(Number(body.cantidad_personajes) || 1)));
        const herramienta = sanitizeText(body.herramienta_usada, 80) || 'Limpieza 3DX';
        const filtros = sanitizeText(body.filtros_activos, 240);
        const entorno = sanitizeText(body.entorno, 60) || 'Estudio / Set';
        const correo = sanitizeText(body.correo_usuario, 160).toLowerCase() || 'invitado@anida.cl';

        await env.DB.prepare(
          `INSERT INTO proyectos_realizados (titulo, duracion_segundos, fps, cantidad_personajes, herramienta_usada, filtros_activos, entorno, correo_usuario)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
        )
          .bind(titulo, duracion, fps, chars, herramienta, filtros, entorno, correo)
          .run();

        await env.DB.prepare(
          `UPDATE usuarios_vox SET ultima_actividad = datetime('now') WHERE correo = ?`,
        )
          .bind(correo)
          .run();

        return jsonResponse({ok: true}, 201);
      }

      // R2 Media Upload
      if (pathname === '/api/upload' && request.method === 'POST') {
        if (!env.BUCKET) {
          return jsonResponse({error: 'Bucket R2 no enlazado en wrangler.toml.'}, 503);
        }
        const contentType = request.headers.get('Content-Type') || '';
        let fileData: ArrayBuffer | null = null;
        let origName = 'audio.wav';
        let mime = 'application/octet-stream';

        if (contentType.includes('multipart/form-data')) {
          const form = await request.formData();
          const entry = form.get('file');
          if (!entry || typeof entry === 'string') {
            return jsonResponse({error: 'Archivo no adjunto.'}, 400);
          }
          origName = entry.name || 'audio.wav';
          mime = entry.type || mime;
          fileData = await entry.arrayBuffer();
        } else {
          origName = sanitizeText(request.headers.get('X-File-Name') || 'audio.wav', 100);
          mime = contentType || mime;
          fileData = await request.arrayBuffer();
        }

        if (!fileData || fileData.byteLength === 0 || fileData.byteLength > 100 * 1024 * 1024) {
          return jsonResponse({error: 'Tamaño de archivo inválido (máx 100 MB).'}, 400);
        }

        const dotIdx = origName.lastIndexOf('.');
        const ext = dotIdx >= 0 ? origName.slice(dotIdx).toLowerCase() : '.wav';
        if (!ALLOWED_R2_EXTS.has(ext)) {
          return jsonResponse({error: 'Extensión de medio no permitida.'}, 400);
        }

        const key = `${crypto.randomUUID()}${ext}`;
        await env.BUCKET.put(key, fileData, {httpMetadata: {contentType: mime}});
        return jsonResponse({ok: true, key, url: `/api/media/${key}`}, 201);
      }

      // R2 Media Streaming
      if (pathname.startsWith('/api/media/') && request.method === 'GET') {
        if (!env.BUCKET) {
          return jsonResponse({error: 'Bucket R2 no enlazado.'}, 503);
        }
        const key = pathname.slice('/api/media/'.length);
        if (!/^[a-zA-Z0-9._-]+$/.test(key)) {
          return jsonResponse({error: 'Identificador inválido.'}, 400);
        }
        const obj = await env.BUCKET.get(key);
        if (!obj) {
          return jsonResponse({error: 'Medio no encontrado en R2.'}, 404);
        }
        return new Response(obj.body, {
          headers: {
            'Content-Type': obj.httpMetadata?.contentType || 'application/octet-stream',
            'Cache-Control': 'public, max-age=3600',
          },
        });
      }

      if (pathname === '/api/admin/status' && request.method === 'GET') {
        const envPassword = (env.ADMIN_PASSWORD || '').trim();
        const row = await env.DB.prepare(
          'SELECT valor_hash FROM admin_config WHERE clave = ?',
        )
          .bind('admin_pass')
          .first<{valor_hash: string}>();
        return jsonResponse({
          configuredViaEnv: envPassword.length > 0,
          hasClaimedHash: Boolean(row?.valor_hash),
        });
      }

      if (pathname === '/api/admin/bootstrap' && request.method === 'POST') {
        const envPassword = (env.ADMIN_PASSWORD || '').trim();
        if (envPassword.length > 0) {
          return jsonResponse({error: 'Clave ya configurada en entorno.'}, 409);
        }
        const existing = await env.DB.prepare(
          'SELECT valor_hash FROM admin_config WHERE clave = ?',
        )
          .bind('admin_pass')
          .first<{valor_hash: string}>();
        if (existing?.valor_hash) {
          return jsonResponse({error: 'Clave ya reclamada.'}, 409);
        }
        const body = (await request.json()) as Record<string, unknown>;
        const password = typeof body.password === 'string' ? body.password.trim() : '';
        if (password.length < 6) {
          return jsonResponse({error: 'La clave debe tener al menos 6 caracteres.'}, 400);
        }
        const hash = await hashPasswordPbkdf2(password);
        await env.DB.prepare(
          `INSERT INTO admin_config (clave, valor_hash, actualizado_en) VALUES (?, ?, datetime('now'))`,
        )
          .bind('admin_pass', hash)
          .run();
        return jsonResponse({ok: true, token: await signAdminToken(env)});
      }

      if (pathname === '/api/admin/login' && request.method === 'POST') {
        const body = (await request.json()) as Record<string, unknown>;
        const password = typeof body.password === 'string' ? body.password.trim() : '';
        if (!password) {
          return jsonResponse({error: 'Clave requerida.'}, 400);
        }
        const envPassword = (env.ADMIN_PASSWORD || '').trim();
        let valid = false;
        if (envPassword.length > 0) {
          const enc = new TextEncoder();
          valid = constantTimeEqual(enc.encode(password), enc.encode(envPassword));
        } else {
          const row = await env.DB.prepare(
            'SELECT valor_hash FROM admin_config WHERE clave = ?',
          )
            .bind('admin_pass')
            .first<{valor_hash: string}>();
          if (!row?.valor_hash) {
            return jsonResponse({error: 'Configura la clave inicial primero.'}, 412);
          }
          valid = await verifyPasswordPbkdf2(password, row.valor_hash);
        }
        if (!valid) {
          return jsonResponse({error: 'Clave incorrecta.'}, 401);
        }
        return jsonResponse({ok: true, token: await signAdminToken(env)});
      }

      if (pathname === '/api/admin/dashboard' && request.method === 'GET') {
        if (!(await verifyAdminToken(request, env))) {
          return jsonResponse({error: 'No autorizado.'}, 401);
        }
        const links = await getEcosystemLinksFromD1(env.DB);

        const usuariosRes = await env.DB.prepare(
          `SELECT u.*, COUNT(p.id) AS proyectos_count
           FROM usuarios_vox u
           LEFT JOIN proyectos_realizados p ON p.correo_usuario = u.correo
           GROUP BY u.id
           ORDER BY u.fecha_registro DESC`,
        ).all<Record<string, unknown>>();

        const proyectosRes = await env.DB.prepare(
          'SELECT * FROM proyectos_realizados ORDER BY fecha_creacion DESC LIMIT 500',
        ).all<Record<string, unknown>>();

        const usuarios = usuariosRes.results;
        const proyectos = proyectosRes.results;
        const estudiantesCount = usuarios.filter((u) => u.perfil === 'estudiante').length;
        const autodidactasCount = usuarios.filter((u) => u.perfil === 'autodidacta').length;
        const duracionTotalSegundos = proyectos.reduce(
          (acc, p) => acc + (Number(p.duracion_segundos) || 0),
          0,
        );

        // Compute tool & filter usage analytics
        const total = proyectos.length;
        const toolCounts = new Map<string, number>();
        const filterCounts = new Map<string, number>();
        for (const p of proyectos) {
          const t = String(p.herramienta_usada || 'Limpieza 3DX');
          toolCounts.set(t, (toolCounts.get(t) || 0) + 1);
          const fStr = String(p.filtros_activos || '');
          if (fStr) {
            for (const part of fStr.split(',').map((s) => s.trim()).filter(Boolean)) {
              filterCounts.set(part, (filterCounts.get(part) || 0) + 1);
            }
          }
        }
        const analytics: Array<{
          nombre: string;
          categoria: 'herramienta' | 'filtro';
          usos: number;
          porcentaje: number;
        }> = [];
        for (const [nombre, usos] of toolCounts.entries()) {
          analytics.push({
            nombre,
            categoria: 'herramienta',
            usos,
            porcentaje: total > 0 ? Math.round((usos / total) * 100) : 0,
          });
        }
        for (const [nombre, usos] of filterCounts.entries()) {
          analytics.push({
            nombre,
            categoria: 'filtro',
            usos,
            porcentaje: total > 0 ? Math.round((usos / total) * 100) : 0,
          });
        }
        analytics.sort((a, b) => b.usos - a.usos);

        return jsonResponse({
          config: {links},
          usuarios,
          proyectos,
          analytics,
          stats: {
            totalUsuarios: usuarios.length,
            estudiantesCount,
            autodidactasCount,
            totalProyectos: proyectos.length,
            duracionTotalSegundos: Number(duracionTotalSegundos.toFixed(1)),
          },
        });
      }

      if (pathname === '/api/admin/config-ecosistema' && request.method === 'PUT') {
        if (!(await verifyAdminToken(request, env))) {
          return jsonResponse({error: 'No autorizado.'}, 401);
        }
        const body = (await request.json()) as {links?: Array<Record<string, unknown>>};
        if (!Array.isArray(body.links)) {
          return jsonResponse({error: 'Formato inválido.'}, 400);
        }
        const sanitized: EcosystemLink[] = [];
        for (const item of body.links.slice(0, 16)) {
          const nombre = sanitizeText(item.nombre, 60);
          const linkUrl = sanitizeText(item.url, 300);
          const descripcion = sanitizeText(item.descripcion, 180);
          if (!nombre || !isValidHttpUrl(linkUrl)) {
            return jsonResponse({error: 'Nombre o URL inválida en enlaces asociados.'}, 400);
          }
          sanitized.push({
            id: sanitizeText(item.id, 60) || `link-${sanitized.length + 1}`,
            nombre,
            url: linkUrl,
            descripcion,
          });
        }

        await env.DB.prepare(
          `INSERT INTO config_ecosistema (clave, valor, actualizado_en) VALUES (?, ?, datetime('now'))
           ON CONFLICT(clave) DO UPDATE SET valor = excluded.valor, actualizado_en = datetime('now')`,
        )
          .bind('ecosystem_links', JSON.stringify(sanitized))
          .run();

        return jsonResponse({ok: true, config: {links: sanitized}});
      }

      return env.ASSETS.fetch(request);
    } catch (err) {
      return jsonResponse(
        {error: err instanceof Error ? err.message : 'Error interno del Worker'},
        500,
      );
    }
  },
};
