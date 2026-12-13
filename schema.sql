-- ANIDA VOX 3DX — Esquema Cloudflare D1
-- Ejecutar con: wrangler d1 execute anida_vox_db --file=./schema.sql

CREATE TABLE IF NOT EXISTS usuarios_vox (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  nombre_completo TEXT NOT NULL,
  correo TEXT NOT NULL UNIQUE,
  perfil TEXT NOT NULL CHECK (perfil IN ('estudiante', 'autodidacta')),
  institucion TEXT DEFAULT '',
  fecha_registro TEXT NOT NULL DEFAULT (datetime('now')),
  ultima_actividad TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_usuarios_correo ON usuarios_vox (correo);
CREATE INDEX IF NOT EXISTS idx_usuarios_perfil ON usuarios_vox (perfil);

CREATE TABLE IF NOT EXISTS proyectos_realizados (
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
);

CREATE INDEX IF NOT EXISTS idx_proyectos_correo ON proyectos_realizados (correo_usuario);
CREATE INDEX IF NOT EXISTS idx_proyectos_fecha ON proyectos_realizados (fecha_creacion);

CREATE TABLE IF NOT EXISTS config_ecosistema (
  clave TEXT PRIMARY KEY,
  valor TEXT NOT NULL,
  actualizado_en TEXT NOT NULL DEFAULT (datetime('now'))
);

INSERT OR IGNORE INTO config_ecosistema (clave, valor) VALUES
  ('ecosystem_links', '[{"id":"anida-web","nombre":"ANIDA Web","url":"https://anida.cl","descripcion":"Portal central del ecosistema audiovisual, catálogo formativo y comunidad ANIDA."},{"id":"anida-360","nombre":"ANIDA 360°","url":"https://anida-360.anida-pichilemu.workers.dev","descripcion":"Entorno inmersivo 360°, recorridos espaciales y proyectos interactivos ANIDA."}]');

CREATE TABLE IF NOT EXISTS admin_config (
  clave TEXT PRIMARY KEY,
  valor_hash TEXT NOT NULL,
  actualizado_en TEXT NOT NULL DEFAULT (datetime('now'))
);
