import React, {useEffect, useState} from 'react';
import {
  BarChart3,
  Download,
  FileJson,
  FolderKanban,
  Globe,
  KeyRound,
  Lock,
  Plus,
  Search,
  ShieldCheck,
  Trash2,
  Users,
  X,
} from 'lucide-react';
import {AdminDashboardData, EcosystemConfig, EcosystemLink} from '../types';
import {
  bootstrapAdminPassword,
  fetchAdminDashboard,
  fetchAdminStatus,
  loginAdmin,
  updateEcosystemConfig,
} from '../utils/api';

interface AdminModalProps {
  open: boolean;
  onClose: () => void;
  onConfigUpdated: (newConfig: EcosystemConfig) => void;
  onAdminAuthenticated?: () => void;
}

export const AdminModal: React.FC<AdminModalProps> = ({
  open,
  onClose,
  onConfigUpdated,
  onAdminAuthenticated,
}) => {
  // Token kept strictly in React memory (never persisted in localStorage)
  const [adminToken, setAdminToken] = useState<string | null>(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [needsBootstrap, setNeedsBootstrap] = useState(false);

  const [password, setPassword] = useState('');
  const [authError, setAuthError] = useState('');
  const [authSubmitting, setAuthSubmitting] = useState(false);

  const [dashboard, setDashboard] = useState<AdminDashboardData | null>(null);
  const [activeTab, setActiveTab] = useState<
    'ecosistema' | 'usuarios' | 'proyectos' | 'analitica'
  >('ecosistema');

  const [links, setLinks] = useState<EcosystemLink[]>([]);
  const [saveMessage, setSaveMessage] = useState('');
  const [userSearch, setUserSearch] = useState('');
  const [profileFilter, setProfileFilter] = useState<'all' | 'estudiante' | 'autodidacta'>(
    'all',
  );

  useEffect(() => {
    if (!open) return;
    if (adminToken) {
      fetchAdminDashboard(adminToken)
        .then((data) => {
          setDashboard(data);
          setLinks(data.config.links || []);
        })
        .catch(() => {
          setAdminToken(null);
        });
      return;
    }

    setStatusLoading(true);
    fetchAdminStatus()
      .then((st) => {
        setNeedsBootstrap(!st.configuredViaEnv && !st.hasClaimedHash);
      })
      .catch(() => setNeedsBootstrap(false))
      .finally(() => setStatusLoading(false));
  }, [open, adminToken]);

  if (!open) return null;

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError('');
    setAuthSubmitting(true);
    try {
      const token = needsBootstrap
        ? await bootstrapAdminPassword(password)
        : await loginAdmin(password);
      setAdminToken(token);
      setPassword('');
      onAdminAuthenticated?.();
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Error de autenticación');
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleAddLink = () => {
    setLinks((prev) => [
      ...prev,
      {
        id: `link-${Date.now()}`,
        nombre: 'Nueva Página ANIDA',
        url: 'https://',
        descripcion: 'Enlace asociado del ecosistema ANIDA.',
      },
    ]);
  };

  const handleUpdateLink = (idx: number, patch: Partial<EcosystemLink>) => {
    setLinks((prev) => prev.map((item, i) => (i === idx ? {...item, ...patch} : item)));
  };

  const handleRemoveLink = (idx: number) => {
    setLinks((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleSaveEcosystem = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!adminToken) return;
    setSaveMessage('');
    try {
      const updated = await updateEcosystemConfig(adminToken, {links});
      setLinks(updated.links);
      onConfigUpdated(updated);
      setSaveMessage('Páginas asociadas guardadas y actualizadas en la barra superior.');
    } catch (err) {
      setSaveMessage(err instanceof Error ? err.message : 'No se pudo guardar.');
    }
  };

  const triggerDownload = (content: string, filename: string, mime: string) => {
    const blob = new Blob([content], {type: mime});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleExportCompleteCsv = () => {
    if (!dashboard) return;
    const esc = (v: unknown) => `"${String(v ?? '').replace(/"/g, '""')}"`;

    const lines: string[] = [];
    lines.push('=== RESUMEN GLOBAL ANIDA VOX 3DX ===');
    lines.push('Métrica,Valor');
    lines.push(`Usuarios Registrados,${dashboard.stats.totalUsuarios}`);
    lines.push(`Estudiantes / Docentes,${dashboard.stats.estudiantesCount}`);
    lines.push(`Autodidactas,${dashboard.stats.autodidactasCount}`);
    lines.push(`Proyectos Realizados,${dashboard.stats.totalProyectos}`);
    lines.push(`Duración Total Procesada (s),${dashboard.stats.duracionTotalSegundos}`);
    lines.push('');

    lines.push('=== ANALÍTICA DE HERRAMIENTAS Y FILTROS MÁS USADOS ===');
    lines.push('Nombre,Categoría,Usos,Porcentaje (%)');
    for (const a of dashboard.analytics) {
      lines.push([esc(a.nombre), esc(a.categoria), a.usos, `${a.porcentaje}%`].join(','));
    }
    lines.push('');

    lines.push('=== DIRECTORIO DE USUARIOS ===');
    lines.push('ID,Nombre Completo,Correo,Perfil,Institución,Proyectos,Fecha Registro');
    for (const u of dashboard.usuarios) {
      lines.push(
        [
          u.id,
          esc(u.nombre_completo),
          esc(u.correo),
          u.perfil === 'estudiante' ? 'Estudiante / Docente' : 'Autodidacta',
          esc(u.institucion || 'Independiente'),
          u.proyectos_count,
          esc(u.fecha_registro),
        ].join(','),
      );
    }
    lines.push('');

    lines.push('=== HISTORIAL DE PROYECTOS REALIZADOS ===');
    lines.push(
      'ID,Proyecto,Correo Usuario,Herramienta,Filtros Activos,Entorno,FPS,Personajes,Duración (s),Fecha',
    );
    for (const p of dashboard.proyectos) {
      lines.push(
        [
          p.id,
          esc(p.titulo),
          esc(p.correo_usuario),
          esc(p.herramienta_usada),
          esc(p.filtros_activos || 'Ninguno'),
          esc(p.entorno),
          esc(p.fps),
          p.cantidad_personajes,
          p.duracion_segundos,
          esc(p.fecha_creacion),
        ].join(','),
      );
    }

    triggerDownload(
      lines.join('\n'),
      'ANIDA_VOX_3DX_Reporte_Completo.csv',
      'text/csv;charset=utf-8;',
    );
  };

  const handleExportCompleteJson = () => {
    if (!dashboard) return;
    const report = {
      generado_en: new Date().toISOString(),
      plataforma: 'ANIDA VOX 3DX',
      resumen_estadistico: dashboard.stats,
      analitica_herramientas_filtros: dashboard.analytics,
      usuarios_registrados: dashboard.usuarios,
      proyectos_realizados: dashboard.proyectos,
    };
    triggerDownload(
      JSON.stringify(report, null, 2),
      'ANIDA_VOX_3DX_Reporte_Completo.json',
      'application/json;charset=utf-8;',
    );
  };

  const filteredUsers = (dashboard?.usuarios || []).filter((u) => {
    const matchesProfile = profileFilter === 'all' || u.perfil === profileFilter;
    const q = userSearch.trim().toLowerCase();
    const matchesSearch =
      !q ||
      u.nombre_completo.toLowerCase().includes(q) ||
      u.correo.toLowerCase().includes(q) ||
      u.institucion.toLowerCase().includes(q);
    return matchesProfile && matchesSearch;
  });

  return (
    <div className="fixed inset-0 z-[60] flex items-center justify-center bg-black/85 p-4">
      <div className="w-full max-w-5xl max-h-[90vh] rounded-2xl bg-[#151a20] border border-white/15 flex flex-col overflow-hidden shadow-2xl">
        {/* Header */}
        <div className="px-6 py-4 border-b border-white/[0.08] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="w-5 h-5 text-[#c8a642]" />
            <div>
              <h2 className="text-base font-semibold text-[#e8ecf1]">
                Visor del Administrador · ANIDA VOX 3DX
              </h2>
              <p className="text-xs text-[#8f9baa]">
                Páginas asociadas, analítica de herramientas, usuarios y bitácora D1
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {adminToken && dashboard && (
              <>
                <button
                  type="button"
                  onClick={handleExportCompleteCsv}
                  className="px-3 py-1.5 rounded-lg bg-[#0c0f12] hover:bg-[#1e252e] border border-white/12 text-xs font-medium text-[#e8ecf1] flex items-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5 text-[#c8a642]" />
                  <span>Reporte .CSV</span>
                </button>
                <button
                  type="button"
                  onClick={handleExportCompleteJson}
                  className="px-3 py-1.5 rounded-lg bg-[#0c0f12] hover:bg-[#1e252e] border border-white/12 text-xs font-medium text-[#e8ecf1] flex items-center gap-1.5 cursor-pointer"
                >
                  <FileJson className="w-3.5 h-3.5 text-[#c8a642]" />
                  <span>Reporte .JSON</span>
                </button>
              </>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Cerrar panel administrador"
              className="p-2 rounded-lg text-[#9aa6b4] hover:text-white hover:bg-white/5 cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Auth Gate or Dashboard */}
        {!adminToken ? (
          <div className="p-8 max-w-md mx-auto w-full my-8">
            <div className="rounded-xl bg-[#0c0f12] border border-white/10 p-6">
              <div className="flex items-center gap-2 text-[#c8a642] mb-2">
                {needsBootstrap ? <KeyRound className="w-5 h-5" /> : <Lock className="w-5 h-5" />}
                <h3 className="text-sm font-semibold text-[#e8ecf1]">
                  {needsBootstrap
                    ? 'Configurar Clave de Administrador (Primer Uso)'
                    : 'Acceso Restringido de Administrador'}
                </h3>
              </div>
              <p className="text-xs text-[#8f9baa] mb-4 leading-relaxed">
                {statusLoading
                  ? 'Verificando configuración del servidor...'
                  : needsBootstrap
                    ? 'La variable ADMIN_PASSWORD aún no está definida en el entorno. Define ahora la clave inicial de administración (ej. ANIDA2026) para proteger el panel.'
                    : 'Ingresa la clave de administrador validada contra ADMIN_PASSWORD.'}
              </p>

              <form onSubmit={handleAuthSubmit} className="space-y-3">
                <input
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={
                    needsBootstrap
                      ? 'Nueva clave (mín. 6 caracteres, ej. ANIDA2026)'
                      : 'Clave de administrador'
                  }
                  className="w-full rounded-lg bg-[#151a20] border border-white/12 px-3.5 py-2.5 text-sm text-[#e8ecf1] focus:outline-none focus:border-[#c8a642]"
                />
                {authError && <p className="text-xs text-red-400">{authError}</p>}
                <button
                  type="submit"
                  disabled={authSubmitting || statusLoading}
                  className="w-full py-2.5 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-sm font-semibold cursor-pointer disabled:opacity-50"
                >
                  {authSubmitting
                    ? 'Verificando...'
                    : needsBootstrap
                      ? 'Guardar Clave y Entrar'
                      : 'Ingresar al Panel'}
                </button>
              </form>
            </div>
          </div>
        ) : (
          <div className="flex-1 flex flex-col overflow-hidden">
            {/* Global KPI Strip */}
            {dashboard && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 px-6 py-4 bg-[#0c0f12]/60 border-b border-white/[0.06]">
                <div>
                  <div className="text-[11px] text-[#8f9baa]">Usuarios Registrados</div>
                  <div className="font-mono text-xl font-semibold text-[#e8ecf1] tabular-nums">
                    {dashboard.stats.totalUsuarios}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#8f9baa]">Estudiantes / Docentes</div>
                  <div className="font-mono text-xl font-semibold text-[#c8a642] tabular-nums">
                    {dashboard.stats.estudiantesCount}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#8f9baa]">Autodidactas</div>
                  <div className="font-mono text-xl font-semibold text-sky-400 tabular-nums">
                    {dashboard.stats.autodidactasCount}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#8f9baa]">Proyectos Procesados</div>
                  <div className="font-mono text-xl font-semibold text-emerald-400 tabular-nums">
                    {dashboard.stats.totalProyectos}
                  </div>
                </div>
              </div>
            )}

            {/* Sub-navigation */}
            <div className="px-6 pt-3 border-b border-white/[0.06] flex items-center gap-2 overflow-x-auto">
              {[
                {id: 'ecosistema' as const, label: 'Páginas Asociadas ANIDA', icon: Globe},
                {id: 'analitica' as const, label: 'Analítica de Uso', icon: BarChart3},
                {id: 'usuarios' as const, label: 'Directorio de Usuarios', icon: Users},
                {id: 'proyectos' as const, label: 'Bitácora de Proyectos', icon: FolderKanban},
              ].map((t) => {
                const Icon = t.icon;
                const active = activeTab === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setActiveTab(t.id)}
                    className={`px-3.5 py-2 text-xs font-medium border-b-2 flex items-center gap-1.5 cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
                      active
                        ? 'border-[#c8a642] text-[#f5dfa0]'
                        : 'border-transparent text-[#8f9baa] hover:text-white'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    <span>{t.label}</span>
                  </button>
                );
              })}
            </div>

            {/* Body */}
            <div className="p-6 overflow-y-auto flex-1">
              {/* TAB 1: DYNAMIC ASSOCIATED PAGES */}
              {activeTab === 'ecosistema' && (
                <form onSubmit={handleSaveEcosystem} className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <p className="text-xs text-[#9aa6b4]">
                      Agrega, edita o elimina enlaces asociados del ecosistema ANIDA. Se reflejan
                      automáticamente en la barra superior con su explicación contextual.
                    </p>
                    <button
                      type="button"
                      onClick={handleAddLink}
                      className="px-3 py-1.5 rounded-lg bg-[#0c0f12] hover:bg-[#1e252e] border border-[#c8a642]/50 text-xs font-semibold text-[#f5dfa0] flex items-center gap-1.5 cursor-pointer"
                    >
                      <Plus className="w-3.5 h-3.5 text-[#c8a642]" />
                      <span>Agregar Página</span>
                    </button>
                  </div>

                  <div className="space-y-3">
                    {links.map((item, idx) => (
                      <div
                        key={item.id}
                        className="rounded-xl bg-[#0c0f12] border border-white/10 p-3.5 grid grid-cols-1 md:grid-cols-12 gap-3 items-start"
                      >
                        <div className="md:col-span-3">
                          <label className="block text-[11px] text-[#8f9baa] mb-1">
                            Nombre del enlace
                          </label>
                          <input
                            type="text"
                            required
                            value={item.nombre}
                            onChange={(e) => handleUpdateLink(idx, {nombre: e.target.value})}
                            placeholder="Ej. ANIDA Web"
                            className="w-full rounded-lg bg-[#151a20] border border-white/12 px-3 py-1.5 text-xs text-[#e8ecf1] focus:outline-none focus:border-[#c8a642]"
                          />
                        </div>
                        <div className="md:col-span-4">
                          <label className="block text-[11px] text-[#8f9baa] mb-1">
                            URL destino (https://)
                          </label>
                          <input
                            type="url"
                            required
                            value={item.url}
                            onChange={(e) => handleUpdateLink(idx, {url: e.target.value})}
                            placeholder="https://anida.cl"
                            className="w-full rounded-lg bg-[#151a20] border border-white/12 px-3 py-1.5 text-xs font-mono text-[#e8ecf1] focus:outline-none focus:border-[#c8a642]"
                          />
                        </div>
                        <div className="md:col-span-4">
                          <label className="block text-[11px] text-[#8f9baa] mb-1">
                            Descripción (Tooltip al pasar cursor)
                          </label>
                          <input
                            type="text"
                            value={item.descripcion || ''}
                            onChange={(e) => handleUpdateLink(idx, {descripcion: e.target.value})}
                            placeholder="Descripción breve..."
                            className="w-full rounded-lg bg-[#151a20] border border-white/12 px-3 py-1.5 text-xs text-[#e8ecf1] focus:outline-none focus:border-[#c8a642]"
                          />
                        </div>
                        <div className="md:col-span-1 flex md:justify-end pt-5">
                          <button
                            type="button"
                            onClick={() => handleRemoveLink(idx)}
                            title="Eliminar página asociada"
                            className="p-2 rounded-lg bg-[#151a20] hover:bg-red-950/50 text-[#8f9baa] hover:text-red-400 border border-white/10 cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>

                  {saveMessage && (
                    <p className="text-xs text-[#f5dfa0] bg-[#c8a642]/10 border border-[#c8a642]/30 rounded-lg px-3 py-2">
                      {saveMessage}
                    </p>
                  )}
                  <button
                    type="submit"
                    className="px-4 py-2 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-semibold cursor-pointer"
                  >
                    Guardar Páginas Asociadas
                  </button>
                </form>
              )}

              {/* TAB 2: ANALÍTICA DE HERRAMIENTAS Y FILTROS */}
              {activeTab === 'analitica' && (
                <div className="space-y-4">
                  <p className="text-xs text-[#9aa6b4]">
                    Porcentaje de uso de herramientas DSP y filtros de limpieza aplicados sobre el
                    total de {dashboard?.stats.totalProyectos || 0} proyectos registrados.
                  </p>
                  {(dashboard?.analytics || []).length === 0 ? (
                    <div className="rounded-xl bg-[#0c0f12] border border-white/10 p-6 text-center text-xs text-[#7c8795]">
                      Aún no hay sesiones o exportaciones suficientes para calcular métricas.
                    </div>
                  ) : (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      {dashboard?.analytics.map((stat) => (
                        <div
                          key={`${stat.categoria}-${stat.nombre}`}
                          className="rounded-xl bg-[#0c0f12] border border-white/10 p-3.5 space-y-2"
                        >
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-medium text-[#e8ecf1]">{stat.nombre}</span>
                            <span className="font-mono text-[#c8a642] tabular-nums">
                              {stat.usos} usos · {stat.porcentaje}%
                            </span>
                          </div>
                          <div className="w-full h-1.5 rounded-full bg-[#1a2028] overflow-hidden">
                            <div
                              className={`h-full rounded-full ${
                                stat.categoria === 'herramienta'
                                  ? 'bg-[#c8a642]'
                                  : 'bg-sky-400'
                              }`}
                              style={{width: `${Math.min(100, stat.porcentaje)}%`}}
                            />
                          </div>
                          <div className="text-[11px] text-[#7c8795]">
                            {stat.categoria === 'herramienta'
                              ? 'Herramienta / Flujo Principal'
                              : 'Filtro DSP de Rodaje'}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* TAB 3: USUARIOS */}
              {activeTab === 'usuarios' && (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <div className="relative flex-1 min-w-[220px] max-w-xs">
                      <Search className="w-3.5 h-3.5 text-[#7c8795] absolute left-3 top-1/2 -translate-y-1/2" />
                      <input
                        type="text"
                        value={userSearch}
                        onChange={(e) => setUserSearch(e.target.value)}
                        placeholder="Buscar nombre, correo o institución..."
                        className="w-full rounded-lg bg-[#0c0f12] border border-white/12 pl-8 pr-3 py-1.5 text-xs text-[#e8ecf1] focus:outline-none focus:border-[#c8a642]"
                      />
                    </div>
                    <select
                      value={profileFilter}
                      onChange={(e) =>
                        setProfileFilter(
                          e.target.value as 'all' | 'estudiante' | 'autodidacta',
                        )
                      }
                      className="rounded-lg bg-[#0c0f12] border border-white/12 px-2.5 py-1.5 text-xs text-[#e8ecf1]"
                    >
                      <option value="all">Todos los perfiles</option>
                      <option value="estudiante">Estudiantes / Docentes</option>
                      <option value="autodidacta">Autodidactas</option>
                    </select>
                  </div>

                  <div className="overflow-x-auto rounded-lg border border-white/[0.08]">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-[#0c0f12] text-[#8f9baa] border-b border-white/[0.08]">
                        <tr>
                          <th className="py-2.5 px-3 font-medium">Nombre</th>
                          <th className="py-2.5 px-3 font-medium">Correo</th>
                          <th className="py-2.5 px-3 font-medium">Perfil / Institución</th>
                          <th className="py-2.5 px-3 font-medium text-right">Proyectos</th>
                          <th className="py-2.5 px-3 font-medium text-right">Registro</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.05]">
                        {filteredUsers.length === 0 ? (
                          <tr>
                            <td colSpan={5} className="py-6 text-center text-[#7c8795]">
                              No hay usuarios registrados que coincidan con el filtro.
                            </td>
                          </tr>
                        ) : (
                          filteredUsers.map((u) => (
                            <tr key={u.id} className="hover:bg-white/[0.02]">
                              <td className="py-2.5 px-3 font-medium text-[#e8ecf1]">
                                {u.nombre_completo}
                              </td>
                              <td className="py-2.5 px-3 font-mono text-[#a4b0be]">{u.correo}</td>
                              <td className="py-2.5 px-3 text-[#cfd8e3]">
                                {u.perfil === 'estudiante'
                                  ? u.institucion || 'Estudiante'
                                  : 'Autodidacta'}
                              </td>
                              <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[#c8a642]">
                                {u.proyectos_count}
                              </td>
                              <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[#8f9baa]">
                                {new Date(u.fecha_registro).toLocaleDateString()}
                              </td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* TAB 4: BITÁCORA DE PROYECTOS */}
              {activeTab === 'proyectos' && (
                <div className="overflow-x-auto rounded-lg border border-white/[0.08]">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-[#0c0f12] text-[#8f9baa] border-b border-white/[0.08]">
                      <tr>
                        <th className="py-2.5 px-3 font-medium">Proyecto</th>
                        <th className="py-2.5 px-3 font-medium">Usuario</th>
                        <th className="py-2.5 px-3 font-medium">Herramienta</th>
                        <th className="py-2.5 px-3 font-medium">Filtros DSP</th>
                        <th className="py-2.5 px-3 font-medium">Entorno</th>
                        <th className="py-2.5 px-3 font-medium text-right">FPS</th>
                        <th className="py-2.5 px-3 font-medium text-right">Duración</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.05]">
                      {(dashboard?.proyectos || []).length === 0 ? (
                        <tr>
                          <td colSpan={7} className="py-6 text-center text-[#7c8795]">
                            Aún no se han registrado exportaciones o sesiones guardadas.
                          </td>
                        </tr>
                      ) : (
                        dashboard?.proyectos.map((p) => (
                          <tr key={p.id} className="hover:bg-white/[0.02]">
                            <td className="py-2.5 px-3 font-medium text-[#e8ecf1]">{p.titulo}</td>
                            <td className="py-2.5 px-3 font-mono text-[#a4b0be]">
                              {p.correo_usuario}
                            </td>
                            <td className="py-2.5 px-3 text-[#cfd8e3]">{p.herramienta_usada}</td>
                            <td className="py-2.5 px-3 text-[#9aa6b4]">
                              {p.filtros_activos || '—'}
                            </td>
                            <td className="py-2.5 px-3 text-[#8f9baa]">{p.entorno}</td>
                            <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[#c8a642]">
                              {p.fps}
                            </td>
                            <td className="py-2.5 px-3 text-right font-mono tabular-nums text-[#cfd8e3]">
                              {p.duracion_segundos.toFixed(1)}s
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
