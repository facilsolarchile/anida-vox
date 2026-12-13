import React, {useRef, useState} from 'react';
import {GraduationCap, Sparkles, UserCheck} from 'lucide-react';
import {UserProfileType, UserSession} from '../types';
import {registerUserSilently, saveUserSessionLocal} from '../utils/api';

interface WelcomeModalProps {
  onComplete: (session: UserSession) => void;
  onOpenAdmin: () => void;
}

export const WelcomeModal: React.FC<WelcomeModalProps> = ({onComplete, onOpenAdmin}) => {
  const [nombre, setNombre] = useState('');
  const [correo, setCorreo] = useState('');
  const [perfil, setPerfil] = useState<UserProfileType>('estudiante');
  const [institucion, setInstitucion] = useState('');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  // Hidden Admin Trigger: 3 rapid clicks OR 3-second hold on the ANIDA VOX 3DX brand logo
  const holdTimerRef = useRef<number | null>(null);
  const clickTimestampsRef = useRef<number[]>([]);

  const handleLogoClick = () => {
    const now = Date.now();
    const recent = clickTimestampsRef.current.filter((t) => now - t <= 650);
    recent.push(now);
    clickTimestampsRef.current = recent;
    if (recent.length >= 3) {
      clickTimestampsRef.current = [];
      onOpenAdmin();
    }
  };

  const startLogoHold = () => {
    if (holdTimerRef.current) window.clearTimeout(holdTimerRef.current);
    holdTimerRef.current = window.setTimeout(() => {
      onOpenAdmin();
    }, 3000);
  };

  const cancelLogoHold = () => {
    if (holdTimerRef.current) {
      window.clearTimeout(holdTimerRef.current);
      holdTimerRef.current = null;
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName = nombre.trim();
    const cleanEmail = correo.trim().toLowerCase();
    const cleanInst = institucion.trim();

    if (cleanName.length < 2) {
      setError('Por favor ingresa tu nombre completo.');
      return;
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(cleanEmail)) {
      setError('Por favor ingresa un correo electrónico válido.');
      return;
    }
    if (perfil === 'estudiante' && cleanInst.length < 2) {
      setError('Indica tu Universidad, Instituto o Escuela Audiovisual.');
      return;
    }

    setError('');
    setSubmitting(true);

    const session: UserSession = {
      nombre_completo: cleanName,
      correo: cleanEmail,
      perfil,
      institucion: perfil === 'estudiante' ? cleanInst : '',
    };

    saveUserSessionLocal(session);
    await registerUserSilently(session);
    setSubmitting(false);
    onComplete(session);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
      <div className="w-full max-w-lg rounded-2xl bg-[#151a20] border border-white/12 p-7 shadow-2xl">
        <div className="mb-6">
          <div className="flex items-center justify-between gap-2 mb-2">
            <span
              onClick={handleLogoClick}
              onMouseDown={startLogoHold}
              onMouseUp={cancelLogoHold}
              onMouseLeave={cancelLogoHold}
              onTouchStart={startLogoHold}
              onTouchEnd={cancelLogoHold}
              className="text-sm font-bold tracking-tight text-[#e8ecf1] select-none cursor-default"
            >
              ANIDA <span className="text-[#c8a642]">VOX 3DX</span>
            </span>
            <span className="text-xs text-[#8f9baa]">
              Sala de Postproducción Sonora
            </span>
          </div>
          <h1 className="text-2xl font-semibold text-[#e8ecf1] tracking-tight">
            Bienvenido al Laboratorio Volumétrico
          </h1>
          <p className="mt-2 text-sm text-[#9aa6b4] leading-relaxed">
            Registra tu perfil académico o independiente para habilitar el estudio 3D, guardar
            sesiones de trabajo y acceder a los manuales audiovisuales.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label
              htmlFor="welcome-name"
              className="block text-xs font-medium text-[#cfd8e3] mb-1.5"
            >
              Nombre completo
            </label>
            <input
              id="welcome-name"
              type="text"
              required
              value={nombre}
              onChange={(e) => setNombre(e.target.value)}
              placeholder="Ej. Camila Rojas Valdés"
              className="w-full rounded-lg bg-[#0c0f12] border border-white/12 px-3.5 py-2.5 text-sm text-[#e8ecf1] placeholder:text-[#5c6775] focus:outline-none focus:border-[#c8a642]"
            />
          </div>

          <div>
            <label
              htmlFor="welcome-email"
              className="block text-xs font-medium text-[#cfd8e3] mb-1.5"
            >
              Correo electrónico
            </label>
            <input
              id="welcome-email"
              type="email"
              required
              value={correo}
              onChange={(e) => setCorreo(e.target.value)}
              placeholder="camila@escuelacine.cl"
              className="w-full rounded-lg bg-[#0c0f12] border border-white/12 px-3.5 py-2.5 text-sm text-[#e8ecf1] placeholder:text-[#5c6775] focus:outline-none focus:border-[#c8a642]"
            />
          </div>

          <div>
            <span className="block text-xs font-medium text-[#cfd8e3] mb-1.5">
              Perfil de formación
            </span>
            <div className="grid grid-cols-2 gap-2 p-1 rounded-lg bg-[#0c0f12] border border-white/10">
              <button
                type="button"
                onClick={() => setPerfil('estudiante')}
                className={`py-2 px-3 rounded-md text-xs font-medium flex items-center justify-center gap-2 transition-colors cursor-pointer ${
                  perfil === 'estudiante'
                    ? 'bg-[#c8a642] text-[#0c0f12]'
                    : 'text-[#9aa6b4] hover:text-white'
                }`}
              >
                <GraduationCap className="w-4 h-4" />
                <span>Estudiante / Docente</span>
              </button>
              <button
                type="button"
                onClick={() => setPerfil('autodidacta')}
                className={`py-2 px-3 rounded-md text-xs font-medium flex items-center justify-center gap-2 transition-colors cursor-pointer ${
                  perfil === 'autodidacta'
                    ? 'bg-[#c8a642] text-[#0c0f12]'
                    : 'text-[#9aa6b4] hover:text-white'
                }`}
              >
                <Sparkles className="w-4 h-4" />
                <span>Autodidacta / Indep.</span>
              </button>
            </div>
          </div>

          {perfil === 'estudiante' && (
            <div>
              <label
                htmlFor="welcome-institution"
                className="block text-xs font-medium text-[#cfd8e3] mb-1.5"
              >
                Universidad, Instituto o Escuela Audiovisual
              </label>
              <input
                id="welcome-institution"
                type="text"
                required
                value={institucion}
                onChange={(e) => setInstitucion(e.target.value)}
                placeholder="Ej. Universidad de Chile / Instituto Arcos / Duoc UC"
                className="w-full rounded-lg bg-[#0c0f12] border border-white/12 px-3.5 py-2.5 text-sm text-[#e8ecf1] placeholder:text-[#5c6775] focus:outline-none focus:border-[#c8a642]"
              />
            </div>
          )}

          {error && (
            <p className="text-xs text-red-400 bg-red-950/40 border border-red-500/30 rounded-lg px-3 py-2">
              {error}
            </p>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="w-full mt-2 py-2.5 px-4 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] font-semibold text-sm flex items-center justify-center gap-2 transition-colors cursor-pointer disabled:opacity-60"
          >
            <UserCheck className="w-4 h-4" />
            <span>{submitting ? 'Ingresando...' : 'Entrar al Laboratorio ANIDA VOX 3DX'}</span>
          </button>
        </form>
      </div>
    </div>
  );
};
