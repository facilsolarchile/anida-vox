import React, {useEffect, useState} from 'react';
import {BookOpen, Compass, Download, GraduationCap, X} from 'lucide-react';
import {
  ADVANCED_MANUAL_MODULES,
  exportManualPdf,
  ManualKind,
  QUICK_MANUAL_MODULES,
} from '../utils/pdfManual';

interface ManualModalProps {
  open: boolean;
  initialKind: ManualKind;
  onClose: () => void;
  userName?: string;
}

export const ManualModal: React.FC<ManualModalProps> = ({
  open,
  initialKind,
  onClose,
  userName,
}) => {
  const [activeKind, setActiveKind] = useState<ManualKind>(initialKind);
  const [activeModuleId, setActiveModuleId] = useState<string>('');

  useEffect(() => {
    setActiveKind(initialKind);
  }, [initialKind, open]);

  const modules = activeKind === 'rapido' ? QUICK_MANUAL_MODULES : ADVANCED_MANUAL_MODULES;

  useEffect(() => {
    if (modules.length > 0) {
      setActiveModuleId(modules[0].id);
    }
  }, [activeKind, modules]);

  if (!open) return null;

  const scrollToModule = (id: string) => {
    setActiveModuleId(id);
    const el = document.getElementById(`manual-mod-${id}`);
    el?.scrollIntoView({behavior: 'smooth', block: 'start'});
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
      <div className="w-full max-w-4xl h-[86vh] rounded-2xl bg-[#151a20] border border-white/12 flex flex-col overflow-hidden shadow-2xl">
        {/* Header */}
        <div className="px-6 py-4 border-b border-white/[0.08] flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <BookOpen className="w-5 h-5 text-[#c8a642]" />
            <div>
              <h2 className="text-base font-semibold text-[#e8ecf1]">
                {activeKind === 'rapido'
                  ? 'Manual Rápido de Usuario (3 Pasos)'
                  : 'Manual Avanzado de Postproducción Volumétrica'}
              </h2>
              <p className="text-xs text-[#8f9baa]">
                Ecosistema ANIDA · Lectura en pantalla y descarga editorial PDF
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* Switch between Quick and Advanced Manual */}
            <div className="flex items-center p-1 rounded-lg bg-[#0c0f12] border border-white/10">
              <button
                type="button"
                onClick={() => setActiveKind('rapido')}
                className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 cursor-pointer transition-colors ${
                  activeKind === 'rapido'
                    ? 'bg-[#c8a642] text-[#0c0f12] font-semibold'
                    : 'text-[#9aa6b4] hover:text-white'
                }`}
              >
                <Compass className="w-3.5 h-3.5" />
                <span>Manual Rápido</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveKind('avanzado')}
                className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 cursor-pointer transition-colors ${
                  activeKind === 'avanzado'
                    ? 'bg-[#c8a642] text-[#0c0f12] font-semibold'
                    : 'text-[#9aa6b4] hover:text-white'
                }`}
              >
                <GraduationCap className="w-3.5 h-3.5" />
                <span>Manual Avanzado</span>
              </button>
            </div>

            <button
              type="button"
              onClick={() => exportManualPdf(activeKind, userName)}
              className="px-3.5 py-2 rounded-lg bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] text-xs font-semibold flex items-center gap-1.5 cursor-pointer transition-colors"
            >
              <Download className="w-4 h-4" />
              <span>Descargar PDF</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Cerrar manual"
              className="p-2 rounded-lg text-[#9aa6b4] hover:text-white hover:bg-white/5 cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Body with Navigable Index Sidebar */}
        <div className="flex-1 flex overflow-hidden">
          <aside className="hidden md:flex w-64 shrink-0 border-r border-white/[0.08] bg-[#0c0f12]/70 p-4 flex-col gap-1.5 overflow-y-auto">
            <div className="text-[11px] font-medium text-[#8f9baa] px-2.5 pb-1.5">
              Índice Navegable
            </div>
            {modules.map((mod) => {
              const active = activeModuleId === mod.id;
              return (
                <button
                  key={mod.id}
                  type="button"
                  onClick={() => scrollToModule(mod.id)}
                  className={`text-left px-3 py-2 rounded-lg text-xs transition-colors cursor-pointer ${
                    active
                      ? 'bg-[#1a2028] text-[#f5dfa0] border border-[#c8a642]/40'
                      : 'text-[#9aa6b4] hover:text-white hover:bg-white/[0.04]'
                  }`}
                >
                  <div className="font-mono text-[10px] text-[#c8a642]">{mod.number}</div>
                  <div className="font-medium mt-0.5 leading-snug">{mod.title}</div>
                </button>
              );
            })}
          </aside>

          <div className="flex-1 p-6 overflow-y-auto space-y-6">
            {modules.map((mod) => (
              <article
                id={`manual-mod-${mod.id}`}
                key={mod.id}
                className="rounded-xl bg-[#0c0f12] border border-white/[0.07] p-5 space-y-3"
              >
                <div>
                  <span className="text-xs font-mono text-[#c8a642]">{mod.number}</span>
                  <h3 className="text-lg font-semibold text-[#e8ecf1] mt-0.5">{mod.title}</h3>
                  <p className="text-xs text-[#8f9baa] mt-0.5">{mod.subtitle}</p>
                </div>
                <div className="space-y-3 pt-2 border-t border-white/[0.06]">
                  {mod.sections.map((sec) => (
                    <div key={sec.heading}>
                      <h4 className="text-sm font-semibold text-[#d9e0e8]">{sec.heading}</h4>
                      <p className="text-sm text-[#9aa6b4] leading-relaxed mt-1">{sec.body}</p>
                    </div>
                  ))}
                </div>
              </article>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
