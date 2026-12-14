import {jsPDF} from 'jspdf';

export type ManualKind = 'rapido' | 'avanzado';

export interface ManualModule {
  id: string;
  number: string;
  title: string;
  subtitle: string;
  sections: Array<{heading: string; body: string}>;
}

export const QUICK_MANUAL_MODULES: ManualModule[] = [
  {
    id: 'q1',
    number: 'Paso 01',
    title: 'Registro y Carga de Video o Audio',
    subtitle: 'Prepara tu sesión de trabajo con la cadencia exacta de cámara.',
    sections: [
      {
        heading: '1.1 Ingreso de Perfil y Selección de FPS',
        body: 'Al abrir ANIDA VOX 3DX ingresa tu nombre, correo e institución (o perfil autodidacta). En la barra superior ajusta el título de tu escena y selecciona el estándar de cuadros por segundo de tu rodaje (23.976, 24, 25, 29.97, 30, 50, 59.94, 60 o 120 fps) para que el código de tiempo HH:MM:SS:FF avance sincronizado al cuadro.',
      },
      {
        heading: '1.2 Importación de Medios o Escena Demo',
        body: 'Haz clic en "Cargar Video / Audio" para abrir archivos .mp4, .mov, .webm, .mkv, .wav, .mp3 o .m4a directamente en el monitor sincronizado, o presiona "Cargar Escena Demo" para practicar de inmediato con una grabación multi-hablante de ejemplo.',
      },
    ],
  },
  {
    id: 'q2',
    number: 'Paso 02',
    title: 'Auto-Diarización Inmediata y Filtros de Rodaje',
    subtitle: 'Al importar un archivo se generan automáticamente los personajes detectados.',
    sections: [
      {
        heading: '2.1 Detección Automática de Hablantes (F0 + MFCC)',
        body: 'Nada más cargar un audio o video, el motor ejecuta vad.onnx, speech_sep.onnx y agrupación por huella vocal (F0 + MFCC) creando en la línea de tiempo multipista a todos los hablantes detectados (Personaje 1, Personaje 2, ...) listos para aislar con "S" o exportar en ".WAV". La Prueba de Sonido queda disponible dentro de cada personaje únicamente como opción avanzada voluntaria.',
      },
      {
        heading: '2.2 Activación de Filtros de Limpieza',
        body: 'En el inspector lateral "Sonido Esencial", elige el ambiente acústico (Estudio, Calle, Oficina o Pieza con Eco) y activa los interruptores independientes según el problema de tu grabación: Golpes de Boom (< 120 Hz), Roce de Ropa (2–8 kHz), Viento / Popping, Zumbido Eléctrico (50/60 Hz) y Cola de Reverberación.',
      },
    ],
  },
  {
    id: 'q3',
    number: 'Paso 03',
    title: 'Aislamiento por Personaje y Exportación WAV',
    subtitle: 'Compara el antes y después, ajusta niveles individuales y descarga tu master limpio.',
    sections: [
      {
        heading: '3.1 Comparador A/B y Control de Hablantes',
        body: 'Alterna en tiempo real entre "A · Original" y "B · Procesado" durante la reproducción. Utiliza los botones S (Solo), Mute y el botón de descarga .WAV directamente en cada pista de personaje para escuchar o exportar una voz aislada en 1 clic.',
      },
      {
        heading: '3.2 Exportación Final WAV y Binaural 24-bit',
        body: 'Presiona "Exportar Limpio (.WAV)" para descargar el master limpio sin compresión destructiva (en 16 bits estándar o 24 bits / 48 kHz si activaste la mezcla Binaural HRTF). También puedes activar Studio Presence para recuperar brillo vocal y presionar "Guardar" para registrar tu trabajo en D1.',
      },
    ],
  },
];

export const ADVANCED_MANUAL_MODULES: ManualModule[] = [
  {
    id: 'a1',
    number: 'Módulo 01',
    title: 'Acústica Volumétrica y Auto-Diarización F0 + MFCC',
    subtitle: 'Lectura geométrica de la nube 3D, coeficientes MFCC y detección neuronal automática.',
    sections: [
      {
        heading: '1.1 Geometría del Espacio Acústico 3DX',
        body: 'Cada nodo en el visor Three.js codifica una ventana espectral del diálogo: el eje vertical (Y) representa la frecuencia fundamental F0 en Hz; el eje horizontal (X) proyecta el paneo estéreo y brillo tímbrico; y el eje Z despliega la trayectoria temporal con estela configurable entre 0.1s y 5.0s.',
      },
      {
        heading: '1.2 Pipeline Automático (vad.onnx + speech_sep.onnx + MFCC)',
        body: 'Al importar cualquier archivo, ANIDA VOX 3DX ejecuta detección de actividad vocal (vad.onnx), separación de diálogos superpuestos (speech_sep.onnx) y clustering espectral por F0 + 13 coeficientes MFCC para crear y calibrar automáticamente todas las pistas de personajes. Opcionalmente puedes expandir "Prueba de Sonido (Avanzado · Opcional)" para recalibrar manualmente un hablante desde micrófono o muestra de 3 segundos.',
      },
    ],
  },
  {
    id: 'a2',
    number: 'Módulo 02',
    title: 'Esculpido Manual 3D: Color, Lazo, Borrador y Ctrl+Z',
    subtitle: 'Corrección quirúrgica de diarización y eliminación espacial de ruidos puntuales.',
    sections: [
      {
        heading: '2.1 Selección por Color y Reasignación con Lazo 3D',
        body: 'Haz clic sobre el recuadro de color de un personaje para iluminar toda su constelación. Si detectas fragmentos cruzados en un debate, selecciona la herramienta "Lazo" o "Clic" en la barra flotante superior del visor 3D, encierra los puntos mal asignados, elige el personaje correcto y presiona "Reasignar".',
      },
      {
        heading: '2.2 Pincel Borrador 3D e Historial Deshacer',
        body: 'Cambia al modo "Borrador" y arrastra sobre ruidos esporádicos (toses, golpes de mesa o interferencias aisladas) para atenuarlos sin afectar el resto del diálogo. Toda edición espacial queda respaldada en la pila de historial reversible mediante Deshacer (Ctrl+Z).',
      },
    ],
  },
  {
    id: 'a3',
    number: 'Módulo 03',
    title: 'Relleno con Room Tone y Sincronía por Claqueta',
    subtitle: 'Continuidad orgánica en edición de diálogos y alineación de doble sistema.',
    sections: [
      {
        heading: '3.1 Extractor y Rellenador de Room Tone (Tono de Sala)',
        body: 'El silencio digital absoluto (-inf dBFS) provoca saltos perceptuales entre cortes de edición. En Sonido Esencial o en la pestaña Herramientas, sitúa el cabezal sobre 2 segundos de ambiente limpio de la misma locación, presiona "Capturar Ambiente 2s" y luego "Rellenar Cortes" para inyectar piso acústico continuo con fundidos cruzados.',
      },
      {
        heading: '3.2 Correlación Cruzada por Forma de Onda',
        body: 'Carga el archivo .wav de tu grabadora externa en el Sincronizador por Forma de Onda. El algoritmo calcula la correlación cruzada de envolventes transientes respecto al audio de cámara, informando el desfase exacto en milisegundos y fotogramas según el FPS activo.',
      },
    ],
  },
  {
    id: 'a4',
    number: 'Módulo 04',
    title: 'Separación Musical (ONNX/HPSS) y Estándares LUFS',
    subtitle: 'Descomposición de stems en 4 pistas, escucha crítica y entrega broadcast.',
    sections: [
      {
        heading: '4.1 Separador Musical 3D (UVR-MDX-NET + HPSS)',
        body: 'En "Separador Musical", el motor utiliza inferencia neuronal UVR-MDX-NET-Inst_HQ_5 en WASM (con respaldo HPSS + Mid/Side) para aislar Voz Principal, Percusión / Batería, Bajo e Instrumental. Ajusta Solo, Mute, volumen y posición binaural HRTF de cada stem y descarga cada pista en WAV de 16 o 24 bits.',
      },
      {
        heading: '4.2 Normalización LUFS (-14 / -23 / -24 LUFS) y Monitor Check',
        body: 'Mide la sonoridad integrada bajo ponderación K (ITU-R BS.1770) y normaliza con techo True Peak a -1.0 dBTP según destino: -14 LUFS (YouTube/Web), -23 LUFS (TV Broadcast EBU R128) o -24 LUFS (Cine DCP). Verifica compatibilidad en Celular, Televisor y Suma Mono observando el medidor de correlación de fase.',
      },
    ],
  },
  {
    id: 'a5',
    number: 'Módulo 05',
    title: 'Mezcla Espacial Binaural 3D (HRTF) y Resíntesis Vocal',
    subtitle: 'Posicionamiento psicoacústico con audífonos y reconstrucción armónica Studio Presence.',
    sections: [
      {
        heading: '5.1 Posicionamiento Binaural HRTF (Azimut, Elevación y Distancia)',
        body: 'En el inspector lateral "Sonido Esencial", selecciona cualquier personaje (o stem musical) y activa "HRTF ON". Arrastra el nodo en el Radar Binaural 3D para ubicar la voz en Azimut (-180° a +180°), Elevación (-45° a +45°) y Distancia (0.5 m a 5.0 m). El motor Web Audio calcula diferencias interaurales de tiempo, nivel y filtrado de pabellón auditivo, exportando un master estéreo binaural en WAV de 24 bits / 48 kHz.',
      },
      {
        heading: '5.2 Resíntesis Armónica Vocal (Studio Presence 0–100%)',
        body: 'Cuando una voz fue grabada fuera de eje o con micrófono distante, sube el deslizador "Studio Presence". Guiado por la máscara de actividad vocal (VAD) para no levantar el ruido de fondo durante pausas, el sintetizador no lineal reconstruye armónicos superiores de presencia y aire (3.5–10 kHz) junto con cuerpo y calidez de proximidad (110–220 Hz).',
      },
    ],
  },
];

export function exportManualPdf(kind: ManualKind, authorName?: string): void {
  const doc = new jsPDF({unit: 'mm', format: 'a4'});
  const pageWidth = doc.internal.pageSize.getWidth();
  const margin = 18;
  const maxWidth = pageWidth - margin * 2;

  const isQuick = kind === 'rapido';
  const modules = isQuick ? QUICK_MANUAL_MODULES : ADVANCED_MANUAL_MODULES;
  const titleText = isQuick
    ? 'Manual Rápido de Usuario (Guía Práctica en 3 Pasos)'
    : 'Manual Avanzado de Postproducción Sonora Volumétrica';

  doc.setFillColor(12, 15, 18);
  doc.rect(0, 0, pageWidth, 42, 'F');
  doc.setTextColor(200, 166, 66);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(18);
  doc.text('ANIDA VOX 3DX', margin, 18);

  doc.setTextColor(232, 236, 241);
  doc.setFontSize(11);
  doc.setFont('helvetica', 'normal');
  doc.text(titleText, margin, 26);

  doc.setFontSize(9);
  doc.setTextColor(160, 170, 182);
  const metaLine = authorName
    ? `Edición Académica ANIDA · Preparado para ${authorName}`
    : 'Edición Académica ANIDA · Laboratorio Volumétrico de Sonido Directo';
  doc.text(metaLine, margin, 34);

  let y = 54;

  for (const mod of modules) {
    if (y > 245) {
      doc.addPage();
      y = 22;
    }

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(9);
    doc.setTextColor(165, 132, 42);
    doc.text(mod.number.toUpperCase(), margin, y);
    y += 5;

    doc.setFontSize(14);
    doc.setTextColor(20, 24, 30);
    doc.text(mod.title, margin, y);
    y += 6;

    doc.setFont('helvetica', 'italic');
    doc.setFontSize(10);
    doc.setTextColor(90, 98, 110);
    const subLines = doc.splitTextToSize(mod.subtitle, maxWidth) as string[];
    doc.text(subLines, margin, y);
    y += subLines.length * 5 + 4;

    for (const sec of mod.sections) {
      if (y > 258) {
        doc.addPage();
        y = 22;
      }
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(10.5);
      doc.setTextColor(30, 36, 44);
      doc.text(sec.heading, margin, y);
      y += 5;

      doc.setFont('helvetica', 'normal');
      doc.setFontSize(9.5);
      doc.setTextColor(55, 62, 72);
      const lines = doc.splitTextToSize(sec.body, maxWidth) as string[];
      doc.text(lines, margin, y);
      y += lines.length * 4.6 + 5;
    }

    doc.setDrawColor(215, 220, 226);
    doc.line(margin, y, pageWidth - margin, y);
    y += 9;
  }

  const filename = isQuick
    ? 'ANIDA_VOX_3DX_Manual_Rapido.pdf'
    : 'ANIDA_VOX_3DX_Manual_Avanzado.pdf';
  doc.save(filename);
}
