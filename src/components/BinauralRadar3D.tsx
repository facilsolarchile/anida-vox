import React, {useRef} from 'react';
import {BinauralPosition, SpeakerCharacter} from '../types';

interface BinauralRadar3DProps {
  value: BinauralPosition;
  activeColor: string;
  activeLabel: string;
  otherSources?: Array<{
    id: string;
    name: string;
    color: string;
    binaural: BinauralPosition;
  }>;
  onChange: (next: BinauralPosition) => void;
}

export const BinauralRadar3D: React.FC<BinauralRadar3DProps> = ({
  value,
  activeColor,
  activeLabel,
  otherSources = [],
  onChange,
}) => {
  const radarRef = useRef<SVGSVGElement | null>(null);
  const draggingRef = useRef(false);

  const size = 216;
  const cx = size / 2;
  const cy = size / 2;
  const maxR = 84; // maps distance 5.0m -> maxR

  const toPolarXY = (b: BinauralPosition) => {
    const azRad = (b.azimuthDeg * Math.PI) / 180;
    const normDist = Math.max(0.5, Math.min(5.0, b.distanceM)) / 5.0;
    const r = normDist * maxR;
    return {
      x: cx + r * Math.sin(azRad),
      y: cy - r * Math.cos(azRad),
    };
  };

  const updateFromPointer = (clientX: number, clientY: number) => {
    const svg = radarRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * size - cx;
    const py = ((clientY - rect.top) / rect.height) * size - cy;

    let azDeg = Math.round((Math.atan2(px, -py) * 180) / Math.PI);
    if (azDeg > 180) azDeg -= 360;
    if (azDeg < -180) azDeg += 360;

    const r = Math.min(maxR, Math.hypot(px, py));
    const dist = Number(Math.max(0.5, Math.min(5.0, (r / maxR) * 5.0)).toFixed(2));

    onChange({
      ...value,
      enabled: true,
      azimuthDeg: azDeg,
      distanceM: dist,
    });
  };

  const activePos = toPolarXY(value);

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-3">
        {/* Interactive Polar Azimuth / Distance Radar */}
        <svg
          ref={radarRef}
          viewBox={`0 0 ${size} ${size}`}
          onPointerDown={(e) => {
            draggingRef.current = true;
            (e.currentTarget as Element).setPointerCapture(e.pointerId);
            updateFromPointer(e.clientX, e.clientY);
          }}
          onPointerMove={(e) => {
            if (draggingRef.current) updateFromPointer(e.clientX, e.clientY);
          }}
          onPointerUp={() => {
            draggingRef.current = false;
          }}
          className="w-44 h-44 shrink-0 rounded-full bg-[#090c0f] border border-white/10 cursor-crosshair select-none touch-none"
        >
          {/* Distance rings: 1.5m, 3.0m, 5.0m */}
          {[0.3, 0.6, 1.0].map((ratio) => (
            <circle
              key={ratio}
              cx={cx}
              cy={cy}
              r={maxR * ratio}
              fill="none"
              stroke="rgba(255,255,255,0.08)"
              strokeDasharray={ratio < 1 ? '3 3' : undefined}
            />
          ))}

          {/* Cardinal axes */}
          <line x1={cx} y1={cy - maxR} x2={cx} y2={cy + maxR} stroke="rgba(255,255,255,0.08)" />
          <line x1={cx - maxR} y1={cy} x2={cx + maxR} y2={cy} stroke="rgba(255,255,255,0.08)" />

          {/* Front cone FOV */}
          <path
            d={`M ${cx} ${cy} L ${cx - 42} ${cy - 72} A ${maxR} ${maxR} 0 0 1 ${cx + 42} ${cy - 72} Z`}
            fill="rgba(200, 166, 66, 0.06)"
          />

          {/* Cardinal Labels */}
          <text x={cx} y={14} textAnchor="middle" fill="#8f9baa" fontSize="9" fontFamily="JetBrains Mono">
            0° Frente
          </text>
          <text x={cx} y={size - 7} textAnchor="middle" fill="#5c6672" fontSize="8" fontFamily="JetBrains Mono">
            ±180° Atrás
          </text>
          <text x={11} y={cy + 3} textAnchor="start" fill="#5c6672" fontSize="8" fontFamily="JetBrains Mono">
            -90°
          </text>
          <text x={size - 11} y={cy + 3} textAnchor="end" fill="#5c6672" fontSize="8" fontFamily="JetBrains Mono">
            +90°
          </text>

          {/* Listener Head Silhouette */}
          <circle cx={cx} cy={cy} r={10} fill="#1b222a" stroke="#c8a642" strokeWidth="1.2" />
          <polygon
            points={`${cx},${cy - 14} ${cx - 4},${cy - 8} ${cx + 4},${cy - 8}`}
            fill="#c8a642"
          />

          {/* Other spatialized speakers */}
          {otherSources
            .filter((o) => o.binaural.enabled)
            .map((other) => {
              const p = toPolarXY(other.binaural);
              return (
                <g key={other.id} opacity={0.65}>
                  <line
                    x1={cx}
                    y1={cy}
                    x2={p.x}
                    y2={p.y}
                    stroke={other.color}
                    strokeWidth="1"
                    strokeDasharray="2 2"
                  />
                  <circle cx={p.x} cy={p.y} r={5} fill={other.color} />
                </g>
              );
            })}

          {/* Active Source Ray & Pin */}
          <line
            x1={cx}
            y1={cy}
            x2={activePos.x}
            y2={activePos.y}
            stroke={activeColor}
            strokeWidth="1.5"
            strokeOpacity={value.enabled ? 0.9 : 0.35}
          />
          <circle
            cx={activePos.x}
            cy={activePos.y}
            r={13}
            fill={activeColor}
            fillOpacity={value.enabled ? 0.16 : 0.05}
          />
          <circle
            cx={activePos.x}
            cy={activePos.y}
            r={6.5}
            fill={activeColor}
            stroke="#0c0f12"
            strokeWidth="1.5"
            opacity={value.enabled ? 1 : 0.45}
          />
        </svg>

        {/* Precision Spherical Controls */}
        <div className="flex-1 min-w-0 space-y-2">
          <div className="text-[11px] font-medium text-[#cfd8e3] truncate">
            {activeLabel}
          </div>

          <div>
            <div className="flex justify-between text-[11px] text-[#8f9baa]">
              <span>Azimut</span>
              <span className="font-mono text-[#f5dfa0] tabular-nums">
                {value.azimuthDeg > 0 ? `+${value.azimuthDeg}°` : `${value.azimuthDeg}°`}
              </span>
            </div>
            <input
              type="range"
              min={-180}
              max={180}
              step={1}
              value={value.azimuthDeg}
              onChange={(e) =>
                onChange({...value, enabled: true, azimuthDeg: Number(e.target.value)})
              }
              className="w-full accent-[#c8a642] cursor-pointer"
            />
          </div>

          <div>
            <div className="flex justify-between text-[11px] text-[#8f9baa]">
              <span>Elevación</span>
              <span className="font-mono text-[#f5dfa0] tabular-nums">
                {value.elevationDeg > 0 ? `+${value.elevationDeg}°` : `${value.elevationDeg}°`}
              </span>
            </div>
            <input
              type="range"
              min={-45}
              max={45}
              step={1}
              value={value.elevationDeg}
              onChange={(e) =>
                onChange({...value, enabled: true, elevationDeg: Number(e.target.value)})
              }
              className="w-full accent-[#c8a642] cursor-pointer"
            />
          </div>

          <div>
            <div className="flex justify-between text-[11px] text-[#8f9baa]">
              <span>Distancia</span>
              <span className="font-mono text-[#f5dfa0] tabular-nums">
                {value.distanceM.toFixed(1)} m
              </span>
            </div>
            <input
              type="range"
              min={0.5}
              max={5.0}
              step={0.1}
              value={value.distanceM}
              onChange={(e) =>
                onChange({...value, enabled: true, distanceM: Number(e.target.value)})
              }
              className="w-full accent-[#c8a642] cursor-pointer"
            />
          </div>
        </div>
      </div>
    </div>
  );
};

export function mapSpeakersToOtherSources(
  speakers: SpeakerCharacter[],
  excludeId: string,
) {
  return speakers
    .filter((s) => s.id !== excludeId)
    .map((s) => ({
      id: s.id,
      name: s.name,
      color: s.color,
      binaural: s.binaural,
    }));
}
