import React, {useEffect, useRef, useState} from 'react';
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {
  ChevronDown,
  ChevronUp,
  Eraser,
  Lasso,
  MousePointerClick,
  Orbit,
  RotateCcw,
  Undo2,
  UserCheck,
} from 'lucide-react';
import {AudioPoint3D, SpeakerCharacter, ToolMode3D} from '../types';

interface VolumetricCloud3DProps {
  points: AudioPoint3D[];
  speakers: SpeakerCharacter[];
  currentTime: number;
  isPlaying: boolean;
  lifetimeSeconds: number;
  onLifetimeChange: (val: number) => void;
  toolMode: ToolMode3D;
  onToolModeChange: (mode: ToolMode3D) => void;
  selectedPointIds: Set<number>;
  onSelectPoints: (ids: Set<number>) => void;
  onErasePoints: (ids: number[]) => void;
  onReassignPoints: (targetSpeakerId: string) => void;
  onUndo: () => void;
  canUndo: boolean;
  onSeekTime: (timeSec: number) => void;
  nodeSizeScale?: number;
  brushRadiusPx?: number;
  hideBottomDock?: boolean;
  audioBuffer?: AudioBuffer | null;
}

const SPHERE_RADIUS = 4.25;
const SUB_PARTICLES_PER_POINT = 4; // 1 core + 3 organic harmonic micro-satellites
const MAX_POINTS_INPUT = 18000;
const MAX_VERTICES = MAX_POINTS_INPUT * SUB_PARTICLES_PER_POINT;

const _vec3 = new THREE.Vector3();
const _color = new THREE.Color();

function detectSoftwareGl(): boolean {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

function pointInPolygon(x: number, y: number, poly: Array<{x: number; y: number}>): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    const intersect =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/**
 * Deterministic spherical/radial projection inside the 3DX harmonic sphere
 * driven by vocal phase (time + stereo pan), fundamental frequency (F0),
 * acoustic energy (RMS), and formant spread.
 */
function computeSphericalPointPosition(
  pt: AudioPoint3D,
  maxTime: number,
  out: THREE.Vector3,
): THREE.Vector3 {
  const normT = maxTime > 0.05 ? pt.time / maxTime : 0;
  const theta = normT * Math.PI * 2 + pt.pan * 1.15;
  const pitchNorm = Math.max(0, Math.min(1, (pt.f0 - 80) / 260));
  const phi = (pitchNorm - 0.5) * Math.PI * 0.76; // Polar angle by F0
  const energyNorm = Math.min(1, pt.rms * 6.8);
  const r = Math.max(
    0.72,
    Math.min(3.85, 1.15 + energyNorm * 1.95 + (pt.formantRatio - 0.5) * 0.85),
  );
  const cosPhi = Math.cos(phi);
  out.set(
    r * cosPhi * Math.cos(theta),
    r * Math.sin(phi),
    r * cosPhi * Math.sin(theta),
  );
  return out;
}

function pseudoHashUnit(seed: number): number {
  let x = (seed ^ 0x9e3779b9) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return x / 4294967295;
}

export const VolumetricCloud3D: React.FC<VolumetricCloud3DProps> = ({
  points,
  speakers,
  currentTime,
  isPlaying,
  lifetimeSeconds,
  onLifetimeChange,
  toolMode,
  onToolModeChange,
  selectedPointIds,
  onSelectPoints,
  onErasePoints,
  onReassignPoints,
  onUndo,
  canUndo,
  onSeekTime,
  nodeSizeScale: externalNodeSize,
  brushRadiusPx: externalBrushRadius,
  hideBottomDock = false,
  audioBuffer = null,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const vectorCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [phaseCorrelation, setPhaseCorrelation] = useState(1);

  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [reassignTarget, setReassignTarget] = useState<string>(speakers[0]?.id || '');
  const [lassoPoly, setLassoPoly] = useState<Array<{x: number; y: number}>>([]);
  const [webglLost, setWebglLost] = useState(false);
  const [internalNodeSizeScale, setInternalNodeSizeScale] = useState(1.0);
  const [internalBrushRadiusPx, setInternalBrushRadiusPx] = useState(24);
  const [cursorPos, setCursorPos] = useState<{x: number; y: number} | null>(null);

  const nodeSizeScale = externalNodeSize ?? internalNodeSizeScale;
  const brushRadiusPx = externalBrushRadius ?? internalBrushRadiusPx;

  useEffect(() => {
    if (speakers.length > 0 && !speakers.some((s) => s.id === reassignTarget)) {
      setReassignTarget(speakers[0].id);
    }
  }, [speakers, reassignTarget]);

  const maxTime = React.useMemo(() => {
    let m = 0;
    for (let i = 0; i < points.length; i++) {
      if (points[i].time > m) m = points[i].time;
    }
    return Math.max(1, m);
  }, [points]);

  const stateRef = useRef({
    points,
    speakers,
    currentTime,
    isPlaying,
    lifetimeSeconds,
    toolMode,
    selectedPointIds,
    nodeSizeScale,
    brushRadiusPx,
    maxTime,
  });
  stateRef.current = {
    points,
    speakers,
    currentTime,
    isPlaying,
    lifetimeSeconds,
    toolMode,
    selectedPointIds,
    nodeSizeScale,
    brushRadiusPx,
    maxTime,
  };

  const callbacksRef = useRef({
    onSelectPoints,
    onErasePoints,
    onSeekTime,
  });
  callbacksRef.current = {onSelectPoints, onErasePoints, onSeekTime};

  const threeRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    controls: OrbitControls;
    particleSystem: THREE.Points;
    playheadRing: THREE.Mesh;
  } | null>(null);

  // Real-time 3D Vectorscope & Stereo/Binaural Phase Correlation Meter (-1 .. +1)
  useEffect(() => {
    const canvas = vectorCanvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = 178;
    const h = 112;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = '#090c0f';
    ctx.fillRect(0, 0, w, h);

    const cx = w * 0.5;
    const cy = h * 0.54;
    const rad = Math.min(w, h) * 0.42;

    // 3D tilted goniometer ring & M/S + L/R axes
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rad, rad * 0.62, 0, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(200, 166, 66, 0.14)';
    ctx.beginPath();
    // Vertical Mid axis
    ctx.moveTo(cx, cy - rad * 0.92);
    ctx.lineTo(cx, cy + rad * 0.85);
    // Horizontal Side axis
    ctx.moveTo(cx - rad * 1.08, cy);
    ctx.lineTo(cx + rad * 1.08, cy);
    // Diagonal L & R axes
    ctx.moveTo(cx - rad * 0.72, cy - rad * 0.58);
    ctx.lineTo(cx + rad * 0.72, cy + rad * 0.58);
    ctx.moveTo(cx + rad * 0.72, cy - rad * 0.58);
    ctx.lineTo(cx - rad * 0.72, cy + rad * 0.58);
    ctx.stroke();

    ctx.font = '9px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(164, 176, 190, 0.75)';
    ctx.fillText('M', cx - 3, 10);
    ctx.fillText('L', cx - rad * 0.86, cy - rad * 0.52);
    ctx.fillText('R', cx + rad * 0.78, cy - rad * 0.52);

    if (!audioBuffer || audioBuffer.length < 32) {
      setPhaseCorrelation(1);
      ctx.restore();
      return;
    }

    const ch0 = audioBuffer.getChannelData(0);
    const ch1 = audioBuffer.numberOfChannels > 1 ? audioBuffer.getChannelData(1) : ch0;
    const sr = audioBuffer.sampleRate;
    const winSamples = Math.min(1024, ch0.length);
    const centerSample = Math.floor(Math.max(0, currentTime) * sr);
    const startIdx = Math.max(1, Math.min(ch0.length - winSamples, centerSample));

    let sumLR = 0;
    let sumLL = 0;
    let sumRR = 0;
    let peak = 0;

    for (let i = 0; i < winSamples; i++) {
      const l = ch0[startIdx + i];
      const r = ch1[startIdx + i];
      sumLR += l * r;
      sumLL += l * l;
      sumRR += r * r;
      const a = Math.max(Math.abs(l), Math.abs(r));
      if (a > peak) peak = a;
    }

    const denom = Math.sqrt(sumLL * sumRR);
    const corr = denom > 1e-8 ? Math.max(-1, Math.min(1, sumLR / denom)) : 1;
    setPhaseCorrelation((prev) => (Math.abs(prev - corr) > 0.01 ? corr : prev));

    if (peak > 1e-4) {
      const normScale = (rad * 0.92) / Math.max(0.12, Math.min(1.0, peak * 1.15));
      const yaw = 0.28;
      const pitch = 0.36;
      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      const cosP = Math.cos(pitch);
      const sinP = Math.sin(pitch);

      for (let i = 0; i < winSamples; i += 2) {
        const idx = startIdx + i;
        const l = ch0[idx];
        const r = ch1[idx];
        const prevL = ch0[idx - 1];
        const prevR = ch1[idx - 1];

        const m = (l + r) * 0.7071;
        const s = (l - r) * 0.7071;
        // Z depth axis: inter-channel phase derivative / stereo transient energy
        const z = ((l - prevL) - (r - prevR)) * 0.85;

        const rotX = s * cosY + z * sinY;
        const rotZ = z * cosY - s * sinY;
        const px = cx + rotX * normScale;
        const py = cy - (m * cosP - rotZ * sinP) * normScale;

        const inPhase = l * r >= 0;
        const depthAlpha = Math.max(0.22, Math.min(0.9, 0.52 + rotZ * 1.4));
        ctx.fillStyle = inPhase
          ? `rgba(245, 223, 160, ${depthAlpha.toFixed(2)})`
          : `rgba(248, 113, 113, ${depthAlpha.toFixed(2)})`;
        ctx.fillRect(px - 0.8, py - 0.8, 1.7, 1.7);
      }
    }

    ctx.restore();
  }, [audioBuffer, currentTime, isPlaying]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareGl();
    const width = container.clientWidth || 800;
    const height = container.clientHeight || 480;
    const pixelRatio = isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0d11);
    scene.fog = new THREE.FogExp2(0x0a0d11, 0.026);

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.1, 120);
    camera.position.set(6.4, 3.6, 8.2);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(pixelRatio);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.06;
    controls.minDistance = 3.2;
    controls.maxDistance = 20;
    controls.maxPolarAngle = Math.PI * 0.92;
    controls.minPolarAngle = Math.PI * 0.08;

    // Warm/cool studio lighting for translucent harmonic dome
    const hemi = new THREE.HemisphereLight(0x88acd4, 0x13171d, 0.75);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff1d6, 1.45);
    keyLight.position.set(8, 10, 8);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xc8a642, 0.85);
    rimLight.position.set(-8, -4, -9);
    scene.add(rimLight);

    // Organic Translucent Harmonic Reference Sphere (No square box, no rectangular floor grid)
    const vaultGroup = new THREE.Group();

    const outerSphereGeo = new THREE.SphereGeometry(SPHERE_RADIUS, 48, 32);
    const fresnelRimMat = new THREE.ShaderMaterial({
      uniforms: {
        uColorRim: {value: new THREE.Color(0x6d93bd)},
        uColorGold: {value: new THREE.Color(0xc8a642)},
      },
      vertexShader: `
        varying vec3 vNormalDir;
        varying vec3 vViewDir;
        void main() {
          vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
          vNormalDir = normalize(normalMatrix * normal);
          vViewDir = normalize(-mvPos.xyz);
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: `
        uniform vec3 uColorRim;
        uniform vec3 uColorGold;
        varying vec3 vNormalDir;
        varying vec3 vViewDir;
        void main() {
          float fresnel = pow(1.0 - abs(dot(vNormalDir, vViewDir)), 3.1);
          vec3 col = mix(uColorRim, uColorGold, fresnel * 0.32);
          float alpha = 0.025 + fresnel * 0.22;
          gl_FragColor = vec4(col, alpha);
        }
      `,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.FrontSide,
    });
    const outerSphere = new THREE.Mesh(outerSphereGeo, fresnelRimMat);
    outerSphere.renderOrder = 2;
    vaultGroup.add(outerSphere);

    const innerShellGeo = new THREE.SphereGeometry(SPHERE_RADIUS - 0.03, 40, 28);
    const innerShellMat = new THREE.MeshPhysicalMaterial({
      color: 0x162230,
      transparent: true,
      opacity: 0.06,
      roughness: 0.14,
      metalness: 0.08,
      depthWrite: false,
      side: THREE.BackSide,
    });
    const innerShell = new THREE.Mesh(innerShellGeo, innerShellMat);
    innerShell.renderOrder = 1;
    vaultGroup.add(innerShell);

    // Subtle circular orbital reference arcs (harmonic equator + 2 inclined meridians + inner core)
    const equatorGeo = new THREE.TorusGeometry(SPHERE_RADIUS + 0.01, 0.008, 8, 96);
    const equatorMat = new THREE.MeshBasicMaterial({
      color: 0x526b88,
      transparent: true,
      opacity: 0.24,
    });
    const equatorRing = new THREE.Mesh(equatorGeo, equatorMat);
    equatorRing.rotation.x = Math.PI / 2;
    vaultGroup.add(equatorRing);

    const meridianGeo = new THREE.TorusGeometry(SPHERE_RADIUS, 0.006, 8, 96);
    const meridianMat = new THREE.MeshBasicMaterial({
      color: 0x3b4d63,
      transparent: true,
      opacity: 0.17,
    });
    const meridianA = new THREE.Mesh(meridianGeo, meridianMat);
    meridianA.rotation.y = Math.PI / 6;
    meridianA.rotation.x = Math.PI / 3;
    vaultGroup.add(meridianA);

    const meridianB = new THREE.Mesh(meridianGeo, meridianMat);
    meridianB.rotation.y = -Math.PI / 3;
    meridianB.rotation.x = -Math.PI / 3;
    vaultGroup.add(meridianB);

    const coreRingGeo = new THREE.TorusGeometry(1.35, 0.006, 8, 72);
    const coreRingMat = new THREE.MeshBasicMaterial({
      color: 0xc8a642,
      transparent: true,
      opacity: 0.14,
    });
    const coreRing = new THREE.Mesh(coreRingGeo, coreRingMat);
    coreRing.rotation.x = Math.PI / 2;
    vaultGroup.add(coreRing);

    // Subtle ambient harmonic dust halo along sphere shell
    const ambientDustGeo = new THREE.BufferGeometry();
    const ambientCount = 420;
    const ambientPos = new Float32Array(ambientCount * 3);
    for (let i = 0; i < ambientCount; i++) {
      const u = pseudoHashUnit(i * 17 + 3);
      const v = pseudoHashUnit(i * 31 + 11);
      const theta = u * Math.PI * 2;
      const phi = Math.acos(2 * v - 1) - Math.PI / 2;
      const r = SPHERE_RADIUS * (0.96 + pseudoHashUnit(i * 43 + 7) * 0.04);
      ambientPos[i * 3] = r * Math.cos(phi) * Math.cos(theta);
      ambientPos[i * 3 + 1] = r * Math.sin(phi);
      ambientPos[i * 3 + 2] = r * Math.cos(phi) * Math.sin(theta);
    }
    ambientDustGeo.setAttribute('position', new THREE.BufferAttribute(ambientPos, 3));
    const ambientDustMat = new THREE.PointsMaterial({
      color: 0x627c9c,
      size: 0.032,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.25,
      depthWrite: false,
    });
    const ambientDust = new THREE.Points(ambientDustGeo, ambientDustMat);
    vaultGroup.add(ambientDust);

    scene.add(vaultGroup);

    // Golden Harmonic Playhead Orbital Ring
    const playheadGeo = new THREE.TorusGeometry(SPHERE_RADIUS + 0.04, 0.013, 10, 96);
    const playheadMat = new THREE.MeshStandardMaterial({
      color: 0xc8a642,
      emissive: 0xc8a642,
      emissiveIntensity: 0.55,
      roughness: 0.25,
      metalness: 0.85,
      transparent: true,
      opacity: 0.65,
    });
    const playheadRing = new THREE.Mesh(playheadGeo, playheadMat);
    playheadRing.rotation.x = Math.PI / 2;
    scene.add(playheadRing);

    // High-Density Fine Luminous Micro-Particles (No chunky spheres, no connecting threads)
    const particleGeo = new THREE.BufferGeometry();
    const posBuf = new Float32Array(MAX_VERTICES * 3);
    const colBuf = new Float32Array(MAX_VERTICES * 3);
    const sizeBuf = new Float32Array(MAX_VERTICES);
    const alphaBuf = new Float32Array(MAX_VERTICES);

    const posAttr = new THREE.BufferAttribute(posBuf, 3);
    const colAttr = new THREE.BufferAttribute(colBuf, 3);
    const sizeAttr = new THREE.BufferAttribute(sizeBuf, 1);
    const alphaAttr = new THREE.BufferAttribute(alphaBuf, 1);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    colAttr.setUsage(THREE.DynamicDrawUsage);
    sizeAttr.setUsage(THREE.DynamicDrawUsage);
    alphaAttr.setUsage(THREE.DynamicDrawUsage);

    particleGeo.setAttribute('position', posAttr);
    particleGeo.setAttribute('color', colAttr);
    particleGeo.setAttribute('aSize', sizeAttr);
    particleGeo.setAttribute('aAlpha', alphaAttr);
    particleGeo.setDrawRange(0, 0);

    const particleMat = new THREE.ShaderMaterial({
      uniforms: {
        uPixelRatio: {value: pixelRatio},
      },
      vertexShader: `
        attribute vec3 color;
        attribute float aSize;
        attribute float aAlpha;
        varying vec3 vColor;
        varying float vAlpha;
        uniform float uPixelRatio;

        void main() {
          vColor = color;
          vAlpha = aAlpha;
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = clamp(aSize * uPixelRatio * (16.5 / max(1.8, -mvPosition.z)), 1.5, 10.0);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        varying vec3 vColor;
        varying float vAlpha;

        void main() {
          vec2 uv = gl_PointCoord - vec2(0.5);
          float d = length(uv);
          if (d > 0.5) discard;
          float core = smoothstep(0.32, 0.03, d);
          float halo = smoothstep(0.5, 0.14, d) * 0.4;
          float intensity = core + halo;
          vec3 lumColor = mix(vColor, vec3(1.0), core * 0.34);
          gl_FragColor = vec4(lumColor, intensity * vAlpha);
        }
      `,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    const particleSystem = new THREE.Points(particleGeo, particleMat);
    particleSystem.frustumCulled = false;
    particleSystem.renderOrder = 3;
    scene.add(particleSystem);

    threeRef.current = {
      scene,
      camera,
      renderer,
      controls,
      particleSystem,
      playheadRing,
    };

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setWebglLost(true);
    };
    const onContextRestored = () => {
      setWebglLost(false);
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 800;
      const h = container.clientHeight || 480;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const ro = new ResizeObserver(handleResize);
    ro.observe(container);

    let frameId = 0;
    let disposed = false;

    const afterDraw = (cb: () => void) => {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (!gl || typeof gl.fenceSync !== 'function') {
        frameId = window.setTimeout(cb, 80);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) return;
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    };

    const clock = new THREE.Clock();

    const tick = () => {
      if (disposed) return;
      const delta = Math.min(0.1, clock.getDelta());
      const {
        points: pts,
        speakers: spks,
        currentTime: curT,
        isPlaying: playing,
        lifetimeSeconds: life,
        toolMode: mode,
        selectedPointIds: selIds,
        nodeSizeScale: nodeScale,
        maxTime: durMax,
      } = stateRef.current;

      controls.enabled = mode === 'orbit';
      controls.update();

      const speakerMap = new Map(spks.map((s) => [s.id, s]));
      const anySolo = spks.some((s) => s.solo);

      // Gentle orbital sweep of harmonic sphere & playhead ring
      const playPhase = durMax > 0 ? (curT / durMax) * Math.PI * 2 : 0;
      playheadRing.rotation.z = THREE.MathUtils.damp(
        playheadRing.rotation.z,
        playing ? playPhase : 0,
        7,
        delta,
      );
      playheadRing.rotation.x = THREE.MathUtils.damp(
        playheadRing.rotation.x,
        Math.PI / 2 + (playing ? Math.sin(clock.elapsedTime * 1.4) * 0.16 : 0.08),
        6,
        delta,
      );
      vaultGroup.rotation.y += delta * (playing ? 0.045 : 0.012);

      const ptCount = Math.min(pts.length, MAX_POINTS_INPUT);
      let vIdx = 0;

      for (let i = 0; i < ptCount; i++) {
        const pt = pts[i];
        const sp = speakerMap.get(pt.speakerId);
        const isSelected = selIds.has(pt.id);

        const timeDelta = Math.abs(curT - pt.time);
        const inTrail = !playing || pt.time <= curT + 0.14;
        const trailFactor =
          curT > 0.05
            ? Math.max(0.16, 1 - Math.max(0, curT - pt.time) / Math.max(0.1, life))
            : 0.9;

        const isNearPlayhead = timeDelta < 0.12;
        const mutedOrInactive =
          pt.erased || (sp && (sp.muted || (anySolo && !sp.solo)));

        computeSphericalPointPosition(pt, durMax, _vec3);

        if (isSelected) {
          _color.set('#ffffff');
        } else if (pt.erased) {
          _color.set('#2c343f');
        } else {
          _color.set(sp?.color || '#c8a642');
        }

        const baseAlpha = pt.erased
          ? 0.12
          : mutedOrInactive
            ? 0.14
            : isSelected
              ? 0.98
              : isNearPlayhead
                ? 0.95
                : inTrail
                  ? 0.35 + trailFactor * 0.52
                  : 0.2;

        const coreSize =
          (pt.erased
            ? 0.9
            : (1.45 + Math.min(1.6, pt.rms * 6.5)) *
              (isSelected ? 1.45 : isNearPlayhead ? 1.38 : 1.0)) * nodeScale;

        for (let sub = 0; sub < SUB_PARTICLES_PER_POINT; sub++) {
          let px = _vec3.x;
          let py = _vec3.y;
          let pz = _vec3.z;
          let pSize = coreSize;
          let pAlpha = baseAlpha;

          if (sub > 0) {
            const h1 = pseudoHashUnit(pt.id * 73 + sub * 197);
            const h2 = pseudoHashUnit(pt.id * 139 + sub * 311);
            const h3 = pseudoHashUnit(pt.id * 251 + sub * 409);
            const spread = 0.1 + pt.formantRatio * 0.22 + Math.min(0.18, pt.rms * 1.4);
            const a1 = h1 * Math.PI * 2;
            const a2 = (h2 - 0.5) * Math.PI;
            const rad = spread * (0.45 + h3 * 0.65);
            px += rad * Math.cos(a2) * Math.cos(a1);
            py += rad * Math.sin(a2);
            pz += rad * Math.cos(a2) * Math.sin(a1);
            pSize = coreSize * (0.55 + h3 * 0.28);
            pAlpha = baseAlpha * (0.52 + h1 * 0.25);
          }

          posBuf[vIdx * 3] = px;
          posBuf[vIdx * 3 + 1] = py;
          posBuf[vIdx * 3 + 2] = pz;
          colBuf[vIdx * 3] = _color.r;
          colBuf[vIdx * 3 + 1] = _color.g;
          colBuf[vIdx * 3 + 2] = _color.b;
          sizeBuf[vIdx] = pSize;
          alphaBuf[vIdx] = pAlpha;
          vIdx++;
        }
      }

      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
      sizeAttr.needsUpdate = true;
      alphaAttr.needsUpdate = true;
      particleGeo.setDrawRange(0, vIdx);

      renderer.render(scene, camera);

      if (isSoftwareGl) {
        afterDraw(tick);
      } else {
        frameId = requestAnimationFrame(tick);
      }
    };

    tick();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      ro.disconnect();
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      controls.dispose();
      particleGeo.dispose();
      particleMat.dispose();
      outerSphereGeo.dispose();
      fresnelRimMat.dispose();
      innerShellGeo.dispose();
      innerShellMat.dispose();
      equatorGeo.dispose();
      equatorMat.dispose();
      meridianGeo.dispose();
      meridianMat.dispose();
      coreRingGeo.dispose();
      coreRingMat.dispose();
      ambientDustGeo.dispose();
      ambientDustMat.dispose();
      playheadGeo.dispose();
      playheadMat.dispose();
      renderer.dispose();
      threeRef.current = null;
    };
  }, []);

  // Pointer interaction for Click, Lasso, and 3D Eraser Brush
  const isDraggingRef = useRef(false);
  const lassoPointsRef = useRef<Array<{x: number; y: number}>>([]);
  const erasedBufferRef = useRef<Set<number>>(new Set());

  const getLocalCoords = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = overlayRef.current?.getBoundingClientRect();
    if (!rect) return {x: 0, y: 0, width: 1, height: 1};
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
      width: rect.width,
      height: rect.height,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (toolMode === 'orbit') return;
    const coords = getLocalCoords(e);
    isDraggingRef.current = true;

    if (toolMode === 'click') {
      const ctx = threeRef.current;
      if (!ctx) return;
      const durMax = stateRef.current.maxTime;
      let bestPt: AudioPoint3D | null = null;
      let bestDist = 16;

      for (const pt of stateRef.current.points) {
        if (pt.erased) continue;
        computeSphericalPointPosition(pt, durMax, _vec3).project(ctx.camera);
        if (_vec3.z > 1) continue;
        const sx = ((_vec3.x + 1) / 2) * coords.width;
        const sy = ((-_vec3.y + 1) / 2) * coords.height;
        const d = Math.hypot(sx - coords.x, sy - coords.y);
        if (d < bestDist) {
          bestDist = d;
          bestPt = pt;
        }
      }

      if (bestPt) {
        const next = new Set(e.shiftKey ? selectedPointIds : []);
        if (next.has(bestPt.id)) next.delete(bestPt.id);
        else next.add(bestPt.id);
        callbacksRef.current.onSelectPoints(next);
        callbacksRef.current.onSeekTime(bestPt.time);
      } else if (!e.shiftKey) {
        callbacksRef.current.onSelectPoints(new Set());
      }
      isDraggingRef.current = false;
    } else if (toolMode === 'lasso') {
      lassoPointsRef.current = [{x: coords.x, y: coords.y}];
      setLassoPoly([{x: coords.x, y: coords.y}]);
    } else if (toolMode === 'eraser') {
      erasedBufferRef.current = new Set();
      applyBrushAt(coords.x, coords.y, coords.width, coords.height);
    }
  };

  const applyBrushAt = (px: number, py: number, width: number, height: number) => {
    const ctx = threeRef.current;
    if (!ctx) return;
    const radiusPx = stateRef.current.brushRadiusPx;
    const durMax = stateRef.current.maxTime;
    const newlyErased: number[] = [];

    for (const pt of stateRef.current.points) {
      if (pt.erased || erasedBufferRef.current.has(pt.id)) continue;
      computeSphericalPointPosition(pt, durMax, _vec3).project(ctx.camera);
      if (_vec3.z > 1) continue;
      const sx = ((_vec3.x + 1) / 2) * width;
      const sy = ((-_vec3.y + 1) / 2) * height;
      if (Math.hypot(sx - px, sy - py) <= radiusPx) {
        erasedBufferRef.current.add(pt.id);
        newlyErased.push(pt.id);
      }
    }
    if (newlyErased.length > 0) {
      callbacksRef.current.onErasePoints(newlyErased);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const coords = getLocalCoords(e);
    if (toolMode === 'eraser' || toolMode === 'lasso') {
      setCursorPos({x: coords.x, y: coords.y});
    } else if (cursorPos) {
      setCursorPos(null);
    }
    if (!isDraggingRef.current) return;
    if (toolMode === 'lasso') {
      const next = [...lassoPointsRef.current, {x: coords.x, y: coords.y}];
      lassoPointsRef.current = next;
      setLassoPoly(next);
    } else if (toolMode === 'eraser') {
      applyBrushAt(coords.x, coords.y, coords.width, coords.height);
    }
  };

  const handlePointerUp = () => {
    if (!isDraggingRef.current) return;
    isDraggingRef.current = false;

    if (toolMode === 'lasso') {
      const poly = lassoPointsRef.current;
      const ctx = threeRef.current;
      const rect = overlayRef.current?.getBoundingClientRect();
      const durMax = stateRef.current.maxTime;
      if (poly.length >= 3 && ctx && rect) {
        const picked = new Set<number>();
        const tol = Math.max(4, stateRef.current.brushRadiusPx * 0.25);
        for (const pt of stateRef.current.points) {
          if (pt.erased) continue;
          computeSphericalPointPosition(pt, durMax, _vec3).project(ctx.camera);
          if (_vec3.z > 1) continue;
          const sx = ((_vec3.x + 1) / 2) * rect.width;
          const sy = ((-_vec3.y + 1) / 2) * rect.height;
          if (
            pointInPolygon(sx, sy, poly) ||
            poly.some((v) => Math.hypot(v.x - sx, v.y - sy) <= tol)
          ) {
            picked.add(pt.id);
          }
        }
        callbacksRef.current.onSelectPoints(picked);
      }
      lassoPointsRef.current = [];
      setLassoPoly([]);
    }
  };

  const resetCamera = () => {
    const ctx = threeRef.current;
    if (!ctx) return;
    ctx.camera.position.set(6.4, 3.6, 8.2);
    ctx.controls.target.set(0, 0, 0);
    ctx.controls.update();
  };

  const polyString = lassoPoly.map((p) => `${p.x},${p.y}`).join(' ');

  return (
    <div className="relative w-full h-full min-h-[380px] bg-[#0a0d11] rounded-xl border border-white/[0.08] overflow-hidden select-none">
      {/* Isolated WebGL Mount */}
      <div ref={mountRef} className="w-full h-full" />

      {/* Pointer Capture Layer for Click / Lasso / Eraser */}
      <div
        ref={overlayRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={() => {
          setCursorPos(null);
          handlePointerUp();
        }}
        className={`absolute inset-0 ${
          toolMode === 'orbit'
            ? 'pointer-events-none'
            : toolMode === 'eraser'
              ? 'cursor-crosshair'
              : 'cursor-pointer'
        }`}
      >
        {lassoPoly.length > 1 && (
          <svg className="w-full h-full pointer-events-none">
            <polygon
              points={polyString}
              fill="rgba(200, 166, 66, 0.16)"
              stroke="#c8a642"
              strokeWidth="1.5"
              strokeDasharray="4 3"
            />
          </svg>
        )}

        {toolMode === 'eraser' && cursorPos && (
          <div
            className="pointer-events-none absolute rounded-full border border-[#c8a642] bg-[#c8a642]/10"
            style={{
              left: cursorPos.x - brushRadiusPx,
              top: cursorPos.y - brushRadiusPx,
              width: brushRadiusPx * 2,
              height: brushRadiusPx * 2,
            }}
          />
        )}
      </div>

      {/* Minimal Spherical Axis Legend */}
      <div
        className={`absolute left-3 pointer-events-none flex items-center gap-2.5 px-3 py-1.5 rounded-lg bg-[#0c0f12]/85 border border-white/10 text-[11px] text-[#a4b0be] ${
          hideBottomDock ? 'bottom-3' : 'top-3'
        }`}
      >
        <span className="font-semibold text-[#e8ecf1]">Bóveda Esférica 3DX</span>
        <span aria-hidden="true">·</span>
        <span className="font-mono">10 ms · FFT 4096</span>
        <span aria-hidden="true">·</span>
        <span className="font-mono">Radial: Energía · Polar: F0 · Fase: Tiempo</span>
      </div>

      {/* Top-Right Camera Reset & Selected Count */}
      <div className="absolute top-3 right-3 flex items-center gap-2">
        {selectedPointIds.size > 0 && (
          <span className="px-2.5 py-1 rounded-md bg-[#c8a642]/20 border border-[#c8a642]/50 text-[#f5dfa0] font-mono text-xs tabular-nums">
            {selectedPointIds.size} puntos sel.
          </span>
        )}
        <button
          type="button"
          onClick={resetCamera}
          title="Restablecer cámara 3D"
          className="px-2.5 py-1.5 rounded-lg bg-[#151a20] hover:bg-[#1e252e] border border-white/10 text-xs text-[#cfd8e3] flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap shrink-0"
        >
          <RotateCcw className="w-3.5 h-3.5 text-[#c8a642]" />
          <span>Centrar</span>
        </button>
      </div>

      {/* Discrete Real-Time 3D Vectorscope (Stereo / HRTF Binaural Phase Goniometer) */}
      <div
        className={`absolute right-3 z-10 w-[198px] rounded-xl bg-[#0c0f12]/90 border border-white/10 p-2.5 pointer-events-none select-none ${
          hideBottomDock ? 'bottom-3' : 'bottom-14'
        }`}
      >
        <div className="flex items-center justify-between text-[10px] mb-1.5">
          <span className="font-semibold text-[#e8ecf1] tracking-wide">Vectorscopio 3D</span>
          <span
            className={`font-mono font-bold tabular-nums ${
              phaseCorrelation < 0
                ? 'text-rose-400'
                : phaseCorrelation < 0.25
                  ? 'text-[#f5dfa0]'
                  : 'text-emerald-300'
            }`}
          >
            {phaseCorrelation >= 0 ? `+${phaseCorrelation.toFixed(2)}` : phaseCorrelation.toFixed(2)}
          </span>
        </div>

        <canvas
          ref={vectorCanvasRef}
          width={178}
          height={112}
          className="w-[178px] h-[112px] block rounded-lg bg-[#090c0f] border border-white/[0.06]"
        />

        {/* Phase Correlation Bar [-1 .. 0 .. +1] */}
        <div className="mt-1.5">
          <div className="relative h-1.5 rounded-full bg-[#151a20] border border-white/[0.06] overflow-hidden">
            <div className="absolute left-1/2 top-0 bottom-0 w-px bg-white/25" />
            <div
              className={`absolute top-0 bottom-0 transition-all duration-75 ${
                phaseCorrelation < 0 ? 'bg-rose-400' : 'bg-emerald-400'
              }`}
              style={
                phaseCorrelation >= 0
                  ? {left: '50%', width: `${Math.min(50, phaseCorrelation * 50)}%`}
                  : {
                      left: `${Math.max(0, 50 + phaseCorrelation * 50)}%`,
                      width: `${Math.min(50, -phaseCorrelation * 50)}%`,
                    }
              }
            />
          </div>
          <div className="flex justify-between font-mono text-[9px] text-[#7c8795] mt-0.5 tabular-nums">
            <span>-1</span>
            <span>Fase 0</span>
            <span>+1</span>
          </div>
        </div>
      </div>

      {webglLost && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#0c0f12]/90 text-sm text-[#a4b0be]">
          Contexto WebGL pausado. Recarga el visor para reanudar la bóveda esférica 3D.
        </div>
      )}

      {/* Collapsible Bottom Control Dock (hidden when DAW renders compact top floating toolbar) */}
      {!hideBottomDock && (
        <div className="absolute bottom-3 left-1/2 -translate-x-1/2 w-[min(900px,95%)] flex flex-col items-center pointer-events-none">
          <button
            type="button"
            onClick={() => setDockCollapsed((v) => !v)}
            className="pointer-events-auto mb-1.5 px-3 py-1 rounded-t-lg bg-[#151a20] border border-b-0 border-white/10 text-[11px] text-[#b4c0ce] hover:text-white flex items-center gap-1.5 cursor-pointer"
          >
            {dockCollapsed ? (
              <>
                <ChevronUp className="w-3.5 h-3.5 text-[#c8a642]" />
                <span>Mostrar controles 3D</span>
              </>
            ) : (
              <>
                <ChevronDown className="w-3.5 h-3.5 text-[#c8a642]" />
                <span>Ocultar controles</span>
              </>
            )}
          </button>

          {!dockCollapsed && (
            <div className="pointer-events-auto w-full rounded-xl bg-[#151a20]/95 border border-white/10 px-3 py-2.5 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-1 p-1 rounded-lg bg-[#0c0f12] border border-white/[0.06]">
                {[
                  {id: 'orbit' as ToolMode3D, label: 'Órbita', icon: Orbit},
                  {id: 'click' as ToolMode3D, label: 'Clic', icon: MousePointerClick},
                  {id: 'lasso' as ToolMode3D, label: 'Lazo', icon: Lasso},
                  {id: 'eraser' as ToolMode3D, label: 'Borrador', icon: Eraser},
                ].map((t) => {
                  const Icon = t.icon;
                  const active = toolMode === t.id;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => onToolModeChange(t.id)}
                      className={`px-2.5 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                        active
                          ? 'bg-[#c8a642] text-[#0c0f12]'
                          : 'text-[#a4b0be] hover:text-white hover:bg-white/5'
                      }`}
                    >
                      <Icon className="w-3.5 h-3.5" />
                      <span>{t.label}</span>
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <div className="flex items-center gap-1.5">
                  <label
                    htmlFor="lifetime-slider"
                    className="text-[11px] text-[#a4b0be] whitespace-nowrap"
                  >
                    Estela
                  </label>
                  <input
                    id="lifetime-slider"
                    type="range"
                    min={0.1}
                    max={5.0}
                    step={0.1}
                    value={lifetimeSeconds}
                    onChange={(e) => onLifetimeChange(Number(e.target.value))}
                    className="w-16 accent-[#c8a642] cursor-pointer"
                  />
                  <span className="font-mono text-[11px] text-[#e8ecf1] w-8 text-right tabular-nums">
                    {lifetimeSeconds.toFixed(1)}s
                  </span>
                </div>

                <div className="flex items-center gap-1.5">
                  <label
                    htmlFor="nodesize-slider"
                    className="text-[11px] text-[#a4b0be] whitespace-nowrap"
                  >
                    Nodo
                  </label>
                  <input
                    id="nodesize-slider"
                    type="range"
                    min={0.3}
                    max={2.4}
                    step={0.1}
                    value={nodeSizeScale}
                    onChange={(e) => setInternalNodeSizeScale(Number(e.target.value))}
                    className="w-16 accent-[#c8a642] cursor-pointer"
                  />
                  <span className="font-mono text-[11px] text-[#e8ecf1] w-8 text-right tabular-nums">
                    {nodeSizeScale.toFixed(1)}x
                  </span>
                </div>

                <div className="flex items-center gap-1.5">
                  <label
                    htmlFor="brushradius-slider"
                    className="text-[11px] text-[#a4b0be] whitespace-nowrap"
                  >
                    Radio
                  </label>
                  <input
                    id="brushradius-slider"
                    type="range"
                    min={6}
                    max={64}
                    step={2}
                    value={brushRadiusPx}
                    onChange={(e) => setInternalBrushRadiusPx(Number(e.target.value))}
                    className="w-16 accent-[#c8a642] cursor-pointer"
                  />
                  <span className="font-mono text-[11px] text-[#e8ecf1] w-9 text-right tabular-nums">
                    {brushRadiusPx}px
                  </span>
                </div>
              </div>

              <div className="flex items-center gap-2">
                {selectedPointIds.size > 0 && speakers.length > 0 && (
                  <div className="flex items-center gap-1.5">
                    <select
                      value={reassignTarget}
                      onChange={(e) => setReassignTarget(e.target.value)}
                      aria-label="Seleccionar personaje destino"
                      className="bg-[#0c0f12] border border-white/15 rounded-md px-2 py-1.5 text-xs text-[#e8ecf1] focus:outline-none focus:border-[#c8a642]"
                    >
                      {speakers.map((sp) => (
                        <option key={sp.id} value={sp.id}>
                          {sp.name}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      onClick={() => onReassignPoints(reassignTarget)}
                      className="px-3 py-1.5 rounded-md bg-[#c8a642] hover:bg-[#d8b753] text-[#0c0f12] font-semibold text-xs flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                    >
                      <UserCheck className="w-3.5 h-3.5" />
                      <span>Reasignar</span>
                    </button>
                  </div>
                )}

                <button
                  type="button"
                  onClick={onUndo}
                  disabled={!canUndo}
                  title="Deshacer último cambio (Ctrl+Z)"
                  className="px-2.5 py-1.5 rounded-md bg-[#0c0f12] border border-white/10 text-xs text-[#cfd8e3] hover:text-white disabled:opacity-35 flex items-center gap-1.5 cursor-pointer whitespace-nowrap shrink-0"
                >
                  <Undo2 className="w-3.5 h-3.5" />
                  <span>Deshacer</span>
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
