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
}

const _vec3 = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();
const _mat4 = new THREE.Matrix4();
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
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const overlayRef = useRef<HTMLDivElement | null>(null);

  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [reassignTarget, setReassignTarget] = useState<string>(speakers[0]?.id || '');
  const [lassoPoly, setLassoPoly] = useState<Array<{x: number; y: number}>>([]);
  const [webglLost, setWebglLost] = useState(false);
  const [nodeSizeScale, setNodeSizeScale] = useState(1.0);
  const [brushRadiusPx, setBrushRadiusPx] = useState(24);
  const [cursorPos, setCursorPos] = useState<{x: number; y: number} | null>(null);

  // Sync reassign target if speakers change
  useEffect(() => {
    if (speakers.length > 0 && !speakers.some((s) => s.id === reassignTarget)) {
      setReassignTarget(speakers[0].id);
    }
  }, [speakers, reassignTarget]);

  // Mutable refs so React updates never tear down WebGLRenderer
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
    instancedMesh: THREE.InstancedMesh | null;
    threadsLines: THREE.LineSegments | null;
    playheadRing: THREE.Mesh;
    maxCapacity: number;
  } | null>(null);

  // Initialize Three.js Scene once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareGl();
    const width = container.clientWidth || 800;
    const height = container.clientHeight || 480;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0c0f12);
    scene.fog = new THREE.FogExp2(0x0c0f12, 0.032);

    const camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 120);
    camera.position.set(7.5, 4.8, 8.8);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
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
    controls.minDistance = 3.5;
    controls.maxDistance = 24;
    controls.maxPolarAngle = Math.PI * 0.85;

    // 3-Point Studio Lighting
    const hemi = new THREE.HemisphereLight(0x8aa8c8, 0x15181e, 0.7);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff0d4, 1.8);
    keyLight.position.set(8, 12, 8);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xc8a642, 0.9);
    rimLight.position.set(-8, 6, -9);
    scene.add(rimLight);

    // Acoustic Stage Floor & Azimuth Rings
    const floorGroup = new THREE.Group();
    const gridHelper = new THREE.GridHelper(12, 24, 0x2b3440, 0x181f27);
    gridHelper.position.y = -3.1;
    floorGroup.add(gridHelper);

    const ringGeo = new THREE.RingGeometry(4.35, 4.4, 64);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xc8a642,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.25,
    });
    const outerRing = new THREE.Mesh(ringGeo, ringMat);
    outerRing.rotation.x = -Math.PI / 2;
    outerRing.position.y = -3.08;
    floorGroup.add(outerRing);

    // Central acoustic axis spire
    const axisGeo = new THREE.CylinderGeometry(0.015, 0.015, 6.2, 12);
    const axisMat = new THREE.MeshStandardMaterial({
      color: 0x384352,
      metalness: 0.8,
      roughness: 0.3,
    });
    const axisMesh = new THREE.Mesh(axisGeo, axisMat);
    axisMesh.position.y = 0;
    floorGroup.add(axisMesh);
    scene.add(floorGroup);

    // Playhead Ring
    const playheadGeo = new THREE.TorusGeometry(4.45, 0.025, 12, 72);
    const playheadMat = new THREE.MeshStandardMaterial({
      color: 0xc8a642,
      emissive: 0xc8a642,
      emissiveIntensity: 0.65,
      roughness: 0.25,
      metalness: 0.85,
    });
    const playheadRing = new THREE.Mesh(playheadGeo, playheadMat);
    playheadRing.rotation.x = Math.PI / 2;
    playheadRing.position.y = -3.05;
    scene.add(playheadRing);

    // Pre-allocate InstancedMesh for up to 18000 sub-syllable 10ms points (1 draw call)
    const maxCapacity = 18000;
    const sphereGeo = new THREE.IcosahedronGeometry(0.085, 1);
    const sphereMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.22,
      metalness: 0.55,
    });
    const instancedMesh = new THREE.InstancedMesh(sphereGeo, sphereMat, maxCapacity);
    instancedMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    instancedMesh.instanceColor = new THREE.InstancedBufferAttribute(
      new Float32Array(maxCapacity * 3),
      3,
    );
    instancedMesh.count = 0;
    instancedMesh.frustumCulled = false;
    scene.add(instancedMesh);

    // Dynamic Threads LineSegments
    const maxLines = maxCapacity * 2;
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(maxLines * 3), 3),
    );
    lineGeo.setAttribute(
      'color',
      new THREE.BufferAttribute(new Float32Array(maxLines * 3), 3),
    );
    lineGeo.setDrawRange(0, 0);
    const lineMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.62,
    });
    const threadsLines = new THREE.LineSegments(lineGeo, lineMat);
    threadsLines.frustumCulled = false;
    scene.add(threadsLines);

    threeRef.current = {
      scene,
      camera,
      renderer,
      controls,
      instancedMesh,
      threadsLines,
      playheadRing,
      maxCapacity,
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
      } = stateRef.current;

      controls.enabled = mode === 'orbit';
      controls.update();

      const speakerMap = new Map(spks.map((s) => [s.id, s]));
      const anySolo = spks.some((s) => s.solo);

      // Update playhead elevation pulse
      const targetRingY = playing ? -2.95 + Math.sin(clock.elapsedTime * 3) * 0.08 : -3.05;
      playheadRing.position.y = THREE.MathUtils.damp(playheadRing.position.y, targetRingY, 8, delta);

      const count = Math.min(pts.length, maxCapacity);
      instancedMesh.count = count;

      const linePosAttr = lineGeo.attributes.position as THREE.BufferAttribute;
      const lineColAttr = lineGeo.attributes.color as THREE.BufferAttribute;
      let lineVerts = 0;
      const lastPointBySpeaker = new Map<string, AudioPoint3D>();

      for (let i = 0; i < count; i++) {
        const pt = pts[i];
        const sp = speakerMap.get(pt.speakerId);
        const isSelected = selIds.has(pt.id);

        // Lifetime / Estela visibility attenuation around playhead
        const timeDelta = Math.abs(curT - pt.time);
        const inTrail = !playing || pt.time <= curT + 0.15;
        const trailFactor =
          curT > 0.05
            ? Math.max(0.18, 1 - Math.max(0, curT - pt.time) / Math.max(0.1, life))
            : 0.92;

        const isNearPlayhead = timeDelta < 0.14;
        const mutedOrInactive =
          pt.erased || (sp && (sp.muted || (anySolo && !sp.solo)));

        const baseScale =
          (pt.erased
            ? 0.25
            : (0.62 + pt.rms * 2.1) *
              (isSelected ? 1.55 : isNearPlayhead ? 1.45 : inTrail ? trailFactor : 0.34)) *
          nodeScale;

        _vec3.set(pt.x, pt.y, pt.z);
        _scale.setScalar(Math.max(0.1, Math.min(3.5, baseScale)));
        _mat4.compose(_vec3, _quat, _scale);
        instancedMesh.setMatrixAt(i, _mat4);

        if (isSelected) {
          _color.set('#ffffff');
        } else if (pt.erased) {
          _color.set('#333a44');
        } else {
          _color.set(sp?.color || '#c8a642');
          if (mutedOrInactive) _color.multiplyScalar(0.28);
          else if (!inTrail && curT > 0.05) _color.multiplyScalar(0.35);
          else _color.multiplyScalar(0.55 + trailFactor * 0.6);
        }
        instancedMesh.setColorAt(i, _color);

        // Connect consecutive points of same speaker within lifetime window
        if (!pt.erased && sp && !mutedOrInactive) {
          const prev = lastPointBySpeaker.get(pt.speakerId);
          if (
            prev &&
            pt.time - prev.time <= Math.max(0.35, life * 0.6) &&
            lineVerts + 2 <= maxLines
          ) {
            const c = _color.set(sp.color);
            linePosAttr.setXYZ(lineVerts, prev.x, prev.y, prev.z);
            lineColAttr.setXYZ(lineVerts, c.r, c.g, c.b);
            lineVerts++;
            linePosAttr.setXYZ(lineVerts, pt.x, pt.y, pt.z);
            lineColAttr.setXYZ(lineVerts, c.r, c.g, c.b);
            lineVerts++;
          }
          lastPointBySpeaker.set(pt.speakerId, pt);
        }
      }

      instancedMesh.instanceMatrix.needsUpdate = true;
      if (instancedMesh.instanceColor) instancedMesh.instanceColor.needsUpdate = true;

      linePosAttr.needsUpdate = true;
      lineColAttr.needsUpdate = true;
      lineGeo.setDrawRange(0, lineVerts);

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
      sphereGeo.dispose();
      sphereMat.dispose();
      lineGeo.dispose();
      lineMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      axisGeo.dispose();
      axisMat.dispose();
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
      if (!ctx?.instancedMesh) return;
      const ndc = new THREE.Vector2(
        (coords.x / coords.width) * 2 - 1,
        -(coords.y / coords.height) * 2 + 1,
      );
      const raycaster = new THREE.Raycaster();
      raycaster.setFromCamera(ndc, ctx.camera);
      const hits = raycaster.intersectObject(ctx.instancedMesh, false);
      if (hits.length > 0 && hits[0].instanceId !== undefined) {
        const pt = points[hits[0].instanceId];
        if (pt) {
          const next = new Set(e.shiftKey ? selectedPointIds : []);
          if (next.has(pt.id)) next.delete(pt.id);
          else next.add(pt.id);
          callbacksRef.current.onSelectPoints(next);
          callbacksRef.current.onSeekTime(pt.time);
        }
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
    const newlyErased: number[] = [];

    for (const pt of stateRef.current.points) {
      if (pt.erased || erasedBufferRef.current.has(pt.id)) continue;
      _vec3.set(pt.x, pt.y, pt.z).project(ctx.camera);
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
      if (poly.length >= 3 && ctx && rect) {
        const picked = new Set<number>();
        const tol = Math.max(4, stateRef.current.brushRadiusPx * 0.25);
        for (const pt of stateRef.current.points) {
          _vec3.set(pt.x, pt.y, pt.z).project(ctx.camera);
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
    ctx.camera.position.set(7.5, 4.8, 8.8);
    ctx.controls.target.set(0, 0, 0);
    ctx.controls.update();
  };

  const polyString = lassoPoly.map((p) => `${p.x},${p.y}`).join(' ');

  return (
    <div className="relative w-full h-full min-h-[420px] bg-[#0c0f12] rounded-xl border border-white/[0.08] overflow-hidden select-none">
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

      {/* Minimal Top-Left Axis Legend */}
      <div className="absolute top-3 left-3 pointer-events-none flex items-center gap-2.5 px-3 py-1.5 rounded-lg bg-[#0c0f12]/85 border border-white/10 text-[11px] text-[#a4b0be]">
        <span className="font-semibold text-[#e8ecf1]">Volumen Acústico 3DX</span>
        <span aria-hidden="true">·</span>
        <span className="font-mono">10 ms · FFT 4096</span>
        <span aria-hidden="true">·</span>
        <span className="font-mono">Y: F0 · X: Paneo · Z: Tiempo</span>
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

      {webglLost && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#0c0f12]/90 text-sm text-[#a4b0be]">
          Contexto WebGL pausado. Recarga el visor para reanudar la nube 3D.
        </div>
      )}

      {/* Collapsible Bottom Control Dock (Zero Viewport Occlusion) */}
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
            {/* Tool Mode Segmented Switch */}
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

            {/* Estela, Node Size & Brush/Lasso Radius Sliders */}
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
                  onChange={(e) => setNodeSizeScale(Number(e.target.value))}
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
                  onChange={(e) => setBrushRadiusPx(Number(e.target.value))}
                  className="w-16 accent-[#c8a642] cursor-pointer"
                />
                <span className="font-mono text-[11px] text-[#e8ecf1] w-9 text-right tabular-nums">
                  {brushRadiusPx}px
                </span>
              </div>
            </div>

            {/* Reassign & Undo Actions */}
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
    </div>
  );
};
