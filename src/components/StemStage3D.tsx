import React, {useEffect, useRef} from 'react';
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {StemTrack} from '../types';

interface StemStage3DProps {
  stems: StemTrack[];
  isPlaying: boolean;
}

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

export const StemStage3D: React.FC<StemStage3DProps> = ({stems, isPlaying}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const stateRef = useRef({stems, isPlaying});
  stateRef.current = {stems, isPlaying};

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;
    const isSoftwareGl = detectSoftwareGl();

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 360;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0c0f12);
    scene.fog = new THREE.FogExp2(0x0c0f12, 0.04);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
    camera.position.set(0, 4.4, 8.6);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.minDistance = 4;
    controls.maxDistance = 16;

    scene.add(new THREE.HemisphereLight(0x9ab3cc, 0x111418, 0.75));
    const key = new THREE.DirectionalLight(0xfff0d4, 1.8);
    key.position.set(6, 10, 6);
    scene.add(key);

    const grid = new THREE.GridHelper(12, 20, 0x2a333d, 0x161b22);
    grid.position.y = -1.6;
    scene.add(grid);

    // 4 composite multi-part acoustic stem towers (base ring + resonator core + halo ring)
    const stemPositions = [
      new THREE.Vector3(-3.3, -1.6, 0),
      new THREE.Vector3(-1.1, -1.6, -1.2),
      new THREE.Vector3(1.1, -1.6, -1.2),
      new THREE.Vector3(3.3, -1.6, 0),
    ];

    const groups: Array<{
      root: THREE.Group;
      core: THREE.Mesh;
      halo: THREE.Mesh;
      coreMat: THREE.MeshStandardMaterial;
    }> = [];

    const baseGeo = new THREE.CylinderGeometry(0.75, 0.85, 0.14, 32);
    const coreGeo = new THREE.CylinderGeometry(0.28, 0.36, 1.8, 24);
    const haloGeo = new THREE.TorusGeometry(0.62, 0.035, 12, 48);

    const colors = ['#c8a642', '#f472b6', '#38bdf8', '#34d399'];

    for (let i = 0; i < 4; i++) {
      const root = new THREE.Group();
      root.position.copy(stemPositions[i]);

      const baseMat = new THREE.MeshStandardMaterial({
        color: 0x1b222a,
        metalness: 0.75,
        roughness: 0.3,
      });
      const baseMesh = new THREE.Mesh(baseGeo, baseMat);
      baseMesh.position.y = 0.07;
      root.add(baseMesh);

      const coreMat = new THREE.MeshStandardMaterial({
        color: colors[i],
        emissive: colors[i],
        emissiveIntensity: 0.25,
        metalness: 0.45,
        roughness: 0.22,
      });
      const core = new THREE.Mesh(coreGeo, coreMat);
      core.position.y = 1.05;
      root.add(core);

      const haloMat = new THREE.MeshStandardMaterial({
        color: colors[i],
        metalness: 0.85,
        roughness: 0.18,
      });
      const halo = new THREE.Mesh(haloGeo, haloMat);
      halo.rotation.x = Math.PI / 2;
      halo.position.y = 1.9;
      root.add(halo);

      scene.add(root);
      groups.push({root, core, halo, coreMat});
    }

    const ro = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth || 720;
      const h = container.clientHeight || 360;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(container);

    let frameId = 0;
    let disposed = false;
    const clock = new THREE.Clock();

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

    const tick = () => {
      if (disposed) return;
      const delta = Math.min(0.1, clock.getDelta());
      const t = clock.getElapsedTime();
      const {stems: curStems, isPlaying: playing} = stateRef.current;
      const anySolo = curStems.some((s) => s.solo);

      controls.update();

      for (let i = 0; i < groups.length; i++) {
        const g = groups[i];
        const stem = curStems[i];
        const active = stem ? !stem.muted && (!anySolo || stem.solo) : true;
        const vol = stem ? stem.volume : 1;
        const energy = stem ? stem.energy : 0.45;
        const pulse = playing && active ? 0.8 + 0.45 * Math.sin(t * (3.5 + i * 1.1)) * energy : 0.7;

        const targetScaleY = active ? Math.max(0.25, vol * (0.65 + energy * 0.9) * pulse) : 0.18;
        g.core.scale.y = THREE.MathUtils.damp(g.core.scale.y, targetScaleY, 8, delta);
        g.core.position.y = 0.14 + g.core.scale.y * 0.9;
        g.halo.position.y = 0.25 + g.core.scale.y * 1.85;
        g.halo.rotation.z += delta * (playing && active ? 1.2 + i * 0.3 : 0.2);
        g.coreMat.emissiveIntensity = active ? 0.35 * vol : 0.04;
      }

      renderer.render(scene, camera);
      if (isSoftwareGl) afterDraw(tick);
      else frameId = requestAnimationFrame(tick);
    };
    tick();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      ro.disconnect();
      controls.dispose();
      baseGeo.dispose();
      coreGeo.dispose();
      haloGeo.dispose();
      renderer.dispose();
    };
  }, []);

  return (
    <div className="relative w-full h-[320px] bg-[#0c0f12] rounded-xl border border-white/[0.08] overflow-hidden">
      <div ref={mountRef} className="w-full h-full" />
      <div className="absolute top-3 left-3 pointer-events-none px-3 py-1.5 rounded-lg bg-[#0c0f12]/85 border border-white/10 text-xs text-[#a4b0be]">
        Escenario Espacial de 4 Stems Musicales
      </div>
    </div>
  );
};
