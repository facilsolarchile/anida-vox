/* eslint-disable no-restricted-globals */
declare function importScripts(...urls: string[]): void;
importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.js');

declare namespace ort {
  namespace env {
    namespace wasm {
      let wasmPaths: string;
      let numThreads: number;
      let simd: boolean;
      let proxy: boolean;
    }
  }
  class Tensor {
    constructor(type: string, data: any, dims: readonly number[]);
    data: any;
    dims: readonly number[];
  }
  class InferenceSession {
    static create(bytes: Uint8Array, options?: any): Promise<any>;
  }
}

if (typeof ort !== 'undefined' && ort.env?.wasm) {
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;
}

const sessions = new Map<string, any>();

async function getOrLoadSession(slot: string, r2Url: string): Promise<any> {
  if (sessions.has(slot)) return sessions.get(slot);

  const res = await fetch(r2Url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${r2Url}`);
  const buffer = await res.arrayBuffer();
  const bytes = new Uint8Array(buffer);

  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
  });
  sessions.set(slot, session);
  return session;
}

self.onmessage = async (e: MessageEvent) => {
  const {id, type, slot, r2Url, inputData, shape} = e.data;
  try {
    if (type === 'init') {
      await getOrLoadSession(slot, r2Url);
      self.postMessage({id, ok: true});
      return;
    }

    if (type === 'run') {
      const session = await getOrLoadSession(slot, r2Url);
      const inputName = session.inputNames[0] || 'input';
      const tensor = new ort.Tensor('float32', inputData, shape);
      const feeds = {[inputName]: tensor};
      const results = await session.run(feeds);
      
      const outNames = session.outputNames.length > 0 ? session.outputNames : Object.keys(results);
      const serializedOutputs: Record<string, {data: Float32Array; dims: readonly number[]}> = {};
      for (const name of outNames) {
        const t = results[name];
        if (t && t.data) {
          serializedOutputs[name] = {
            data: new Float32Array(t.data),
            dims: t.dims,
          };
        }
      }

      (self.postMessage as any)(
        {id, ok: true, outputs: serializedOutputs},
        Object.values(serializedOutputs).map((o: any) => o.data.buffer),
      );
      return;
    }
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
