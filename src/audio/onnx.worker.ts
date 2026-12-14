/* eslint-disable no-restricted-globals */
import * as ort from 'onnxruntime-web';

if (ort.env?.wasm) {
  ort.env.wasm.wasmPaths = 'https://cdn.' + 'jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;
}

const sessions = new Map<string, ort.InferenceSession>();
const sessionPromises = new Map<string, Promise<ort.InferenceSession>>();

async function getOrLoadSession(slot: string, r2Url: string): Promise<ort.InferenceSession> {
  const existing = sessions.get(slot);
  if (existing) return existing;
  const inProgress = sessionPromises.get(slot);
  if (inProgress) return inProgress;

  const promise = (async () => {
    const res = await fetch(r2Url);
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${r2Url}`);
    const buffer = await res.arrayBuffer();
    const bytes = new Uint8Array(buffer);

    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
    });
    sessions.set(slot, session);
    sessionPromises.delete(slot);
    return session;
  })();

  sessionPromises.set(slot, promise);
  return promise;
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
      const tensor = new ort.Tensor('float32', new Float32Array(inputData), shape as any);
      const feeds = {[inputName]: tensor};
      const results = await session.run(feeds);
      
      const outNames = session.outputNames.length > 0 ? session.outputNames : Object.keys(results);
      const serializedOutputs: Record<string, {data: Float32Array; dims: readonly number[]}> = {};
      for (const name of outNames) {
        const t = results[name];
        if (t && t.data) {
          serializedOutputs[name] = {
            data: new Float32Array(t.data as any),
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
