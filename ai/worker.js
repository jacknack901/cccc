/* Background removal in the viewer's own browser. Nothing is uploaded and nothing is billed.
   Model: IS-Net general use (DIS, Apache-2.0). Runtime: ONNX Runtime Web (MIT). */
import * as ort from './ort.mjs';
let session, size;
const at = f => new URL(f, import.meta.url);
async function get(f, tick) {
  const r = await fetch(at(f));
  if (!r.ok) throw Error(f + ' ' + r.status);
  if (!r.body) { const b = new Uint8Array(await r.arrayBuffer()); tick(b.length); return b; }
  const rd = r.body.getReader(), a = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; a.push(value); n += value.length; tick(value.length); }
  const o = new Uint8Array(n); let p = 0; for (const c of a) { o.set(c, p); p += c.length; } return o;
}
/* the model files are base64 text, since that is what every host serves */
function unpack(t) {
  while (t.length && t[t.length - 1] < 43) t = t.subarray(0, -1);
  const pad = t[t.length - 1] == 61 ? t[t.length - 2] == 61 ? 2 : 1 : 0, L = new Uint8Array(256), o = new Uint8Array(t.length / 4 * 3 - pad);
  [...'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'].forEach((c, i) => L[c.charCodeAt(0)] = i);
  for (let i = 0, p = 0; i < t.length; i += 4) { const v = L[t[i]] << 18 | L[t[i + 1]] << 12 | L[t[i + 2]] << 6 | L[t[i + 3]]; o[p++] = v >> 16; o[p++] = v >> 8; o[p++] = v; }
  return o;
}
async function boot(s) {
  let done = 0; const all = 73.3e6, tick = n => { done += n; postMessage({ load: Math.min(.99, done / all) }); };
  const [wasm, graph, a, b] = await Promise.all(['ort.wasm', `isnet${s}.txt`, 'isnet-0.txt', 'isnet-1.txt'].map(async f => { const b = await get(f, tick); return f.endsWith('txt') ? unpack(b) : b; }));
  const data = new Uint8Array(a.length + b.length); data.set(a); data.set(b, a.length);
  ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = wasm.buffer; ort.env.logLevel = 'error';
  session = await ort.InferenceSession.create(graph, { executionProviders: ['wasm'], externalData: [{ path: 'isnet.bin', data }] });
  size = s; postMessage({ load: 1 });
}
onmessage = async e => {
  const { id, s, px } = e.data;
  try {
    if (!session || size != s) await boot(s);
    const n = s * s, x = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) x[c * n + i] = px[i * 4 + c] / 255 - .5;
    const out = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, s, s]) }), y = out[session.outputNames[0]].data, m = new Uint8Array(n);
    for (let i = 0; i < n; i++) m[i] = y[i] * 255 + .5;
    postMessage({ id, m }, [m.buffer]);
  } catch (err) { postMessage({ id, err: String(err?.message || err) }); }
};
