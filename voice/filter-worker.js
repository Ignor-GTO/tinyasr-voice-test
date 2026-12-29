// Шумодав (RNNoise) и отпечаток голоса (3D-Speaker CAM++). Работает отдельно, чтобы не тормозить страницу.
import { fbank, Denoiser } from "./dsp.js";
import { download, setupOrt, model } from "./download.js?v=3";
let rnnoise, denoiser, ort, speaker;
const handlers = {
  async loadDenoise() { rnnoise ??= await (await import("./rnnoise.js")).Rnnoise.load(); },
  async loadSpeaker() {
    if (speaker) return;
    ort = await import("./ort.wasm.min.mjs"); setupOrt(ort);
    const buf = await download(model("speaker.onnx"), (a, b) => b && postMessage({ progress: a / b }));
    speaker = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ["wasm"] });
  },
  resetDenoise() { denoiser?.destroy(); denoiser = new Denoiser(rnnoise.createDenoiseState()); },
  denoise({ pcm }) { return denoiser.push(pcm); },
  async embed({ pcm }) {
    const f = fbank(pcm);
    if (f.frames < 20) return null;
    const r = await speaker.run({ x: new ort.Tensor("float32", f.data, [1, f.frames, f.bins]) });
    return Array.from(r.embedding.data);
  },
};
let queue = Promise.resolve();  // строго по порядку: куски звука не должны меняться местами
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try { postMessage({ id: data.id, result: await handlers[data.type](data) }); }
    catch (e) { postMessage({ id: data.id, error: String(e.message || e) }); }
  });
};
