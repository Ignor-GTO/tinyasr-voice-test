// Озвучка: Supertonic 3 (русский, английский) и Gapiring (узбекский). Отдаёт звук кусками по мере готовности.
import * as ort from "./ort.wasm.min.mjs";
import { download, setupOrt, model } from "./download.js";
import { Supertonic, split } from "./supertonic.js";
setupOrt(ort);
let engine, current = 0;
const pause = () => new Promise(r => setTimeout(r));  // даёт воркеру принять сообщение «стоп»

async function loadSupertonic(progress) {
  const names = { duration: "tts-duration_predictor.onnx", text: "tts-text_encoder.onnx", vector: "tts-vector-w8.onnx", vocoder: "tts-vocoder-f16.onnx", indexer: "tts-indexer.bin", voices: "tts-voices.bin" };
  const files = {}, TOTAL = 159e6;
  caches.open("tinyasr").then(c => { for (const old of ["tts-vector_estimator.onnx", "tts-vocoder.onnx"]) c.delete(model(old)); }).catch(() => {});  // прежняя, менее точная версия
  let before = 0;
  for (const [k, n] of Object.entries(names)) {
    files[k] = await download(model(n), got => progress((before + got) / TOTAL));
    before += files[k].byteLength;
  }
  const tts = await Supertonic.create(ort, files);
  return {
    rate: tts.rate,
    async *speak(text, o, plan) {
      const parts = split(text, 200);
      const cut = parts[0]?.match(/^.{40,}?[.!?…](?=\s)/s)?.[0];  // первый кусок короче: звук начинается раньше
      if (cut) parts.splice(0, 1, cut, parts[0].slice(cut.length).trim());
      plan(parts.map(p => p.length));
      for (const [i, part] of parts.entries()) {
        if (i) yield new Float32Array(tts.rate * 0.2);
        yield await tts.speak(part, o);
      }
    },
  };
}
async function loadGapiring(progress) {
  const { Gapiring, REPO } = await import("./gapiring/index.js");
  const { prepareUzbek } = await import("./uz.js");
  const TOTAL = 117e6, seen = {};
  const read = async name => new Uint8Array(await download(`https://huggingface.co/${REPO}/resolve/main/edge/${name}`, got => {
    seen[name] = got; progress(Math.min(1, Object.values(seen).reduce((a, b) => a + b) / TOTAL));
  }));
  const tts = await Gapiring.load({ read, threads: ort.env.wasm.numThreads });
  return {
    rate: 24000,
    speak(text, o, plan) {
      const ready = prepareUzbek(text);
      plan([ready.length]);
      return tts.stream(ready, { voice: o.voice, role: "assistant", manner: o.manner });
    },
  };
}

onmessage = async ({ data: m }) => {
  if (m.type === "stop") { current = 0; return; }
  current = m.id;
  try {
    engine ??= (m.engine === "gapiring" ? loadGapiring : loadSupertonic)(p => postMessage({ progress: p })).catch(e => { engine = null; throw e; });
    const e = await engine;
    postMessage({ id: m.id, started: true });
    for await (const pcm of e.speak(m.text, m.options, plan => postMessage({ id: m.id, plan }))) {
      await pause();
      if (current !== m.id) return;
      postMessage({ id: m.id, pcm, rate: e.rate });
    }
    postMessage({ id: m.id, done: true });
  } catch (e) { postMessage({ id: m.id, error: String(e.message || e) }); }
};
