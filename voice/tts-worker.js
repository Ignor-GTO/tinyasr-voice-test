// Озвучка: Supertonic 3 (русский, английский) и Gapiring (узбекский). Отдаёт звук кусками по мере готовности.
import * as ort from "./ort.wasm.min.mjs";
import { download, setupOrt, model, roomy } from "./download.js?v=3";
import { Supertonic, split } from "./supertonic.js?v=3";
setupOrt(ort);
let engine, current = 0;
const pause = () => new Promise(r => setTimeout(r));  // даёт воркеру принять сообщение «стоп»

async function hasGpu() {
  const a = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }).catch(() => null);
  return !!a && !(a.info?.isFallbackAdapter ?? a.isFallbackAdapter);
}
const gunzip = b => new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).text();
const HOMOGRAPHS = "https://huggingface.co/egnch/tiny-voca-ru/resolve/406538817cc365e55b6571c12b81ca74e4cb878c/onnx/omograph.onnx";
async function loadStress(get) {  // ударения: словарь, модель для незнакомых слов, модель для «замок»
  const at = f => new URL("./ru/" + f, import.meta.url).href;
  const { RuStress, readMarks, toAcute } = await import("./ru/stress.js");
  const [dictionary, vocab, accentFile, choiceFile] = await Promise.all([get(at("stress.txt.gz")).then(gunzip), get(at("omograph_vocab.txt.gz")).then(gunzip), get(at("accent.onnx")), get(HOMOGRAPHS).catch(() => null)]);
  const open = b => ort.InferenceSession.create(new Uint8Array(b), { executionProviders: ["wasm"] });
  const T = a => new ort.Tensor("int64", BigInt64Array.from(a, BigInt), [1, a.length]);
  const run = async (s, ids) => { const all = { input_ids: T(ids), attention_mask: T(ids.map(() => 1)), token_type_ids: T(ids.map(() => 0)) }; return (await s.run(Object.fromEntries(s.inputNames.map(n => [n, all[n]])))).logits; };
  const a = await open(accentFile), h = choiceFile && await open(choiceFile).catch(() => null);
  const stress = new RuStress({
    dictionary, vocab,
    accent: async ids => { const r = await run(a, ids); return { data: r.data, width: r.dims[2] }; },
    choose: h && (async ids => { const { data } = await run(h, ids); return data[1] - data[0]; }),
  });
  return async text => toAcute(await stress.accentuate(readMarks(text)));
}
async function loadSupertonic(progress, allowGpu) {
  const names = { duration: "tts-duration_predictor.onnx", text: "tts-text_encoder.onnx", vector: "tts-vector-w8.onnx", vocoder: "tts-vocoder-f16.onnx", indexer: "tts-indexer.bin", voices: "tts-voices.bin" };
  const gpu = allowGpu && await hasGpu(), TOTAL = gpu ? 200e6 : 172e6, seen = {};
  const get = url => download(url, got => { seen[url] = got; progress(Math.min(1, Object.values(seen).reduce((a, b) => a + b) / TOTAL)); });
  caches.open("tinyasr").then(c => { for (const old of ["tts-vector_estimator.onnx", "tts-vocoder.onnx"]) c.delete(model(old)); }).catch(() => {});  // прежняя, менее точная версия
  const files = Object.fromEntries(await Promise.all(Object.entries(names).map(async ([k, n]) => [k, await get(model(n))])));
  const accents = await loadStress(get).catch(e => { console.warn("ударения:", e); return null; });
  let tts, onGpu = false;
  if (gpu) try {
    const g = await import("./ort.webgpu.min.mjs"); setupOrt(g);
    g.env.wasm.wasmBinary = await get(new URL("./ort-wasm-simd-threaded.asyncify.wasm", import.meta.url).href);
    const check = await get(model("tts-check.bin"));
    postMessage({ gpuStart: true });  // страница следит: если видеокарта зависнет, она перезапустит воркер без неё
    tts = await Supertonic.create(g, { ...files }, { gpu: true, check }); onGpu = true;
  } catch (e) { console.warn("видеокарта не подошла, считает процессор:", e); }
  if (!tts) {
    tts = await Supertonic.create(ort, files, { fast: roomy });
    await tts.speak("Раз, два.", { steps: 1 });  // прогрев: первый запуск всегда медленнее
  }
  return {
    rate: tts.rate, gpu: onGpu,
    async *speak(text, o, plan) {
      if (o.lang === "ru" && accents) { text = await accents(text); postMessage({ accents: text }); }
      const parts = [];  // по предложениям: чем короче куски, тем раньше начинается звук
      for (const p of split(text, 180).flatMap(p => p.split(/(?<=[.!?…])\s+/))) {
        if (parts.length && parts.at(-1).length < 35) parts[parts.length - 1] += " " + p; else parts.push(p);
      }
      plan(parts.map(p => p.replaceAll("\u0301", "").length));
      const steps = onGpu || o.careful ? 8 : 5;
      for (const [i, part] of parts.entries()) {
        if (i) yield new Float32Array(tts.rate * 0.2);
        yield await tts.speak(part, { ...o, steps });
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
  if (m.type !== "warm") current = m.id;
  try {
    engine ??= (m.engine === "gapiring" ? loadGapiring : loadSupertonic)(p => postMessage({ progress: p }), m.gpu).catch(e => { engine = null; throw e; });
    const e = await engine;
    postMessage({ ready: true, gpu: !!e.gpu });
    if (m.type === "warm" || current !== m.id) return;
    postMessage({ id: m.id, started: true });
    for await (const pcm of e.speak(m.text, m.options, plan => postMessage({ id: m.id, plan }))) {
      await pause();
      if (current !== m.id) return;
      postMessage({ id: m.id, pcm, rate: e.rate });
    }
    postMessage({ id: m.id, done: true });
  } catch (e) { postMessage({ id: m.id, error: String(e.message || e) }); }
};
