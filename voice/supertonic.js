// Синтез речи Supertonic 3 (русский, английский). Порядок шагов и подготовка текста взяты из
// веб-примера Supertonic (https://github.com/supertone-inc/supertonic, MIT, © 2025 Supertone Inc.).
const RATE = 44100, CHUNK = 512 * 6, DIM = 144, VOICES = 10;

function clean(text, lang) {
  const map = { "–": "-", "‑": "-", "—": "-", "_": " ", "“": '"', "”": '"', "«": '"', "»": '"', "‘": "'", "’": "'", "`": "'", "´": "'", "[": " ", "]": " ", "|": " ", "/": " ", "#": " ", "→": " ", "←": " " };
  text = text.normalize("NFKD").replace(/[\p{Extended_Pictographic}\u{1F1E6}-\u{1F1FF}\uFE0F]/gu, "")
    .replace(/[–‑—_“”«»‘’`´[\]|/#→←]/g, c => map[c]).replace(/[♥☆♡©\\]/g, "")
    .replace(/ ([,.!?;:])/g, "$1").replace(/\s+/g, " ").trim();
  if (!/[.!?;:,'")…]$/.test(text)) text += ".";
  return `<${lang}>${text}</${lang}>`;
}
export function split(text, max = 300) {  // куски по предложениям, не длиннее max
  const out = [];
  for (const par of text.split(/\n+/)) {
    let cur = "";
    for (let s of par.trim().split(/(?<=[.!?…])\s+/)) {
      while (s.length > max) {  // очень длинное предложение режем по запятой или пробелу
        let k = Math.max(s.lastIndexOf(", ", max) + 1, 0) || s.lastIndexOf(" ", max);
        if (k <= 0) k = max;
        if (cur) { out.push(cur); cur = ""; }
        out.push(s.slice(0, k).trim()); s = s.slice(k).trim();
      }
      if (cur && cur.length + s.length + 1 > max) { out.push(cur); cur = s; }
      else cur += (cur ? " " : "") + s;
    }
    if (cur) out.push(cur);
  }
  return out.filter(s => /[\p{L}\p{N}]/u.test(s));
}

export class Supertonic {
  // files: { duration, text, vector, vocoder, indexer, voices } — ArrayBuffer каждого файла
  // gpu: два тяжёлых этапа считает видеокарта; check — эталонный ответ, с которым она сверяется перед работой.
  // fast: распаковать веса заранее (на четверть быстрее, но нужно на 200 МБ больше памяти)
  static async create(ort, files, { gpu = false, fast = false, check } = {}) {
    const t = new Supertonic(), extra = gpu || fast ? { session: { disable_quant_qdq: "1" } } : {};
    const open = (b, k) => ort.InferenceSession.create(new Uint8Array(b), { executionProviders: [gpu && (k === "vector" || k === "vocoder") ? "webgpu" : "wasm"], extra });
    t.ort = ort; t.indexer = new Int32Array(files.indexer); t.voices = files.voices;
    for (const k of ["duration", "text", "vector", "vocoder"]) { t[k] = await open(files[k], k); if (!gpu) files[k] = null; }
    if (gpu) { await t.#verify(new Float32Array(check)); for (const k in files) files[k] = null; }
    return t;
  }
  // некоторые драйверы видеокарт считают с ошибками, и вместо речи выходит шум: сверяем ответ с эталоном
  async #verify(want) {
    const L = 6, T = 8, t = (d, s) => new this.ort.Tensor("float32", d, s), wave = n => Float32Array.from({ length: n }, (_, i) => Math.sin(i * 1.7) * 0.8), ones = n => new Float32Array(n).fill(1);
    const a = await this.vector.run({ noisy_latent: t(wave(DIM * L), [1, DIM, L]), text_emb: t(wave(256 * T), [1, 256, T]), style_ttl: t(wave(12800), [1, 50, 256]), latent_mask: t(ones(L), [1, 1, L]), text_mask: t(ones(T), [1, 1, T]), current_step: t(ones(1), [1]), total_step: t(ones(1).fill(8), [1]) });
    const b = await this.vocoder.run({ latent: t(wave(DIM * L), [1, DIM, L]) });
    let at = 0;
    for (const got of [a.denoised_latent.data, b.wav_tts.data]) {
      let err = 0, all = 0;
      for (const v of got) { err += (v - want[at]) ** 2; all += want[at++] ** 2; }
      if (!(err / all < 1e-3)) throw new Error("видеокарта считает неточно");
    }
    const from = performance.now();
    await this.speak("Добрый день, как ваши дела сегодня?", { steps: 4 });
    await this.speak("Добрый день, как ваши дела сегодня?", { steps: 4 });
    if (performance.now() - from > 6000) throw new Error("видеокарта слишком медленная");
  }
  async release() { for (const k of ["duration", "text", "vector", "vocoder"]) await this[k]?.release().catch(() => {}); }
  get rate() { return RATE; }
  #style(v) {  // voice.bin: 6 размеров int64, затем стили [10,50,256] и [10,8,16]
    const f = (off, dims) => { const n = dims[1] * dims[2]; return new this.ort.Tensor("float32", new Float32Array(this.voices, 48 + (off + v * n) * 4, n), dims); };
    return { ttl: f(0, [1, 50, 256]), dp: f(VOICES * 50 * 256, [1, 8, 16]) };
  }
  // один кусок текста -> Float32Array 44,1 кГц
  async speak(text, { lang = "ru", voice = 0, speed = 1.05, steps = 8 } = {}) {
    const T = (type, data, dims) => new this.ort.Tensor(type, data, dims), F = (n, v) => new Float32Array(n).fill(v);
    const ids = BigInt64Array.from(Array.from({ length: (text = clean(text, lang)).length }, (_, i) => BigInt(this.indexer[text.charCodeAt(i)] ?? -1)));
    const text_ids = T("int64", ids, [1, ids.length]), text_mask = T("float32", F(ids.length, 1), [1, 1, ids.length]), style = this.#style(voice);
    const { duration } = await this.duration.run({ text_ids, style_dp: style.dp, text_mask });
    const samples = Math.floor(duration.data[0] / speed * RATE), len = Math.max(1, Math.ceil(samples / CHUNK));
    const { text_emb } = await this.text.run({ text_ids, style_ttl: style.ttl, text_mask });
    let x = Float32Array.from({ length: DIM * len }, () => Math.sqrt(-2 * Math.log(Math.max(1e-4, Math.random()))) * Math.cos(2 * Math.PI * Math.random()));
    const latent_mask = T("float32", F(len, 1), [1, 1, len]), total_step = T("float32", F(1, steps), [1]);
    for (let s = 0; s < steps; s++) {
      const r = await this.vector.run({ noisy_latent: T("float32", x, [1, DIM, len]), text_emb, style_ttl: style.ttl, latent_mask, text_mask, current_step: T("float32", F(1, s), [1]), total_step });
      x = r.denoised_latent.data;
    }
    const { wav_tts } = await this.vocoder.run({ latent: T("float32", x, [1, DIM, len]) });
    return wav_tts.data.slice(0, samples);
  }
}
