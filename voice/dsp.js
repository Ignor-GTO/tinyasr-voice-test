// Обработка звука без зависимостей: признаки для модели голоса и пересчёт частоты для RNNoise.

// Лог-мел признаки, как в Kaldi: окно 25 мс, шаг 10 мс, 80 полос, среднее вычтено
const N = 512, WIN = 400, HOP = 160, BINS = 80;
const hamming = Float64Array.from({ length: WIN }, (_, i) => 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (WIN - 1)));
const mel = f => 1127 * Math.log(1 + f / 700);
const MEL = (() => {
  const lo = mel(20), step = (mel(8000) - lo) / (BINS + 1), out = [];
  for (let b = 0; b < BINS; b++) {
    const l = lo + b * step, c = l + step, r = c + step, w = [];
    for (let k = 0; k < N / 2; k++) {
      const m = mel(k * 16000 / N);
      if (m > l && m < r) w.push([k, m <= c ? (m - l) / step : (r - m) / step]);
    }
    out.push(w);
  }
  return out;
})();
function fft(re, im) {
  for (let i = 1, j = 0; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= N; len <<= 1) {
    const half = len / 2, a = -2 * Math.PI / len;
    for (let k = 0; k < half; k++) {
      const c = Math.cos(a * k), s = Math.sin(a * k);
      for (let i = k; i < N; i += len) {
        const j = i + half, x = re[j] * c - im[j] * s, y = re[j] * s + im[j] * c;
        re[j] = re[i] - x; im[j] = im[i] - y; re[i] += x; im[i] += y;
      }
    }
  }
}
export function fbank(pcm) {
  const T = pcm.length < WIN ? 0 : 1 + Math.floor((pcm.length - WIN) / HOP), out = new Float32Array(T * BINS), mean = new Float64Array(BINS);
  const re = new Float64Array(N), im = new Float64Array(N);
  for (let t = 0; t < T; t++) {
    re.fill(0); im.fill(0);
    let dc = 0;
    for (let i = 0; i < WIN; i++) dc += pcm[t * HOP + i];
    dc /= WIN;
    for (let i = 0; i < WIN; i++) re[i] = pcm[t * HOP + i] - dc;
    for (let i = WIN - 1; i > 0; i--) re[i] -= 0.97 * re[i - 1];
    re[0] -= 0.97 * re[0];
    for (let i = 0; i < WIN; i++) re[i] *= hamming[i];
    fft(re, im);
    for (let b = 0; b < BINS; b++) {
      let e = 0;
      for (const [k, w] of MEL[b]) e += w * (re[k] * re[k] + im[k] * im[k]);
      e = Math.log(Math.max(e, 1.1920929e-7));
      out[t * BINS + b] = e; mean[b] += e / T;
    }
  }
  for (let i = 0; i < out.length; i++) out[i] -= mean[i % BINS];
  return { data: out, frames: T, bins: BINS };
}
export const cosine = (a, b) => { let s = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { s += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return s / Math.sqrt(x * y || 1); };

// RNNoise работает на 48 кГц кадрами по 480 отсчётов; здесь 16 кГц -> 48 -> шумодав -> 16
const TAPS = 95, MID = (TAPS - 1) / 2;
const LP = (() => {
  const h = Float64Array.from({ length: TAPS }, (_, i) => {
    const x = i - MID, w = 0.42 - 0.5 * Math.cos(2 * Math.PI * i / (TAPS - 1)) + 0.08 * Math.cos(4 * Math.PI * i / (TAPS - 1));
    return w * (x ? Math.sin(Math.PI * x * 0.31) / (Math.PI * x) : 0.31);
  });
  const s = h.reduce((a, b) => a + b);
  return h.map(v => v / s);
})();
export class Denoiser {
  constructor(state) { this.state = state; this.rest = new Float32Array(0); this.up = new Float32Array(TAPS - 1); this.down = new Float32Array(TAPS - 1); }
  // возвращает столько звука, сколько набралось целых кадров по 10 мс
  push(pcm) {
    const x = new Float32Array(this.rest.length + pcm.length); x.set(this.rest); x.set(pcm, this.rest.length);
    const n = Math.floor(x.length / 160), out = new Float32Array(n * 160);
    for (let f = 0; f < n; f++) {
      const a = new Float32Array(TAPS - 1 + 480); a.set(this.up);
      for (let i = 0; i < 160; i++) a[TAPS - 1 + i * 3] = x[f * 160 + i] * 3 * 32768;
      this.up = a.slice(480);
      const frame = new Float32Array(480);
      for (let i = 0; i < 480; i++) { let s = 0; for (let k = i % 3; k < TAPS; k += 3) s += LP[k] * a[i + TAPS - 1 - k]; frame[i] = s; }
      this.state.processFrame(frame);
      const b = new Float32Array(TAPS - 1 + 480); b.set(this.down); b.set(frame, TAPS - 1);
      this.down = b.slice(480);
      for (let i = 0; i < 160; i++) { let s = 0; for (let k = 0; k < TAPS; k++) s += LP[k] * b[i * 3 + TAPS - 1 - k]; out[f * 160 + i] = s / 32768; }
    }
    this.rest = x.slice(n * 160);
    return out;
  }
  destroy() { this.state.destroy(); }
}
