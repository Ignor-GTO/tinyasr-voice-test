// Скачивание с прогрессом и кэшем браузера. Возвращает ArrayBuffer.
export async function download(url, onProgress = () => {}) {
  const cache = await (async () => caches.open("tinyasr"))().catch(() => null);
  const hit = await cache?.match(url).catch(() => null);
  if (hit) return hit.arrayBuffer();
  const r = await fetch(url);
  if (!r.ok) throw new Error(`не скачался ${url.split("/").pop()} (${r.status})`);
  const total = +r.headers.get("content-length"), parts = [];
  let got = 0;
  for (const rd = r.body.getReader();;) {
    const { done, value } = await rd.read();
    if (done) break;
    parts.push(value); got += value.length;
    onProgress(got, total);
  }
  const blob = new Blob(parts);
  await cache?.put(url, new Response(blob)).catch(() => {});
  return blob.arrayBuffer();
}
export function setupOrt(ort) {
  ort.env.wasm.wasmPaths = new URL("./", import.meta.url).href;
  // потоки доступны, только если страница изолирована (это делает sw.js)
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
}
export const model = name => new URL("./models/" + name, import.meta.url).href;
