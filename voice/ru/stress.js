// Ударения в русском тексте: словарь, модель для незнакомых слов и модель для слов вроде «замок», где решает смысл.
// Перенесено на JavaScript из tiny-voca-ru 0.2.3 (Apache-2.0, см. NOTICE-tiny-voca-ru), данные и модели из RUAccent (MIT).
const CLITICS = new Set(["а", "б", "без", "безо", "бы", "в", "во", "для", "до", "ж", "же", "за", "и", "из", "изо", "к", "ко", "ли", "ль", "на", "над", "не", "ни", "но", "о", "об", "обо", "от", "ото", "по", "под", "подо", "пред", "предо", "при", "про", "с", "со", "у"]);
const ENCLITICS = new Set(["ка", "либо", "нибудь", "таки", "то"]), PROCLITICS = new Set(["кое", "кой"]), NE_STRESSED = new Set(["был", "были", "было"]);
// частое чтение, если в словаре первым стоит редкое
const PREFERRED = new Map(Object.entries({"после": "п+осле", "года": "г+ода", "году": "год+у", "дома": "д+ома", "времени": "вр+емени", "воды": "вод+ы", "гости": "г+ости", "самого": "с+амого", "самом": "с+амом", "самой": "с+амой", "потом": "пот+ом", "пора": "пор+а", "саду": "сад+у", "берегу": "берег+у", "вечера": "в+ечера", "моем": "моём", "нем": "нём", "семью": "с+емью", "лесу": "лес+у", "семьи": "семь+и", "объем": "объём", "подъем": "подъём", "пятой": "п+ятой", "полу": "пол+у", "еды": "ед+ы", "века": "в+ека", "такая": "так+ая", "тому": "том+у", "должно": "должн+о", "мало": "м+ало", "начал": "н+ачал", "передал": "п+ередал", "светло": "светл+о", "широко": "широк+о", "части": "ч+асти", "соли": "с+оли", "боли": "б+оли", "кости": "к+ости", "женя": "ж+еня", "андреевич": "андр+еевич", "алексеевна": "алекс+еевна", "константинович": "констант+инович", "романович": "ром+анович", "иванович": "ив+анович", "павлович": "п+авлович", "игоревич": "+игоревич", "дмитриевич": "дм+итриевич", "глебович": "гл+ебович"}));
const PATRONYMICS = new Set(["алексеевна", "андреевич", "глебович", "дмитриевич", "иванович", "игоревич", "константинович", "павлович", "романович"]);
const ACCENT_IDS = new Map(["[pad]", "[unk]", "[bos]", "[eos]", "'", "-", ".", "?", "`", "c", "e", "́", "а", "б", "в", "г", "д", "е", "ж", "з", "и", "й", "к", "л", "м", "н", "о", "п", "р", "с", "т", "у", "ф", "х", "ц", "ч", "ш", "щ", "ъ", "ы", "ь", "э", "ю", "я", "ё"].map((c, i) => [c, i]));

const VOWELS = "аеёиоуыэюя", WORD = /[а-яё+]+(?:-[а-яё+]+)*/giu, ACCENT_MAX = 58;
const fold = w => w.toLowerCase().replaceAll("+", "").replaceAll("ё", "е");
const vowels = w => [...w.toLowerCase()].filter(c => VOWELS.includes(c)).length;
function implied(w) {  // ударение и так понятно: есть ё или гласная одна
  if (w.includes("ё")) return w;
  const at = [...w].flatMap((c, i) => VOWELS.includes(c) ? [i] : []);
  return at.length === 1 ? w.slice(0, at[0]) + "+" + w.slice(at[0]) : null;
}
function apply(word, reading) {  // переносит «+» и ё на слово, сохраняя заглавные буквы
  let i = 0;
  return [...reading].map(c => { if (c === "+") return c; const o = word[i++]; return o !== o.toLowerCase() ? c.toUpperCase() : c; }).join("");
}
function partsOf(word) {  // части через дефис; пустая строка вместо безударных
  const p = word.toLowerCase().split("-");
  return p.map((x, i) => CLITICS.has(x) || (i && ENCLITICS.has(x)) || (i < p.length - 1 && PROCLITICS.has(x)) ? "" : x);
}
function finish(word) {
  const low = partsOf(word.replaceAll("+", ""));
  return word.split("-").map((p, i) => low[i] ? p.replaceAll("+ё", "ё").replaceAll("+Ё", "Ё") : p.replaceAll("+", "")).join("-");
}

// ----- токены для модели, которая выбирает чтение по смыслу (BERT WordPiece) -----
const PUNCT = /[!-/:-@[-`{-~\p{P}]/u;
export class WordPiece {
  constructor(text) { this.ids = new Map(text.replace(/\n$/, "").split("\n").map((t, i) => [t, i])); }
  encode(text) {
    const out = [];
    for (const piece of text.replace(/[\u0000\ufffd]|(?![\t\n\r])\p{C}/gu, "").split(/[\s\p{Zs}]+/u)) {
      let buf = "";
      const flush = () => { if (buf) out.push(...this.#word(buf)); buf = ""; };
      for (const c of piece) if (PUNCT.test(c)) { flush(); out.push(...this.#word(c)); } else buf += c;
      flush();
    }
    return out;
  }
  #word(w) {
    if (w.length > 100) return [1];
    const ids = [];
    for (let a = 0; a < w.length;) {
      let b = w.length, id;
      for (; b > a; b--) if ((id = this.ids.get((a ? "##" : "") + w.slice(a, b))) !== undefined) break;
      if (b === a) return [1];
      ids.push(id); a = b;
    }
    return ids;
  }
}
const BREAK = /(?<=[.!?…])(?:["')\]»“])?\s+|\n+/g;
function homographInputs(wp, text, start, end, candidates) {
  let from = 0, to = text.length;
  for (const m of text.matchAll(BREAK)) {
    if (m.index + m[0].length <= start) from = m.index + m[0].length;
    else if (m.index >= end) { to = m.index; break; }
  }
  const enc = s => wp.encode(s.replaceAll("+", "").toLowerCase());
  const left = enc(text.slice(from, start)).slice(-200), word = enc(text.slice(start, end)), right = enc(text.slice(end, to)).slice(0, 200);
  return candidates.map(c => [2, ...left, 30522, ...word, 30523, ...right, 3, ...wp.encode(c.toLowerCase()), 3]);
}

export class RuStress {
  #lexicon = new Map(); #learned = new Map();
  // dictionary: слово в строке, чтения через пробел. accent(ids) -> { data, width }: логиты для каждой буквы.
  // choose(ids) -> число: насколько чтение подходит по смыслу. vocab: словарь WordPiece. accent и choose можно не давать.
  constructor({ dictionary, vocab, accent, choose }) {
    this.accent = accent; this.choose = choose; this.wp = vocab && new WordPiece(vocab);
    for (const line of dictionary.split("\n")) {
      if (!line) continue;
      let r = line.split(" ");
      const key = fold(r[0]), best = PREFERRED.get(key);
      if (best && r.includes(best)) r = [best, ...r.filter(x => x !== best)];
      else if (best && PATRONYMICS.has(key)) r = [best];
      this.#lexicon.set(key, r);
    }
  }
  #readings(w) {
    if (CLITICS.has(w)) return [];
    let found = this.#lexicon.get(fold(w)) ?? [];
    if (w.includes("ё")) found = found.filter(r => r.replaceAll("+", "") === w);
    if (found.length) return found;
    const s = implied(w);
    return s ? [s] : [];
  }
  #variants(w) {  // разные ударения при одинаковом написании
    const c = this.#readings(w).filter(r => r.includes("+") && r.replaceAll("+", "") === w);
    return c.length > 1 ? c : [];
  }
  homographs(text) {
    const out = [];
    for (const m of text.matchAll(WORD)) {
      const word = m[0];
      if (word.includes("+")) continue;
      if (word.includes("-") && this.#lexicon.has(fold(word))) {
        const c = this.#variants(word.toLowerCase());
        if (c.length) out.push([m.index, m.index + word.length, c]);
        continue;
      }
      let at = m.index;
      const low = partsOf(word);
      word.split("-").forEach((p, i) => { const c = low[i] ? this.#variants(low[i]) : []; if (c.length) out.push([at, at + p.length, c]); at += p.length + 1; });
    }
    return out;
  }
  async #predict(w) {
    if (this.#learned.has(w)) return this.#learned.get(w);
    if (!this.accent || w.length > ACCENT_MAX || !vowels(w)) return null;
    const { data, width } = await this.accent([2, ...[...w].map(c => ACCENT_IDS.get(c) ?? 1), 3]);
    let best = -1, top = -1;
    [...w].forEach((c, i) => {
      if (!VOWELS.includes(c)) return;
      const row = data.subarray((i + 1) * width, (i + 2) * width);
      let sum = 0; for (const x of row) sum += Math.exp(x - row[1]);
      if (1 / sum > top) { best = i; top = 1 / sum; }
    });
    const s = best < 0 ? null : w.slice(0, best) + "+" + w.slice(best);
    this.#learned.set(w, s);
    return s;
  }
  // текст -> текст с «+» перед ударной гласной. Слова, где «+» уже есть, не трогает
  async accentuate(text) {
    const chosen = new Map();
    if (this.choose && this.wp) for (const [a, b, cand] of this.homographs(text)) {
      let best = 0, top = -Infinity;
      for (const [i, ids] of homographInputs(this.wp, text, a, b, cand).entries()) { const s = await this.choose(ids); if (s > top) { top = s; best = i; } }
      chosen.set(a, cand[best]);
    }
    const found = [...text.matchAll(WORD)], words = [];
    for (const m of found) {
      const word = m[0];
      if (word.includes("+")) { words.push(finish(word)); continue; }
      const full = word.includes("-") && this.#lexicon.get(fold(word));
      if (full) { words.push(finish(apply(word, chosen.get(m.index) ?? full[0]))); continue; }
      const low = partsOf(word), out = [];
      let at = m.index;
      for (const [i, p] of word.split("-").entries()) {
        const s = low[i] && (chosen.get(at) ?? this.#readings(low[i])[0] ?? await this.#predict(low[i]));
        out.push(s && fold(s) === fold(p) ? apply(p, s) : p);
        at += p.length + 1;
      }
      words.push(finish(out.join("-")));
    }
    for (let i = 1; i < words.length; i++) {  // не́ был, не́ было
      const a = found[i - 1], b = found[i], gap = text.slice(a.index + a[0].length, b.index);
      if (fold(words[i - 1]) === "не" && NE_STRESSED.has(fold(words[i])) && /^\s+$/.test(gap) && !(a[0] + b[0]).includes("+")) {
        words[i - 1] = apply(a[0], "н+е"); words[i] = words[i].replaceAll("+", "");
      }
    }
    let out = "", at = 0;
    found.forEach((m, i) => { out += text.slice(at, m.index) + words[i]; at = m.index + m[0].length; });
    return out + text.slice(at);
  }
}
// «зам+ок» или «замо́к» из текста пользователя -> «зам+ок»
export const readMarks = t => t.replace(/([аеёиоуыэюя])\u0301/gi, "+$1");
// «+» -> знак ударения, который понимает Supertonic. В односложных словах он не нужен
export const toAcute = t => t.replace(WORD, w => w.split("-").map(p => vowels(p) > 1 || /\+/.test(p) && vowels(p) === 1 && /^н\+е$/i.test(p) ? p.replace(/\+([аеиоуыэюя])/gi, "$1\u0301").replaceAll("+", "") : p.replaceAll("+", "")).join("-"));
