// Подготовка узбекского текста для Gapiring: кириллица -> латиница, числа -> слова
const CYR = { а: "a", б: "b", в: "v", г: "g", д: "d", ё: "yo", ж: "j", з: "z", и: "i", й: "y", к: "k", л: "l", м: "m", н: "n", о: "o", п: "p", р: "r", с: "s", т: "t", у: "u", ф: "f", х: "x", ц: "ts", ч: "ch", ш: "sh", щ: "sh", ъ: "'", ы: "i", ь: "", э: "e", ю: "yu", я: "ya", ў: "o'", қ: "q", ғ: "g'", ҳ: "h" };
export function toLatin(text) {
  return text.replace(/[а-яёўқғҳ]/gi, (c, i) => {
    const l = c.toLowerCase(), prev = (text[i - 1] || "").toLowerCase();
    const r = l === "е" ? (!/[а-яёўқғҳ]/.test(prev) || /[аеёиоуэюяўъь]/.test(prev) ? "ye" : "e") : CYR[l];
    return c === l ? r : r.charAt(0).toUpperCase() + r.slice(1);
  });
}
const ONES = ["", "bir", "ikki", "uch", "to'rt", "besh", "olti", "yetti", "sakkiz", "to'qqiz"];
const TENS = ["", "o'n", "yigirma", "o'ttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "to'qson"];
const BIG = ["", "ming", "million", "milliard", "trillion"];
export function number(s) {
  s = s.replace(/^0+(?=\d)/, "");
  if (s === "0") return "nol";
  if (s.length > 15) return [...s].map(d => ONES[+d] || "nol").join(" ");
  const out = [];
  for (let g = Math.ceil(s.length / 3) - 1; g >= 0; g--) {
    const n = +s.slice(Math.max(0, s.length - 3 * g - 3), s.length - 3 * g);
    if (!n) continue;
    const h = Math.floor(n / 100);
    if (h) out.push(h > 1 ? ONES[h] : "", "yuz");
    out.push(TENS[Math.floor(n / 10) % 10], n === 1 && g === 1 ? "" : ONES[n % 10], BIG[g]);
  }
  return out.filter(Boolean).join(" ");
}
const ordinal = s => { const w = number(s); return w + (/[aeiou]$/.test(w) ? "nchi" : "inchi"); };
export function prepareUzbek(text) {
  return toLatin(text)
    .replace(/(\d)[ \u00a0\u202f](?=\d{3}(?!\d))/g, "$1")
    .replace(/\b(\d{1,2}):(\d{2})\b/g, (_, h, m) => number(h) + (m === "00" ? "" : " " + number(m)))
    .replace(/(\d+)\s*%/g, "$1 foiz")
    .replace(/(\d+)[.,](\d{1,3})(?!\d)/g, (_, a, b) => `${number(a)} butun ${["o'ndan", "yuzdan", "mingdan"][b.length - 1]} ${number(b)}`)
    .replace(/(\d+)-(?=\p{L})/gu, (_, n) => ordinal(n) + " ")
    .replace(/\d+/g, n => number(n));
}
