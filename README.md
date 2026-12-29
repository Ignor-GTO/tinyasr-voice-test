# tinyasr-voice-test

Тестовый проект: распознавание и озвучка речи прямо в браузере, без сервера и видеокарты. Звук и текст никуда не отправляются, из сети скачиваются только модели.

## Запуск

```bash
python3 -m http.server 8000
```

Откройте http://localhost:8000. Микрофон работает только на localhost или по https. Открытый как файл `index.html` умеет только распознавание.

## Распознавание

- [TinyASR](https://github.com/dkaraush/tinyasr), 10 вариантов языка (`LANGS` в `index.html`), с микрофона и из файла. Около 35 МБ на модель.
- **Только мой голос.** Записывается образец на 10 секунд, затем каждая фраза сверяется с ним, чужие в текст не попадают. Модель 3D-Speaker CAM++, 28 МБ. Отпечаток хранится в `localStorage`.
  - Если пропадают свои фразы, уменьшите `VOICE_THRESHOLD`; если проходят чужие, увеличьте.
  - Когда двое говорят одновременно, голоса не разделяются.
- **Шумодав.** RNNoise. По умолчанию выключен: в замерах с искусственным шумом распознавание с ним было немного хуже, чем без него.

## Озвучка

- Русский и английский: Supertonic 3 (int8, сборка sherpa-onnx), 10 голосов, 145 МБ.
- Узбекский: [Gapiring Edge v2](https://huggingface.co/islomov/gapi-uz-gapiring-v2), 2 голоса и интонации, 117 МБ, скачивается с Hugging Face. Кириллица переводится в латиницу, числа в слова (`voice/uz.js`).
- Результат можно скачать в WAV.

`sw.js` включает потоки WebAssembly, без них озвучка заметно медленнее.

## Статус

Проверено в Chrome на синтезированной речи; узбекская озвучка запускается, качество на слух не оценивалось. Не проверено: живые голоса на русском, Safari, Firefox, телефон.

## Лицензии

Код страницы: GPL-3.0-or-later (`LICENSE`), обвязка WebAssembly, захват микрофона и `sw.js` взяты из демо TinyASR.

| Что | Где | Лицензия |
|---|---|---|
| Модель Supertonic 3, © Supertone Inc. | `voice/models/tts-*` | BigScience Open RAIL-M, есть ограничения на использование |
| Код Supertonic | `voice/supertonic.js` | MIT |
| 3D-Speaker CAM++ | `voice/models/speaker.onnx` | Apache-2.0 |
| RNNoise, rnnoise-wasm | `voice/rnnoise.js` | BSD-3-Clause, Apache-2.0 |
| ONNX Runtime Web | `voice/ort*` | MIT |
| Gapiring by Gapi | `voice/gapiring/` | код MIT, модель и голоса CC BY 4.0 |

Тексты лицензий: папка `licenses/`, для Gapiring `voice/gapiring/LICENSE`.
