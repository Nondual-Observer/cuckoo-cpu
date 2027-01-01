> **Единый движок:** **[Cuckoo Engine v3.0.0 (libsph)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** запускает все ранее выпущенные контейнеры `.sph` (LLM и ASR поколений v1/v2/v3/v4) без переконвертации на Linux CUDA 12.4, macOS Apple Metal, Linux CPU и Windows x64. Подробнее в [инструкции по переходу](https://github.com/Nondual-Observer/cuckoo-runtime/blob/main/docs/MIGRATION_V1_V2_TO_V3.md).

# Cuckoo 4-8-4 (4.7 bpw) на базе Qwen3.5-4B (2,55 ГБ для CUDA, Metal и CPU)

[![Релиз](https://img.shields.io/badge/Model-v2.1.0-brightgreen.svg)](https://github.com/Nondual-Observer/cuckoo-cpu) [![Cuckoo Runtime](https://img.shields.io/badge/Runtime-v3.0.0-blue.svg)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Релизная статья (RU)](article/ARTICLE_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Движок Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** · **[Коллекция Cuckoo](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовая модель:** [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0)  
> **Рантайм (CUDA, Metal, CPU):** [Nondual-Observer/cuckoo-runtime](https://github.com/Nondual-Observer/cuckoo-runtime) · **Веса:** `qwen35-4b-cuckoo-v2-s63.sph` + `tokenizer.json`  
> **Теория (ТНР / DOT):** [Часть I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Часть II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Лицензия:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007, № 2026138397.

Единый сферический контейнер `qwen35-4b-cuckoo-v2-s63.sph` объёмом 2,55 ГБ (схема Cuckoo 4-8-4, честная битность 4,71 bpw) собран для гибридной рассуждающей модели Qwen3.5-4B без внешних калибровочных датасетов и без дообучения. Файл включает 4-битные сферические базовые веса, защищённые 8-битные критические проекции, 4-битные эмбеддинги и голову, рекуррентные вентили FP32, встроенный 15-тензорный модуль чернового предсказания (MTP) и поддержку 4-битного сферического KV-кэша до 262 144 токенов под управлением [Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) (замороженный срез `6ccfdc6`, C11 ABI v1.7, 213 символов) на NVIDIA CUDA, Apple Silicon Metal и процессорах x86_64/ARM64. Подробное описание устройства, протоколы замеров и ограничения вынесены в [релизную статью](article/ARTICLE_RU.md).

![Спецификации модели Qwen3.5-4B Cuckoo](cards/01_specs_ru.png)

*Размер весов сокращён в 3,7 раза с 9,32 ГБ (16-bit BF16) до одного файла 2,55 ГБ со встроенным черновым модулем MTP, 4-битным сферическим кэшем контекста и защитой от зацикливания.*

## Главные результаты

### Распределение логитов, память и скорость

На контрольном наборе из 56 текстов (15 815 токенов) расхождение с 16-bit BF16 составляет 0,0274 по KLD при 95,7% совпадения первого токена и отношении перплексии 0,9993 (`benchmarks/c4_beacon56_v2_s63_verified.json`). На проверках в Cuckoo Runtime v0.2.3 (`6ccfdc6`) на Tesla T4 все режимы (M=1 auto1sl, K=1, K=2, K=3 и длинный префилл 4 195 токенов DeltaNet WY) совпадают со строгим FP32 внутри `.sph` по всем 128/128 токенам (`benchmarks/t4_v023_roofline_report.json`).

![Рабочая память на CPU без видеокарты](cards/02_memory_cpu_ru.png)

На 8-ядерном процессоре ARM64 без видеокарты (0% GPU) на одном стенде пик памяти процесса составляет 2,92 ГБ против 12,05 ГБ у 16-bit PyTorch (в 4,1 раза меньше) и 6,09 ГБ у 4-bit GGUF (`benchmarks/arm64_cpu_v2_s63_verified.json`). На окне 262 144 токенов на Apple Metal 4-битный сферический KV-кэш сжимает буфер с 8,59 до 3,09 ГБ (экономия 5,50 ГБ) при минимальном пороге видеопамяти 6,05 ГБ и прохождении 12 из 12 агентных сценариев Pi (`benchmarks/live_4b_metal_pi12_report.json`).

![Скорость декода на GPU и CPU](cards/03_speed_gpu_ru.png)

В Cuckoo Runtime v0.2.3 на NVIDIA Tesla T4 (CUDA 13.0, без cuBLAS на горячем пути, 0 Б спиллов) базовый шаг генерации достигает 58,29 ток/с (эффективная пропускная способность 148,6 ГБ/с), опережая `llama.cpp Q4_K_M` (55,50 ток/с, 2,73 ГБ) без спекуляции; встроенный MTP ускоряет декод до 83,94 ток/с (K=1, tau=1,88) и 91,56 ток/с (K=2, tau=2,76, 233,5 ГБ/с), чтение 475 токенов идёт на 1 296,7 ток/с, а префилл 4 195 токенов WY достигает 1 053,9 ток/с (ускорение в 2,50 раза). На Apple M1 Max Metal генерация достигает 59,4 ток/с на прозе (K=1) и 64,0 ток/с на коде (K=2, 163,2 ГБ/с, паритет с `llama.cpp Q4_K_M` 65,4 +/- 5,2 ток/с) при префилле 430,8 ток/с на 512 токенах и 181,1 ток/с на 16K (в 3,30 раза быстрее строгого пути). На ARM64 CPU 8T (NEON, 0% GPU) декод ускоряется до 24,08 ток/с (K=0) и 29,10 ток/с (K=2, 74,2 ГБ/с, в 2,78 раза быстрее строгого пути) при префилле 150,8 ток/с (`benchmarks/t4_v023_roofline_report.json`, `benchmarks/mac_v023_metal_cpu_report.json`).

### Бенчмарки рассуждений на 32K и 80K и длинный контекст 260K

При искусственном потолке 32 768 токенов компактная рассуждающая модель часто не успевает завершить длинную цепочку без повторов. На паспортном лимите 80K доля незакрытых рассуждений падает почти до нуля, однако открытый ориентир 16-bit BF16 прогнан только на потолке 32K (на равном потолке 32K Cuckoo рассуждает длиннее и чаще упирается в предел длины).

![MATH-500 L4-L5 на 32K и 80K](cards/04_b01_math500_ru.png)

На сложных уровнях 4 – 5 набора MATH-500 переход на потолок 80K снижает обрывы с 10,3% (26 здоровых обрывов и 1 петля) до 0,4% (1 здоровый обрыв и 0 петель) и поднимает точность до 88,9% против 87,2% у 16-bit на 32K; на полной выборке из 500 задач точность растёт с 86,4% до 91,0%.

![GPQA Diamond на 32K и 80K](cards/04_b02_gpqa_diamond_ru.png)

На научных PhD-вопросах GPQA Diamond при потолке 80K модель закрывает 100% рассуждений без петель и поднимает точность с 58,6% до 72,7% против 73,9% у 16-bit на 32K.

![AllenAI IFBench на 32K](cards/04_b03_ifbench_ru.png)

На 300 задачах строгого следования инструкциям AllenAI IFBench сборка Cuckoo показывает 197/300 (65,7% строгая оценка, 68,3% мягкая), опережая 16-bit BF16 (169/300, 56,3%) на +9,3 п.п. и снижая долю обрывов с 14,3% до 0,3% (1 здоровый обрыв, 0 незакрытых петель).

![AIME 2025 на 32K и 80K](cards/04_b04_aime2025_ru.png)

На олимпиаде AIME 2025 потолок 80K сокращает здоровые обрывы с 46,7% до 10,0% при нуле петель и повышает точность с 50,0% до 70,0% против 62,5% у 16-bit на 32K.

![AIME 2026 на 32K и 80K](cards/04_b05_aime2026_ru.png)

На AIME 2026 при лимите 80K незавершённой остаётся только одна задача (3,3%) без единой петли, а точность вырастает с 43,3% до 80,0% против 61,7% у 16-bit на 32K.

| Бенчмарк | Задач | 16-bit, 32K | Cuckoo, 32K | **Cuckoo, 80K** |
| :--- | :---: | :---: | :---: | :---: |
| AllenAI IFBench | 300 | 56,3 | **65,7** | н/д |
| GSM8K | 200 из 1 319 | н/д | **95,5** | н/д |
| ARC-Challenge | 200 из 1 172 | н/д | **95,5** | н/д |
| MMLU-Pro | 140 из 12 032 | н/д | **72,9** | н/д |
| HumanEval | 164 | н/д | **87,8** | н/д |
| CodeCheck | 48 | н/д | **75,0** | н/д |
| MATH-500 | 500 | н/д | 86,4 | **91,0** |
| MATH-500 L4-L5 | 262 | 87,2 | 81,7 | **88,9** |
| GPQA Diamond | 198 | **73,9** | 58,6 | 72,7 |
| AIME 2025 | 30 | 62,5 | 50,0 | **70,0** |
| AIME 2026 | 30 | 61,7 | 43,3 | **80,0** |

*Значения точности в процентах. На 6 проверках NIAH 32K, 131K и 260K на NVIDIA Tesla T4 пройдено 6 из 6 тестов в жадном и паспортном режимах (5 из 6 трасс выводят оба ключа и сумму до упора в лимит генерации с `closed: false`); при входе 259 927 токенов видеопамять составляет 11,36 ГБ при скорости генерации 5,8 – 5,9 ток/с (`benchmarks/v2_4b_32k_80k_audit.json`).*

## Контейнер весов и бинарные пакеты рантайма (v3.0.0)

| Файл / Архив | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-4b-cuckoo-v2-s63.sph` | Единый контейнер Cuckoo 4-8-4 (4,71 bpw) + встроенный 15-тензорный MTP (CUDA, Metal, CPU) | 2,55 ГБ (2 547 443 328 Б) | `dc8230951837c5981d770c26979b28e0eac405d3d0ef04d7e0365d38b7d4d76e` |
| `tokenizer.json` | Стандартный BPE словарь Qwen3.5-4B | 12,81 МБ (12 807 982 Б) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| [cuckoo-engine-bin-linux-x86_64-cuda.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CUDA 12.4 static (sm_75 – sm_90, glibc 2.35) | 35,74 МБ (35 743 054 Б) | `42d12995ab98c6ebf3b78e02f247dda2386c6881ca440717ee227ea8eb740c47` |
| [cuckoo-engine-bin-macos-arm64-metal.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-macos-arm64-metal.tar.gz) | Cuckoo Engine v3.0.0 macOS arm64 Apple Metal (M1 – M4) + NEON CPU | 2,02 МБ (2 024 167 Б) | `ecfb2774e95eaca3aab43766aff48bb1925e96308e28fee505344bae8c9cefeb` |
| [cuckoo-engine-bin-linux-x86_64-cpu.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CPU (glibc 2.35, AVX-512 / AVX2 / scalar) | 1,84 МБ (1 838 786 Б) | `7480b5479ee7aa64618ec50bc67885cad35d9745a4064e638d5003dc6c4830ec` |
| [cuckoo-engine-bin-windows-x86_64.zip](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-windows-x86_64.zip) | Cuckoo Engine v3.0.0 Windows x64 MSVC 2022 CPU (AVX-512 / AVX2 / scalar) | 2,75 МБ (2 745 953 Б) | `239cc886d2ca1c31e8c40a4ab68e831ecfa5192d7b8fb2cdf597d470533828c9` |

## Быстрый старт (CLI, Python и OpenAI HTTP-сервер)

```bash
# 1. Загрузка весов (2,55 ГБ), словаря и рантайма Cuckoo Engine v3.0.0
huggingface-cli download Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU \
  qwen35-4b-cuckoo-v2-s63.sph tokenizer.json --local-dir ./weights

| [cuckoo-engine-bin-linux-x86_64-cuda.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CUDA 12.4 static (sm_75 – sm_90, glibc 2.35) | 35,74 МБ (35 743 054 Б) | `42d12995ab98c6ebf3b78e02f247dda2386c6881ca440717ee227ea8eb740c47` |
| [cuckoo-engine-bin-macos-arm64-metal.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-macos-arm64-metal.tar.gz) | Cuckoo Engine v3.0.0 macOS arm64 Apple Metal (M1 – M4) + NEON CPU | 2,02 МБ (2 024 167 Б) | `ecfb2774e95eaca3aab43766aff48bb1925e96308e28fee505344bae8c9cefeb` |
| [cuckoo-engine-bin-linux-x86_64-cpu.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CPU (glibc 2.35, AVX-512 / AVX2 / scalar) | 1,84 МБ (1 838 786 Б) | `7480b5479ee7aa64618ec50bc67885cad35d9745a4064e638d5003dc6c4830ec` |
| [cuckoo-engine-bin-windows-x86_64.zip](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-windows-x86_64.zip) | Cuckoo Engine v3.0.0 Windows x64 MSVC 2022 CPU (AVX-512 / AVX2 / scalar) | 2,75 МБ (2 745 953 Б) | `239cc886d2ca1c31e8c40a4ab68e831ecfa5192d7b8fb2cdf597d470533828c9` |
mkdir -p ./cuckoo_sdk && tar -xzf cuckoo-engine-bin-macos-arm64-metal.tar.gz --strip-components=1 -C ./cuckoo_sdk

# 2. Прямой запуск рассуждений из командной строки (turbo и MTP включены по умолчанию)
./cuckoo_sdk/bin/cuckoo_llm \
  --model ./weights/qwen35-4b-cuckoo-v2-s63.sph \
  --tokenizer ./weights/tokenizer.json \
  --backend auto --mode thinking \
  --prompt "Find all positive integers n such that n^2 + 19n + 92 is a square."

# 3. OpenAI-совместимый HTTP-сервер до 262 144 токенов с 4-битным сферическим KV-кэшем
python3 ./cuckoo_sdk/python/serve_cuckoo.py \
  --model ./weights/qwen35-4b-cuckoo-v2-s63.sph \
  --tokenizer ./weights/tokenizer.json \
  --lib ./cuckoo_sdk/lib/libsph_shared.so \
  --kv-codec turbo --max-seq 262144 --port 8080
```

## Содержимое репозитория и связь с Cuckoo Runtime

Основной бинарный движок для запуска контейнера `qwen35-4b-cuckoo-v2-s63.sph` (Cuckoo 4-8-4, 4,71 bpw, `SPH4F64`) на NVIDIA CUDA 13.0, Apple Metal и CPU поставляется в [Nondual-Observer/cuckoo-runtime](https://github.com/Nondual-Observer/cuckoo-runtime) (v0.2.3, замороженный срез `6ccfdc6`). Этот репозиторий служит исходным и оценочным спутником модели Qwen3.5-4B:

- `python/` и `scripts/`: лёгкий Python SDK `cuckoo_engine.py`, OpenAI-совместимый HTTP-сервер `serve_cuckoo.py` и пусковой скрипт `serve_cuckoo.sh`, синхронизированные с Cuckoo Runtime v0.2.3.
- `include/sph/` и `include/cuckoo_api.h`: замороженные заголовочные файлы C11 ABI v1.7 (213 символов) и встраиваемый заголовок.
- `src/`, `tests/`, `CMakeLists.txt`, `Makefile`, `examples/`: автономный исходный код CPU-инференса (`SPH4CPU`) для самостоятельной сборки на Linux, macOS и Windows C11/Win32, а также скрипт проверки `eval.py`.
- `apple_metal/`: архивный SwiftPM-пакет Apple Metal GPU (текущие 2,55 ГБ веса исполняются через Cuckoo Runtime v0.2.3).
- `article/`, `benchmarks/`, `cards/`: релизные статьи, сырые JSON-отчёты верификации и 16 карточек графиков.
- `verification/verify_repo_integrity.py` и `SHA256SUMS.txt`: автономная проверка контрольных сумм, ссылок и лицензионных ограничений.

## Ограничения

- **Текстовый режим:** визуальный энкодер исходной модели удалён при сжатии для экономии памяти.
- **Собственный формат контейнера:** файлы `.sph` запускаются через `cuckoo-runtime` (`cuckoo_llm`, Python SDK или OpenAI HTTP-сервер) и не поддерживаются стандартными загрузчиками вроде PyTorch или vLLM.
- **Чувствительность к потолку 32K:** сложные задачи олимпиад и GPQA Diamond требуют полного окна 80K для закрытия длинных рассуждений (эталон 16-bit оценивался только на 32K, и на равном потолке 32K сборка Cuckoo уступает 16-bit на 4 из 5 наборов из-за обрыва длинных цепочек).

## Поддержка исследований

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Модель, контейнер `.sph`, заголовки C11 и сопутствующие бинарные сборки распространяются по лицензии **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) только для личного и некоммерческого исследовательского использования. **No patent license is granted for commercial use.** Защищено патентными заявками РФ № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007 и № 2026138397 (ФИПС). Базовая модель Qwen/Qwen3.5-4B (Copyright Alibaba Cloud) атрибутирована в [`NOTICE`](NOTICE) и [`THIRD_PARTY_LICENSES/APACHE-2.0-UPSTREAM.txt`](THIRD_PARTY_LICENSES/APACHE-2.0-UPSTREAM.txt).
