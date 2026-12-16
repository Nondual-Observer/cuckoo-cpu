# Cuckoo CPU & Mobile Metal (Qwen3.5-4B · движок 2,51 ГБ для CPU, iPhone, iPad и Mac)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Веса на Hugging Face (2,51 ГБ)](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU)** · **[Коллекция Cuckoo](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовая модель:** [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0)  
> **Веса:** [Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU) (`qwen35-Cuckoo-cpu-mini.sph` + `tokenizer.json`)  
> **Теория (ТНР / DOT):** [Часть I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Часть II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Лицензия:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007, № 2026138397.

Cuckoo объединяет автономный встраиваемый процессорный движок на C++17 с чистым C11 интерфейсом (Windows 11, Linux и macOS x86_64 AVX2 и ARM64 NEON SDOT) и нативный Swift-пакет для Apple Metal GPU под iPhone, iPad (iOS 17+) и Mac (macOS 14+), работающие с одним и тем же контейнером весов `qwen35-Cuckoo-cpu-mini.sph` объёмом 2,51 ГБ (на 507 МБ меньше стандартного 3,01 ГБ Q4_K_M GGUF при встроенном внутрь модуле спекулятивного драфта MTP). Подробный разбор архитектуры, рентгена весов и двухконтурной защиты от петель приведён в [релизной статье](article/ARTICLE_RU.md).

![Спецификации модели: Qwen3.5-4B Cuckoo CPU](cards/01_specs_ru.png)

*Веса Qwen3.5-4B сжаты в 3,72 раза с 9,32 ГБ в 16-bit BF16 до одного файла 2,51 ГБ `.sph` v4 с ортогональным вращением FWHT-64 + ALS-4 на выходных проекциях, 32 защищёнными 8-битными матрицами, встроенным модулем MTP и двухконтурным подавлением резонанса KV + SSM.*

- **Рабочая память на чистом CPU (Intel Xeon x86_64 и 8 ядер ARM64):** без видеокарты Cuckoo снижает пик ОЗУ в 3,63 раза на Intel Xeon (2,89 ГБ против 10,49 ГБ) и в 4,00 раза на 8 ядрах ARM64 (3,02 ГБ против 12,05 ГБ в окне 8К и 3,60 ГБ на полном контексте 32 768 токенов).

![Рабочая память на чистом CPU](cards/02_memory_cpu_ru.png)

- **Скорость чистого CPU на x86_64 AVX2 (1 ядро Intel Xeon, 2 потока):** автономный C++17 AVX2 ускоряет генерацию в 3,79 раза относительно 16-bit (3,26 ток/с на коде C11 и 3,48 ток/с на математике против 0,86 ток/с) и ускоряет префилл в 4,64 раза (6,92 против 1,49 ток/с).

![Скорость чистого CPU на Intel Xeon x86_64 AVX2](cards/03_speed_cpu_x86_ru.png)

- **Скорость чистого CPU на ARM64 NEON с SDOT (8 ядер, 0% GPU):** ядра прямой выборки SDOT и побитово точный MTP дают 58,8 ток/с генерации (в 2,61 раза быстрее llama.cpp Q4_K_M с 22,6 ток/с и в 9,23 раза быстрее 16-bit PyTorch) и удерживают 168,5 ток/с на префилле 32 768 токенов.

![Скорость чистого CPU на 8 ядрах ARM64 NEON SDOT](cards/03b_speed_cpu_arm_ru.png)

*Зачем нужна ARM64 CPU сборка и откуда такой разрыв: наш C++17 ARM64 движок ориентирован на ARM-серверы без видеокарт (AWS Graviton, Ampere), платы уровня Raspberry Pi 5, мобильные устройства и ноутбуки Windows-on-ARM, используя процессор Apple M1 Max строго как 8-ядерный стенд ARM64 с отключённым Metal (0% GPU). Архитектура ARM64 даёт 32 векторных регистра и одноинструкционное 8-битное скалярное произведение SDOT (`vdotq_s32`), обгоняя распаковку в Apple Accelerate FP32 BLAS на 39,4%, тогда как PyTorch CPU не имеет аппаратных матричных инструкций BF16 на M1.*

- **Мобильный и настольный Apple Metal GPU (`apple_metal/`, iOS 17+ и macOS 14+):** 18 кастомных ядер Metal GPU v3 (выровненное 128-байтное матрично-векторное умножение Q4_LUT16, аппаратные матричные плитки, объединённый FlashAttn256, строгий 32-битный GatedDeltaNet на 24 слоях, предвыделенный буфер KV и спекулятивный MTP + Lookup) загружают тот же файл 2,51 ГБ за 1,75 с при пике памяти GPU 2,58 ГБ (общий объём процесса 2,79 ГБ, свободно помещается на iPhone с 8 ГБ ОЗУ). Скорость чтения контекста достигает 491,0 ток/с (461,8 ток/с на длине 4 567 токенов при 100% точности поиска факта, в 2,9 раза быстрее 8 ядер CPU), генерация держит от 30,5 до 37,3 ток/с при 78,2% принятых драфтов MTP. Автономные тесты ядер без скачивания весов (`cuckoo-metal --self-test`) проходят на полосе 495,8 ГБ/с, а код чисто собирается под целевую архитектуру iOS arm64.

- **Полные выборки 32 768 токенов (0% искусственных обрезок мысли):** на 1 270 задачах полных публичных сплитов при потолке 32 768 токенов Cuckoo набирает 91,00% на MATH-500, 68,69% на GPQA Diamond, 56,33% strict (59,00% loose) на IFBench-300, 89,63% на HumanEval-164 и 63,33% на AIME 2025 (среднее по 4 сплитам 69,84% против 68,45% у 16-bit), при 0 повторных тегах `</think>` и 0 петель на слепом стресс-тесте из 15 задач.

![Полные 32K бенчмарки](cards/04_benchmarks_32k_ru.png)

## Сводка полных 32К бенчмарков (потолок 32 768, без лимита мысли)

| Бенчмарк (100% выборки) | 16-bit BF16 ↑ | **Cuckoo 4-bit SPH ↑** | Закрытие `</think>` |
| :--- | :---: | :---: | :---: |
| MATH-500 (500) | 84,5% | **91,00%** | 98,4% |
| GPQA Diamond (198) | 67,6% | **68,69%** | 85,9% |
| IFBench Strict (300) | 59,2% | **56,33%** | 90,7% |
| AIME 2025 (30, 32K) | 62,5% | **63,33%** | 66,7% |
| **Среднее по 4 сплитам (1 028)** | **68,45%** | **69,84%** | **0 двойных `</think>`** |
| HumanEval (164) | н/д | **89,63%** | 100,0% |
| AIME 2026 (30, 32K) | н/д | **70,00%** | 76,7% |
| CodeCheck-48 (4 языка) | н/д | **81,25%** | 100,0% |

*Замеры выполнены на 100% официальных сплитов с потолком контекста и генерации 32 768 токенов (температура 0,75, top-p 0,95, top-k 20, штраф присутствия 0,75) без обрезки размышления. Машиночитаемые сертификаты лежат в [`benchmarks/`](benchmarks/).*

## Контейнер весов

| Файл | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-Cuckoo-cpu-mini.sph` | Текстовые веса 4-bit/8-bit + встроенный MTP (`SPH4CPU v4`) | 2,51 ГБ (2 506 083 968 байт) | `ae1add5a6a8df5ce07343937bfefb6bfd68a16ba08ced883d3956f70c26e0240` |
| `tokenizer.json` | Стандартный BPE словарь Qwen3.5-4B | 12,81 МБ (12 807 982 байт) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

## Сборка и быстрый старт (0 внешних зависимостей)

```bash
# 1. Собрать нативный C++17 / C11 движок (Windows 11 MSVC, Linux GCC/Clang AVX2 или macOS/Linux ARM64)
cmake -S . -B /tmp/cuckoo_build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cuckoo_build --config Release --parallel
ctest --test-dir /tmp/cuckoo_build -C Release --output-on-failure

# 2. Скачать контейнер весов 2,51 ГБ и tokenizer.json с Hugging Face
huggingface-cli download Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU   qwen35-Cuckoo-cpu-mini.sph tokenizer.json --local-dir ./weights

# 3. Мгновенная генерация без размышлений или 32К рассуждение из CLI
/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 4   --no-think -p "Write a lock-free SPSC ring buffer in pure C11 stdatomic.h."

/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 8   -c 32768 --fast-prefill 1 --think -n 32768 -p "Find all positive integers n such that n^2 + 19n + 92 is a square."

# 4. Локальный OpenAI-совместимый HTTP сервер (/v1/chat/completions, /v1/models, /health)
/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 4   -c 8192 --low-priority -s @configs/system_prompt_c11_dx12.txt --serve 8080

# 5. Воспроизведение полных 32К бенчмарков
python3 eval.py --model ./weights/qwen35-Cuckoo-cpu-mini.sph --tokenizer ./weights/tokenizer.json   --binary /tmp/cuckoo_build/cuckoo --dataset ./prompts.jsonl --out ./traces_32k.jsonl --threads 8
```

### Мобильный и настольный Apple Metal GPU для iOS 17+ (iPhone / iPad) и macOS 14+ (`apple_metal/`)

Подключите папку `apple_metal/` как Swift Package в Xcode (`File -> Add Package Dependencies...`) для приложений iOS 17+ и macOS 14+ (на iPhone с 8 ГБ ОЗУ включите право `com.apple.developer.kernel.increased-memory-limit`), либо соберите автономный macOS CLI и прогоните тесты ядер без весов из терминала:

```bash
# Сборка Release Metal CLI и проверка всех 6 групп Metal-ядер без скачивания файла 2,51 ГБ
cd apple_metal
xcodebuild -scheme cuckoo-metal -configuration Release -destination 'platform=macOS,arch=arm64' -derivedDataPath /tmp/cuckoo_metal_dd build
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal --self-test

# Запуск генерации на Apple Metal GPU на том же контейнере весов 2,51 ГБ
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal \
  -m ../weights/qwen35-Cuckoo-cpu-mini.sph -k ../weights/tokenizer.json \
  -n 256 -p "Write a lock-free SPSC ring buffer in pure C11 stdatomic.h."
```

Подробная инструкция интеграции в iPhone и SwiftUI приведена в [apple_metal/README.md](apple_metal/README.md).

## Структура репозитория

- `apple_metal/`: автономный Swift-пакет (библиотека `Cuckoo4BMetal`, утилита `cuckoo-metal` и автономные тесты ядер `XCTest`) для iPhone, iPad (iOS 17+) и Apple Silicon macOS Metal GPU.

- `article/`: основная релизная статья ([RU](article/ARTICLE_RU.md), [EN](article/ARTICLE_EN.md)).
- `include/`: чистый C11 заголовок встраивания (`cuckoo_api.h`).
- `src/`: процессорный движок C++17 без зависимостей (`cuckoo_simd.hpp`, `cuckoo_model.hpp`, `cuckoo_api.cpp`).
- `tests/` и `eval.py`: модульные тесты `-Werror` и скрипт воспроизведения 32К бенчмарков.
- `examples/` и `configs/`: пример встраивания в Win32 C11 (`win32_c_embed_demo.c`) и системный контракт C11 / DirectX 12.
- `cards/`, `benchmarks/`, `verification/`: двуязычные карточки и JSON-сертификаты замеров.

## Поддержка исследований

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Распространяется по лицензии Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)) только для некоммерческих исследований и личного ознакомления. **Никакая патентная лицензия для коммерческого использования не предоставляется (`No patent license is granted for commercial use.`).** Решения защищены патентными заявками РФ № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007 и № 2026138397 (ФИПС). Базовая модель Qwen/Qwen3.5-4B (Copyright Alibaba Cloud) указана согласно разделу 4 лицензии Apache License 2.0.
