# Cuckoo CPU и Mobile Metal (Qwen3.5-4B · движок 2,51 ГБ для CPU, iPhone, iPad и Mac)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Веса на Hugging Face (2,51 ГБ)](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU)** · **[Коллекция Cuckoo](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовая модель:** [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0)  
> **Веса:** [Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU) (`qwen35-Cuckoo-cpu-mini.sph` + `tokenizer.json`)  
> **Теория (ТНР / DOT):** [Часть I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Часть II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Лицензия:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007, № 2026138397.

Cuckoo объединяет автономный процессорный движок на C++17 с чистым интерфейсом C11 (Windows 11, Linux и macOS на x86_64 и ARM64) и нативный Swift-пакет для Apple Metal GPU под iPhone, iPad (iOS 17+) и Mac (macOS 14+). Оба движка читают один и тот же файл весов `qwen35-Cuckoo-cpu-mini.sph` объёмом 2,51 ГБ. Этот контейнер на 235 – 507 МБ компактнее стандартных 4-битных сборок GGUF объёмом 2,74 – 3,01 ГБ и уже содержит внутри модуль чернового предсказания нескольких токенов. Полный разбор устройства, замеров и ограничений вынесен в [релизную статью](article/ARTICLE_RU.md).

![Спецификации модели: Qwen3.5-4B Cuckoo](cards/01_specs_ru.png)

*Размер весов сокращён в 3,7 раза с 9,32 ГБ в 16-bit BF16 до одного файла 2,51 ГБ с ортогональным поворотом полносвязных блоков, 32 защищёнными 8-битными выходными проекциями, встроенным черновым модулем MTP и двухконтурной защитой от зацикливания.*

## Главные результаты

### Рабочая память без видеокарты

На процессоре без видеокарты при контексте 8 192 токена Cuckoo снижает пик оперативной памяти в 3,3 раза на 4-ядерном Intel Xeon (2,9 ГБ против 9,4 ГБ) и в 4,0 раза на 8 ядрах ARM64 (3,0 ГБ против 12,1 ГБ). Даже на полном окне 32 768 токенов расход ОЗУ остаётся на уровне 3,6 ГБ и свободно помещается на ноутбуках с 8 и 16 ГБ памяти без ухода в файл подкачки.

![Рабочая память на чистом CPU](cards/02_memory_cpu_ru.png)

### Скорость на процессорах x86_64 и ARM64

На 4-ядерном Intel Xeon 2,2 ГГц AVX2 без видеокарты Cuckoo ускоряет генерацию кода в 4,5 раза относительно самого быстрого нативного режима PyTorch Intel MKL FP32 (10,9 против 2,4 ток/с) и выдаёт 11,9 ток/с на математике, опережая стандартный 4-bit GGUF на 26% на 4 ядрах (10,9 против 8,7 ток/с) и в 1,6 раза на 8 потоках при экономии 1,7 ГБ ОЗУ.

![Скорость чистого CPU на Intel Xeon x86_64 AVX2](cards/03_speed_cpu_x86_ru.png)

На 8 ядрах ARM64 с полностью отключённым Metal GPU (0% GPU) и на одинаковом 51-токеновом запросе для всех трёх сборок прямые целочисленные ядра SDOT вместе с побитово точным черновым модулем удваивают и генерацию (48 против 23 ток/с), и чтение промпта (174 против 82 ток/с) относительно стандартного 4-bit GGUF, работая в 7,5 раза быстрее 16-bit PyTorch.

![Скорость чистого CPU на 8 ядрах ARM64 NEON](cards/03b_speed_cpu_arm_ru.png)

*Процессорная сборка ARM64 предназначена для ARM-серверов без видеокарт (AWS Graviton, Ampere), одноплатных компьютеров уровня Raspberry Pi 5 и ноутбуков Windows-on-ARM; чип Apple M1 Max использован здесь строго как 8-ядерный стенд ARM64 с выключенным Metal. На длинном контексте до 32 768 токенов Cuckoo удерживает 169 ток/с на чтении промпта и 38 – 59 ток/с на генерации при 100% точности поиска скрытого кода (`benchmarks/arm64_cpu_1k_32k_verified.json`).*

### Мобильный и настольный Apple Metal GPU (`apple_metal/`)

Для iPhone (от 8 ГБ ОЗУ), iPad и Mac Apple Silicon пакет `apple_metal/` запускает тот же файл 2,51 ГБ напрямую на графическом процессоре Apple Metal. На стенде Apple Silicon с нулевым приростом свопа модель загружается за 1,8 с при пике памяти GPU 2,58 ГБ (общий объём процесса 2,79 ГБ), обрабатывает промпт на скорости 491 ток/с при длине 1,2К и 462 ток/с при длине 4,6К (в 2,9 раза быстрее 8 ядер CPU, 100% точности поиска факта) и генерирует 30,5 ток/с на коде и 37,3 ток/с на математике при 78% принятых черновых токенов.

### Полные 32К бенчмарки рассуждений и кода

На четырёх открытых бенчмарках с потолком 32 768 токенов без искусственного ограничения длины рассуждений Cuckoo показывает среднюю точность 69,8% против 68,5% у 16-битного эталона на 1 028 задачах, при нуле повторных тегов `</think>` на всех 1 270 проверенных трассах.

![Полные 32K бенчмарки](cards/04_benchmarks_32k_ru.png)

| Бенчмарк | 16-bit BF16, % ↑ | **Cuckoo 4-bit SPH, % ↑** |
| :--- | :---: | :---: |
| MATH-500 | 84,5 | **91,0** |
| GPQA Diamond | 67,6 | **68,7** |
| IFBench Strict | 59,2 | **56,3** |
| AIME 2025 | 62,5 | **63,3** |
| **Среднее по 4 наборам** | **68,5** | **69,8** |
| HumanEval | н/д | **89,6** |
| AIME 2026 | н/д | **70,0** |
| CodeCheck-48 | н/д | **81,3** |

*Замеры выполнены на 100% каждого набора (MATH-500: 500, GPQA Diamond: 198, IFBench: 300, AIME 2025: 30, HumanEval: 164, AIME 2026: 30, CodeCheck-48: 48; всего 1 270 задач) при потолке 32 768 токенов (температура 0,75, top-p 0,95, top-k 20, штраф присутствия 0,75). Доля трасс с закрытием `</think>` в пределах 32К: HumanEval 100%, CodeCheck-48 100%, MATH-500 98,4%, IFBench 90,7%, GPQA 85,9%, AIME 2026 76,7%, AIME 2025 66,7%. Машиночитаемые сертификаты лежат в [`benchmarks/`](benchmarks/).*

## Контейнер весов

| Файл | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-Cuckoo-cpu-mini.sph` | Текстовые веса 4-bit/8-bit + встроенный MTP | 2,51 ГБ (2 506 083 968 байт) | `ae1add5a6a8df5ce07343937bfefb6bfd68a16ba08ced883d3956f70c26e0240` |
| `tokenizer.json` | Стандартный BPE словарь Qwen3.5-4B | 12,81 МБ (12 807 982 байт) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

## Сборка и быстрый старт

### Автономный процессорный движок C++17 / C11 (Windows 11, Linux, macOS)

```bash
# 1. Сборка нативного CPU-движка (Windows 11 MSVC, Linux GCC/Clang AVX2 или macOS/Linux ARM64)
cmake -S . -B /tmp/cuckoo_build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cuckoo_build --config Release --parallel
ctest --test-dir /tmp/cuckoo_build -C Release --output-on-failure

# 2. Загрузка контейнера весов 2,51 ГБ, словаря и конфига с Hugging Face
huggingface-cli download Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU \
  qwen35-Cuckoo-cpu-mini.sph tokenizer.json config.json --local-dir ./weights

# 3. Прямой ответ без размышления или рассуждение на 32К
/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 4 \
  --no-think -p "Write a lock-free SPSC ring buffer in pure C11 stdatomic.h."

/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 8 \
  -c 32768 --fast-prefill 1 --think -n 32768 -p "Find all positive integers n such that n^2 + 19n + 92 is a square."

# 4. Локальный OpenAI-совместимый HTTP-сервер (/v1/chat/completions, /v1/models, /health)
/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 4 \
  -c 8192 --low-priority -s @configs/system_prompt_c11_dx12.txt --serve 8080

# 5. Воспроизведение полных 32К бенчмарков
python3 eval.py --model ./weights/qwen35-Cuckoo-cpu-mini.sph --tokenizer ./weights/tokenizer.json \
  --binary /tmp/cuckoo_build/cuckoo --dataset ./prompts.jsonl --out ./traces_32k.jsonl --threads 8
```

### Встраивание в приложения на чистом C11 (`include/cuckoo_api.h`)

```c
#include "cuckoo_api.h"

CuckooEngine *eng = cuckoo_load("qwen35-Cuckoo-cpu-mini.sph", "tokenizer.json", 4, 8192);
cuckoo_set_low_priority(eng, 1); /* не мешать потоку отрисовки 60 FPS */
cuckoo_set_fast_prefill(eng, 1); /* 0 = плотный проход, 1 = CAT(0) 1-Pole Q8, 2 = Turbo */
cuckoo_set_system_prompt(eng, "You are an embedded game command assistant.");

CuckooGenParams gp = cuckoo_default_params(0); /* 0 = быстрый ответ, 1 = рассуждение 32К */
cuckoo_generate(eng, "Spawn guard_01 at (12.5, 0, -4)", 0, &gp, my_stream_cb, NULL, NULL, 0, &stats);
cuckoo_free(eng);
```

### Нативный Apple Metal GPU для iOS 17+ и macOS 14+ (`apple_metal/`)

Подключите папку `apple_metal/` как Swift Package в Xcode (`File -> Add Package Dependencies...`) для приложений iPhone, iPad и Mac (на iPhone с 8 ГБ ОЗУ включите право `com.apple.developer.kernel.increased-memory-limit`), либо соберите и проверьте утилиту macOS Apple Silicon из терминала:

```bash
# Сборка Release Metal CLI и проверка всех 6 групп GPU-ядер без скачивания файла 2,51 ГБ
cd apple_metal
xcodebuild -scheme cuckoo-metal -configuration Release -destination 'platform=macOS,arch=arm64' -derivedDataPath /tmp/cuckoo_metal_dd build
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal --self-test

# Запуск генерации на Apple Metal GPU с тем же контейнером весов 2,51 ГБ
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal \
  -m ../weights/qwen35-Cuckoo-cpu-mini.sph -k ../weights/tokenizer.json \
  -n 256 -p "Write a lock-free SPSC ring buffer in pure C11 stdatomic.h."
```

Инструкция интеграции в iPhone и SwiftUI приведена в [apple_metal/README.md](apple_metal/README.md).

## Структура репозитория

- `apple_metal/`: автономный Swift-пакет (библиотека `Cuckoo4BMetal`, утилита `cuckoo-metal` и тесты Metal-ядер без весов) для iOS 17+ и macOS 14+.
- `article/`: основная релизная статья ([RU](article/ARTICLE_RU.md), [EN](article/ARTICLE_EN.md)).
- `include/`: чистый заголовок C11 для встраивания (`cuckoo_api.h`).
- `src/`: процессорный движок на C++17 без внешних зависимостей (`cuckoo_simd.hpp`, `cuckoo_model.hpp`, `cuckoo_api.cpp`).
- `tests/` и `eval.py`: модульные тесты SIMD/ABI/MTP и скрипт воспроизведения 32К бенчмарков.
- `examples/` и `configs/`: пример встраивания в Win32 C11 (`win32_c_embed_demo.c`, `run_fireapi_win11.bat`) и системный контракт.
- `cards/`, `benchmarks/`, `verification/`: двуязычные графики, JSON-сертификаты замеров и скрипт проверки целостности.

## Поддержка исследований

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Распространяется по лицензии Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)) только для некоммерческих исследований и личного ознакомления. **Никакая патентная лицензия для коммерческого использования не предоставляется (`No patent license is granted for commercial use.`).** Решения защищены патентными заявками РФ № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007 и № 2026138397 (ФИПС). Базовая модель Qwen/Qwen3.5-4B (Copyright Alibaba Cloud) указана согласно разделу 4 лицензии Apache License 2.0.
