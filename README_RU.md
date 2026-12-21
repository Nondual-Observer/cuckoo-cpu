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

На процессоре без видеокарты при контексте 8 192 токена Cuckoo снижает пик оперативной памяти в 4,3 раза на Intel Xeon x86 (3,0 ГБ против 12,8 ГБ в 16-bit PyTorch и 6,2 ГБ в 4-bit GGUF) и в 4,0 раза на 8 ядрах ARM64 (3,0 ГБ против 12,1 ГБ). Даже на полном окне 32 768 токенов расход ОЗУ остаётся на уровне 3,6 ГБ и свободно помещается на ноутбуках с 8 и 16 ГБ памяти без ухода в файл подкачки.

![Рабочая память на чистом CPU](cards/02_memory_cpu_ru.png)

### Скорость на процессорах x86_64 и ARM64

На сервере Intel Xeon Platinum 8488C без видеокарты (2 физических ядра, AVX-512 VNNI) нативные 512-битные целочисленные ядра вместе с побитово точным встроенным черновым модулем MTP ускоряют генерацию до 8,1 ток/с на коде (в 1,7 раза быстрее 4,9 ток/с у 4-bit GGUF), 10,0 ток/с на контексте 8K (в 2,1 раза быстрее 4,7 ток/с у GGUF и в 7,7 раза быстрее 1,3 ток/с у 16-bit PyTorch) и 11,0 ток/с на математике (в 2,2 раза быстрее GGUF), одновременно вдвое сокращая пик ОЗУ на 8K с 6,2 до 3,0 ГБ. На 4-ядерном (8-поточном) AMD EPYC 7B12 с AVX2 генерация достигает 13,7 – 14,1 ток/с на коде, 15,1 – 17,9 ток/с на контексте 8K (в 1,7 раза быстрее 10,8 ток/с у GGUF на 8 потоках) и 19,8 ток/с на математике (`benchmarks/xeon8488c_avx512_3way_verified.json`, `benchmarks/epyc_4core_avx2_v12_verified.json`).

![Скорость декода на Intel Xeon x86_64 AVX-512 VNNI](cards/03_speed_cpu_x86_ru.png)

*На длинном контексте x86_64 от 512 до 7 346 токенов Cuckoo держит ровную скорость чтения промпта (25 – 27 ток/с на 2 ядрах Xeon 8488C и 37 – 40 ток/с на 4 ядрах EPYC) со 100% точностью двушагового поиска; на кристаллах Sapphire Rapids с блоками AMX переупакованный GEMM в GGUF (37 – 43 ток/с) и oneDNN AMX BF16 (38 – 60 ток/с) остаются быстрее на чистом чтении промпта.*

На 8 ядрах ARM64 с полностью отключённым Metal GPU (0% GPU) и на одинаковом 51-токеновом запросе для всех трёх сборок прямые целочисленные ядра SDOT вместе с побитово точным черновым модулем удваивают и генерацию (48 против 23 ток/с), и чтение промпта (174 против 82 ток/с) относительно стандартного 4-bit GGUF, работая в 7,5 раза быстрее 16-bit PyTorch.

![Скорость чистого CPU на 8 ядрах ARM64 NEON](cards/03b_speed_cpu_arm_ru.png)

*Процессорная сборка ARM64 предназначена для ARM-серверов без видеокарт (AWS Graviton, Ampere), одноплатных компьютеров уровня Raspberry Pi 5 и ноутбуков Windows-on-ARM; чип Apple M1 Max использован здесь строго как 8-ядерный стенд ARM64 с выключенным Metal. На длинном контексте до 32 768 токенов Cuckoo удерживает 169 ток/с на чтении промпта и 38 – 59 ток/с на генерации при 100% точности поиска скрытого кода (`benchmarks/arm64_cpu_1k_32k_verified.json`).*

### Мобильный и настольный Apple Metal GPU (`apple_metal/`)

Для iPhone (от 8 ГБ ОЗУ), iPad и Mac Apple Silicon пакет `apple_metal/` запускает тот же файл 2,51 ГБ напрямую на графическом процессоре Apple Metal. На стенде Apple Silicon с нулевым приростом свопа модель загружается за 1,8 с при пике памяти GPU 2,58 ГБ (общий объём процесса 2,79 ГБ), обрабатывает промпт на скорости 491 ток/с при длине 1,2К и 462 ток/с при длине 4,6К (в 2,9 раза быстрее 8 ядер CPU, 100% точности поиска факта) и генерирует 30,5 ток/с на коде и 37,3 ток/с на математике при 78% принятых черновых токенов.

### Полные 32К бенчмарки рассуждений (единый грейдер)

Все пять бенчмарков ниже пересчитаны одним общим грейдером и одним трёхкомпонентным аудитором обрывов (упор в потолок, петли повторов и повторные теги `</think>`) при потолке 32 768 токенов на 820 открытых задачах. Полные 32К замеры стандартного 4-bit GGUF Q4_K_M на тех же 820 задачах сейчас в процессе и будут добавлены третьим столбцом на все пять графиков по завершении прогона.

![MATH-500 L4-L5 32K](cards/04_b01_math500_32k_ru.png)

На самых сложных уровнях 4 – 5 набора MATH-500 сборка Cuckoo держит паритет с 16-bit по точности, длине завершённых рассуждений и низкой доле обрывов (на полной выборке из 500 задач точность составляет 91,0%). Замеры для оригинального 4-bit GGUF сейчас в процессе.

![GPQA Diamond 32K](cards/04_b02_gpqa_diamond_32k_ru.png)

На сложных научных вопросах GPQA Diamond сборка Cuckoo рассуждает длиннее 16-bit и чаще упирается в потолок 32К, что напрямую объясняет отставание по точности в столбце обрывов. Замеры для оригинального 4-bit GGUF сейчас в процессе.

![AllenAI IFBench 32K](cards/04_b03_ifbench_32k_ru.png)

Под официальным строгим грейдером AllenAI при одинаковом потолке 32К на всех 300 задачах обе модели совпадают по точности, при этом Cuckoo заметно реже уходит в обрыв. Замеры для оригинального 4-bit GGUF сейчас в процессе.

![AIME 2025 32K](cards/04_b04_aime2025_32k_ru.png)

На олимпиаде AIME 2025 обе сборки исчерпывают окно 32К примерно на трети задач; Cuckoo сохраняет паритет по точности и чуть реже упирается в потолок. Замеры для оригинального 4-bit GGUF сейчас в процессе.

![AIME 2026 32K](cards/04_b05_aime2026_32k_ru.png)

На AIME 2026 сборка Cuckoo реже упирается в потолок при сопоставимой длине рассуждений; на 30 задачах разница в пару решений лежит в пределах разброса одного прогона. Замеры для оригинального 4-bit GGUF сейчас в процессе. Машиночитаемый сертификат единого грейдера лежит в [`benchmarks/identical_grader_32k_audit.json`](benchmarks/identical_grader_32k_audit.json).

## Контейнеры весов и готовый бинарный пакет

| Файл | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-4b-cuckoo-v4-q5q6.sph` | Единый контейнер v4 5-bit/6-bit + встроенный MTP (Metal, CUDA, CPU) | 3,30 ГБ (3 300 123 584 байт) | `5139e11f0359d9086cf50b86049c2fdca3200d2b401eb8f3867933c3facb09ea` |
| `qwen35-Cuckoo-cpu-mini.sph` | Компактные текстовые веса 4-bit/8-bit для CPU и iOS + встроенный MTP | 2,51 ГБ (2 506 083 968 байт) | `ae1add5a6a8df5ce07343937bfefb6bfd68a16ba08ced883d3956f70c26e0240` |
| `tokenizer.json` | Стандартный BPE словарь Qwen3.5-4B | 12,81 МБ (12 807 982 байт) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| cuckoo-engine-bin-macos-arm64-metal.tar.gz | Готовый бинарный пакет macOS Apple Silicon (Metal + NEON) | 1,22 МБ (1 218 144 байт) | `176a3002e3e075f685266c7f9b559d5900d337b3df22b239378ef6cb25021fcb` |
| cuckoo-engine-bin-linux-x86_64-cuda.tar.gz | Готовый бинарный пакет Linux x86_64 (NVIDIA CUDA + AVX2) | 8,35 МБ (8 352 848 байт) | `b34fdcbc53b25b6acc68acb7db515315c5f1f805ca9a46f73bb2d6982b62d486` |
| cuckoo-engine-bin-linux-x86_64-cpu.tar.gz | Готовый бинарный пакет Linux x86_64 (чистый CPU AVX2) | 1,17 МБ (1 171 423 байт) | `aee308041b9266fab2791509e2771a25002aa7713bdfe4b12f62111c831c6127` |

## Сборка и быстрый старт

### Готовый единый бинарный пакет (Apple Metal, NVIDIA CUDA, CPU и Python)

```bash
# 1. Загрузка единого контейнера v4, словаря и распаковка готового бинарного пакета
huggingface-cli download Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU \
  qwen35-4b-cuckoo-v4-q5q6.sph tokenizer.json --local-dir ./weights

tar -xzf cuckoo-engine-bin-macos-arm64-metal.tar.gz

# 2. Запуск рассуждений до 32К через cuckoo_llm (паспорт модели читается из .sph автоматически)
./cuckoo-engine-bin-macos-arm64-metal/bin/cuckoo_llm \
  --model ./weights/qwen35-4b-cuckoo-v4-q5q6.sph \
  --tokenizer ./weights/tokenizer.json \
  --backend auto --mtp on \
  --prompt "Find all positive integers n such that n^2 + 19n + 92 is a square."

# 3. Вызов из Python без внешних зависимостей (python/cuckoo_engine.py)
python3 -c '
import sys; sys.path.insert(0, "python")
from cuckoo_engine import CuckooModel
with CuckooModel("./weights/qwen35-4b-cuckoo-v4-q5q6.sph", lib_path="./cuckoo-engine-bin-macos-arm64-metal/lib/libsph_shared.dylib") as m:
    print("Архитектура:", m.arch_id, "| Потолок паспорта:", m.passport.max_new_tokens)
'
```

### Автономный процессорный движок C++17 / C11 (Windows 11, Linux, macOS)

```bash
# 1. Сборка нативного CPU-движка (автовыбор AVX-512 VNNI, AVX-VNNI, AVX2 или ARM64 NEON)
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
- `include/` и `python/`: замороженные заголовки C11 (`include/sph/*.h`), заголовок процессорного движка (`cuckoo_api.h`) и обёртка Python без внешних библиотек (`python/cuckoo_engine.py`).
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
