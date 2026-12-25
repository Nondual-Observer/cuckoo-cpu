@echo off
REM Ready-to-run Windows 11 launcher for Quad-Core Intel Core i5 / i7 (16 GB DDR4, CPU-only)
REM Uses 4 physical threads, low-priority background mode (smooth 60 FPS game loops),
REM instant no_think mode, pinned system prompt, native MTP acceleration, and local OpenAI HTTP API.

set MODEL=qwen35-4b-cuckoo-v2-s63.sph
set TOKENIZER=configs\tokenizer.json
set SYSPROMPT=@configs\system_prompt_c11_dx12.txt

cuckoo.exe -m "%MODEL%" -k "%TOKENIZER%" -t 4 -c 8192 --low-priority --no-think -s "%SYSPROMPT%" --serve 8080
