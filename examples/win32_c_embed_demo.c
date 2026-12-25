/*
 * win32_c_embed_demo.c — Minimal pure C11 example showing how to embed
 * `qwen35-Cuckoo-cpu` directly into a Windows 11 C / Win32 / DirectX 12 game.
 *
 * Build with MSVC (x64):
 *   cl /O2 /std:c11 /I..\include win32_c_embed_demo.c cuckoo_core.lib ws2_32.lib
 */
#include <stdio.h>
#include <string.h>
#include "cuckoo_api.h"

static int on_token_stream(const char *piece, size_t len, void *userdata) {
    (void)userdata;
    fwrite(piece, 1, len, stdout);
    fflush(stdout);
    return 0; /* return non-zero to interrupt generation early */
}

int main(int argc, char **argv) {
    const char *model_path = (argc > 1) ? argv[1] : "qwen35-4b-cuckoo-v2-s63.sph";
    const char *tok_path   = (argc > 2) ? argv[2] : "configs/tokenizer.json";

    printf("[GameEmbed] Loading %s (SIMD=%s)...\n", model_path, cuckoo_simd_name());
    CuckooEngine *eng = cuckoo_load(model_path, tok_path, 4, 8192);
    if (!eng) {
        fprintf(stderr, "[GameEmbed] Load error: %s\n", cuckoo_last_error(NULL));
        return 1;
    }

    /* Keep worker threads below normal priority so the 60 FPS game loop stays smooth */
    cuckoo_set_low_priority(eng, 1);

    /* Pin a short system prompt ONCE (cached in recurrent + KV state) */
    int32_t cached = cuckoo_set_system_prompt(
        eng,
        "You are an embedded game command assistant. Reply ONLY with a JSON object "
        "{\"tool\":\"<name>\",\"args\":{...}} when executing game commands."
    );
    printf("[GameEmbed] System prompt pinned (%d tokens).\n\n", cached);

    /* Fast no_think mode for instant in-game command dispatch */
    CuckooGenParams gp = cuckoo_default_params(0);
    gp.max_new_tokens = 128;

    CuckooStats st;
    memset(&st, 0, sizeof(st));
    cuckoo_generate(
        eng,
        "Call tool `fireapi_spawn` with entity=\"guard_01\", x=12.5, y=0.0, z=-4.0, hostile=false.",
        0, /* stateless turn starting from pinned system prompt */
        &gp,
        on_token_stream,
        NULL,
        NULL,
        0,
        &st
    );

    printf("\n[GameEmbed] gen=%d tok | prefill=%.1f ms | decode=%.1f ms (%.2f tok/s)\n",
           st.generated_tokens, st.prefill_ms, st.decode_ms, st.tokens_per_sec);

    cuckoo_free(eng);
    return 0;
}
