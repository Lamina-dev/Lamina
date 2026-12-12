// C 辅助函数负责读取 SDL_Event/SDL_FRect 指针数据。
// SDL3 >= 3.2; cmake -S examples -B build/snake-plugin -DCMAKE_PREFIX_PATH=<SDL3-prefix>
// cmake --build build/snake-plugin --config Release

#define SDL_MAIN_HANDLED
#include <SDL3/SDL.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#define SNAKE_API __declspec(dllexport)
#else
#define SNAKE_API __attribute__((visibility("default")))
#endif

// LSR-003 int arguments and results use signed 64-bit values.
SNAKE_API void *snake_title_buffer(void) {
    return malloc(128);
}

SNAKE_API void snake_free(void *pointer) {
    free(pointer);
}

SNAKE_API int64_t snake_title(char *buffer, int64_t kind, int64_t score, int64_t length) {
    switch (kind) {
    case 0:
        return snprintf(buffer, 128, "Lamina Snake   score=%lld len=%lld   [Arrows/WASD] [Q quit]",
                        (long long)score, (long long)length);
    case 1:
        return snprintf(buffer, 128, "Lamina Snake   press a direction key to start ...");
    case 2:
        return snprintf(buffer, 128, "GAME OVER   score=%lld   [R restart] [Q quit]", (long long)score);
    case 3:
        return snprintf(buffer, 128, "YOU WIN!   score=%lld   [R restart] [Q quit]", (long long)score);
    default:
        return -1;
    }
}

SNAKE_API int64_t snake_random(void) {
    return rand();
}

SNAKE_API void snake_seed(int64_t seed) {
    srand((unsigned int)seed);
}

SNAKE_API bool snake_init(int64_t flags) {
    if (flags < 0 || flags > UINT32_MAX) return false;
    return SDL_Init((SDL_InitFlags)flags);
}

SNAKE_API void *snake_window(const char *title, int64_t width, int64_t height, int64_t flags) {
    if (width < 1 || width > INT_MAX || height < 1 || height > INT_MAX || flags < 0) return NULL;
    return SDL_CreateWindow(title, (int)width, (int)height, (SDL_WindowFlags)flags);
}

SNAKE_API void *snake_renderer(void *window, int64_t name) {
    if (name != 0) return NULL;
    return SDL_CreateRenderer((SDL_Window *)window, NULL);
}

SNAKE_API bool snake_draw_color(void *renderer, int64_t r, int64_t g, int64_t b, int64_t a) {
    if (r < 0 || r > 255 || g < 0 || g > 255 || b < 0 || b > 255 || a < 0 || a > 255) return false;
    return SDL_SetRenderDrawColor((SDL_Renderer *)renderer, (Uint8)r, (Uint8)g, (Uint8)b, (Uint8)a);
}

SNAKE_API bool snake_delay(int64_t milliseconds) {
    if (milliseconds < 0 || milliseconds > UINT32_MAX) return false;
    SDL_Delay((Uint32)milliseconds);
    return true;
}

SNAKE_API int64_t snake_ticks(void) {
    const Uint64 ticks = SDL_GetTicks();
    return ticks <= INT64_MAX ? (int64_t)ticks : -1;
}

SNAKE_API bool snake_key_pressed(int64_t scancode) {
    SDL_PumpEvents();
    int count = 0;
    const bool *keys = SDL_GetKeyboardState(&count);
    if (keys == NULL || scancode < 0 || scancode >= count) return false;
    return keys[scancode];
}

SNAKE_API bool snake_quit_pending(void) {
    SDL_PumpEvents();
    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
        if (ev.type == SDL_EVENT_QUIT) return true;
    }
    return false;
}

SNAKE_API void snake_fill_rect(void *renderer, int64_t x, int64_t y, int64_t w, int64_t h) {
    const SDL_FRect r = { (float)x, (float)y, (float)w, (float)h };
    SDL_RenderFillRect((SDL_Renderer *)renderer, &r);
}
