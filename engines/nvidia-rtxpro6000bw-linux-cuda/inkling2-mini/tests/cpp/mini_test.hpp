// Very small test helper for the host tests (no external dependency).
#pragma once
#include <cstdio>

inline int g_fail = 0;
inline int g_checks = 0;

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_fail;                                                                      \
        }                                                                                  \
    } while (0)

#define CHECK_THROWS(expr)                                                                       \
    do {                                                                                         \
        ++g_checks;                                                                              \
        bool thrown = false;                                                                     \
        try {                                                                                    \
            (void)(expr);                                                                        \
        } catch (...) {                                                                          \
            thrown = true;                                                                       \
        }                                                                                        \
        if (!thrown) {                                                                           \
            std::fprintf(stderr, "%s:%d: no exception from: %s\n", __FILE__, __LINE__, #expr);   \
            ++g_fail;                                                                            \
        }                                                                                        \
    } while (0)

inline int test_result(const char* name) {
    std::printf("%s: %d checks, %d failed\n", name, g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
