#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" double nearest_rgb(const uint8_t *a, const uint8_t *b, const uint8_t *ma, const uint8_t *mb,
                              int h, int w, int radius) {
    int64_t total = 0, count = 0;
#pragma omp parallel for reduction(+ : total, count)
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int i = y * w + x;
            if (!ma[i])
                continue;
            ++count;
            auto diff = [&](int j) {
                return std::abs(int(a[3 * i]) - b[3 * j]) + std::abs(int(a[3 * i + 1]) - b[3 * j + 1]) +
                       std::abs(int(a[3 * i + 2]) - b[3 * j + 2]);
            };
            int best = mb[i] ? diff(i) : 765;
            for (int dy = -radius; dy <= radius && best > 18; dy++) {
                if (y + dy < 0 || y + dy >= h)
                    continue;
                int span = int(std::sqrt(radius * radius - dy * dy));
                for (int dx = std::max(-x, -span); dx <= std::min(w - 1 - x, span); dx++) {
                    int j = i + w * dy + dx;
                    if (mb[j])
                        best = std::min(best, diff(j));
                }
            }
            total += std::max(0, best - 18);
        }
    return 1. - double(total) / (747. * count);
}
