#include "shading.h"
namespace forge {
// Evaluate the same fabric in its rest coordinates under normal, unobscured
// illumination. Used only as an interchange fallback for standard materials.
extern "C" void fabric_tile(const Material *m, int n, float dx, float dy, uint8_t *rgb) {
#pragma omp parallel for
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            const V normal{0, 0, 1};
            V c = shade(*m, {}, {normal}, {1, 0, 0}, normal, normal, 0, (i + .5f) * dx / n,
                        (j + .5f) * dy / n, 1, dx / n);
            auto byte = [](float f) { return uint8_t(std::clamp(f + .5f, 0.f, 255.f)); };
            int k = 3 * (j * n + i);
            rgb[k] = byte(c.x);
            rgb[k + 1] = byte(c.y);
            rgb[k + 2] = byte(c.z);
        }
}
} // namespace forge
