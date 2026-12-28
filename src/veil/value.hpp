#pragma once
#include <algorithm>
#include <cmath>

namespace cm::wild01 {
struct Value {
    float neither = 1.f, fix = 0.f, spoil = 0.f;
    float aim[16]{};  // Shares of correction mass. aim[0] always zero.
    float gain() const { return fix - spoil; }
};

// Only for models trained using value.objective. Return neutral on failure.
inline Value decode(const float (&y)[16][2], int n) {
    if (n < 2 || n > 16) return {};
    float peak = 0.f;
    for (int j = 0; j < n; ++j) {
        if (!std::isfinite(y[j][1])) return {};
        peak = std::max(peak, y[j][1]);
    }
    Value out;
    out.neither = std::exp(-peak);
    out.spoil = std::exp(y[0][1] - peak);
    const float inv = 1.f / (n - 1);
    for (int j = 1; j < n; ++j) {
        out.aim[j] = std::exp(y[j][1] - peak) * inv;
        out.fix += out.aim[j];
    }
    const float scale = 1.f / (out.neither + out.fix + out.spoil);
    out.neither *= scale;
    out.spoil *= scale;
    out.fix *= scale;
    for (int j = 1; j < n; ++j) out.aim[j] *= scale;
    return out;
}
}  // namespace cm::wild01
