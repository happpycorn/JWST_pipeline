// Kernels copied from N159 51B (lhe.cpp, spline.cpp); only the thread count is now an argument.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// Circular local histogram equalisation: 1024 bins, clip limit, linear blend.
extern "C" void disc(const uint16_t *p, const float *src, float *out, int h, int w, int r,
                     float clip, float blend, int threads) {
    const int pitch = w + 2 * r;
    std::vector<int> left, right;
    int count = 0;
    for (int j = -r; j <= r; j++) {
        int d = int(std::sqrt(double(r) * r - double(j) * j));
        left.push_back((j + r) * pitch + r - d);
        right.push_back((j + r) * pitch + r + d + 1);
        count += 2 * d + 1;
    }
    const float inv = 1.f / count, cap = clip * count / 1024.f;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int y = 0; y < h; y++) {
        alignas(64) int bins[1024] = {};
        const uint16_t *row = p + size_t(y) * pitch;
        for (int j = 0; j <= 2 * r; j++)
            for (int i = left[j]; i < right[j]; i++) bins[row[i]]++;
        for (int x = 0; x < w; x++) {
            const size_t idx = size_t(y) * w + x;
            const float q = std::clamp(src[idx] * 1023.f, 0.f, 1023.f);
            const int k = std::min(int(q), 1022);
            const float f = q - k;
            float lo = 0, tot = 0;
            #pragma omp simd reduction(+ : lo, tot)
            for (int i = 0; i < 1024; i++) {
                float a = std::min(float(bins[i]), cap);
                tot += a;
                lo += (i < k) ? a : 0;
            }
            const float a = std::min(float(bins[k]), cap), b = std::min(float(bins[k + 1]), cap);
            const float cdf = (lo + 0.5f * (a + f * (a + b)) + (count - tot) * ((q + .5f) / 1024.f)) * inv;
            out[idx] = src[idx] + blend * (cdf - src[idx]);
            if (x + 1 < w) {
                const uint16_t *col = row + x;
                for (int j = 0; j <= 2 * r; j++) {
                    bins[col[left[j]]]--;
                    bins[col[right[j]]]++;
                }
            }
        }
    }
}

static int mirror(int k, int n) { return k < 0 ? -k : k >= n ? 2 * n - 2 - k : k; }

// Undecimated B3 spline convolution. Symmetric extension matches REFLECT_101.
extern "C" void spline(const float *p, float *dst, int h, int w, int r, int threads) {
    #pragma omp parallel num_threads(threads)
    {
        std::vector<float> buf(w + 4 * r);
        #pragma omp for schedule(static)
        for (int i = 0; i < h; i++) {
            const float *a = p + size_t(mirror(i - 2 * r, h)) * w, *b = p + size_t(mirror(i - r, h)) * w,
                        *c = p + size_t(i) * w, *d = p + size_t(mirror(i + r, h)) * w,
                        *e = p + size_t(mirror(i + 2 * r, h)) * w;
            float *tmp = buf.data() + 2 * r, *out = dst + size_t(i) * w;
            #pragma omp simd
            for (int x = 0; x < w; x++)
                tmp[x] = ((a[x] + e[x]) * .0625f + (b[x] + d[x]) * .25f) + .375f * c[x];
            for (int k = 1; k <= 2 * r; k++) {
                tmp[-k] = tmp[k];
                tmp[w - 1 + k] = tmp[w - 1 - k];
            }
            #pragma omp simd
            for (int x = 0; x < w; x++)
                out[x] = ((tmp[x - 2 * r] + tmp[x + 2 * r]) * .0625f + (tmp[x - r] + tmp[x + r]) * .25f)
                         + .375f * tmp[x];
        }
    }
}
