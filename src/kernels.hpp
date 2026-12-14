#pragma once

#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>

namespace kernels {

inline void rmsnorm(std::span<float> out, std::span<const float> x, std::span<const float> weight) {
  assert(out.size() == x.size() && x.size() == weight.size());
  const std::size_t n = x.size();

  float ss = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    ss += x[i] * x[i];
  }
  ss /= static_cast<float>(n);
  ss += 1e-5f;
  const float inv_rms = 1.0f / std::sqrt(ss);

  for (std::size_t i = 0; i < n; ++i) {
    out[i] = weight[i] * (inv_rms * x[i]);
  }
}

inline void softmax(std::span<float> x) {
  assert(!x.empty());
  const std::size_t n = x.size();

  float max_val = x[0];
  for (std::size_t i = 1; i < n; ++i) {
    if (x[i] > max_val) {
      max_val = x[i];
    }
  }

  float sum = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - max_val);
    sum += x[i];
  }

  const float inv_sum = 1.0f / sum;
  for (std::size_t i = 0; i < n; ++i) {
    x[i] *= inv_sum;
  }
}

inline void matmul(std::span<float> out, std::span<const float> x, std::span<const float> w) {
  const std::size_t d = out.size();
  const std::size_t n = x.size();
  assert(w.size() == d * n);

  for (std::size_t i = 0; i < d; ++i) {
    float val = 0.0f;
    const float* row = w.data() + i * n;
    for (std::size_t j = 0; j < n; ++j) {
      val += row[j] * x[j];
    }
    out[i] = val;
  }
}

inline void rope(std::span<float> q, std::span<float> k, std::size_t pos, std::size_t head_size) {
  const std::size_t dim = q.size();
  const std::size_t kv_dim = k.size();
  assert(dim % 2 == 0 && kv_dim % 2 == 0 && head_size % 2 == 0);

  for (std::size_t i = 0; i < dim; i += 2) {
    const std::size_t head_dim = i % head_size;
    const float freq = 1.0f / std::pow(10000.0f, static_cast<float>(head_dim) / static_cast<float>(head_size));
    const float angle = static_cast<float>(pos) * freq;
    const float cos_val = std::cos(angle);
    const float sin_val = std::sin(angle);

    const float q0 = q[i];
    const float q1 = q[i + 1];
    q[i] = q0 * cos_val - q1 * sin_val;
    q[i + 1] = q0 * sin_val + q1 * cos_val;

    if (i < kv_dim) {
      const float k0 = k[i];
      const float k1 = k[i + 1];
      k[i] = k0 * cos_val - k1 * sin_val;
      k[i + 1] = k0 * sin_val + k1 * cos_val;
    }
  }
}

inline void swiglu(std::span<float> hb, std::span<const float> hb2) {
  assert(hb.size() == hb2.size());
  for (std::size_t i = 0; i < hb.size(); ++i) {
    const float val = hb[i];
    const float silu = val / (1.0f + std::exp(-val));
    hb[i] = silu * hb2[i];
  }
}

} // namespace kernels
