#pragma once

#include "kernels.hpp"
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <stdexcept>
#include <vector>

struct RunState {
  std::vector<float> x;
  std::vector<float> xb;
  std::vector<float> xb2;
  std::vector<float> hb;
  std::vector<float> hb2;
  std::vector<float> q;
  std::vector<float> att;
  std::vector<float> logits;
  std::vector<float> key_cache;
  std::vector<float> value_cache;

  explicit RunState(const Config& c) {
    const auto dim = static_cast<std::size_t>(c.dim);
    const auto hidden_dim = static_cast<std::size_t>(c.hidden_dim);
    const auto n_layers = static_cast<std::size_t>(c.n_layers);
    const auto n_heads = static_cast<std::size_t>(c.n_heads);
    const auto n_kv_heads = static_cast<std::size_t>(c.n_kv_heads);
    const auto vocab_size = static_cast<std::size_t>(c.vocab_size);
    const auto seq_len = static_cast<std::size_t>(c.seq_len);
    const auto kv_dim = (dim * n_kv_heads) / n_heads;

    x.resize(dim);
    xb.resize(dim);
    xb2.resize(dim);
    hb.resize(hidden_dim);
    hb2.resize(hidden_dim);
    q.resize(dim);
    att.resize(n_heads * seq_len);
    logits.resize(vocab_size);
    key_cache.resize(n_layers * seq_len * kv_dim);
    value_cache.resize(n_layers * seq_len * kv_dim);
  }
};

class Transformer {
  public:
    explicit Transformer(const LoadedModel& model) : config_(model.config), weights_(model.weights), state_(model.config) {}

    std::span<const float> forward(int32_t token, std::size_t pos) {
      const auto dim = static_cast<std::size_t>(config_.dim);
      const auto hidden_dim = static_cast<std::size_t>(config_.hidden_dim);
      const auto n_layers = static_cast<std::size_t>(config_.n_layers);
      const auto n_heads = static_cast<std::size_t>(config_.n_heads);
      const auto n_kv_heads = static_cast<std::size_t>(config_.n_kv_heads);
      const auto vocab_size = static_cast<std::size_t>(config_.vocab_size);
      const auto seq_len = static_cast<std::size_t>(config_.seq_len);

      if (token < 0 || static_cast<std::size_t>(token) >= vocab_size) {
        throw std::out_of_range("Token ID out of vocab range");
      }

      if (pos >= seq_len) {
        throw std::out_of_range("Pos exceeds model seq_len");
      }

      const std::size_t head_size = dim / n_heads;
      const std::size_t kv_dim = (dim * n_kv_heads) / n_heads;
      const std::size_t kv_mul = n_heads / n_kv_heads;
      const float inv_sqrt_head = 1.0f / std::sqrt(static_cast<float>(head_size));

      const float* content_row = weights_.token_embedding_table.data() + static_cast<std::size_t>(token) * dim;
      std::copy_n(content_row, dim, state_.x.data());

      for (std::size_t l = 0; l < n_layers; ++l) {
        kernels::rmsnorm(state_.xb, state_.x, weights_.rms_att_weight.subspan(l * dim, dim));

        const std::size_t loff = l * seq_len * kv_dim;
        std::span<float> k_cur{state_.key_cache.data() + loff + pos * kv_dim, kv_dim};
        std::span<float> v_cur{state_.value_cache.data() + loff + pos * kv_dim, kv_dim};

        kernels::matmul(state_.q, state_.xb, weights_.wq.subspan(l * dim * dim, dim * dim));
        kernels::matmul(k_cur, state_.xb, weights_.wk.subspan(l * dim * kv_dim, dim * kv_dim));
        kernels::matmul(v_cur, state_.xb, weights_.wv.subspan(l * dim * kv_dim, dim * kv_dim));

        kernels::rope(state_.q, k_cur, pos, head_size);

        for (std::size_t h = 0; h < n_heads; ++h) {
          const float* q_h = state_.q.data() + h * head_size;
          std::span<float> att_h{state_.att.data() + h * seq_len, pos + 1};
          const std::size_t kv_head = h / kv_mul;

          for (std::size_t t = 0; t <= pos; ++t) {
            const float* k_t = state_.key_cache.data() + loff + t * kv_dim + kv_head * head_size;

            float score = 0.0f;
            for (std::size_t i = 0; i < head_size; ++i) {
              score += q_h[i] * k_t[i];
            }
            att_h[t] = score * inv_sqrt_head;
          }

          kernels::softmax(att_h);

          float* xb_h = state_.xb.data() + h * head_size;
          std::fill_n(xb_h, head_size, 0.0f);
          for (std::size_t t = 0; t <= pos; ++t) {
            const float* v_t = state_.value_cache.data() + loff + t * kv_dim + kv_head * head_size;

            const float a = att_h[t];
            for (std::size_t i = 0; i < head_size; ++i) {
              xb_h[i] += a * v_t[i];
            }
          }
        }

        kernels::matmul(state_.xb2, state_.xb, weights_.wo.subspan(l * dim * dim, dim * dim));
        for (std::size_t i = 0; i < dim; ++i) {
          state_.x[i] += state_.xb2[i];
        }

        kernels::rmsnorm(state_.xb, state_.x, weights_.rms_ffn_weight.subspan(l * dim, dim));

        kernels::matmul(state_.hb, state_.xb, weights_.w1.subspan(l * dim * hidden_dim, dim * hidden_dim));
        kernels::matmul(state_.hb2, state_.xb, weights_.w3.subspan(l * dim * hidden_dim, dim * hidden_dim));
        kernels::swiglu(state_.hb, state_.hb2);
        kernels::matmul(state_.xb, state_.hb, weights_.w2.subspan(l * hidden_dim * dim, hidden_dim * dim));

        for (std::size_t i = 0; i < dim; ++i) {
          state_.x[i] += state_.xb[i];
        }
      }

      kernels::rmsnorm(state_.x, state_.x, weights_.rms_final_weight);
      kernels::matmul(state_.logits, state_.x, weights_.wcls);

      return state_.logits;
    }

    const Config& config() const noexcept { return config_; }

  private:
    Config config_;
    TransformerWeights weights_;
    RunState state_;
};
