#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>

struct Config {
  int32_t dim;
  int32_t hidden_dim;
  int32_t n_layers;
  int32_t n_heads;
  int32_t n_kv_heads;
  int32_t vocab_size;
  int32_t seq_len;
};

static_assert(sizeof(Config) == 7 * sizeof(int32_t), "Config must be 28 tightly packed bytes");

struct TransformerWeights {
  std::span<const float> token_embedding_table;
  std::span<const float> rms_att_weight;
  std::span<const float> wq;
  std::span<const float> wk;
  std::span<const float> wv;
  std::span<const float> wo;
  std::span<const float> rms_ffn_weight;
  std::span<const float> w1;
  std::span<const float> w2;
  std::span<const float> w3;
  std::span<const float> rms_final_weight;
  std::span<const float> wcls;
};

struct LoadedModel {
  Config config{};
  bool shared_weights{true};
  TransformerWeights weights{};
  std::size_t mapped_floats{0};
};

inline LoadedModel parse_checkpoint(std::span<const std::byte> file_bytes) {
  if (file_bytes.size() < sizeof(Config)) {
    throw std::runtime_error("Checkpoint file smaller than Config header");
  }

  LoadedModel model{};
  std::memcpy(&model.config, file_bytes.data(), sizeof(Config));

  model.shared_weights = model.config.vocab_size > 0;
  model.config.vocab_size = std::abs(model.config.vocab_size);

  if (model.config.dim <= 0 || model.config.n_heads <= 0 || model.config.dim % model.config.n_heads != 0) {
    throw std::runtime_error("Invalid model dimensions in Config header");
  }

  const std::size_t weight_bytes = file_bytes.size() - sizeof(Config);
  if (weight_bytes % sizeof(float) != 0) {
    throw std::runtime_error("Checkpoint weight section is not 4-byte float aligned");
  }

  const auto* base = reinterpret_cast<const float*>(file_bytes.data() + sizeof(Config));
  const std::size_t total_floats = weight_bytes / sizeof(float);
  std::size_t offset = 0;

  auto take = [&](std::size_t count) -> std::span<const float> {
    if (offset + count > total_floats) {
      throw std::runtime_error("Checkpoint truncated while mapping weights");
    }

    std::span<const float> slice{base + offset, count};
    offset += count;
    return slice;
  };

  const auto dim = static_cast<std::size_t>(model.config.dim);
  const auto hidden_dim = static_cast<std::size_t>(model.config.hidden_dim);
  const auto n_layers = static_cast<std::size_t>(model.config.n_layers);
  const auto n_heads = static_cast<std::size_t>(model.config.n_heads);
  const auto n_kv_heads = static_cast<std::size_t>(model.config.n_kv_heads);
  const auto vocab_size = static_cast<std::size_t>(model.config.vocab_size);
  const auto seq_len = static_cast<std::size_t>(model.config.seq_len);
  const auto head_size = dim / n_heads;

  auto& w = model.weights;
  w.token_embedding_table = take(vocab_size * dim);
  w.rms_att_weight = take(n_layers * dim);
  w.wq = take(n_layers * dim * (n_heads * head_size));
  w.wk = take(n_layers * dim * (n_kv_heads * head_size));
  w.wv = take(n_layers * dim * (n_kv_heads * head_size));
  w.wo = take(n_layers * (n_heads * head_size) * dim);
  w.rms_ffn_weight = take(n_layers * dim);
  w.w1 = take(n_layers * dim * hidden_dim);
  w.w2 = take(n_layers * hidden_dim * dim);
  w.w3 = take(n_layers * dim * hidden_dim);
  w.rms_final_weight = take(dim);

  static_cast<void>(take(seq_len * head_size / 2));
  static_cast<void>(take(seq_len * head_size / 2));

  w.wcls = model.shared_weights ? w.token_embedding_table : take(vocab_size * dim);
  model.mapped_floats = offset;

  return model;
}
