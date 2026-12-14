#include "mmap_file.hpp"
#include "model.hpp"
#include "kernels.hpp"
#include "tokenizer.hpp"
#include "transformer.hpp"

#include <iostream>
#include <string>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <random>
#include <span>
#include <vector>

class Sampler {
  public:
    Sampler(std::size_t vocab_size, float temperature, float top_p, uint64_t seed) : temperature_(temperature), top_p_(top_p), rng_(seed), probs_(vocab_size), candidates_(vocab_size) {}

    int32_t sample(std::span<const float> logits) {
      if (temperature_ <= 0.0f) {
        return argmax(logits);
      }

      const std::size_t n = logits.size();
      const float inv_temp = 1.0f / temperature_;
      for (std::size_t i = 0; i < n; ++i) {
        probs_[i] = logits[i] * inv_temp;
      }
      kernels::softmax(probs_);

      const float coin = dist_(rng_);
      if (top_p_ < 0.0f || top_p_ >= 1.0f) {
        return sample_mult(probs_, coin);
      }
      return sample_topp(probs_, top_p_, coin);
    }

  private:
    struct ProbIndex {
      float prob;
      int32_t index;
    };

    static int32_t argmax(std::span<const float> v) noexcept {
      std::size_t best = 0;
      for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) {
          best = i;
        }
      }

      return static_cast<int32_t>(best);
    }

    static int32_t sample_mult(std::span<const float> probs, float coin) noexcept {
      float cdf = 0.0f;
      for (std::size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (coin < cdf) {
          return static_cast<int32_t>(i);
        }
      }
      return static_cast<int32_t>(probs.size() - 1);
    }

    int sample_topp(std::span<const float> probs, float top_p, float coin) {
      const std::size_t n = probs.size();
      const float cutoff = (1.0f - top_p) / static_cast<float>(n - 1);

      std::size_t n_cand = 0;
      for (std::size_t i = 0; i < n; ++i) {
        if (probs[i] >= cutoff) {
          candidates_[n_cand++] = {probs[i], static_cast<int32_t>(i)};
        }
      }

      std::sort(candidates_.begin(), candidates_.begin() + static_cast<std::ptrdiff_t>(n_cand), [](const ProbIndex& a, const ProbIndex& b) { return a.prob > b.prob; });

      float cumulative = 0.0f;
      std::size_t last_idx = n_cand - 1;
      for (std::size_t i = 0; i < n_cand; ++i) {
        cumulative += candidates_[i].prob;
        if (cumulative > top_p) {
          last_idx = i;
          break;
        }
      }

      const float target = coin * cumulative;
      float cdf = 0.0f;
      for (std::size_t i = 0; i <= last_idx; ++i) {
        cdf += candidates_[i].prob;
        if (target < cdf) {
          return candidates_[i].index;
        }
      }

      return candidates_[last_idx].index;
    }

    float temperature_;
    float top_p_;
    std::mt19937_64 rng_;
    std::uniform_real_distribution<float> dist_{0.0f, 1.0f};
    std::vector<float> probs_;
    std::vector<ProbIndex> candidates_;
};

int main(int argc, char* argv[]) {
  const std::string checkpoint_path = (argc > 1) ? argv[1] : "weights/stories15M.bin";
  const std::string prompt = (argc > 2) ? argv[2] : "In a land far, far away";
  const float temperature = (argc > 3) ? std::stof(argv[3]) : 0.8f;
  const std::string tokenizer_path = "weights/tokenizer.bin";

  try {
    MmapFile file(checkpoint_path);
    LoadedModel model = parse_checkpoint(file.bytes());

    const auto& c = model.config;

    std::cout << "Loaded checkpoint: " << checkpoint_path << "\n"
              << "  File size: " << file.size() << " bytes\n"
              << "  dim: " << c.dim << "\n"
              << "  hidden_dim: " << c.hidden_dim << "\n"
              << "  n_layers: " << c.n_layers << "\n"
              << "  n_heads: " << c.n_heads << "\n"
              << "  n_kv_heads: " << c.n_kv_heads << "\n"
              << "  vocab_size: " << c.vocab_size << "\n"
              << "  seq_len: " << c.seq_len << "\n"
              << "  shared_weights: " << (model.shared_weights ? "true" : "false") << "\n"
              << "  mapped_floats: " << model.mapped_floats << "\n";

    Transformer transformer(model);
    Tokenizer tokenizer(tokenizer_path, static_cast<std::size_t>(c.vocab_size));

    const std::size_t steps = static_cast<std::size_t>(c.seq_len);
    const uint64_t seed = 42;
    Sampler sampler(static_cast<std::size_t>(c.vocab_size), temperature, 0.9f, seed);

    std::vector<int32_t> prompt_tokens = tokenizer.encode(prompt, true, false);
    if (prompt_tokens.empty()) {
      throw std::runtime_error("Prompt encoding produced 0 tokens");
    }

    int32_t token = prompt_tokens[0];
    std::size_t generated = 0;
    const auto start = std::chrono::steady_clock::now();

    for (std::size_t pos = 0; pos < steps; ++pos) {
      std::span<const float> logits = transformer.forward(token, pos);

      int32_t next = 0;
      if (pos + 1 < prompt_tokens.size()) {
        next = prompt_tokens[pos + 1];
      } else {
        next = sampler.sample(logits);
      }

      ++generated;

      if (next == 1 && pos + 1 >= prompt_tokens.size()) {
        break;
      }

      std::cout << tokenizer.decode(token, next) << std::flush;
      token = next;
    }

    const auto end = std::chrono::steady_clock::now();
    const double elapsed_sec = std::chrono::duration<double>(end - start).count();
    const double tok_per_sec = static_cast<double>(generated) / elapsed_sec;
    const double ms_per_tok = (elapsed_sec * 1000.0) / static_cast<double>(generated);

    std::cout << "\n\n[Generated " << generated << " tokens in " << std::fixed <<std::setprecision(2) << elapsed_sec << "s | " << tok_per_sec << " tok/s | " << ms_per_tok << " ms/tok]\n";
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }

  return 0;
}
