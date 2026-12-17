#include "mmap_file.hpp"
#include "model.hpp"
#include "transformer.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <new>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace {
  bool g_track_allocs = false;
  std::size_t g_alloc_count = 0;
  std::size_t g_alloc_bytes = 0;
}

void* operator new(std::size_t size) {
  if (g_track_allocs) {
    ++g_alloc_count;
    g_alloc_bytes += size;
  }

  if (void* ptr = std::malloc(size == 0 ? 1 : size)) {
    return ptr;
  }
  throw std::bad_alloc();
}

void operator delete(void* ptr) noexcept {
  std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
  std::free(ptr);
}

struct BenchStats {
  double mean_ms{0.0};
  double p50_ms{0.0};
  double p99_ms{0.0};
  double tok_per_sec{0.0};
  std::size_t total_allocs{0};
  std::size_t total_bytes{0};
};

int32_t argmax(std::span<const float> v) noexcept {
  std::size_t best = 0;
  for (std::size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[best]) {
      best = i;
    }
  }

  return static_cast<int32_t>(best);
}

BenchStats compute_stats(std::vector<double>& latencies_ms, std::size_t total_allocs, std::size_t total_bytes) {
  const double sum_ms = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
  std::sort(latencies_ms.begin(), latencies_ms.end());

  const std::size_t n = latencies_ms.size();
  BenchStats s{};
  s.mean_ms = sum_ms / static_cast<double>(n);
  s.p50_ms = latencies_ms[n / 2];
  s.p99_ms = latencies_ms[(n * 99) / 100];
  s.tok_per_sec = 1000.0 / s.mean_ms;
  s.total_allocs = total_allocs;
  s.total_bytes = total_bytes;

  return s;
}

int main(int argc, char* argv[]) {

  const std::string checkpoint_path = (argc > 1) ? argv[1] : "weights/stories15M.bin";
  constexpr std::size_t kTokensPerPass = 200;
  constexpr std::size_t kPasses = 5;
  constexpr std::size_t kTotalTokens = kTokensPerPass * kPasses;

  try {
    MmapFile file(checkpoint_path);
    LoadedModel model = parse_checkpoint(file.bytes());
    Transformer transformer(model);

    int32_t tok = 1;
    for (std::size_t pos = 0; pos < 32; ++pos) {
      tok = argmax(transformer.forward(tok, pos));
    }

    std::vector<double> prealloc_ms;
    std::vector<double> dynamic_ms;
    prealloc_ms.reserve(kTotalTokens);
    dynamic_ms.reserve(kTotalTokens);

    std::vector<int32_t> prealloc_tokens;
    std::vector<int32_t> dynamic_tokens;
    prealloc_tokens.reserve(kTokensPerPass);
    dynamic_tokens.reserve(kTokensPerPass);

    g_alloc_count = 0;
    g_alloc_bytes = 0;
    for (std::size_t pass = 0; pass < kPasses; ++pass) {
      int32_t token = 1;
      for (std::size_t pos = 0; pos < kTokensPerPass; ++pos) {
        g_track_allocs = true;
        const auto t0 = std::chrono::steady_clock::now();
        std::span<const float> logits = transformer.forward(token, pos);
        const auto t1 = std::chrono::steady_clock::now();
        g_track_allocs = false;

        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        prealloc_ms.push_back(ms);
        token = argmax(logits);
        if (pass == 0) {
          prealloc_tokens.push_back(token);
        }
      }
    }
    const BenchStats pre = compute_stats(prealloc_ms, g_alloc_count, g_alloc_bytes);

    g_alloc_count = 0;
    g_alloc_bytes = 0;
    for (std::size_t pass = 0; pass < kPasses; ++pass) {
      int32_t token = 1;
      for (std::size_t pos = 0; pos < kTokensPerPass; ++pos) {
        g_track_allocs = true;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> logits = transformer.forward_dynamic(token, pos);
        const auto t1 = std::chrono::steady_clock::now();
        g_track_allocs = false;

        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        dynamic_ms.push_back(ms);
        token = argmax(logits);
        if (pass == 0) {
          dynamic_tokens.push_back(token);
        }
      }
    }
    const BenchStats dyn = compute_stats(dynamic_ms, g_alloc_count, g_alloc_bytes);

    const bool outputs_match = (prealloc_tokens == dynamic_tokens);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Benchmark: Pre-Allocated vs. Dynamic Heap (" << kTotalTokens << " tokens, batch_size=1)\n";
    std::cout << "Output equivalence check: " << (outputs_match ? "PASS (bit-identical)" : "FAIL") << "\n\n";
    std::cout << "Mode          | Mean (ms) | p50 (ms) | p99 (ms) | tok/s | Allocs/tok | KB/tok\n";
    std::cout << "--------------|-----------|----------|----------|-------|------------|-------\n";
    std::cout << "Pre-allocated | " << std::setw(9) << pre.mean_ms
              << " | " << std::setw(8) << pre.p50_ms
              << " | " << std::setw(8) << pre.p99_ms
              << " | " << std::setw(7) << pre.tok_per_sec
              << " | " << std::setw(10) << (pre.total_allocs / kTotalTokens)
              << " | " << std::setw(6) << (static_cast<double>(pre.total_bytes) / kTotalTokens / 1024.0)
              << "\n";
    std::cout << "Dynamic heap  | " << std::setw(9) << dyn.mean_ms
              << " | " << std::setw(8) << dyn.p50_ms
              << " | " << std::setw(8) << dyn.p99_ms
              << " | " << std::setw(7) << dyn.tok_per_sec
              << " | " << std::setw(10) << (dyn.total_allocs / kTotalTokens)
              << " | " << std::setw(6) << (static_cast<double>(dyn.total_bytes) / kTotalTokens / 1024.0)
              << "\n";
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }

  return 0;
}
