#include "mmap_file.hpp"
#include "model.hpp"

#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
  const std::string checkpoint_path = (argc > 1) ? argv[1] : "weights/stories15M.bin";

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
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }

  return 0;
}
