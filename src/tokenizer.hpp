#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
  public:
    Tokenizer(const std::string& path, std::size_t vocab_size) : vocab_(vocab_size), scores_(vocab_size) {
      std::ifstream in(path, std::ios::binary);
      if (!in) {
        throw std::runtime_error("Failed to open tokenizer file: " + path);
      }

      if (!in.read(reinterpret_cast<char*>(&max_token_length_), sizeof(max_token_length_))) {
        throw std::runtime_error("Failed to read max_token_length from tokenizer");
      }

      token_to_id_.reserve(vocab_size);
      for (std::size_t i = 0; i < vocab_size; ++i) {
        float score = 0.0f;
        int32_t len = 0;
        if (!in.read(reinterpret_cast<char*>(&score), sizeof(score)) || !in.read(reinterpret_cast<char*>(&len), sizeof(len)) || len < 0) {
          throw std::runtime_error("Corrupted tokenizer enter at index " + std::to_string(i));
        }

        std::string piece(static_cast<std::size_t>(len), '\0');
        if (len > 0 && !in.read(piece.data(), len)) {
          throw std::runtime_error("Truncated tokenizer string at index " + std::to_string(i));
        }

        scores_[i] = score;
        vocab_[i] = std::move(piece);
        token_to_id_.emplace(vocab_[i], static_cast<int32_t>(i));
      }
    }

    std::vector<int32_t> encode(const std::string& text, bool bos = true, bool eos = false) const {
      std::vector<int32_t> tokens;
      if (bos) {
        tokens.push_back(1);
      }

      if (!text.empty()) {
        if (auto it = token_to_id_.find(" "); it != token_to_id_.end()) {
          tokens.push_back(it->second);
        }
      }

      std::string utf8_char;
      for (std::size_t i = 0; i < text.size(); ++i) {
        utf8_char.clear();
        utf8_char.push_back(text[i]);
        while (i + 1 < text.size() && (static_cast<unsigned char>(text[i + 1]) & 0xC0) == 0x80) {
          utf8_char.push_back(text[++i]);
        }

        if (auto it = token_to_id_.find(utf8_char); it != token_to_id_.end()) {
          tokens.push_back(it->second);
        } else {
          for (char ch : utf8_char) {
            tokens.push_back(static_cast<int32_t>(static_cast<unsigned char>(ch)) + 3);
          }
        }
      }

      std::string merged;
      merged.reserve(static_cast<std::size_t>(max_token_length_) * 2 + 2);

      while (tokens.size() >= 2) {
        float best_score = -std::numeric_limits<float>::infinity();
        int32_t best_id = -1;
        std::size_t best_idx = 0;

        for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
          merged.clear();
          merged.append(vocab_[static_cast<std::size_t>(tokens[i])]);
          merged.append(vocab_[static_cast<std::size_t>(tokens[i + 1])]);

          if (auto it = token_to_id_.find(merged); it != token_to_id_.end()) {
            const float score = scores_[static_cast<std::size_t>(it->second)];
            if (score > best_score) {
              best_score = score;
              best_id = it->second;
              best_idx = i;
            }
          }
        }

        if (best_id == -1) {
          break;
        }

        tokens[best_idx] = best_id;
        tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
      }

      if (eos) {
        tokens.push_back(2);
      }

      return tokens;
    }

    std::string decode(int32_t prev_token, int32_t token) const {
      if (token < 0 || static_cast<std::size_t>(token) >= vocab_.size()) {
        throw std::out_of_range("Token ID out of tokenizer range");
      }

      const std::string& piece = vocab_[static_cast<std::size_t>(token)];

      if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
        const int hi = hex_value(piece[3]);
        const int lo = hex_value(piece[4]);
        if (hi >= 0 && lo >= 0) {
          return std::string(1, static_cast<char>((hi << 4) | lo));
        }
      }

      if (prev_token == 1 && !piece.empty() && piece[0] == ' ') {
        return piece.substr(1);
      }

      return piece;
    }

  private:
    static int hex_value(char c) noexcept {
      if (c >= '0' && c <= '9') return c - '0';
      if (c >= 'a' && c <= 'f') return c - 'a' + 10;
      if (c >= 'A' && c <= 'F') return c - 'A' + 10;
      return -1;
    }

    int32_t max_token_length_{0};
    std::vector<std::string> vocab_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int32_t> token_to_id_;
};
