#pragma once

#include <cstddef>
#include <fcntl.h>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

class MmapFile {
public:
  explicit MmapFile(const std::string &path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ == -1) {
      throw std::runtime_error("Failed to open file: " + path);
    }

    struct stat st{};
    if (::fstat(fd_, &st) == -1 || st.st_size <= 0) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("Failed to stat file or file is empty: " + path);
    }

    size_ = static_cast<std::size_t>(st.st_size);
    void *mapped = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("mmap failed for file: " + path);
    }

    data_ = static_cast<const std::byte *>(mapped);
  }

  ~MmapFile() { cleanup(); }

  MmapFile(const MmapFile &) = delete;
  MmapFile &operator=(const MmapFile &) = delete;

  MmapFile(MmapFile &&other) noexcept
      : fd_(std::exchange(other.fd_, -1)),
        data_(std::exchange(other.data_, nullptr)),
        size_(std::exchange(other.size_, 0)) {}

  MmapFile &operator=(MmapFile &&other) noexcept {
    if (this != &other) {
      cleanup();
      fd_ = std::exchange(other.fd_, -1);
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }

    return *this;
  }

  std::span<const std::byte> bytes() const noexcept { return {data_, size_}; }

  std::size_t size() const noexcept { return size_; }

private:
  void cleanup() noexcept {
    if (data_ != nullptr) {
      ::munmap(const_cast<std::byte *>(data_), size_);
      data_ = nullptr;
    }

    if (fd_ != -1) {
      ::close(fd_);
      fd_ = -1;
    }

    size_ = 0;
  }

  int fd_{-1};
  const std::byte *data_{nullptr};
  std::size_t size_{0};
};
