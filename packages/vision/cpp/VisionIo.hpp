#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace margelo::nitro::onnx::vision {

// One read policy for model files and image files: a byte sequence or a path,
// never a half-read stream. A zero-byte image is a caller bug, not a frame.
inline std::vector<std::uint8_t> readFileBytes(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot open file: " + path);
  }
  input.seekg(0, std::ios::end);
  const std::streamoff size = input.tellg();
  if (size <= 0) {
    throw std::runtime_error("file is empty: " + path);
  }
  input.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (!input.read(reinterpret_cast<char*>(bytes.data()), size)) {
    throw std::runtime_error("cannot read file: " + path);
  }
  return bytes;
}

}  // namespace margelo::nitro::onnx::vision
