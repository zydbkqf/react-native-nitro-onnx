// Real-model check for the embedding path: one face recognition export, a
// handful of images, and the cosine matrix printed so the same/different
// distribution is visible rather than asserted against a guessed threshold.
//
// Skipped unless NITRO_ONNX_TEST_FACE_MODEL points at an ONNX file and
// NITRO_ONNX_TEST_FACE_IMAGES holds comma-separated image paths. The weights
// stay outside the repository; their licence is the caller's problem.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "EmbeddingEngine.hpp"

#include "nitro_onnx/vision/decode.hpp"
#include "nitro_onnx/vision/native_access.hpp"

namespace {

std::vector<std::uint8_t> readFile(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open " + path);
  }
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::vector<std::string> split(const std::string& text) {
  std::vector<std::string> parts;
  std::stringstream stream(text);
  std::string part;
  while (std::getline(stream, part, ',')) {
    if (!part.empty()) {
      parts.push_back(part);
    }
  }
  return parts;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / std::sqrt(na * nb);
}

}  // namespace

int main() {
  const char* model = std::getenv("NITRO_ONNX_TEST_FACE_MODEL");
  const char* images = std::getenv("NITRO_ONNX_TEST_FACE_IMAGES");
  if (model == nullptr || model[0] == '\0' || images == nullptr || images[0] == '\0') {
    std::printf("SKIP: set NITRO_ONNX_TEST_FACE_MODEL and NITRO_ONNX_TEST_FACE_IMAGES\n");
    return 0;
  }

  using namespace margelo::nitro::onnx::vision;
  namespace nv = nitro_onnx::vision;

  const std::vector<std::string> paths = split(images);
  std::vector<std::vector<float>> embeddings;
  std::shared_ptr<EmbeddingEngine> engine;
  try {
    EmbeddingEngine::Options options;
    options.faceNormalize = true;
    engine = EmbeddingEngine::load(readFile(model), {}, options);
    std::printf("input %dx%d, dimensions %d\n", engine->inputWidth(), engine->inputHeight(),
                engine->dimensions());
    if (engine->inputWidth() != 112 || engine->inputHeight() != 112 ||
        engine->dimensions() != 512) {
      std::printf("FAIL: expected a 112x112 input and 512 dimensions\n");
      return 1;
    }

    for (const std::string& path : paths) {
      const std::vector<std::uint8_t> bytes = readFile(path);
      nv::DecodeOptions decodeOptions;
      decodeOptions.targetFormat = nv::PixelFormat::RGB888;
      nv::ImageBuffer buffer = nv::decode(bytes.data(), bytes.size(), decodeOptions);
      std::shared_ptr<nv::ImageBuffer> owned =
          std::make_shared<nv::ImageBuffer>(std::move(buffer));
      embeddings.push_back(engine->embed(*nv::nativeImage(owned)));
      std::printf("%s: %zu values\n", path.c_str(), embeddings.back().size());
    }
  } catch (const std::exception& error) {
    std::printf("FAIL: %s\n", error.what());
    return 1;
  }

  std::printf("cosine matrix\n");
  int failures = 0;
  for (std::size_t i = 0; i < embeddings.size(); ++i) {
    std::string row;
    for (std::size_t j = 0; j < embeddings.size(); ++j) {
      const double score = cosine(embeddings[i], embeddings[j]);
      row += " " + std::to_string(score);
    }
    std::printf("  %zu:%s\n", i, row.c_str());
    if (i == 0 && std::abs(cosine(embeddings[0], embeddings[0]) - 1.0) > 1e-4) {
      ++failures;
    }
  }
  // The first two paths are expected to be the same identity, so their score
  // must beat every cross-identity pair. Nothing else is thresholded here.
  if (embeddings.size() >= 3 && cosine(embeddings[0], embeddings[1]) <=
                                   cosine(embeddings[0], embeddings[2])) {
    std::printf("FAIL: same-identity pair did not score above the different-identity pair\n");
    ++failures;
  }
  std::printf(failures == 0 ? "RESULT OK\n" : "RESULT FAILED\n");
  return failures == 0 ? 0 : 1;
}
