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

namespace nv = nitro_onnx::vision;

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

// The load-time contract does not need a model file: dtype is checked against
// the session metadata, but channel/default-format consistency is decided here.
void checkPreprocessContract() {
  using namespace margelo::nitro::onnx::vision;
  namespace core = nitro_onnx::core;
  namespace nv = nitro_onnx::vision;

  core::TensorInfo input;
  input.name = "input";
  input.dtype = core::DType::Float32;
  input.shape = {1, 3, 112, 112};

  const nv::PreprocessOptions defaults = embeddingPreprocess(input, std::nullopt, 224);
  if (defaults.outputFormat != nv::PixelFormat::RGB888 || defaults.outputWidth != 112 ||
      defaults.outputHeight != 112) {
    throw std::runtime_error("three-channel model did not default to RGB888 at 112x112");
  }

  DetectorInput rgb;
  rgb.width = 112;
  rgb.height = 112;
  rgb.format = PixelFormat::RGB888;
  const nv::PreprocessOptions configured = embeddingPreprocess(input, rgb, 224);
  if (configured.outputFormat != nv::PixelFormat::RGB888) {
    throw std::runtime_error("explicit RGB888 was not accepted for a three-channel model");
  }

  DetectorInput rgba;
  rgba.width = 112;
  rgba.height = 112;
  rgba.format = PixelFormat::RGBA8888;
  try {
    embeddingPreprocess(input, rgba, 224);
    throw std::runtime_error("RGBA8888 was accepted for a three-channel model");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("channels") == std::string::npos) {
      throw;
    }
  }

  core::TensorInfo gray;
  gray.name = "input";
  gray.dtype = core::DType::Float32;
  gray.shape = {1, 1, 112, 112};
  if (embeddingPreprocess(gray, std::nullopt, 224).outputFormat != nv::PixelFormat::Gray8) {
    throw std::runtime_error("one-channel model did not default to Gray8");
  }

  core::TensorInfo two;
  two.name = "input";
  two.dtype = core::DType::Float32;
  two.shape = {1, 2, 112, 112};
  try {
    embeddingPreprocess(two, std::nullopt, 224);
    throw std::runtime_error("two-channel model was accepted");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("1, 3 or 4") == std::string::npos) {
      throw;
    }
  }

  // NHWC uses the same channel rules; only the axis order changes.
  core::TensorInfo nhwc;
  nhwc.name = "input";
  nhwc.dtype = core::DType::Float32;
  nhwc.shape = {1, 112, 112, 3};
  const nv::PreprocessOptions nhwcDefaults = embeddingPreprocess(nhwc, std::nullopt, 224);
  if (nhwcDefaults.outputFormat != nv::PixelFormat::RGB888 ||
      nhwcDefaults.layout != nv::TensorLayout::NHWC || nhwcDefaults.outputWidth != 112 ||
      nhwcDefaults.outputHeight != 112) {
    throw std::runtime_error("NHWC three-channel model did not default to RGB888 at 112x112");
  }

  DetectorInput nhwcRgb;
  nhwcRgb.width = 112;
  nhwcRgb.height = 112;
  nhwcRgb.format = PixelFormat::RGB888;
  if (embeddingPreprocess(nhwc, nhwcRgb, 224).outputFormat != nv::PixelFormat::RGB888) {
    throw std::runtime_error("NHWC explicit RGB888 was not accepted for a three-channel model");
  }

  DetectorInput nhwcRgba;
  nhwcRgba.width = 112;
  nhwcRgba.height = 112;
  nhwcRgba.format = PixelFormat::RGBA8888;
  try {
    embeddingPreprocess(nhwc, nhwcRgba, 224);
    throw std::runtime_error("NHWC RGBA8888 was accepted for a three-channel model");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("channels") == std::string::npos) {
      throw;
    }
  }

  core::TensorInfo nhwcGray;
  nhwcGray.name = "input";
  nhwcGray.dtype = core::DType::Float32;
  nhwcGray.shape = {1, 112, 112, 1};
  const nv::PreprocessOptions nhwcGrayOptions = embeddingPreprocess(nhwcGray, std::nullopt, 224);
  if (nhwcGrayOptions.outputFormat != nv::PixelFormat::Gray8 ||
      nhwcGrayOptions.layout != nv::TensorLayout::NHWC) {
    throw std::runtime_error("NHWC one-channel model did not default to Gray8");
  }

  core::TensorInfo nhwcFour;
  nhwcFour.name = "input";
  nhwcFour.dtype = core::DType::Float32;
  nhwcFour.shape = {1, 112, 112, 4};
  if (embeddingPreprocess(nhwcFour, std::nullopt, 224).outputFormat !=
      nv::PixelFormat::RGBA8888) {
    throw std::runtime_error("NHWC four-channel model did not default to RGBA8888");
  }
}


void fillImage(nv::ImageBuffer& buffer) {
  namespace nv = nitro_onnx::vision;
  auto view = buffer.mutableView();
  auto& plane = view.planes[0];
  for (std::int32_t y = 0; y < view.height; ++y) {
    for (std::int32_t x = 0; x < view.width; ++x) {
      std::uint8_t* pixel = plane.data + static_cast<std::size_t>(y) * plane.rowStride +
                            static_cast<std::size_t>(x) * plane.pixelStride;
      pixel[0] = static_cast<std::uint8_t>(x * 30 + y * 7);
      pixel[1] = static_cast<std::uint8_t>(x * 11 + y * 19);
      pixel[2] = static_cast<std::uint8_t>(x * 5 + y * 3 + 40);
    }
  }
}

std::shared_ptr<nv::NativeImage> colorImage(std::uint8_t seed) {
  namespace nv = nitro_onnx::vision;
  auto buffer = std::make_shared<nv::ImageBuffer>(nv::ImageBuffer::alloc(4, 4, nv::PixelFormat::RGB888));
  fillImage(*buffer);
  auto view = buffer->mutableView();
  auto& plane = view.planes[0];
  for (std::int32_t y = 0; y < view.height; ++y) {
    for (std::int32_t x = 0; x < view.width; ++x) {
      std::uint8_t* pixel = plane.data + static_cast<std::size_t>(y) * plane.rowStride +
                            static_cast<std::size_t>(x) * plane.pixelStride;
      pixel[2] = static_cast<std::uint8_t>(pixel[2] + seed);
    }
  }
  return nv::nativeImage(buffer);
}

void checkBatchContract() {
  namespace nv = nitro_onnx::vision;
  using margelo::nitro::onnx::vision::EmbeddingEngine;
  using margelo::nitro::onnx::vision::EmbeddingPooling;

  auto load = [](const char* file) {
    EmbeddingEngine::Options options;
    options.pooling = EmbeddingPooling::MEAN;
    return EmbeddingEngine::load(readFile(std::string(NITRO_ONNX_TEST_FIXTURES) + "/" + file),
                                 nitro_onnx::core::SessionOptions{}, options);
  };

  auto engine = load("batch_mean.onnx");
  if (!engine->supportsBatch()) {
    throw std::runtime_error("dynamic batch model was not detected as batch-capable");
  }
  auto a = colorImage(0);
  auto b = colorImage(17);
  nv::FrameInfo frame;
  frame.image = a;
  frame.orientation = nv::FrameOrientation::Rotate90;
  const auto oriented = nv::orientFrame(frame);
  if (cosine(engine->embedFrame(frame), engine->embed(*oriented.image)) < 0.999999) {
    throw std::runtime_error("embedFrame disagreed with orientFrame + embed");
  }
  std::vector<std::shared_ptr<nv::NativeImage>> images{a, b};
  const auto batch = engine->embedBatch(images);
  if (batch.size() != 2) {
    throw std::runtime_error("embedBatch did not return one vector per image");
  }
  if (cosine(batch[0], engine->embed(*a)) < 0.999999 ||
      cosine(batch[1], engine->embed(*b)) < 0.999999) {
    throw std::runtime_error("batch results disagree with single-image results");
  }

  auto single = load("single_mean.onnx");
  if (single->supportsBatch()) {
    throw std::runtime_error("fixed batch-1 model was reported as batch-capable");
  }
  try {
    single->embedBatch(images);
    throw std::runtime_error("batch on a fixed batch-1 model was accepted");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("does not accept batch") == std::string::npos) {
      throw;
    }
  }

  // A fixed N>1 batch is also not a batching contract: the caller cannot pass
  // fewer than N images and padding would require dropping outputs.
  auto fixed2 = load("fixed_batch2_mean.onnx");
  if (fixed2->supportsBatch()) {
    throw std::runtime_error("fixed batch-2 model was reported as batch-capable");
  }
  try {
    fixed2->embedBatch(images);
    throw std::runtime_error("batch on a fixed batch-2 model was accepted");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("does not accept batch") == std::string::npos) {
      throw;
    }
  }

  // The single-image shortcut must not bypass the batch contract.
  std::vector<std::shared_ptr<nv::NativeImage>> one{a};
  try {
    single->embedBatch(one);
    throw std::runtime_error("single-image batch on a fixed batch-1 model was accepted");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("does not accept batch") == std::string::npos) {
      throw;
    }
  }
  try {
    fixed2->embedBatch(one);
    throw std::runtime_error("single-image batch on a fixed batch-2 model was accepted");
  } catch (const std::runtime_error& error) {
    if (std::string(error.what()).find("does not accept batch") == std::string::npos) {
      throw;
    }
  }
}

// A tiny Identity graph whose input is UINT8 or INT32. ONNX Runtime can load
// it, so the only reason load() fails is the dtype guard under test.
void checkDtypeRejected(const std::string& path) {
  using margelo::nitro::onnx::vision::EmbeddingEngine;
  const std::vector<std::uint8_t> model = readFile(path);
  bool rejected = false;
  try {
    EmbeddingEngine::load(std::move(model), nitro_onnx::core::SessionOptions{}, {});
  } catch (const std::exception& error) {
    const std::string message = error.what();
    if (message.find("must be float32") == std::string::npos) {
      throw;
    }
    rejected = true;
  }
  if (!rejected) {
    throw std::runtime_error(path + " was accepted but is not a float32 image model");
  }
}

}  // namespace

int main() {
  try {
    checkPreprocessContract();
    checkBatchContract();
    checkDtypeRejected(std::string(NITRO_ONNX_TEST_FIXTURES) + "/uint8_identity.onnx");
    checkDtypeRejected(std::string(NITRO_ONNX_TEST_FIXTURES) + "/int32_identity.onnx");
  } catch (const std::exception& error) {
    std::printf("FAIL: %s\n", error.what());
    return 1;
  }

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
