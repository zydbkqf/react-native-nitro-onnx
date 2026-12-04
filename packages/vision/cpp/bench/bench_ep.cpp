#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <iostream>
#include <map>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include <sys/resource.h>

#include "nitro_onnx/core/ep.hpp"
#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/core/tensor.hpp"

namespace {

using Clock = std::chrono::steady_clock;

std::vector<std::uint8_t> readFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("cannot open " + path);
  }
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(file)),
                                   std::istreambuf_iterator<char>());
}

std::size_t maxRssKb() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    return 0;
  }
  // macOS reports bytes, Linux reports KiB.
#if defined(__APPLE__)
  return static_cast<std::size_t>(usage.ru_maxrss) / 1024;
#else
  return static_cast<std::size_t>(usage.ru_maxrss);
#endif
}

double percentile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) {
    return 0.0;
  }
  const double rank = p * static_cast<double>(sorted.size() - 1);
  const std::size_t low = static_cast<std::size_t>(rank);
  const std::size_t high = std::min(low + 1, sorted.size() - 1);
  const double weight = rank - static_cast<double>(low);
  return sorted[low] * (1.0 - weight) + sorted[high] * weight;
}

std::vector<std::int64_t> inputShape(const nitro_onnx::core::TensorInfo& info,
                                     const std::string& override) {
  if (!override.empty()) {
    std::vector<std::int64_t> shape;
    std::stringstream stream(override);
    std::string part;
    while (std::getline(stream, part, ',')) {
      shape.push_back(std::stoll(part));
    }
    return shape;
  }
  std::vector<std::int64_t> shape = info.shape;
  for (std::int64_t& dim : shape) {
    if (dim <= 0) {
      dim = 1;  // a benchmark needs a concrete shape; 1 keeps dynamic models loadable
    }
  }
  return shape;
}

const char* dtypeName(nitro_onnx::core::DType dtype) {
  switch (dtype) {
    case nitro_onnx::core::DType::Float32: return "float32";
    case nitro_onnx::core::DType::Float16: return "float16";
    case nitro_onnx::core::DType::Int32: return "int32";
    case nitro_onnx::core::DType::UInt8: return "uint8";
    default: return "other";
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0]
              << " <model.onnx> [iterations] [provider] [shape e.g. 1,3,640,640]\n";
    return 2;
  }
  const std::string modelPath = argv[1];
  const int iterations = argc >= 3 ? std::max(1, std::atoi(argv[2])) : 20;
  const std::string provider = argc >= 4 ? argv[3] : "";
  const std::string shapeOverride = argc >= 5 ? argv[4] : "";

  auto model = readFile(modelPath);

  nitro_onnx::core::SessionOptions options;
  options.optimization = nitro_onnx::core::Optimization::All;
  if (!provider.empty()) {
    options.executionProviders.push_back(nitro_onnx::core::EpPreference{provider, false, {}});
  }

  const auto providers = nitro_onnx::core::listProviders();
  std::cout << "model=" << modelPath << "\n";
  std::cout << "requested_provider=" << (provider.empty() ? "default(cpu)" : provider) << "\n";
  for (const auto& info : providers) {
    std::cout << "provider=" << info.name << " available=" << (info.available ? "yes" : "no")
              << (info.reason.empty() ? "" : (" reason=" + info.reason)) << "\n";
  }

  const auto createStart = Clock::now();
  nitro_onnx::core::Session session(model.data(), model.size(), options);
  const double createMs =
      std::chrono::duration<double, std::milli>(Clock::now() - createStart).count();
  std::cout << "session_create_ms=" << createMs << "\n";
  std::cout << "active_providers=";
  for (std::size_t i = 0; i < session.activeProviders().size(); ++i) {
    std::cout << (i == 0 ? "" : ",") << session.activeProviders()[i];
  }
  std::cout << "\n";

  const auto& inputs = session.metadata().inputs;
  if (inputs.empty()) {
    std::cerr << "model has no inputs\n";
    return 1;
  }
  std::cout << "input=" << inputs.front().name << " dtype=" << dtypeName(inputs.front().dtype)
            << " shape=";
  for (std::size_t i = 0; i < inputs.front().shape.size(); ++i) {
    std::cout << (i == 0 ? "" : ",") << inputs.front().shape[i];
  }
  std::cout << "\n";
  if (inputs.front().dtype != nitro_onnx::core::DType::Float32) {
    std::cerr << "benchmark currently fills float32 inputs only\n";
    return 3;
  }
  const auto shape = inputShape(inputs.front(), shapeOverride);
  std::size_t count = 1;
  for (std::int64_t dim : shape) {
    count *= static_cast<std::size_t>(dim);
  }
  std::vector<float> data(count, 0.0f);
  auto makeInput = [&]() {
    std::vector<nitro_onnx::core::Tensor> tensors;
    tensors.push_back(nitro_onnx::core::Tensor::fromData(
        data.data(), count * sizeof(float), shape, nitro_onnx::core::DType::Float32));
    return tensors;
  };

  auto printOutput = [](const std::vector<nitro_onnx::core::Tensor>& tensors) {
    double sum = 0.0;
    double squares = 0.0;
    std::size_t values = 0;
    for (const auto& tensor : tensors) {
      if (tensor.dtype() != nitro_onnx::core::DType::Float32) {
        continue;
      }
      const auto* data = static_cast<const float*>(tensor.data());
      const std::size_t n = tensor.byteSize() / sizeof(float);
      for (std::size_t i = 0; i < n; ++i) {
        sum += data[i];
        squares += static_cast<double>(data[i]) * data[i];
      }
      values += n;
    }
    std::cout << "output_values=" << values << " output_sum=" << sum
              << " output_l2=" << std::sqrt(squares) << "\n";
  };

  const auto firstStart = Clock::now();
  auto output = session.run({inputs.front().name}, makeInput(), {});
  const double firstMs =
      std::chrono::duration<double, std::milli>(Clock::now() - firstStart).count();
  std::cout << "first_inference_ms=" << firstMs << " output_tensors=" << output.size() << "\n";
  printOutput(output);

  const int warmups = 3;
  std::vector<double> warm;
  for (int i = 0; i < warmups; ++i) {
    const auto start = Clock::now();
    output = session.run({inputs.front().name}, makeInput(), {});
    warm.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  std::cout << "warmup_mean_ms="
            << std::accumulate(warm.begin(), warm.end(), 0.0) / static_cast<double>(warm.size())
            << "\n";

  std::vector<double> samples;
  samples.reserve(static_cast<std::size_t>(iterations));
  for (int i = 0; i < iterations; ++i) {
    const auto start = Clock::now();
    output = session.run({inputs.front().name}, makeInput(), {});
    samples.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  std::sort(samples.begin(), samples.end());
  const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
  std::cout << "iterations=" << iterations << "\n";
  std::cout << "mean_ms=" << mean << "\n";
  std::cout << "p50_ms=" << percentile(samples, 0.50) << "\n";
  std::cout << "p95_ms=" << percentile(samples, 0.95) << "\n";
  std::cout << "min_ms=" << samples.front() << "\n";
  std::cout << "max_ms=" << samples.back() << "\n";
  std::cout << "peak_rss_kb=" << maxRssKb() << "\n";
  return 0;
}
