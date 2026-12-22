#include "platform/materialized_dir.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <unistd.h>

#include "TabularErrors.hpp"
#include "package/path_safety.hpp"
#include "platform/absolute_file.hpp"

namespace nitro::onnx::tabular::platform {

namespace {

std::atomic<unsigned> sessionCounter{0};

}  // namespace

std::shared_ptr<MaterializedDir> MaterializedDir::create(const std::string& cacheRoot) {
  std::error_code ec;
  const unsigned index = sessionCounter.fetch_add(1);
  const std::string root = joinRoot(cacheRoot,
                                    "nni-tabular-" + std::to_string(getpid()) + "-" +
                                        std::to_string(index));
  std::filesystem::create_directories(root, ec);
  if (ec) {
    throw TabularException(TabularErrorCode::ModelLoadFailed,
                           "cannot create session cache directory: " + root);
  }
  return std::shared_ptr<MaterializedDir>(new MaterializedDir(std::move(root)));
}

MaterializedDir::MaterializedDir(std::string root) : root_(std::move(root)) {}

MaterializedDir::~MaterializedDir() {
  std::error_code ec;
  std::filesystem::remove_all(root_, ec);
  // Best-effort cleanup: a missing/locked root is not something the session
  // could act on after unload.
}

std::string MaterializedDir::materialize(const std::string& relPath,
                                         const std::string& bytes) {
  package::requireSafePackagePath(relPath);

  const std::string target = joinRoot(root_, relPath);
  std::filesystem::path targetPath(target);
  std::error_code ec;
  std::filesystem::create_directories(targetPath.parent_path(), ec);
  if (ec) {
    throw TabularException(TabularErrorCode::ModelLoadFailed,
                           "cannot create cache directory for " + relPath);
  }

  const std::string tmp = target + ".tmp-" + std::to_string(sessionCounter.fetch_add(1));
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      throw TabularException(TabularErrorCode::ModelLoadFailed,
                             "cannot write cache copy for " + relPath);
    }
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
      throw TabularException(TabularErrorCode::ModelLoadFailed,
                             "failed to write cache copy for " + relPath);
    }
  }

  std::filesystem::rename(tmp, targetPath, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    throw TabularException(TabularErrorCode::ModelLoadFailed,
                           "cannot publish cache copy for " + relPath);
  }
  return target;
}

}  // namespace nitro::onnx::tabular::platform
