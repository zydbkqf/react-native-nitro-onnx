#pragma once

#include <memory>
#include <string>

namespace nitro::onnx::tabular::platform {

// Session-private, immutable materialization root (design §5.3 / §5.4).
//
// One directory per loaded session, created under the platform writable cache
// root. The session owns it through the shared_ptr kept on LoadedModelSession;
// unload / session destruction removes the whole tree. The caller never names a
// cache path and never reads inside it directly.
//
// M1 builds the core session from model bytes, so this root currently stages the
// verified external schemaSource copy and any later asset a native consumer
// needs a real path for. An absolute (writable) package is copied here before
// verification to close the TOCTOU window; read-only bundle / asset / resource
// sources are read straight into a byte snapshot and do not materialize.
class MaterializedDir {
 public:
  // Creates a uniquely named subdirectory under `cacheRoot`. Throws
  // ModelLoadFailed if the root cannot be created.
  static std::shared_ptr<MaterializedDir> create(const std::string& cacheRoot);

  ~MaterializedDir();

  MaterializedDir(const MaterializedDir&) = delete;
  MaterializedDir& operator=(const MaterializedDir&) = delete;

  const std::string& root() const { return root_; }

  // Writes `bytes` into `<root>/<safe relPath>` through a `.tmp-` side file and an
  // atomic rename, so a reader never sees a half-written file. Re-materializing
  // the same relPath replaces the prior copy. Throws ModelLoadFailed on an I/O
  // failure. Returns the on-disk copy path.
  std::string materialize(const std::string& relPath, const std::string& bytes);

 private:
  explicit MaterializedDir(std::string root);

  std::string root_;
};

}  // namespace nitro::onnx::tabular::platform
