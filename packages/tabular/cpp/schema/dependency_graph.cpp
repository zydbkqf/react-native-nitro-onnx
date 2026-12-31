#include "schema/dependency_graph.hpp"

#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "TabularErrors.hpp"

namespace nitro::onnx::tabular::schema {

namespace {

[[noreturn]] void reject(TabularErrorCode code, const std::string& message) {
  throw TabularException(code, "schema: " + message);
}

// The refs a feature depends on. Legacy `source` names raw columns; the new
// `inputs` array carries an explicit kind per reference (design §5.10).
std::vector<FeatureRef> depsOf(const ContinuousFeature& feature) {
  std::vector<FeatureRef> out;
  if (feature.inputs) {
    out = *feature.inputs;
  } else {
    for (const auto& source : feature.source) {
      out.push_back(FeatureRef{RefKind::Column, source});
    }
  }
  return out;
}

// Batch-scope operators resolve over the combined sequence in a fixed pass
// order (share -> window -> period); their outputs are not visible to other
// nodes, so a batch-scope feature cannot be referenced as a dependency (§5.10).
bool isBatchOp(const std::string& op) {
  return op == "share" || op.rfind("rolling_", 0) == 0 || op == "cumsum" ||
         op == "trend_slope" || op == "yoy" || op == "mom" || op == "lag";
}

}  // namespace

std::vector<std::string> topologicalOrder(const TabularSchema& schema) {
  const auto& features = schema.continuous;
  const size_t n = features.size();

  std::unordered_map<std::string, size_t> index;
  std::unordered_set<std::string> categoricalNames;
  for (const auto& feature : schema.categorical) categoricalNames.insert(feature.name);

  for (size_t i = 0; i < n; ++i) {
    if (!index.insert({features[i].name, i}).second) {
      reject(TabularErrorCode::ConfigInvalid,
             "feature \"" + features[i].name + "\" is declared more than once");
    }
  }

  // Edge: dependency -> dependent. A `column` ref is an external input and is
  // not a DAG node, so it adds no edge.
  std::vector<std::vector<size_t>> adjacency(n);
  std::vector<size_t> indegree(n, 0);

  for (size_t i = 0; i < n; ++i) {
    const auto& feature = features[i];
    std::unordered_set<std::string> seen;
    for (const auto& ref : depsOf(feature)) {
      const std::string key = (ref.kind == RefKind::Feature ? "feature:" : "column:") + ref.name;
      if (!seen.insert(key).second) {
        reject(TabularErrorCode::ConfigInvalid,
               "feature \"" + feature.name + "\" depends on \"" + ref.name + "\" more than once");
      }
      if (ref.kind == RefKind::Column) continue;

      const auto it = index.find(ref.name);
      if (it == index.end()) {
        if (categoricalNames.count(ref.name)) {
          reject(TabularErrorCode::FeatureDependencyUnsupported,
                 "feature \"" + feature.name + "\" references categorical feature \"" + ref.name +
                     "\"; cross-type references are not supported");
        }
        reject(TabularErrorCode::ConfigInvalid,
               "feature \"" + feature.name + "\" references undeclared feature \"" + ref.name + "\"");
      }
      const size_t dependency = it->second;
      if (dependency == i) {
        reject(TabularErrorCode::FeatureDependencyCycle,
               "feature \"" + feature.name + "\" references itself");
      }
      if (isBatchOp(features[dependency].op)) {
        reject(TabularErrorCode::FeatureDependencyUnsupported,
               "feature \"" + feature.name + "\" references batch-scope feature \"" +
                   ref.name + "\"; only single-row features may be dependencies");
      }
      adjacency[dependency].push_back(i);
      ++indegree[i];
    }
  }

  // Kahn's algorithm; among ready nodes the lowest declaration index wins, so
  // the declaration order is the stable tie-breaker.
  std::vector<size_t> ready;
  for (size_t i = 0; i < n; ++i) {
    if (indegree[i] == 0) ready.push_back(i);
  }

  std::vector<size_t> placed;
  std::vector<std::string> order;
  while (!ready.empty()) {
    std::sort(ready.begin(), ready.end());
    const size_t current = ready.front();
    ready.erase(ready.begin());
    placed.push_back(current);
    order.push_back(features[current].name);
    for (const size_t next : adjacency[current]) {
      if (--indegree[next] == 0) ready.push_back(next);
    }
  }

  if (placed.size() < n) {
    const std::unordered_set<size_t> placedSet(placed.begin(), placed.end());
    // Three-color DFS over the unplaced nodes to recover a concrete cycle path.
    enum Color { White, Gray, Black };
    std::vector<Color> color(n, White);
    std::vector<size_t> stack;
    std::vector<size_t> cycle;
    bool found = false;

    std::function<void(size_t)> dfs = [&](size_t node) {
      if (found) return;
      color[node] = Gray;
      stack.push_back(node);
      for (const size_t next : adjacency[node]) {
        if (color[next] == Gray) {
          const auto start = std::find(stack.begin(), stack.end(), next);
          cycle.assign(start, stack.end());
          cycle.push_back(next);
          found = true;
          return;
        }
        if (color[next] == White) dfs(next);
        if (found) return;
      }
      stack.pop_back();
      color[node] = Black;
    };

    for (size_t i = 0; i < n && !found; ++i) {
      if (!placedSet.count(i) && color[i] == White) dfs(i);
    }

    std::string path;
    for (size_t k = 0; k < cycle.size(); ++k) {
      if (k != 0) path += " -> ";
      path += features[cycle[k]].name;
    }
    reject(TabularErrorCode::FeatureDependencyCycle, "feature dependency cycle: " + path);
  }

  return order;
}

}  // namespace nitro::onnx::tabular::schema
