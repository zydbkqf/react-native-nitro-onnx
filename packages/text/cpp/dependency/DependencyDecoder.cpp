#include "dependency/DependencyDecoder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace nitro::onnx::text {

namespace {

bool isUsable(float score) { return std::isfinite(score) && score > -std::numeric_limits<float>::infinity(); }

float scoreAt(const std::vector<float>& scores, size_t n, size_t row, size_t column) {
  return scores[row * (n + 1) + column];
}

/** Walking `from -> heads[from - 1] ...` reaches `to`, so adding `from -> to` closes a cycle. */
bool closesCycle(const std::vector<int32_t>& heads, int32_t from, int32_t to) {
  int32_t cursor = to;
  for (size_t step = 0; step <= heads.size() && cursor != 0; ++step) {
    if (cursor == from) return true;
    if (cursor < 0 || static_cast<size_t>(cursor) > heads.size()) return false;
    cursor = heads[static_cast<size_t>(cursor - 1)];
  }
  return false;
}

/** Best legal head for `row`, ignoring `row` itself; -1 when every candidate is unusable. */
int32_t bestLegalHead(const std::vector<float>& scores, size_t n, size_t row, size_t skipHead) {
  int32_t best = -1;
  float bestScore = -std::numeric_limits<float>::infinity();
  for (size_t column = 0; column <= n; ++column) {
    if (column == row + 1) continue;
    if (skipHead != 0 && column == skipHead) continue;
    const float score = scoreAt(scores, n, row, column);
    if (!isUsable(score)) continue;
    if (best < 0 || score > bestScore) {
      best = static_cast<int32_t>(column);
      bestScore = score;
    }
  }
  return best;
}

/** Second-best legal head score, used to pick the most uncertain node of a cycle. */
float secondBestScore(const std::vector<float>& scores, size_t n, size_t row, int32_t bestHead) {
  float second = -std::numeric_limits<float>::infinity();
  for (size_t column = 0; column <= n; ++column) {
    if (column == row + 1 || column == static_cast<size_t>(bestHead)) continue;
    const float score = scoreAt(scores, n, row, column);
    if (!isUsable(score)) continue;
    if (score > second) second = score;
  }
  return second;
}

/** Collects every node that sits on a cycle; empty when the graph is a forest. */
std::vector<int32_t> cycleMembers(const std::vector<int32_t>& heads) {
  const size_t n = heads.size();
  std::vector<int32_t> members;
  // 0 = unseen, 1 = on the current walk, 2 = done.
  std::vector<char> state(n, 0);
  for (size_t start = 0; start < n; ++start) {
    if (state[start] != 0) continue;
    std::vector<int32_t> path;
    int32_t cursor = static_cast<int32_t>(start) + 1;
    while (cursor != 0 && state[static_cast<size_t>(cursor - 1)] == 0) {
      state[static_cast<size_t>(cursor - 1)] = 1;
      path.push_back(cursor);
      cursor = heads[static_cast<size_t>(cursor - 1)];
    }
    if (cursor != 0 && state[static_cast<size_t>(cursor - 1)] == 1) {
      const auto begin = std::find(path.begin(), path.end(), cursor);
      for (auto it = begin; it != path.end(); ++it) {
        members.push_back(*it);
      }
    }
    for (int32_t node : path) {
      state[static_cast<size_t>(node - 1)] = 2;
    }
  }
  return members;
}

}  // namespace

bool isSingleRootedTree(const std::vector<int32_t>& heads) {
  const size_t n = heads.size();
  size_t roots = 0;
  for (size_t row = 0; row < n; ++row) {
    if (heads[row] == 0) {
      ++roots;
      continue;
    }
    if (heads[row] < 0 || static_cast<size_t>(heads[row]) > n) return false;
  }
  if (roots != 1) return false;
  for (size_t row = 0; row < n; ++row) {
    int32_t cursor = static_cast<int32_t>(row) + 1;
    size_t steps = 0;
    while (cursor != 0) {
      if (steps++ > n) return false;
      cursor = heads[static_cast<size_t>(cursor - 1)];
    }
  }
  return true;
}

DependencyDecodeResult decodeDependencySentence(const DependencySentence& sentence,
                                                const std::vector<float>& arcScores,
                                                const std::vector<int32_t>& relIds,
                                                const std::vector<int32_t>* uposIds,
                                                const DependencyLabelSet& labels, size_t maxTokens,
                                                const std::vector<float>* relScores) {
  DependencyDecodeResult result;
  const size_t n = sentence.tokens.size();
  if (n == 0) {
    result.status = DependencyDecodeStatus::EmptySentence;
    return result;
  }
  if (maxTokens != 0 && n > maxTokens) {
    result.status = DependencyDecodeStatus::TokenLimitExceeded;
    return result;
  }
  const size_t relClasses = labels.deprel.size();
  const bool hasRelScores = relScores != nullptr;
  if (arcScores.size() != n * (n + 1) || (!hasRelScores && relIds.size() != n) ||
      (hasRelScores && relClasses != 0 && relScores->size() != n * (n + 1) * relClasses) ||
      (uposIds != nullptr && uposIds->size() != n)) {
    result.status = DependencyDecodeStatus::ShapeMismatch;
    return result;
  }

  // Label ids are checked before any score work so a broken label resource never
  // produces a tree with silently dropped relations.
  if (hasRelScores && relClasses == 0) {
    result.status = DependencyDecodeStatus::LabelOutOfRange;
    return result;
  }
  for (size_t row = 0; row < n; ++row) {
    if (!hasRelScores && (relIds[row] < 0 || static_cast<size_t>(relIds[row]) >= relClasses)) {
      result.status = DependencyDecodeStatus::LabelOutOfRange;
      result.errorIndex = row;
      return result;
    }
    if (uposIds != nullptr && ((*uposIds)[row] < 0 || static_cast<size_t>((*uposIds)[row]) >= labels.upos.size())) {
      result.status = DependencyDecodeStatus::LabelOutOfRange;
      result.errorIndex = row;
      return result;
    }
  }

  std::vector<int32_t> heads(n, -1);
  for (size_t row = 0; row < n; ++row) {
    heads[row] = bestLegalHead(arcScores, n, row, 0);
    if (heads[row] < 0) {
      result.status = DependencyDecodeStatus::NoValidHead;
      result.errorIndex = row;
      return result;
    }
  }

  if (std::none_of(heads.begin(), heads.end(), [](int32_t head) { return head == 0; })) {
    int32_t rootRow = -1;
    float rootScore = -std::numeric_limits<float>::infinity();
    for (size_t row = 0; row < n; ++row) {
      const float score = scoreAt(arcScores, n, row, 0);
      if (!isUsable(score)) continue;
      if (rootRow < 0 || score > rootScore) {
        rootRow = static_cast<int32_t>(row);
        rootScore = score;
      }
    }
    if (rootRow < 0) {
      result.status = DependencyDecodeStatus::NoValidHead;
      result.errorIndex = 0;
      return result;
    }
    heads[static_cast<size_t>(rootRow)] = 0;
  }

  // Break cycles one at a time: the node with the smallest margin between its
  // current head and its best alternative is the least committed, so it moves.
  for (size_t guard = 0; guard <= n; ++guard) {
    const auto members = cycleMembers(heads);
    if (members.empty()) break;

    int32_t victim = -1;
    float margin = -std::numeric_limits<float>::infinity();
    for (int32_t node : members) {
      const auto row = static_cast<size_t>(node - 1);
      const float best = scoreAt(arcScores, n, row, static_cast<size_t>(heads[row]));
      const float second = secondBestScore(arcScores, n, row, heads[row]);
      const float currentMargin = isUsable(second) ? best - second : std::numeric_limits<float>::infinity();
      if (victim < 0 || currentMargin < margin ||
          (currentMargin == margin && node < victim)) {
        victim = node;
        margin = currentMargin;
      }
    }
    if (victim < 0) break;

    const auto row = static_cast<size_t>(victim - 1);
    int32_t replacement = -1;
    float replacementScore = -std::numeric_limits<float>::infinity();
    for (size_t column = 0; column <= n; ++column) {
      if (column == row + 1 || column == static_cast<size_t>(heads[row])) continue;
      const float score = scoreAt(arcScores, n, row, column);
      if (!isUsable(score)) continue;
      if (closesCycle(heads, victim, static_cast<int32_t>(column))) continue;
      if (replacement < 0 || score > replacementScore) {
        replacement = static_cast<int32_t>(column);
        replacementScore = score;
      }
    }
    if (replacement < 0) {
      // The cycle victim has no usable reattachment (root included); fabricating a
      // root arc would produce a second root that the tree check rejects anyway.
      // Report the infeasible node directly instead of a phantom double root.
      result.status = DependencyDecodeStatus::NoValidHead;
      result.errorIndex = row;
      return result;
    }
    heads[row] = replacement;
  }

  if (!isSingleRootedTree(heads)) {
    result.status = DependencyDecodeStatus::NoValidHead;
    return result;
  }

  // Relation ids resolve last: `relScores` is indexed by the selected head, so
  // the argmax has to wait for the cycle repair above.
  std::vector<int32_t> resolvedRelIds = relIds;
  if (hasRelScores) {
    resolvedRelIds.assign(n, 0);
    for (size_t row = 0; row < n; ++row) {
      const float* base = relScores->data() + (row * (n + 1) + static_cast<size_t>(heads[row])) * relClasses;
      resolvedRelIds[row] = static_cast<int32_t>(std::max_element(base, base + relClasses) - base);
    }
  }

  result.tree.start = sentence.start;
  result.tree.end = sentence.end;
  result.tree.tokens.reserve(n);
  for (size_t row = 0; row < n; ++row) {
    DependencyToken token;
    token.index = static_cast<int32_t>(row) + 1;
    token.text = sentence.tokens[row].text;
    token.start = sentence.tokens[row].start;
    token.end = sentence.tokens[row].end;
    token.head = heads[row];
    token.deprel = labels.deprel[static_cast<size_t>(resolvedRelIds[row])];
    if (uposIds != nullptr) {
      token.upos = labels.upos[static_cast<size_t>((*uposIds)[row])];
    }
    result.tree.tokens.push_back(std::move(token));
  }
  return result;
}

}  // namespace nitro::onnx::text
