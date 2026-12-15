// Text EP guard (P3-end §6.3): XNNPACK is the one provider the text layer
// refuses to route to, because on Transformer/quantized text models its only
// claimed nodes are attention Softmax and that path segfaults on the real
// BERT-NER. The name match must accept the short and full aliases with any
// separator/casing, and must not substring-match a lookalike name.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/ep_guard_test

#include <cstdio>
#include <string>

#include "model/EpTextGuard.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
  }
}

void xnnpackAliasesRejected() {
  check(isXnnpackEp("xnnpack"), "short name");
  check(isXnnpackEp("XNNPACK"), "upper case");
  check(isXnnpackEp("Xnnpack"), "mixed case");
  check(isXnnpackEp("XNNPACKExecutionProvider"), "full ORT name");
  check(isXnnpackEp("xnnpack_execution_provider"), "underscore separators");
  check(isXnnpackEp("xnnpack-execution-provider"), "dash separators");
  check(isXnnpackEp(" xnnpack "), "surrounding spaces");
}

void otherProvidersKept() {
  check(!isXnnpackEp("cpu"), "cpu is kept");
  check(!isXnnpackEp("CPUExecutionProvider"), "full cpu name is kept");
  check(!isXnnpackEp("coreml"), "coreml is kept");
  check(!isXnnpackEp("nnapi"), "nnapi is kept");
  check(!isXnnpackEp("qnn"), "qnn is kept");
  check(!isXnnpackEp(""), "empty name is kept");
}

void noSubstringMatch() {
  // Exact aliases only: a name that merely contains "xnnpack" must not match.
  check(!isXnnpackEp("notxnnpack"), "prefix lookalike is kept");
  check(!isXnnpackEp("xnnpackfork"), "suffix lookalike is kept");
}

void excludedEntryKeepsNameAndReason() {
  const ExcludedProvider entry = excludedEntry("XNNPACKExecutionProvider");
  check(entry.name == "XNNPACKExecutionProvider", "excluded entry keeps requested name");
  check(std::string(entry.reason) == kXnnpackTextGuardReason, "excluded entry carries policy reason");
  check(!std::string(entry.reason).empty(), "reason is not a bare marker");
}

}  // namespace

int main() {
  xnnpackAliasesRejected();
  otherProvidersKept();
  noSubstringMatch();
  excludedEntryKeepsNameAndReason();
  if (g_failures == 0) {
    std::printf("ep_guard_test: ok\n");
    return 0;
  }
  std::fprintf(stderr, "ep_guard_test: %d failure(s)\n", g_failures);
  return 1;
}
