// The output guard, as a pure function. What is worth testing is not "does it
// strip three dots" — it is every case where stripping would be the wrong
// decision: an author's own ellipsis, a two-dot abbreviation, an ellipsis in the
// middle of the sentence, a decode that is nothing but an ellipsis, and the
// fallbacks that must not report a guard at all.

#include <cstdio>
#include <string>

#include "rewrite/RewriteGuard.hpp"

using nitro::onnx::text::GuardedSentence;
using nitro::onnx::text::RewriteOutputGuard;
using nitro::onnx::text::guardRewriteOutput;

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& what) {
  ++checks;
  if (!condition) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
  }
}

const char* kUtf8Ellipsis = "\xE2\x80\xA6";

void expectNone(const std::string& source, const std::string& candidate, const std::string& what) {
  const GuardedSentence guarded = guardRewriteOutput(source, candidate);
  check(guarded.text == candidate, what + ": the model's own text comes back untouched");
  check(guarded.guard == RewriteOutputGuard::None, what + ": guard is none");
}

void expectStripped(const std::string& source, const std::string& candidate, const std::string& expected,
                    const std::string& what) {
  const GuardedSentence guarded = guardRewriteOutput(source, candidate);
  check(guarded.text == expected, what + ": got '" + guarded.text + "', want '" + expected + "'");
  check(guarded.guard == RewriteOutputGuard::TrailingEllipsis, what + ": guard is trailing-ellipsis");
}

}  // namespace

int main() {
  // The measured defect: the t5-efficient family ends a correction with `...`
  // the source did not have.
  expectStripped("If I will see him, I will tell him.", "If I see him, I will tell him...",
                 "If I see him, I will tell him.", "ascii ellipsis");
  expectStripped("The childrens are playing outside.", "The children are playing outside...",
                 "The children are playing outside.", "ascii ellipsis, second sentence");
  expectStripped("She go to school every day.", std::string("She goes to school every day.") + kUtf8Ellipsis,
                 "She goes to school every day.", "U+2026 ellipsis");
  expectStripped("She go to school every day.", "She goes to school every day. ...",
                 "She goes to school every day.", "spaced ellipsis");
  expectStripped("She go to school every day.", "She goes to school every day....",
                 "She goes to school every day.", "four dots");
  // A space left behind by the strip would make the correction look like it ends
  // mid-sentence, so the strip takes the padding with it.
  expectStripped("She go to school every day.", "She goes to school every day...   ",
                 "She goes to school every day.", "trailing spaces after ellipsis");

  // Not the artifact's defect: the author wrote the ellipsis.
  expectNone("Wait . . .", "Wait...", "source already ends with ascii ellipsis");
  expectNone(std::string("I don't know") + kUtf8Ellipsis, std::string("I'm not sure") + kUtf8Ellipsis,
             "source already ends with U+2026");

  // Not an ellipsis at all.
  expectNone("Mr. Smith went home .", "Mr. Smith went home.", "sentence-final period");
  expectNone("He said so .", "He said so..", "two dots are not three");

  // Mid-sentence ellipsis is content, not a trailing artifact.
  expectNone("He paused .", "He paused... and left.", "ellipsis followed by more words");

  // The strip puts back the period the ellipsis replaced: dropping the dots and
  // nothing else would turn `him...` into `him`, which is a new defect.
  expectStripped("She go to school every day .", "She goes to school every day...",
                 "She goes to school every day.", "period restored after stripping");
  expectStripped("Did she go to school .", "Did she go to school!...",
                 "Did she go to school!", "keeps the candidate's own exclamation mark");

  // A decode that is nothing but an ellipsis leaves no correction to show:
  // returning an empty string would be an answer the model never gave.
  {
    const GuardedSentence guarded = guardRewriteOutput("She go to school every day.", "...");
    check(guarded.text == "She go to school every day.", "ellipsis-only decode falls back to the source");
    check(guarded.guard == RewriteOutputGuard::TrailingEllipsis,
          "ellipsis-only decode still reports the guard, not 'nothing changed'");
  }
  {
    const GuardedSentence guarded = guardRewriteOutput("She go to school every day.", std::string(kUtf8Ellipsis) + " ");
    check(guarded.text == "She go to school every day.", "whitespace-padded U+2026 decode falls back");
    check(guarded.guard == RewriteOutputGuard::TrailingEllipsis, "and reports the guard");
  }

  // Guarded text that keeps its own final punctuation.
  {
    const GuardedSentence guarded = guardRewriteOutput("She ask me a question .", "She asks me a question?...");
    check(guarded.text == "She asks me a question?", "a question mark before the ellipsis survives");
    check(guarded.guard == RewriteOutputGuard::TrailingEllipsis, "and the guard fired");
  }

  std::printf("%d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}