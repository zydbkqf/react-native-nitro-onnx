#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "assets/asset_manifest.hpp"
#include "assets/asset_resolver.hpp"

namespace nitro::onnx::text::assets {

// The two files cppjieba cannot work without, plus the optional user dictionary.
struct BundledJieba {
  std::string dict;
  std::string hmm;
  std::string userDict;  // empty when the caller supplied none
};

// What this build actually ships, as the platform sees it. `ok == false` is a
// normal state, not an error: a host that builds its own dictionary tree has no
// bundle, and the components then fall back to their "you must pass a path"
// message. `error` only exists so that message can say why.
struct BundledSource {
  bool ok = false;
  std::string error;
  // Kept here rather than read back out of the resolver: the interface has no
  // manifest accessor, and adding one would make every future resolver answer a
  // question only this caller asks.
  std::shared_ptr<const AssetManifest> manifest;
  std::shared_ptr<AssetResolver> resolver;
};

// One implementation per platform, because "where the bytes are" is the whole
// question this layer answers:
//   .ios.mm      a resource bundle next to the app binary; files are used in
//                place, no copy is ever made
//   .android.cpp APK assets have no path, so they are extracted into the app
//                cache on first use (ExtractedAssetCache owns those rules)
//   .stub.cpp    desktop builds ship nothing; every lookup reports that
BundledSource openBundledSource();

// Logical paths of the built-in Chinese dictionaries, taken from the shipped
// manifest rather than derived from it. The manifest can say a unit has files;
// it cannot say which file is the maximum-probability dictionary and which is
// the HMM model. Keeping the two names here is what lets a rename break a test
// (cpp/tests/bundled_assets_test.cpp checks them against the real manifest)
// instead of quietly loading the wrong file at runtime.
inline constexpr std::string_view kBundledJiebaUnit = "dict-jieba";
inline constexpr std::string_view kBundledJiebaDictPath = "dict/jieba/jieba.dict.utf8";
inline constexpr std::string_view kBundledJiebaHmmPath = "dict/jieba/hmm_model.utf8";

// The English irregular paradigm. Named here, not derived from the manifest, for
// the same reason as the jieba paths: a rename must break a test rather than load
// the wrong unit silently.
inline constexpr std::string_view kBundledParadigmUnit = "paradigm-en";
inline constexpr std::string_view kBundledParadigmPath = "dict/en/paradigm.bin";

// The packaged Hunspell pair. en_US is the only dictionary that ships; a caller
// that passes its own `dictionaries` never touches these, and a caller that
// passes none gets exactly this pair, so the default has one name in the code and
// one unit in the manifest.
inline constexpr std::string_view kBundledSpellEnUnit = "dict-spell-en";
inline constexpr std::string_view kBundledSpellEnAffPath = "dict/en/en_US.aff";
inline constexpr std::string_view kBundledSpellEnDicPath = "dict/en/en_US.dic";

// The same file under the name its second consumer uses: the inflector reads the
// Hunspell dictionary as a plain headword list, so "dict-spell-en's .dic" and "the
// headword list" are one file with one path and one unit.
inline constexpr std::string_view kHeadwordListPath = kBundledSpellEnDicPath;

// The packaged Chinese stopword table. Merged with the builtin function words at
// keyword-load time rather than replacing them: the builtin table is the only
// place English function words live, so replacing would make an English text
// keep "the" and "of" as keywords on a device and drop them on desktop.
inline constexpr std::string_view kBundledZhStopwordsUnit = "dict-zh-stopwords";
inline constexpr std::string_view kBundledZhStopwordsPath = "dict/zh/stopwords.txt";

// The CJK spell checker's two Chinese tables and its lexicon. The lexicon is
// jieba's dictionary under its tokenizer name: one file, two readers (segmenter
// and spell word list), the same arrangement as the English headword list. Its
// third column is a POS tag the lexicon reader ignores.
inline constexpr std::string_view kBundledZhConfusionUnit = "dict-zh-confusion";
inline constexpr std::string_view kBundledZhConfusionPath = "dict/zh/confusion-zh-hans.bin";
inline constexpr std::string_view kBundledZhPinyinUnit = "dict-zh-pinyin";
inline constexpr std::string_view kBundledZhPinyinPath = "dict/zh/pinyin.bin";
inline constexpr std::string_view kBundledZhLexiconPath = kBundledJiebaDictPath;

// The packaged asset tree, as one process-wide object.
//
// Process-wide because the extraction cache only serialises concurrent first
// visits through per-path locks that live inside it: two instances over the same
// cache root would race, and the alternative - one cache per component - would
// extract the same 5.5 MB once per jieba consumer. The manifest is immutable, so
// there is nothing to invalidate between callers.
class BundledAssets {
 public:
  static bool available();
  // nullptr when nothing is bundled. The object outlives every caller (static
  // storage), so handing out the pointer is safe.
  static const AssetManifest* manifest();
  // Empty string when nothing is bundled.
  static std::string manifestDigest();

  // Whether the installed manifest promises this logical path. Asked by callers
  // that have a real choice between "this build ships no such file" and "the
  // package promised it and it is unusable": the inflector's headword list is one,
  // and asking the manifest instead of opening the file is what makes the two
  // states testable without a bundle on disk.
  static bool declares(std::string_view logicalPath);

  // Real filesystem path for a manifest path. Throws AssetNotFound,
  // AssetIntegrityMismatch or AssetExtractFailed, and ConfigInvalid when this
  // build ships no assets at all.
  static std::string resolve(const std::string& logicalPath);

  // The built-in Chinese dictionaries. Throws ConfigInvalid naming the missing
  // path when the shipped manifest does not declare them - that is a packaging
  // bug, not a caller mistake, so it must not look like AssetNotFound.
  static BundledJieba jieba();
  static BundledJieba jieba(std::string_view userDictPath);

  // Test seam: replaces the platform source. Only meaningful before the first
  // lookup in a process, which for the test binary is the whole run.
  static void installForTesting(std::shared_ptr<const AssetManifest> manifest,
                                std::shared_ptr<AssetResolver> resolver);
  static void resetForTesting();

 private:
  struct State;
  static State& state();
};

}  // namespace nitro::onnx::text::assets