project(NitroOnnxText)
cmake_minimum_required(VERSION 3.18.1)
set(CMAKE_CXX_STANDARD 20)

# The package root, one level up from android/.
set(NITRO_ONNX_TEXT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")

# The Rust tokenizers are precompiled per ABI under android/rust and linked in
# here: the library ships as a static archive, so it becomes part of this
# module's .so and the app needs no Rust toolchain. Regenerate with
# packages/text/scripts/build-rust-libs.sh.
#
# ONNX_TEXT_TOKENIZER mirrors the desktop/CMake knob: unset or "all" links the
# adapter, "" / off / none leaves it out (a host that tokenizes on its own).
set(NITRO_ONNX_TEXT_TOKENIZER_STATE "all")
if(DEFINED ENV{ONNX_TEXT_TOKENIZER})
  string(TOLOWER "$ENV{ONNX_TEXT_TOKENIZER}" NITRO_ONNX_TEXT_TOKENIZER_STATE)
endif()
if(NITRO_ONNX_TEXT_TOKENIZER_STATE STREQUAL "" OR NITRO_ONNX_TEXT_TOKENIZER_STATE STREQUAL "off" OR
   NITRO_ONNX_TEXT_TOKENIZER_STATE STREQUAL "none" OR NITRO_ONNX_TEXT_TOKENIZER_STATE STREQUAL "0")
  set(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED OFF)
  message(STATUS "ONNX_TEXT_TOKENIZER: tokenizer adapter disabled")
else()
  set(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED ON)
  set(NITRO_RUST_LIB "${NITRO_ONNX_TEXT_ROOT}/android/rust/${ANDROID_ABI}/libnitro_tokenizers.a")
  if(NOT EXISTS "${NITRO_RUST_LIB}")
    message(FATAL_ERROR
      "Prebuilt libnitro_tokenizers.a missing for ABI ${ANDROID_ABI}. "
      "Run packages/text/scripts/build-rust-libs.sh to produce it.")
  endif()
endif()

set(NITRO_TEXT_SOURCES
  ${NITRO_ONNX_TEXT_ROOT}/cpp/base/utf8_offset.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/base/sentence_break.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/base/abbreviation_dictionary.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/base/word_splitter.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/base/grapheme.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/base/sentence_spans.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/base/sha256.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/base/lemma_key.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/assets/json.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/assets/asset_manifest.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/assets/asset_resolver.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/assets/asset_source.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/assets/extracted_asset_cache.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/assets/materialized_assets.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/assets/android_asset_resolver.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/assets/bundled_assets.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/assets/unit_verification.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/capability/CapabilityReport.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/assets/bundled_assets_source.android.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/completion/trie_completer.cpp
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/utf8proc/utf8proc.c
  ${NITRO_ONNX_TEXT_ROOT}/cpp/jieba/jieba_adapter.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/jieba/jieba_config.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/lid/fasttext_lid_adapter.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/hunspell/hunspell_adapter.cpp
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/args.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/autotune.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/densematrix.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/dictionary.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/fasttext.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/loss.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/matrix.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/meter.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/model.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/productquantizer.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/quantmatrix.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/utils.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src/vector.cc
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell/affentry.cxx
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell/affixmgr.cxx
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell/csutil.cxx
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell/filemgr.cxx
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell/hashmgr.cxx
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell/hunspell.cxx
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell/hunzip.cxx
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell/phonet.cxx
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell/replist.cxx
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell/suggestmgr.cxx
  # Nitro binding
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroOnnxText.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextCompleter.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextLanguageDetector.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextSpellChecker.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextEncoder.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextClassifier.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextNer.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextPos.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextSummarizer.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextSentenceSegmenter.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextReadabilityAnalyzer.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextKeywordExtractor.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextPunctuator.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextReranker.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextSemanticMatcher.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextLemmatizer.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextInflector.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextRewriter.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextCjkSpellChecker.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextDependencyParser.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/readability/syllables.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/readability/readability_metrics.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/graph/graph_rank.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/keyword/KeywordEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/keyword/Stopwords.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/lemma/LemmaEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/morph/EnMorphRules.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/morph/ParadigmTable.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/morph/MorphEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/morph/DicWordLexicon.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/morph/UdFeatures.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/spell/CjkSpellEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/dependency/DependencyAligner.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/dependency/DependencyBatcher.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/dependency/DependencyDecoder.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/dependency/DependencyLabels.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/dependency/DependencyParserEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/ngram/NgramTypes.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/ngram/NgramReader.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/ngram/NgramWriter.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/ngram/NgramTokenizer.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/ngram/NgramScoringEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/grammar/GrammarRules.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/grammar/GrammarEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextGrammarChecker.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/punctuation/PunctuationChunker.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/punctuation/PunctuationVocab.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/punctuation/PunctuationEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/punctuation/PunctuationWordEngine.cpp
  # Model tasks: contract validation, pooling, batch building and the engines.
  # These consume core's session, which ships separately as a prefab module.
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/MatchDecision.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/PairBudget.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/NliScoring.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/NliEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/ModelContract.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/ConfigConversion.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/PoolingEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/RerankScoring.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/TextBatchBuilder.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/EnginePostProcess.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/PunctuationDecode.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/TextModelEngines.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/TextRerankerEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/TokenDecoding.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/Seq2SeqDecode.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/Seq2SeqContract.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/Seq2SeqEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/rewrite/RewriteProfile.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/rewrite/RewriteGuard.cpp
  # TextRank is pure compute, no core session involved.
  ${NITRO_ONNX_TEXT_ROOT}/cpp/summarize/TextRankEngine.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/model/SessionFactory.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/platform/TextResource.android.cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/platform/ModelBytes.cpp
)

# JNI entry point: it hands the JavaVM to nitrogen's generated initialize().
if(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED)
  list(APPEND NITRO_TEXT_SOURCES
    "${NITRO_ONNX_TEXT_ROOT}/cpp/tokenizer/tokenizer_adapter.cpp"
    "${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextTokenizer.cpp")
else()
  list(APPEND NITRO_TEXT_SOURCES "${NITRO_ONNX_TEXT_ROOT}/cpp/NitroTextTokenizerUnsupported.cpp")
endif()

list(APPEND NITRO_TEXT_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/main/cpp/cpp-adapter.cpp")

add_library(NitroOnnxText SHARED ${NITRO_TEXT_SOURCES})

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../nitrogen/generated/android/NitroOnnxText+autolinking.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/../nitrogen/generated/android/NitroOnnxText+autolinking.cmake")
endif()

# Core's headers are consumed directly; the definition has to precede the
# include list, otherwise the variable is still empty here.
set(NITRO_ONNX_CORE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../core")

include_directories(
  ${NITRO_ONNX_CORE_ROOT}/include
  ${NITRO_ONNX_TEXT_ROOT}/cpp
  ${NITRO_ONNX_TEXT_ROOT}/cpp/base
  ${NITRO_ONNX_TEXT_ROOT}/cpp/tokenizer
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/utf8proc/include
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/cppjieba/include
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/fasttext/src
  ${NITRO_ONNX_TEXT_ROOT}/thirdparty/hunspell/src/hunspell
  ${NITRO_ONNX_TEXT_ROOT}
)

# Core owns the ORT Environment and the session facade, and it must exist once
# per process: it comes in as a prefab module, never as sources.
# AGP names the prefab package after the Gradle project; core's module is
# `NitroOnnxCore`. The directory fallback mirrors vision's build because a
# Gradle project dependency only publishes headers.
find_package(react-native-nitro-onnx_core REQUIRED CONFIG)
get_target_property(NITRO_ONNX_CORE_LOCATION react-native-nitro-onnx_core::NitroOnnxCore IMPORTED_LOCATION)
if(NOT NITRO_ONNX_CORE_LOCATION)
  if(NOT DEFINED NITRO_ONNX_CORE_PREFAB_DIR)
    message(FATAL_ERROR "core resolved as header-only and NITRO_ONNX_CORE_PREFAB_DIR is unset")
  endif()
  string(TOLOWER "${CMAKE_BUILD_TYPE}" NITRO_ONNX_CORE_BUILD_TYPE)
  if(NOT NITRO_ONNX_CORE_BUILD_TYPE STREQUAL "debug")
    set(NITRO_ONNX_CORE_BUILD_TYPE "release")
  endif()
  set(NITRO_ONNX_CORE_SHARED_DIR
      "${NITRO_ONNX_CORE_PREFAB_DIR}/${NITRO_ONNX_CORE_BUILD_TYPE}/prefab/modules/NitroOnnxCore/libs/android.${CMAKE_ANDROID_ARCH_ABI}")
  if(NOT EXISTS "${NITRO_ONNX_CORE_SHARED_DIR}/libNitroOnnxCore.so")
    message(FATAL_ERROR "libNitroOnnxCore.so not found in ${NITRO_ONNX_CORE_SHARED_DIR}")
  endif()
endif()

# Rust's std on Android resolves through these, and the tokenizers crate needs
# dl for its dynamic symbol lookups.
find_library(LOG_LIB log)
target_link_libraries(NitroOnnxText ${LOG_LIB} android
  react-native-nitro-onnx_core::NitroOnnxCore ${CMAKE_DL_LIBS})
if(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED)
  target_link_libraries(NitroOnnxText ${NITRO_RUST_LIB})
  target_compile_definitions(NitroOnnxText PRIVATE NITRO_ONNX_TEXT_HAS_TOKENIZERS=1)
endif()

if(NITRO_ONNX_CORE_SHARED_DIR)
  target_link_libraries(NitroOnnxText "${NITRO_ONNX_CORE_SHARED_DIR}/libNitroOnnxCore.so")
endif()

# Nothing outside the JNI surface is meant to be visible; the Nitro export
# macro opts specific symbols back in.
target_compile_options(NitroOnnxText PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
# The JIEBA component is part of the default build (§8.0.1); dropping the source
# above and this define is what produces a build without segmentation.
target_compile_definitions(NitroOnnxText PRIVATE NITRO_ONNX_TEXT_HAS_JIEBA=1 NITRO_ONNX_TEXT_HAS_NGRAM=1)
# fastText and Hunspell are vendored too; both load their model/dictionary from
# a runtime ModelPath.
target_compile_definitions(NitroOnnxText PRIVATE NITRO_ONNX_TEXT_HAS_FASTTEXT=1 NITRO_ONNX_TEXT_HAS_HUNSPELL=1)
