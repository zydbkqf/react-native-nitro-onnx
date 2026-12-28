cmake_minimum_required(VERSION 3.16)
project(NitroOnnxText LANGUAGES C CXX)

# Base layer always builds standalone (utf8proc vendored, no prebuilt binaries).
#
# Tokenizer switch, following runtime-android-qnn's QNN_ROOT convention: the
# environment variable is the entry point and CMake just mirrors it.
#   ONNX_TEXT_TOKENIZER unset / "all" -> the Rust-backed adapter is compiled
#   ONNX_TEXT_TOKENIZER "" / off / none -> the adapter is left out entirely
# The Rust archives are precompiled and never rebuilt here, so leaving the
# adapter out only stops the C++ side from linking it; unused objects in a
# static archive are never pulled into the app anyway.
# Absent means "all"; an explicitly empty value means "disabled", so the fallback
# keys off DEFINED instead of testing the value.
# An explicitly set environment variable always wins: the value is cached in the
# build directory, so without FORCE a host that flipped the switch would keep
# the mode CMake first saw until the .cxx directory is deleted.
if(DEFINED ENV{ONNX_TEXT_TOKENIZER})
  set(NITRO_ONNX_TEXT_TOKENIZER "$ENV{ONNX_TEXT_TOKENIZER}" CACHE STRING "all, off/none or empty" FORCE)
elseif(NOT DEFINED NITRO_ONNX_TEXT_TOKENIZER)
  set(NITRO_ONNX_TEXT_TOKENIZER "all" CACHE STRING "all, off/none or empty")
endif()
string(TOLOWER "${NITRO_ONNX_TEXT_TOKENIZER}" NITRO_ONNX_TEXT_TOKENIZER_NORMALISED)
if(NITRO_ONNX_TEXT_TOKENIZER_NORMALISED STREQUAL "" OR NITRO_ONNX_TEXT_TOKENIZER_NORMALISED STREQUAL "off" OR
   NITRO_ONNX_TEXT_TOKENIZER_NORMALISED STREQUAL "none" OR NITRO_ONNX_TEXT_TOKENIZER_NORMALISED STREQUAL "0")
  set(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED OFF)
  message(STATUS "ONNX_TEXT_TOKENIZER=${NITRO_ONNX_TEXT_TOKENIZER}: tokenizer adapter disabled")
else()
  set(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED ON)
endif()

option(NITRO_ONNX_TEXT_BUILD_TESTS "Build standalone tests" OFF)
option(NITRO_ONNX_TEXT_WITH_JIEBA "Build the cppjieba segmenter (vendored, dictionaries at runtime)" ON)
option(NITRO_ONNX_TEXT_WITH_FASTTEXT "Build the vendored fastText language detector" ON)
option(NITRO_ONNX_TEXT_WITH_HUNSPELL "Build the vendored Hunspell checker" ON)
option(NITRO_ONNX_TEXT_WITH_NGRAM "Build the NGM1 n-gram scorer" ON)
# Mobile builds consume the committed libraries (scripts/build-rust-libs.sh);
# desktop builds rebuild through cargo so a source change is picked up.
option(NITRO_ONNX_TEXT_PREBUILT_RUST "Link the precompiled Rust tokenizer library" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(nitro_onnx_text_utf8proc STATIC
  thirdparty/utf8proc/utf8proc.c
)
target_include_directories(nitro_onnx_text_utf8proc SYSTEM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/utf8proc/include
)
set_target_properties(nitro_onnx_text_utf8proc PROPERTIES
  C_STANDARD 99
  POSITION_INDEPENDENT_CODE ON
)

add_library(nitro_onnx_text_base STATIC
  cpp/base/utf8_offset.cpp
  cpp/base/abbreviation_dictionary.cpp
  cpp/base/word_splitter.cpp
  cpp/base/grapheme.cpp
  cpp/base/sentence_break.cpp
  cpp/base/sentence_spans.cpp
  cpp/base/sha256.cpp
  cpp/base/lemma_key.cpp
  cpp/completion/trie_completer.cpp
)
target_include_directories(nitro_onnx_text_base PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(nitro_onnx_text_base PUBLIC nitro_onnx_text_utf8proc)
target_compile_features(nitro_onnx_text_base PUBLIC cxx_std_20)
# Grammar: the deterministic rule set is pure; the per-sentence engine needs a
# classifier session and is compiled by the pod / Android build only.
add_library(nitro_onnx_text_grammar STATIC
  cpp/grammar/GrammarRules.cpp)
target_link_libraries(nitro_onnx_text_grammar PUBLIC nitro_onnx_text_base)
set_target_properties(nitro_onnx_text_grammar PROPERTIES CXX_EXTENSIONS OFF)

if(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED)
  # Every target links the base layer, so one PUBLIC definition reaches all of
  # them: code that needs the adapter is guarded by #ifdef.
  target_compile_definitions(nitro_onnx_text_base PUBLIC NITRO_ONNX_TEXT_HAS_TOKENIZERS=1)
endif()
set_target_properties(nitro_onnx_text_base PROPERTIES CXX_EXTENSIONS OFF)

# Assets: manifest parsing, integrity checks and the resolver interface. Pure C++
# (no platform API), so every platform build includes it and the three platform
# resolvers only supply the storage half.
add_library(nitro_onnx_text_assets STATIC
  cpp/assets/json.cpp
  cpp/assets/asset_manifest.cpp
  cpp/assets/asset_resolver.cpp
  cpp/assets/asset_source.cpp
  cpp/assets/extracted_asset_cache.cpp
  cpp/assets/materialized_assets.cpp
  cpp/assets/bundled_assets.cpp
  cpp/assets/unit_verification.cpp
  # Desktop builds ship no dictionary tree; this stub answers that for the
  # standalone tests. The Android and iOS factories are other translation units
  # for the same symbol, selected by the platform build.
  cpp/assets/bundled_assets_source.stub.cpp
)
target_link_libraries(nitro_onnx_text_assets PUBLIC nitro_onnx_text_base)
set_target_properties(nitro_onnx_text_assets PROPERTIES CXX_EXTENSIONS OFF)

# Capability report: the runtime answer behind capabilities(). Compiled into the
# binary from the declaration (see cpp/capability/capability_table.generated.hpp)
# rather than parsed from a shipped JSON, so the answer cannot disagree with the
# code that ships.
add_library(nitro_onnx_text_capability STATIC cpp/capability/CapabilityReport.cpp)
target_link_libraries(nitro_onnx_text_capability PUBLIC nitro_onnx_text_assets)
set_target_properties(nitro_onnx_text_capability PROPERTIES CXX_EXTENSIONS OFF)

# Lemma is word-level and pure: the splitter plus a dictionary, no tokenizer.
add_library(nitro_onnx_text_lemma STATIC cpp/lemma/LemmaEngine.cpp)
target_link_libraries(nitro_onnx_text_lemma PUBLIC nitro_onnx_text_base)
set_target_properties(nitro_onnx_text_lemma PROPERTIES CXX_EXTENSIONS OFF)

# Morphology: the regular English rules plus the irregular table reader. Pure -
# no tokenizer, no ORT - because both halves are decided by data and arithmetic.
add_library(nitro_onnx_text_morph STATIC
  cpp/morph/EnMorphRules.cpp
  cpp/morph/ParadigmTable.cpp
  cpp/morph/MorphEngine.cpp
  cpp/morph/DicWordLexicon.cpp
  cpp/morph/UdFeatures.cpp)
target_link_libraries(nitro_onnx_text_morph PUBLIC nitro_onnx_text_base)
set_target_properties(nitro_onnx_text_morph PROPERTIES CXX_EXTENSIONS OFF)

# CJK spell: pure resource logic too; n-gram scoring stays out of this library.
add_library(nitro_onnx_text_spell STATIC cpp/spell/CjkSpellEngine.cpp)
target_link_libraries(nitro_onnx_text_spell PUBLIC nitro_onnx_text_base)
set_target_properties(nitro_onnx_text_spell PROPERTIES CXX_EXTENSIONS OFF)

# Dependency: token alignment, tree decoding, sentence batching and the label
# table. The ORT engine needs a session and is compiled by the pod / Android
# build only, mirroring the punctuation engine.
add_library(nitro_onnx_text_dependency STATIC
  cpp/dependency/DependencyAligner.cpp
  cpp/dependency/DependencyBatcher.cpp
  cpp/dependency/DependencyDecoder.cpp
  cpp/dependency/DependencyLabels.cpp)
target_link_libraries(nitro_onnx_text_dependency PUBLIC nitro_onnx_text_base)
set_target_properties(nitro_onnx_text_dependency PROPERTIES CXX_EXTENSIONS OFF)

# n-gram: NGM1 reader/scorer is pure; jieba tokenisation links the vendored
# segmenter when it is part of the build, otherwise the declaration rejects.
if(NITRO_ONNX_TEXT_WITH_NGRAM)
  add_library(nitro_onnx_text_ngram STATIC
    cpp/ngram/NgramTypes.cpp
    cpp/ngram/NgramReader.cpp
    cpp/ngram/NgramWriter.cpp
    cpp/ngram/NgramTokenizer.cpp
    cpp/ngram/NgramScoringEngine.cpp)
  target_link_libraries(nitro_onnx_text_ngram PUBLIC nitro_onnx_text_base)
  target_compile_definitions(nitro_onnx_text_ngram PUBLIC NITRO_ONNX_TEXT_HAS_NGRAM=1)
  if(NITRO_ONNX_TEXT_WITH_JIEBA)
    target_link_libraries(nitro_onnx_text_ngram PUBLIC nitro_onnx_text_jieba)
    target_compile_definitions(nitro_onnx_text_ngram PUBLIC NITRO_ONNX_TEXT_HAS_JIEBA=1)
  endif()
  set_target_properties(nitro_onnx_text_ngram PROPERTIES CXX_EXTENSIONS OFF)
endif()

if(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED)
  if(NITRO_ONNX_TEXT_PREBUILT_RUST AND ANDROID)
    set(NITRO_RUST_LIB "${CMAKE_CURRENT_SOURCE_DIR}/android/rust/${ANDROID_ABI}/libnitro_tokenizers.a")
    if(NOT EXISTS "${NITRO_RUST_LIB}")
      message(FATAL_ERROR "Missing prebuilt Rust library for ABI ${ANDROID_ABI}. Run packages/text/scripts/build-rust-libs.sh")
    endif()
    add_library(nitro_onnx_text_tokenizers STATIC IMPORTED GLOBAL)
    set_target_properties(nitro_onnx_text_tokenizers PROPERTIES IMPORTED_LOCATION "${NITRO_RUST_LIB}")
    set(NITRO_RUST_EXTRA_LIBS log dl)
  else()
    find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
    set(NITRO_RUST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/rust/nitro_tokenizers")
    set(NITRO_RUST_TARGET_DIR "${CMAKE_BINARY_DIR}/rust-target")

    set(NITRO_CARGO_ENV ${CMAKE_COMMAND} -E env "PATH=$ENV{HOME}/.cargo/bin:$ENV{PATH}")
    add_custom_target(nitro_tokenizers_rust
      COMMAND ${NITRO_CARGO_ENV} ${CARGO_EXECUTABLE} build --release
              --manifest-path "${NITRO_RUST_DIR}/Cargo.toml"
              --target-dir "${NITRO_RUST_TARGET_DIR}"
      BYPRODUCTS "${NITRO_RUST_TARGET_DIR}/release/libnitro_tokenizers.a"
      COMMENT "cargo build nitro_tokenizers"
      VERBATIM
    )

    add_library(nitro_onnx_text_tokenizers STATIC IMPORTED GLOBAL)
    set_target_properties(nitro_onnx_text_tokenizers PROPERTIES
      IMPORTED_LOCATION "${NITRO_RUST_TARGET_DIR}/release/libnitro_tokenizers.a"
    )
    add_dependencies(nitro_onnx_text_tokenizers nitro_tokenizers_rust)
  endif()

  add_library(nitro_onnx_text_tokenizer STATIC cpp/tokenizer/tokenizer_adapter.cpp)
  target_link_libraries(nitro_onnx_text_tokenizer PUBLIC
    nitro_onnx_text_base
    nitro_onnx_text_tokenizers
    ${NITRO_RUST_EXTRA_LIBS}
  )
  if(APPLE)
    target_link_libraries(nitro_onnx_text_tokenizer PUBLIC
      "-framework Foundation" "-framework Security"
    )
  endif()
endif()

if(NITRO_ONNX_TEXT_WITH_JIEBA)
  add_library(nitro_onnx_text_jieba STATIC cpp/jieba/jieba_adapter.cpp)
  target_include_directories(nitro_onnx_text_jieba SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/cppjieba/include
  )
  target_link_libraries(nitro_onnx_text_jieba PUBLIC nitro_onnx_text_base)
  set_target_properties(nitro_onnx_text_jieba PROPERTIES CXX_EXTENSIONS OFF)
endif()


# fastText: vendored sources, no model in the binary (lid.176.ftz is a runtime
# ModelPath). Only the supervised path is exercised, but the library compiles
# as one unit because its internals share headers.
if(NITRO_ONNX_TEXT_WITH_FASTTEXT)
  add_library(nitro_onnx_text_fasttext STATIC
    thirdparty/fasttext/src/args.cc
    thirdparty/fasttext/src/autotune.cc
    thirdparty/fasttext/src/densematrix.cc
    thirdparty/fasttext/src/dictionary.cc
    thirdparty/fasttext/src/fasttext.cc
    thirdparty/fasttext/src/loss.cc
    thirdparty/fasttext/src/matrix.cc
    thirdparty/fasttext/src/meter.cc
    thirdparty/fasttext/src/model.cc
    thirdparty/fasttext/src/productquantizer.cc
    thirdparty/fasttext/src/quantmatrix.cc
    thirdparty/fasttext/src/utils.cc
    thirdparty/fasttext/src/vector.cc
    cpp/lid/fasttext_lid_adapter.cpp
  )
  target_include_directories(nitro_onnx_text_fasttext SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/fasttext/src
  )
  target_include_directories(nitro_onnx_text_fasttext PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp>
  )
  target_link_libraries(nitro_onnx_text_fasttext PUBLIC nitro_onnx_text_base)
  set_target_properties(nitro_onnx_text_fasttext PROPERTIES CXX_EXTENSIONS OFF)
endif()

# Hunspell: vendored sources (MPL/GPL/LGPL tri-licence), dictionaries at runtime.
if(NITRO_ONNX_TEXT_WITH_HUNSPELL)
  add_library(nitro_onnx_text_hunspell STATIC
    thirdparty/hunspell/src/hunspell/affentry.cxx
    thirdparty/hunspell/src/hunspell/affixmgr.cxx
    thirdparty/hunspell/src/hunspell/csutil.cxx
    thirdparty/hunspell/src/hunspell/filemgr.cxx
    thirdparty/hunspell/src/hunspell/hashmgr.cxx
    thirdparty/hunspell/src/hunspell/hunspell.cxx
    thirdparty/hunspell/src/hunspell/hunzip.cxx
    thirdparty/hunspell/src/hunspell/phonet.cxx
    thirdparty/hunspell/src/hunspell/replist.cxx
    thirdparty/hunspell/src/hunspell/suggestmgr.cxx
    cpp/hunspell/hunspell_adapter.cpp
  )
  target_include_directories(nitro_onnx_text_hunspell SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/hunspell/src/hunspell
  )
  target_include_directories(nitro_onnx_text_hunspell PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp>
  )
  target_link_libraries(nitro_onnx_text_hunspell PUBLIC nitro_onnx_text_base)
  set_target_properties(nitro_onnx_text_hunspell PROPERTIES CXX_EXTENSIONS OFF)
endif()

# Bidirectional weighted graph ranking, shared by sentence TextRank and keywords.
add_library(nitro_onnx_text_graph STATIC cpp/graph/graph_rank.cpp)
target_link_libraries(nitro_onnx_text_graph PUBLIC nitro_onnx_text_base)
set_target_properties(nitro_onnx_text_graph PROPERTIES CXX_EXTENSIONS OFF)

# Keyword extraction: word-splitter terms, sentence co-occurrence graph, batch IDF.
add_library(nitro_onnx_text_keyword STATIC
  cpp/keyword/KeywordEngine.cpp
  cpp/keyword/Stopwords.cpp
)
target_link_libraries(nitro_onnx_text_keyword PUBLIC nitro_onnx_text_base nitro_onnx_text_graph)
set_target_properties(nitro_onnx_text_keyword PROPERTIES CXX_EXTENSIONS OFF)

# Readability is pure counting over the word splitter and sentence break; no ORT, no Nitro.
add_library(nitro_onnx_text_readability STATIC
  cpp/readability/syllables.cpp
  cpp/readability/readability_metrics.cpp
)
target_link_libraries(nitro_onnx_text_readability PUBLIC nitro_onnx_text_base)
set_target_properties(nitro_onnx_text_readability PROPERTIES CXX_EXTENSIONS OFF)

# Punctuation frontend: chunking and the character vocabulary. The engine itself
# needs ONNX Runtime and is compiled by the pod / Android build only.
add_library(nitro_onnx_text_punctuation STATIC
  cpp/punctuation/PunctuationChunker.cpp
  cpp/punctuation/PunctuationVocab.cpp
)
target_link_libraries(nitro_onnx_text_punctuation PUBLIC nitro_onnx_text_base)
set_target_properties(nitro_onnx_text_punctuation PROPERTIES CXX_EXTENSIONS OFF)

# TextRank is pure compute over the sentence splitter; no ORT, no Nitro.
add_library(nitro_onnx_text_summarize STATIC cpp/summarize/TextRankEngine.cpp)
target_link_libraries(nitro_onnx_text_summarize PUBLIC nitro_onnx_text_base nitro_onnx_text_graph)
set_target_properties(nitro_onnx_text_summarize PROPERTIES CXX_EXTENSIONS OFF)

if(NITRO_ONNX_TEXT_BUILD_TESTS)
  enable_testing()
  find_package(Threads REQUIRED)

  # The model contract and the maths around it are deliberately free of ORT and
  # Nitro, so they are tested straight from sources. TextBatchBuilder is left
  # out on purpose: it pulls the tokenizer adapter and its Rust archive.
  # core ships its dtype names in one translation unit with no ORT dependency,
  # so the pure tests take it directly instead of linking the runtime.
  add_library(nitro_onnx_text_model_pure STATIC
    cpp/model/ModelContract.cpp
    cpp/model/PoolingEngine.cpp
    cpp/model/MatchDecision.cpp
    cpp/model/PairBudget.cpp
    cpp/model/NliScoring.cpp
    cpp/model/RerankScoring.cpp
    cpp/model/TokenDecoding.cpp
    cpp/model/Seq2SeqDecode.cpp
    cpp/model/Seq2SeqContract.cpp
    cpp/model/EnginePostProcess.cpp
    cpp/model/PunctuationDecode.cpp
    cpp/rewrite/RewriteGuard.cpp
    cpp/base/utf8_offset.cpp
    cpp/base/word_splitter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/cpp/common/DtypeNames.cpp
  )
  target_include_directories(nitro_onnx_text_model_pure PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
  )
  # utf8_offset.cpp lives here too; it needs the vendored utf8proc headers.
  target_include_directories(nitro_onnx_text_model_pure SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/utf8proc/include
  )
  target_link_libraries(nitro_onnx_text_model_pure PUBLIC nitro_onnx_text_utf8proc)
  target_compile_features(nitro_onnx_text_model_pure PUBLIC cxx_std_20)
  set_target_properties(nitro_onnx_text_model_pure PROPERTIES CXX_EXTENSIONS OFF)

  set(NITRO_TEXT_TESTS utf8_offset_test sentence_break_test trie_completer_test
      pooling_engine_test model_contract_test token_decoding_test textrank_test
      readability_test keyword_test grapheme_test punctuation_chunk_test
      punctuation_vocab_test
      run_admission_test rerank_scoring_test match_decision_test pair_budget_test nli_scoring_test lemma_engine_test lemma_key_test cjk_spell_test
      morph_rules_test paradigm_table_test morph_engine_test dic_word_lexicon_test ud_features_test
      load_claim_test zh_confusion_bundled_test cjk_spell_corpus_test
      dependency_test grammar_rules_test sha256_test sentence_spans_test
      ep_guard_test
      error_codes_test assets_json_test asset_manifest_test asset_resolver_test
      extracted_asset_cache_test materialized_assets_test bundled_assets_test
      capability_report_test seq2seq_decode_test seq2seq_contract_test rewrite_guard_test ort_error_text_test
      word_id_sentinel_test core_error_mapping_test engine_postprocess_test punctuation_decode_test
      scalar_config_test)
  if(NITRO_ONNX_TEXT_WITH_NGRAM)
    list(APPEND NITRO_TEXT_TESTS ngram_test)
  endif()
  if(NITRO_ONNX_TEXT_WITH_JIEBA)
    list(APPEND NITRO_TEXT_TESTS jieba_adapter_test)
  endif()
  if(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED)
    list(APPEND NITRO_TEXT_TESTS tokenizer_adapter_test regex_backend_test)
  endif()
  if(NITRO_ONNX_TEXT_WITH_FASTTEXT)
    list(APPEND NITRO_TEXT_TESTS lid_adapter_test)
  endif()
  if(NITRO_ONNX_TEXT_WITH_HUNSPELL)
    list(APPEND NITRO_TEXT_TESTS hunspell_adapter_test spell_bundled_test)
  endif()
  # TextBatchBuilder needs the tokenizer archive, so it cannot live in the pure
  # library above; it gets its own executable instead.
  if(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED)
    add_executable(batch_builder_test cpp/tests/batch_builder_test.cpp cpp/model/TextBatchBuilder.cpp)
    target_link_libraries(batch_builder_test PRIVATE nitro_onnx_text_model_pure nitro_onnx_text_tokenizer)
    target_compile_definitions(batch_builder_test PRIVATE
      NITRO_ONNX_TEXT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
    )
    add_test(NAME batch_builder_test COMMAND batch_builder_test)
  endif()

  foreach(test_name IN LISTS NITRO_TEXT_TESTS)
    add_executable(${test_name} cpp/tests/${test_name}.cpp)
    if(test_name STREQUAL "jieba_adapter_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_jieba)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_JIEBA_DICT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/dict/jieba"
        NITRO_ONNX_TEXT_TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}"
      )
    elseif(test_name STREQUAL "lid_adapter_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_fasttext)
    elseif(test_name STREQUAL "hunspell_adapter_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_hunspell)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_SPELL_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/hunspell"
      )
    elseif(test_name STREQUAL "spell_bundled_test")
      # Reads the shipped pair rather than a fixture: a corrupted or wrongly
      # pinned en_US.dic has to fail here, not on a phone.
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_hunspell)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_SPELL_REAL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/dict/en"
      )
    elseif(test_name STREQUAL "cjk_spell_corpus_test")
      # 用随包的三张表跑三份正确语料与两份错形清单：误报预算和召回都对着真文件断言。
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_spell)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_ZH_DICT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/dict/zh"
        NITRO_ONNX_TEXT_JIEBA_DICT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/dict/jieba"
        NITRO_ONNX_TEXT_SPELL_CORPUS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/spell/corpus"
      )
    elseif(test_name STREQUAL "zh_confusion_bundled_test")
      # Reads the shipped set and the shipped jieba table: a row whose target the
      # dictionary does not know can never reach stage 2, and that has to fail
      # here rather than surface as "suggest returns nothing".
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_spell)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_ZH_DICT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/dict/zh"
        NITRO_ONNX_TEXT_JIEBA_DICT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/dict/jieba"
      )
    elseif(test_name STREQUAL "textrank_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_summarize)
    elseif(test_name STREQUAL "readability_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_readability)
    elseif(test_name STREQUAL "keyword_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_keyword)
      # Reads the packaged table from the repository tree: the file that ships is
      # the artifact under test, not a fixture that can drift away from it.
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_TEXT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
      )
    elseif(test_name STREQUAL "lemma_engine_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_lemma)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
      )
    elseif(test_name STREQUAL "lemma_key_test")
      # Reads the shared golden fixture, so it needs the JSON reader too.
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_assets)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
      )
    elseif(test_name STREQUAL "grapheme_test")
      # Reads the shared grapheme golden fixture, so it needs the JSON reader too.
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_assets)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
      )
    elseif(test_name STREQUAL "cjk_spell_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_spell)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
      )
    elseif(test_name STREQUAL "morph_rules_test")
      # Needs the JSON reader for the generated golden fixture.
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_morph nitro_onnx_text_assets)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
      )
    elseif(test_name STREQUAL "dic_word_lexicon_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_morph)
    elseif(test_name STREQUAL "ud_features_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_morph)
    elseif(test_name STREQUAL "morph_engine_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_morph)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_PARADIGM_BIN="${CMAKE_CURRENT_SOURCE_DIR}/dict/en/paradigm.bin"
      )
    elseif(test_name STREQUAL "paradigm_table_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_morph)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_PARADIGM_BIN="${CMAKE_CURRENT_SOURCE_DIR}/dict/en/paradigm.bin"
      )
    elseif(test_name STREQUAL "dependency_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_dependency)
    elseif(test_name STREQUAL "grammar_rules_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_grammar)
    elseif(test_name STREQUAL "assets_json_test" OR test_name STREQUAL "asset_manifest_test" OR
           test_name STREQUAL "asset_resolver_test" OR test_name STREQUAL "extracted_asset_cache_test" OR
           test_name STREQUAL "materialized_assets_test" OR test_name STREQUAL "bundled_assets_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_assets Threads::Threads)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}"
        NITRO_ONNX_TEXT_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
        NITRO_ONNX_TEXT_TEXT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
      )
    elseif(test_name STREQUAL "capability_report_test")
      # Reads the aggregation golden from assets/, and installs a manifest through
      # the same seam the asset tests use.
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_capability Threads::Threads)
      target_compile_definitions(${test_name} PRIVATE
        NITRO_ONNX_TEXT_TEST_TMP="${CMAKE_CURRENT_BINARY_DIR}"
        NITRO_ONNX_TEXT_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
        NITRO_ONNX_TEXT_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
        NITRO_ONNX_TEXT_TEXT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
      )
    elseif(test_name STREQUAL "ngram_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_ngram)
    elseif(test_name STREQUAL "punctuation_chunk_test" OR test_name STREQUAL "punctuation_vocab_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_punctuation)
    elseif(test_name STREQUAL "pooling_engine_test" OR test_name STREQUAL "model_contract_test" OR
           test_name STREQUAL "token_decoding_test" OR test_name STREQUAL "rerank_scoring_test" OR
           test_name STREQUAL "match_decision_test" OR test_name STREQUAL "pair_budget_test" OR
           test_name STREQUAL "nli_scoring_test" OR test_name STREQUAL "seq2seq_decode_test" OR
           test_name STREQUAL "seq2seq_contract_test" OR test_name STREQUAL "rewrite_guard_test" OR
           test_name STREQUAL "word_id_sentinel_test" OR test_name STREQUAL "core_error_mapping_test" OR
           test_name STREQUAL "engine_postprocess_test" OR
           test_name STREQUAL "punctuation_decode_test" OR
           test_name STREQUAL "scalar_config_test" OR
           test_name STREQUAL "ep_guard_test")
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_model_pure)
    else()
      target_link_libraries(${test_name} PRIVATE nitro_onnx_text_base)
    endif()
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
  if(NITRO_ONNX_TEXT_TOKENIZERS_ENABLED)
    target_link_libraries(tokenizer_adapter_test PRIVATE nitro_onnx_text_tokenizer)
    target_compile_definitions(tokenizer_adapter_test PRIVATE
      NITRO_ONNX_TEXT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
    )
    target_link_libraries(regex_backend_test PRIVATE nitro_onnx_text_tokenizer)
    target_compile_definitions(regex_backend_test PRIVATE
      NITRO_ONNX_TEXT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
    )
  endif()

  # Timing harness, deliberately without add_test: it prints instead of asserting.
  add_executable(lemma_bench cpp/tests/lemma_bench.cpp)
  target_link_libraries(lemma_bench PRIVATE nitro_onnx_text_lemma)
  target_compile_definitions(lemma_bench PRIVATE
    NITRO_ONNX_TEXT_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
  )
endif()
