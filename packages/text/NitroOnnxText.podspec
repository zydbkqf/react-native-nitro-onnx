require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  # Named after nitro.json's iosModuleName. The pod carries the base layer, the
  # tokenizer adapter and the Rust tokenizers behind it. The Rust side is
  # precompiled into NitroTextTokenizers.xcframework: consumers need no Rust
  # toolchain, only the checked-in artifact (scripts/build-rust-libs.sh).
  s.name         = "NitroOnnxText"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.1" }
  s.static_framework = true

  # Production translation units only. `cpp/tests` is excluded by pattern, and
  # `thirdparty/utf8proc` is compiled here as plain C rather than through CMake
  # because the pod has no CMake step.
  # ONNX_TEXT_TOKENIZER: unset/"all" compiles the Rust-backed adapter, ""/off/
  # none leaves it out so a host can tokenize on its own. The precompiled Rust
  # archive stays on disk either way; unused static objects never enter the app.
  # unset (nil) compiles the adapter; an explicitly empty value turns it off.
  tokenizer_env = ENV['ONNX_TEXT_TOKENIZER']
  tokenizer_state = tokenizer_env.nil? ? 'all' : tokenizer_env.strip.downcase
  tokenizers_enabled = !(tokenizer_state == '' || tokenizer_state == 'off' || tokenizer_state == 'none' ||
                         tokenizer_state == '0')
  tokenizer_define = tokenizers_enabled ? ' NITRO_ONNX_TEXT_HAS_TOKENIZERS=1' : ''

  base_sources = [
    "cpp/base/*.{h,hpp,cpp}",
    # Nitro binding: the factory, the tokenizer object and the platform file
    # reader. TextErrors.hpp travels with them because both throw through it.
    "cpp/*.{h,hpp,cpp}",
    "cpp/platform/*.{h,hpp,mm,cpp}",
    # Asset manifest parsing, the resolver interface and the packaged bundle. No
    # platform API here except in the two .mm/-android pieces, which are added or
    # excluded below.
    "cpp/assets/*.{h,hpp,cpp}",
    # Capability report: the compiled declaration plus the runtime aggregation
    # behind capabilities(). Pure C++, no platform API.
    "cpp/capability/*.{h,hpp,cpp}",
    "cpp/assets/*.mm",
    # cppjieba is header-only; its adapter and the config-to-paths helper are the
    # only translation units.
    "cpp/jieba/*.{h,hpp,cpp}",
    # Model tasks: contract validation, pooling, batch building and the two
    # engines. These are the only translation units that need core's session.
    "cpp/model/*.{h,hpp,cpp}",
    # Rewriting: the seq2seq engine loop and the GEC profile. Both draw on
    # core's session; neither ships weights.
    "cpp/rewrite/*.{h,hpp,cpp}",
    # Completion is pure in-memory code; no dictionary ships in the binary.
    "cpp/completion/*.{h,hpp,cpp}",
    # Vendored fastText (LID) and Hunspell (spell) plus their adapters. Models
    # and dictionaries are runtime paths; nothing is compiled in.
    "cpp/lid/*.{h,hpp,cpp}",
    "cpp/hunspell/*.{h,hpp,cpp}",
    # TextRank summariser: pure compute over the sentence splitter.
    "cpp/summarize/*.{h,hpp,cpp}",
    # PageRank core shared by the summariser and the keyword extractor.
    "cpp/graph/*.{h,hpp,cpp}",
    # Keyword extraction (TextRank single doc, TF-IDF batch) and its stopword list.
    "cpp/keyword/*.{h,hpp,cpp}",
    # Readability: word splitter, syllable counter and the four metrics.
    "cpp/readability/*.{h,hpp,cpp}",
    # Punctuation: chunking, vocabulary and the ONNX restore engine.
    "cpp/punctuation/*.{h,hpp,cpp}",
    # Lemmatisation: word-splitter tokenisation, dictionary and suffix rules.
    "cpp/lemma/*.{h,hpp,cpp}",
    # Morphology: the English rules and the NPD1 irregular-table reader.
    "cpp/morph/*.{h,hpp,cpp}",
    # CJK spell: lexicon, confusion set, pinyin lookup and candidate ranking.
    "cpp/spell/*.{h,hpp,cpp}",
    # Dependency parsing: token alignment, biaffine decode, batching and the
    # ORT engine (word-level model, no re-segmentation).
    "cpp/dependency/*.{h,hpp,cpp}",
    # NGM1 reader/writer, tokenizer fingerprints and the backoff scorer.
    "cpp/ngram/*.{h,hpp,cpp}",
    # Grammar rules plus the per-sentence classification engine.
    "cpp/grammar/*.{h,hpp,cpp}",
    "thirdparty/fasttext/src/*.{h,hpp,cc}",
    "thirdparty/hunspell/src/hunspell/*.{h,hxx,cxx}",
    "thirdparty/utf8proc/utf8proc.c",
    "thirdparty/utf8proc/include/utf8proc.h"
  ]
  base_sources << "cpp/tokenizer/*.{h,hpp,cpp}" if tokenizers_enabled
  s.source_files = base_sources
  # The desktop stub and the Android factory are other platforms' translation
  # units for the same symbol; only the .mm belongs in this pod.
  excluded = ["cpp/tests/**/*", "cpp/platform/TextResource.android.cpp",
              "cpp/assets/bundled_assets_source.android.cpp",
              "cpp/assets/bundled_assets_source.stub.cpp"]
  # The adapter TU and its public header only exist in on-builds, so the
  # tokenizer glob is appended to the base list rather than listed there.
  if tokenizers_enabled
    # The stub replaces the real object in builds without the adapter.
    excluded << "cpp/NitroTextTokenizerUnsupported.cpp"
  else
    excluded << "cpp/tokenizer/tokenizer_adapter.cpp" << "cpp/NitroTextTokenizer.cpp"
  end
  s.exclude_files = excluded
  # Only the base and tokenizer headers are public: the binding headers pull in
  # NitroModules and would force consumers to compile with those include paths.
  s.public_header_files = [
    "cpp/base/*.{h,hpp}",
    "cpp/tokenizer/*.{h,hpp}"
  ]
  # Nitrogen's generated headers live outside `include`, so the mapping covers
  # the pod root; a narrower dir would leave them uncopied.
  s.header_mappings_dir = "."

  # The precompiled Rust libraries. Static archives inside an xcframework keep
  # their own headers, so the C ABI header is not duplicated here. Skipped when
  # the tokenizer adapter is left out, so the pod never references the archive.
  if tokenizers_enabled
    s.vendored_frameworks = "ios/NitroTextTokenizers.xcframework"
  end

  # The dictionaries and the manifest that describes them ship as one resource
  # bundle: a resource bundle is copied into the app as a directory, so a rooted
  # resolver can use the files in place - no extraction, no cache dir, and the
  # manifest and the bytes it lists cannot drift apart inside a release. That
  # covers jieba (the segmenter's dictionary and the CJK spell lexicon), the
  # English paradigm table, the en_US spell pair, the Chinese stopword table, the
  # Chinese confusion set and the Chinese pinyin table; the LID model, every frequency
  # lexicon and every model weight stay runtime ModelPaths. Only the manifest is bundled, not the whole assets/
  # folder: goldens, schemas and capability data are build inputs, and packaging
  # them would be the "多打" case the asset policy rejects.
  # `dict` goes in as a directory, not `dict/**/*`: CocoaPods flattens a glob of
  # single files into the bundle root, which would move `dict/jieba/x.utf8` to
  # `x.utf8` and break every path the manifest declares.
  s.resource_bundles = {
    "NitroOnnxTextAssets" => ["assets/assets-manifest.json", "dict"]
  }

  s.frameworks = "Foundation", "Security"
  s.requires_arc = true
  s.libraries = "c++"

  s.dependency "RNNitroOnnxCore"

  s.pod_target_xcconfig = {
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    "SWIFT_OBJC_INTEROP_MODE" => "objcxx",
    "GCC_PREPROCESSOR_DEFINITIONS" =>
      "$(inherited) NITRO_ONNX_TEXT_HAS_JIEBA=1 NITRO_ONNX_TEXT_HAS_NGRAM=1" \
      " NITRO_ONNX_TEXT_WITH_FASTTEXT=1 NITRO_ONNX_TEXT_HAS_FASTTEXT=1 NITRO_ONNX_TEXT_WITH_HUNSPELL=1 NITRO_ONNX_TEXT_HAS_HUNSPELL=1#{tokenizer_define}",
    "OTHER_CFLAGS" =>
      "$(inherited) -DNITRO_ONNX_TEXT_VERSION=\\\"#{package['version']}\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/cpp\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/thirdparty/utf8proc/include\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/thirdparty/cppjieba/include\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/thirdparty/fasttext/src\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/thirdparty/hunspell/src/hunspell\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/nitrogen/generated/shared/c++\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/nitrogen/generated/ios\\\"",
    "HEADER_SEARCH_PATHS" =>
      "\"${PODS_TARGET_SRCROOT}/cpp\" \"${PODS_TARGET_SRCROOT}/thirdparty/utf8proc/include\"" \
      " \"${PODS_TARGET_SRCROOT}/thirdparty/cppjieba/include\"" \
      " \"${PODS_TARGET_SRCROOT}/thirdparty/fasttext/src\"" \
      " \"${PODS_TARGET_SRCROOT}/thirdparty/hunspell/src/hunspell\"" \
      " \"${PODS_ROOT}/Headers/Public/NitroOnnxText/nitrogen/generated/shared/c++\"" \
      " \"${PODS_ROOT}/Headers/Public/NitroOnnxText/nitrogen/generated/ios\"" \
      " \"${PODS_ROOT}/Headers/Public/RNNitroOnnxCore\"" \
      " \"${PODS_ROOT}/Headers/Public/RNNitroOnnxCore/nitro_onnx\"" \
      " $(inherited)",
  }

  # `pod install` runs before `nitrogen` in a fresh checkout. Loading the
  # autolinking script unconditionally would make that step fail on a missing
  # generated file, so the pod still installs (base + tokenizer only) before
  # codegen and gains the bridge afterwards.
  autolinking = 'nitrogen/generated/ios/NitroOnnxText+autolinking.rb'
  if File.exist?(File.join(__dir__, autolinking))
    load autolinking
    add_nitrogen_files(s)
  end
end
