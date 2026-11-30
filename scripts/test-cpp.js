import fs from 'fs';
import path from 'path';
import { execSync } from 'child_process';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ROOT = path.resolve(__dirname, '..');
const ANDROID_CMAKE_DIR = path.join(ROOT, 'android');
const BUILD_DIR = path.join(ROOT, 'cpp', 'build-tests');

// --functional runs the model-backed suite instead of the unit tests. It needs
// SHERPA_TEST_DATA and is deliberately kept out of CTest, so a plain `ctest`
// stays a fast check that works without the ~1.6 GB model tree.
const FUNCTIONAL = process.argv.includes('--functional');
const TARGET = FUNCTIONAL ? 'NitroOnnxSpeechFunctionalTests' : 'NitroOnnxSpeechTests';

function run(command, cwd) {
  console.log(`[test-cpp] ${command}`);
  execSync(command, { cwd, stdio: 'inherit' });
}

if (!fs.existsSync(BUILD_DIR)) {
  fs.mkdirSync(BUILD_DIR, { recursive: true });
}

run(`cmake -S "${ANDROID_CMAKE_DIR}" -B "${BUILD_DIR}" -DBUILD_ONNX_SPEECH_TESTS=ON`, ROOT);
run(`cmake --build "${BUILD_DIR}" --target ${TARGET} --parallel`, ROOT);

if (FUNCTIONAL) {
  if (!process.env.SHERPA_TEST_DATA) {
    console.error('[test-cpp] SHERPA_TEST_DATA is not set (e.g. SHERPA_TEST_DATA=$HOME/models-sherpa)');
    process.exit(1);
  }
  run(`"${path.join(BUILD_DIR, TARGET)}"`, ROOT);
} else {
  run(`ctest --test-dir "${BUILD_DIR}" --output-on-failure`, ROOT);
}
