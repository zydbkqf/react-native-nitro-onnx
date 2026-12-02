#!/usr/bin/env node
// Restores the x86_64 iOS simulator slice.
//
// npm ships an arm64-only simulator slice (~70 MB smaller per install). The
// Intel half lives in a GitHub Release asset and gets merged back into the
// vendored xcframework here with `lipo -create`. Runs on Intel hosts, when
// NITRO_ONNX_ARCH=intel is set, and on Apple Silicon whenever the installed
// Xcode SDK still advertises x86_64 for the simulator (generic destination
// builds target both archs). No-ops on Linux and Windows.
'use strict'

const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const crypto = require('node:crypto')
const { execFileSync } = require('node:child_process')

const PKG_ROOT = path.join(__dirname, '..')
const SIM_BIN = path.join(
  PKG_ROOT,
  'ios/onnxruntime.xcframework/ios-arm64_x86_64-simulator/onnxruntime.framework/onnxruntime',
)

const log = (msg) => process.stdout.write(`[nitro-onnx/runtime-ios] ${msg}\n`)

function wantsIntelSlice() {
  if (process.platform !== 'darwin') return false
  if (process.arch === 'x64' || process.env.NITRO_ONNX_ARCH === 'intel') return true
  if (process.env.NITRO_ONNX_ARCH) return false
  // Apple Silicon still links x86_64 for `-destination 'generic/platform=iOS
  // Simulator'`, so restore the slice whenever the SDK can target it.
  try {
    const sdkPath = execFileSync('xcrun', ['--sdk', 'iphonesimulator', '--show-sdk-path'], {
      encoding: 'utf8',
    }).trim()
    const settings = JSON.parse(
      execFileSync('plutil', ['-convert', 'json', '-o', '-', path.join(sdkPath, 'SDKSettings.plist')], {
        encoding: 'utf8',
      }),
    )
    return (settings.SupportedTargets?.iphonesimulator?.Archs ?? []).includes('x86_64')
  } catch {
    return false
  }
}

function hasArch(file, arch) {
  // `lipo -info` prints the path, which itself contains "x86_64" (the slice
  // directory is named ios-arm64_x86_64-simulator), so ask lipo directly.
  try {
    execFileSync('lipo', ['-verify_arch', arch, file], { stdio: 'ignore' })
    return true
  } catch {
    return false
  }
}

function sha256(file) {
  return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex')
}

function manualHint(asset, reason) {
  log(`x86_64 simulator slice not installed: ${reason}`)
  log(`Download ${asset.fileName} from:`)
  log(`  ${asset.url}`)
  log('then run:')
  log(`  lipo -create "${SIM_BIN}" <downloaded .a> -output "${SIM_BIN}.fat" && mv "${SIM_BIN}.fat" "${SIM_BIN}"`)
  log('')
  if (process.arch === 'x64') {
    log('Failing the install on purpose: the xcframework Info.plist still lists')
    log('x86_64, so Xcode would try to link it and stop with "missing architecture".')
    log('Fix the download, or set NITRO_ONNX_SKIP_POSTINSTALL=1 if this machine will')
    log('never build for the Intel simulator.')
    process.exitCode = 1
  } else {
    log('Apple Silicon: install continues, but builds that target the Intel simulator')
    log('will fail to link until the slice is merged. Set NITRO_ONNX_ARCH=arm64 to')
    log('skip this download entirely.')
  }
}

function download(url, dest) {
  execFileSync(
    'curl',
    ['-fsSL', '--retry', '3', '--retry-delay', '2', '--retry-all-errors', '--http1.1', '-o', dest, url],
    { stdio: 'inherit' },
  )
}

function main() {
  if (!wantsIntelSlice()) return
  if (process.env.NITRO_ONNX_SKIP_POSTINSTALL === '1') {
    log('postinstall skipped')
    return
  }
  if (!fs.existsSync(SIM_BIN)) {
    log('simulator framework missing, skipping')
    return
  }

  const manifest = JSON.parse(fs.readFileSync(path.join(PKG_ROOT, 'manifest.json'), 'utf8'))
  const asset = manifest.simulatorX86_64
  if (!asset || !asset.url || !asset.sha256) {
    log('manifest.json has no simulatorX86_64 entry, cannot restore the Intel slice')
    return
  }

  if (hasArch(SIM_BIN, 'x86_64')) {
    log('x86_64 simulator slice already present')
    return
  }

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'nitro-onnx-ort-x64-'))
  const archive = path.join(tmp, asset.fileName)
  try {
    log(`downloading ${asset.fileName} (${Math.round(asset.size / 1048576)} MB)`)
    download(asset.url, archive)

    const actual = sha256(archive)
    if (actual !== asset.sha256) {
      manualHint(asset, `sha256 mismatch (expected ${asset.sha256}, got ${actual})`)
      return
    }

    // The asset is a zip: `lipo` silently ignores non-Mach-O inputs, so the
    // archive has to be unpacked before the merge.
    const extractDir = path.join(tmp, 'extract')
    execFileSync('unzip', ['-o', '-q', archive, '-d', extractDir], { stdio: 'inherit' })
    const slices = fs.readdirSync(extractDir).filter((name) => name.endsWith('.a'))
    if (slices.length !== 1) {
      manualHint(asset, `expected one .a in the asset, found ${slices.length}`)
      return
    }

    const merged = `${SIM_BIN}.fat`
    execFileSync('lipo', ['-create', SIM_BIN, path.join(extractDir, slices[0]), '-output', merged], {
      stdio: 'inherit',
    })
    fs.renameSync(merged, SIM_BIN)

    if (!hasArch(SIM_BIN, 'x86_64')) {
      manualHint(asset, 'lipo merge did not produce an x86_64 slice')
      return
    }
    log('x86_64 simulator slice merged')
  } catch (error) {
    manualHint(asset, error.message)
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
}

main()
