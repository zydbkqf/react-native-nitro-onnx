// Autolinking needs to know the package class, otherwise the native library is
// never loaded and every hybrid object lookup fails at runtime.
module.exports = {
  dependency: {
    platforms: {
      android: {
        sourceDir: './android',
        packageImportPath: 'import com.margelo.nitro.onnx.vision.camera.VisionCameraPackage;',
        packageInstance: 'new VisionCameraPackage()',
      },
      ios: {},
    },
  },
}
