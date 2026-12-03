// This package only ships jniLibs, but it still has to be a Gradle module: the
// app's APK gets libonnxruntime.so from here, and vision links against the same
// copy. Without the declaration autolinking reports android as null and the
// prebuilt never reaches the app.
module.exports = {
  dependency: {
    platforms: {
      android: {},
    },
  },
}
