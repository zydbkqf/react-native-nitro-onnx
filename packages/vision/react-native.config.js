// Tells React Native's autolinking where this package's native projects live;
// without the declaration the CLI reports the android platform as null and no
// Gradle module is generated.
module.exports = {
  dependency: {
    platforms: {
      ios: {},
      android: {},
    },
  },
}
