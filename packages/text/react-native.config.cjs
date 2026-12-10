// Tells React Native's autolinking where this package's native projects live.
module.exports = {
  dependency: {
    platforms: {
      ios: {},
      android: {sourceDir: 'android'},
    },
  },
}
