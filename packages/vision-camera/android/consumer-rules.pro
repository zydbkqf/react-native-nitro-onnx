# The JNI bridge looks these up by name on every capture session
# (`cpp/android/ImageProxyLease.cpp`), so minification must not rename or strip
# them. CameraX ships consumer rules that keep the use case classes, but not the
# accessor names a by-name `GetMethodID` depends on.
-keep class androidx.camera.core.ImageProxy { *; }
-keep class androidx.camera.core.ImageProxy$PlaneProxy { *; }
