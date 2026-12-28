package com.margelo.nitro.onnx.tabular;

import com.facebook.react.ReactPackage;
import com.facebook.react.bridge.NativeModule;
import com.facebook.react.bridge.ReactApplicationContext;
import com.facebook.react.uimanager.ViewManager;

import java.util.Collections;
import java.util.List;

/**
 * Autolinking only links a Gradle module whose Android sources expose a ReactPackage.
 * Tabular's JS surface is registered from C++ (NitroOnnxTabularOnLoad.cpp), so this
 * class registers no React modules; the static block loads the JNI library, which is
 * what actually runs JNI_OnLoad and registers the Nitro HybridObjects.
 */
public class NitroOnnxTabularPackage implements ReactPackage {

  private static native void nativeSetCacheDir(String dir);

  static {
    NitroOnnxTabularOnLoad.initializeNative();
  }

  @Override
  public List<NativeModule> createNativeModules(ReactApplicationContext reactContext) {
    try {
      nativeSetCacheDir(reactContext.getCacheDir().getAbsolutePath());
    } catch (Throwable t) {
      // The native JNI resolver falls back to Application#getCacheDir().
    }
    return Collections.emptyList();
  }

  @Override
  public List<ViewManager> createViewManagers(ReactApplicationContext reactContext) {
    return Collections.emptyList();
  }
}
