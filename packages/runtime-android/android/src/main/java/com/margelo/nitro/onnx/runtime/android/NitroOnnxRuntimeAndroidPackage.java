package com.margelo.nitro.onnx.runtime.android;

import com.facebook.react.ReactPackage;
import com.facebook.react.bridge.NativeModule;
import com.facebook.react.bridge.ReactApplicationContext;
import com.facebook.react.uimanager.ViewManager;

import java.util.Collections;
import java.util.List;

/**
 * Autolinking only links a package whose Android source exposes a ReactPackage, and
 * this module has no JS surface at all: it exists so Gradle puts libonnxruntime.so
 * on the classpath of every package that links ONNX Runtime. Registering nothing is
 * the whole point — a module list would give the app a handle it cannot use.
 */
public class NitroOnnxRuntimeAndroidPackage implements ReactPackage {
  @Override
  public List<NativeModule> createNativeModules(ReactApplicationContext reactContext) {
    return Collections.emptyList();
  }

  @Override
  public List<ViewManager> createViewManagers(ReactApplicationContext reactContext) {
    return Collections.emptyList();
  }
}
