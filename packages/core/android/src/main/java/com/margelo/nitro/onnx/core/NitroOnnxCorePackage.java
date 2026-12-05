package com.margelo.nitro.onnx.core;

import androidx.annotation.Nullable;

import com.facebook.react.ReactPackage;
import com.facebook.react.bridge.NativeModule;
import com.facebook.react.bridge.ReactApplicationContext;
import com.facebook.react.uimanager.ViewManager;

import java.util.Collections;
import java.util.List;

/**
 * Autolinking only links a package whose Android source exposes a ReactPackage, and
 * this module has no JS surface at all: it exists so Gradle puts libNitroOnnxCore.so
 * on the classpath of the packages that consume core. Registering nothing is the
 * whole point — a real module list would give the app a handle it cannot use.
 */
public class NitroOnnxCorePackage implements ReactPackage {
  @Override
  public List<NativeModule> createNativeModules(ReactApplicationContext reactContext) {
    return Collections.emptyList();
  }

  @Override
  public List<ViewManager> createViewManagers(ReactApplicationContext reactContext) {
    return Collections.emptyList();
  }
}
