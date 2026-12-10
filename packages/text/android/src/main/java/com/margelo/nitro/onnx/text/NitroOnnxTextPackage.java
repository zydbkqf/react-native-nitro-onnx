package com.margelo.nitro.onnx.text;

import androidx.annotation.Nullable;

import com.facebook.react.ReactPackage;
import com.facebook.react.bridge.NativeModule;
import com.facebook.react.bridge.ReactApplicationContext;
import com.facebook.react.uimanager.ViewManager;

import java.util.Collections;
import java.util.List;

/**
 * Autolinking only links a Gradle module whose Android sources expose a ReactPackage.
 * Text's JS surface is registered from C++ (NitroOnnxTextOnLoad.cpp), so this class
 * registers no React modules; the static block loads the JNI library, which is what
 * actually runs JNI_OnLoad and registers the Nitro HybridObjects.
 */
public class NitroOnnxTextPackage implements ReactPackage {
  static {
    NitroOnnxTextOnLoad.initializeNative();
  }

  @Override
  public List<NativeModule> createNativeModules(ReactApplicationContext reactContext) {
    return Collections.emptyList();
  }

  @Override
  public List<ViewManager> createViewManagers(ReactApplicationContext reactContext) {
    return Collections.emptyList();
  }
}
