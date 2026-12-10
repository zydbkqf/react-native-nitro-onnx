package com.margelo.nitro.onnx.runtime.android.qnn;

import com.facebook.react.ReactPackage;
import com.facebook.react.bridge.NativeModule;
import com.facebook.react.bridge.ReactApplicationContext;
import com.facebook.react.uimanager.ViewManager;

import java.util.Collections;
import java.util.List;

/**
 * Autolinking only links a package whose Android source exposes a ReactPackage.
 * This module ships the QNN-enabled ONNX Runtime and the QAIRT runtime libraries
 * out of QNN_ROOT; it has no JS surface, so it registers nothing and exists purely
 * so the prebuilts reach the APK without every consumer copying them by hand.
 */
public class NitroOnnxRuntimeAndroidQnnPackage implements ReactPackage {
  @Override
  public List<NativeModule> createNativeModules(ReactApplicationContext reactContext) {
    return Collections.emptyList();
  }

  @Override
  public List<ViewManager> createViewManagers(ReactApplicationContext reactContext) {
    return Collections.emptyList();
  }
}
