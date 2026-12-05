package com.margelo.nitro.onnx.vision.camera

import com.facebook.react.BaseReactPackage
import com.facebook.react.bridge.NativeModule
import com.facebook.react.uimanager.ViewManager
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.module.model.ReactModuleInfoProvider
import com.margelo.nitro.onnx.vision.camera.views.HybridCameraViewManager

/** Loads the native library so JNI_OnLoad can register the hybrid objects. */
class VisionCameraPackage : BaseReactPackage() {
  override fun getModule(name: String, reactContext: ReactApplicationContext): NativeModule? = null

  override fun getReactModuleInfoProvider(): ReactModuleInfoProvider = ReactModuleInfoProvider { HashMap() }

  override fun createNativeModules(reactContext: ReactApplicationContext): List<NativeModule> = emptyList()

  /** Registered here, not by codegen: the view is a Nitro HybridView. */
  override fun createViewManagers(reactContext: ReactApplicationContext): List<ViewManager<*, *>> =
    listOf(HybridCameraViewManager())

  companion object {
    init {
      NitroOnnxVisionCameraOnLoad.initializeNative()
    }
  }
}
