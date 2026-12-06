#pragma once

#include <jni.h>

#include <cstdint>

#include "../bridge/SchedulerHandle.hpp"

namespace nitro_onnx::vision_camera::android {

enum class SubmitResult : jint {
  Accepted = 0,
  NotRunning = 1,
  FpsLimit = 2,
  Backpressure = 3,
  Released = 4,
  UnsupportedLayout = 5,
  InvalidView = 6,
};

void initialize(JNIEnv* env, JavaVM* vm);

std::uint64_t nowNs();

jint submit(JNIEnv* env, bridge::SchedulerHandle& handle, jobject proxy, jlong timestampNs,
            jlong sequence, jint rotationDegrees);

}  // namespace nitro_onnx::vision_camera::android
