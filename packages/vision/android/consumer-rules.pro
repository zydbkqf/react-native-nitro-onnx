# The C++ platform decoder resolves this class and method by name from
# JNI_OnLoad. R8 would otherwise rename or remove them because no Java code
# calls them directly.
-keep class com.margelo.nitro.onnx.vision.VisionImageDecoder {
    public static byte[] decode(byte[], int, int, long);
}
