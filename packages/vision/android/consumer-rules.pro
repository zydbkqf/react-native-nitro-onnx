# The C++ platform decoder resolves this class and methods by name from
# JNI_OnLoad. R8 would otherwise rename or remove them because no Java code
# calls them directly.
-keep class com.margelo.nitro.onnx.vision.VisionImageDecoder {
    public static int[] probe(byte[], int, int, long, boolean);
    public static java.nio.ByteBuffer decodeInto(byte[], java.nio.ByteBuffer, int, int, int, int, long);
}
