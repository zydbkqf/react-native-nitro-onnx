#include <cstdio>
#include <onnxruntime_c_api.h>
extern "C" OrtStatus* OrtSessionOptionsAppendExecutionProvider_Nnapi(OrtSessionOptions*, uint32_t flags);

int main(int argc, char** argv) {
  const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  printf("ORT version %s\n", OrtGetApiBase()->GetVersionString());
  OrtSessionOptions* so = nullptr;
  api->CreateSessionOptions(&so);
  OrtStatus* st = OrtSessionOptionsAppendExecutionProvider_Nnapi(so, 0);
  if (st) { printf("append nnapi FAILED: %s\n", api->GetErrorMessage(st)); api->ReleaseStatus(st); return 2; }
  printf("append nnapi OK\n");
  if (argc > 1) {
    OrtEnv* env = nullptr; api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "probe", &env);
    OrtSession* sess = nullptr;
    st = api->CreateSession(env, argv[1], so, &sess);
    if (st) { printf("session FAILED: %s\n", api->GetErrorMessage(st)); return 3; }
    printf("session created with nnapi provider\n");
    api->ReleaseSession(sess); api->ReleaseEnv(env);
  }
  api->ReleaseSessionOptions(so);
  return 0;
}
