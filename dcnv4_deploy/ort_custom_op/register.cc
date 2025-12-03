#include "dcnv4_ort.h"
#include <onnxruntime_c_api.h>

static DCNv4CPU g_dcnv4_cpu;

extern "C" {

// ORT expects this signature in custom op libraries:
ORT_API_STATUS(OrtRegisterCustomOps, _In_ OrtSessionOptions* options,
               _In_ const OrtApiBase* apiBase) {
  Ort::CustomOpDomain domain("custom_ops");
  domain.Add(&g_dcnv4_cpu);

  Ort::UnownedSessionOptions so(options);
  so.Add(domain);
  return nullptr;
}

}
