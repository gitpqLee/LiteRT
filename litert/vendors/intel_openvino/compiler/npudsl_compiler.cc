// Copyright 2026 Intel Corporation.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "litert/vendors/intel_openvino/compiler/npudsl_compiler.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/intel_openvino/compiler/npudsl_tensors.h"
#include "litert/vendors/intel_openvino/dispatch/npudsl/npudsl_host.h"

namespace litert::openvino::npudsl {
namespace {

#if defined(_WIN32)
constexpr char kLibraryName[] = "npudsl.dll";
#else
constexpr char kLibraryName[] = "libnpudsl.so";
#endif

// The directory of this plugin library (npudsl.dll is deployed next to it).
std::string OwnDirectory() {
#if defined(_WIN32)
  HMODULE self = nullptr;
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCSTR>(&OwnDirectory), &self)) {
    return "";
  }
  char path[MAX_PATH * 4];
  const DWORD n = GetModuleFileNameA(self, path, sizeof(path));
  if (n == 0 || n >= sizeof(path)) return "";
  std::string p(path, n);
  const auto slash = p.find_last_of("\\/");
  return slash == std::string::npos ? "" : p.substr(0, slash + 1);
#else
  Dl_info info;
  if (!dladdr(reinterpret_cast<void*>(&OwnDirectory), &info) || !info.dli_fname) {
    return "";
  }
  std::string p = info.dli_fname;
  const auto slash = p.rfind('/');
  return slash == std::string::npos ? "" : p.substr(0, slash + 1);
#endif
}

// npudsl.dll's host table with the compile functions (npudsl_catalog_pick,
// npudsl_bundle_from_sources), or nullptr with `why`. NPUDSL_LIBRARY, else
// next to this plugin, else the loader's search path.
const npudsl_host_api* HostApi(std::string& why) {
  static std::mutex mu;
  static const npudsl_host_api* api = nullptr;
  static std::string error;
  std::lock_guard<std::mutex> lock(mu);
  if (api || !error.empty()) {
    why = error;
    return api;
  }
  std::vector<std::string> tried;
  if (const char* env = std::getenv("NPUDSL_LIBRARY"); env && *env) {
    tried.push_back(env);
  } else {
    if (const auto dir = OwnDirectory(); !dir.empty()) tried.push_back(dir + kLibraryName);
    tried.push_back(kLibraryName);
  }
  void* lib = nullptr;
  std::string where;
  for (const auto& path : tried) {
#if defined(_WIN32)
    lib = reinterpret_cast<void*>(LoadLibraryA(path.c_str()));
#else
    lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    if (lib) {
      where = path;
      break;
    }
  }
  using GetApi = const npudsl_host_api* (*)(void);
  GetApi get = nullptr;
  if (lib) {
#if defined(_WIN32)
    get = reinterpret_cast<GetApi>(GetProcAddress(reinterpret_cast<HMODULE>(lib), NPUDSL_GET_HOST_API_SYMBOL));
#else
    get = reinterpret_cast<GetApi>(dlsym(lib, NPUDSL_GET_HOST_API_SYMBOL));
#endif
  }
  const npudsl_host_api* table = get ? get() : nullptr;
  if (!lib) {
    error = absl::StrCat("cannot load the NPU DSL library (", tried.front(), "; set NPUDSL_LIBRARY)");
  } else if (!table) {
    error = absl::StrCat(where, " exports no ", NPUDSL_GET_HOST_API_SYMBOL);
  } else if (table->version != NPUDSL_HOST_API_VERSION ||
             table->struct_size < offsetof(npudsl_host_api, bundle_from_sources) +
                                      sizeof(table->bundle_from_sources) ||
             !table->catalog_pick || !table->bundle_from_sources) {
    error = absl::StrCat(where, " is too old to compile a TFLite model (no npudsl_bundle_from_sources)");
  } else {
    api = table;
    LITERT_LOG(LITERT_INFO, "NPU DSL compiler: library %s", where.c_str());
  }
  why = error;
  return api;
}

// The subgraph's host tensors as an npudsl tensor source (format "tflite").
int FindTensor(void* ctx, const char* name, npudsl_tensor* out) {
  const auto* tensors = static_cast<const std::map<std::string, HostTensor>*>(ctx);
  const auto it = tensors->find(name);
  if (it == tensors->end()) return NPUDSL_ENOTFOUND;
  out->name = it->first.c_str();
  out->type = it->second.type.c_str();
  out->n_dims = static_cast<uint32_t>(it->second.ne.size());
  for (size_t i = 0; i < 4; ++i) out->ne[i] = i < it->second.ne.size() ? it->second.ne[i] : 1;
  out->data = it->second.data;
  out->bytes = it->second.bytes;
  return NPUDSL_OK;
}

void* GrowString(void* ctx, uint64_t bytes) {
  auto* s = static_cast<std::string*>(ctx);
  s->resize(static_cast<size_t>(bytes));
  return s->data();
}

bool NameMatches(absl::string_view name, absl::string_view exact) {
  const std::string lower = absl::AsciiStrToLower(name);
  return lower == exact || absl::EndsWith(lower, absl::StrCat("_", exact)) ||
         absl::EndsWith(lower, absl::StrCat(":", exact));
}

bool IsIntIndexTensor(const litert::compiler::Tensor& t) {
  const auto et = t.ElementType();
  return et == litert::ElementType::Int32 || et == litert::ElementType::Int64;
}

bool IsFloatLogitsTensor(const litert::compiler::Tensor& t) {
  const auto et = t.ElementType();
  return et == litert::ElementType::Float32 || et == litert::ElementType::Float16;
}

}  // namespace

std::vector<std::string> ConfiguredModelPaths() {
  const char* env = std::getenv("NPUDSL_MODELS");
  if (!env || !*env) return {};
#if defined(_WIN32)
  constexpr char kSep = ';';
#else
  constexpr char kSep = ':';
#endif
  std::vector<std::string> out;
  const std::string s(env);
  size_t start = 0;
  while (start <= s.size()) {
    const size_t end = std::min(s.find(kSep, start), s.size());
    if (end > start) out.push_back(s.substr(start, end - start));
    start = end + 1;
  }
  return out;
}

std::optional<LlmSubgraphInfo> MatchLlmSubgraph(
    const litert::compiler::Subgraph& subgraph) {
  LlmSubgraphInfo info;
  const auto inputs = subgraph.Inputs();
  const auto outputs = subgraph.Outputs();
  bool has_prefill_name = false;
  bool has_decode_name = false;

  for (int i = 0; i < static_cast<int>(inputs.size()); ++i) {
    const auto name = inputs[i].Name();
    const std::string lower = absl::AsciiStrToLower(name);
    if (absl::StartsWith(lower, "prefill")) has_prefill_name = true;
    if (absl::StartsWith(lower, "decode")) has_decode_name = true;

    if (info.token_ids_index < 0 && IsIntIndexTensor(inputs[i]) &&
        (NameMatches(name, "token_ids") || NameMatches(name, "tokens"))) {
      info.token_ids_index = i;
      if (auto rt = inputs[i].RankedTensorType(); rt.HasValue()) {
        const auto dims = rt.Value().Layout().Dimensions();
        if (!dims.empty()) info.num_tokens = dims.back();
      }
    } else if (info.positions_index < 0 && IsIntIndexTensor(inputs[i]) &&
               (NameMatches(name, "positions") ||
                NameMatches(name, "input_pos") || NameMatches(name, "pos"))) {
      info.positions_index = i;
    }
  }

  for (int i = 0; i < static_cast<int>(outputs.size()); ++i) {
    const auto name = outputs[i].Name();
    const std::string lower = absl::AsciiStrToLower(name);
    if (absl::StartsWith(lower, "prefill")) has_prefill_name = true;
    if (absl::StartsWith(lower, "decode")) has_decode_name = true;

    if (info.logits_index < 0 && IsFloatLogitsTensor(outputs[i]) &&
        (NameMatches(name, "logits") || NameMatches(name, "logits_output"))) {
      info.logits_index = i;
      if (auto rt = outputs[i].RankedTensorType(); rt.HasValue()) {
        const auto dims = rt.Value().Layout().Dimensions();
        if (!dims.empty() && dims.back() > 0) info.vocab_size = dims.back();
      }
    }
  }

  if (info.token_ids_index < 0 || info.positions_index < 0) {
    return std::nullopt;
  }

  if (info.num_tokens == 1 && !has_prefill_name) {
    info.is_decode = true;
  } else if (info.num_tokens > 1 || info.num_tokens < 0 || has_prefill_name) {
    info.is_decode = false;
  } else {
    info.is_decode = has_decode_name || info.logits_index >= 0;
  }

  if (info.is_decode && info.logits_index < 0) {
    return std::nullopt;
  }
  return info;
}

std::string FormatCallInfo(const LlmSubgraphInfo& info) {
  const std::string base = info.is_decode ? "decode" : "prefill";
  const bool default_indices =
      info.token_ids_index == 0 && info.positions_index == 1 &&
      (!info.is_decode || info.logits_index == 0);
  if (default_indices) return base;
  if (info.is_decode) {
    return absl::StrCat(base, ";", info.token_ids_index, ",",
                        info.positions_index, ",", info.logits_index);
  }
  return absl::StrCat(base, ";", info.token_ids_index, ",",
                      info.positions_index);
}

bool TryPartition(const litert::compiler::Subgraph& subgraph,
                  LiteRtOpList selected_ops, LiteRtStatus* status) {
  if (ConfiguredModelPaths().empty()) return false;
  const auto info = MatchLlmSubgraph(subgraph);
  if (!info.has_value()) return false;

  const auto ops = subgraph.Ops();
  if (ops.empty()) return false;
  for (const auto& op : ops) {
    const LiteRtStatus st = op.ctx()->push_op(selected_ops, op.Get(), 0);
    if (st != kLiteRtStatusOk) {
      *status = st;
      return true;
    }
  }
  LITERT_LOG(LITERT_INFO,
             "NPU DSL compiler: selected whole %s subgraph (%zu ops, "
             "tokens_in=%d, pos_in=%d, logits_out=%d)",
             info->is_decode ? "decode" : "prefill", ops.size(),
             info->token_ids_index, info->positions_index, info->logits_index);
  *status = kLiteRtStatusOk;
  return true;
}

bool TryCompile(const litert::compiler::Model& model,
                std::vector<std::string>* byte_code,
                std::vector<std::string>* graph_names, LiteRtStatus* status) {
  const auto paths = ConfiguredModelPaths();
  if (paths.empty()) return false;

  const auto num_partitions = model.NumSubgraphs();
  if (num_partitions == 0) return false;
  std::vector<LlmSubgraphInfo> matched;
  int decode_partition = -1;
  for (size_t p = 0; p < num_partitions; ++p) {
    auto sg = model.Subgraph(p);
    if (!sg.HasValue()) return false;
    auto info = MatchLlmSubgraph(sg.Value());
    if (!info.has_value()) return false;
    if (info->is_decode && decode_partition < 0) decode_partition = static_cast<int>(p);
    matched.push_back(*info);
  }
  if (decode_partition < 0) return false;
  auto decode = model.Subgraph(decode_partition);
  if (!decode.HasValue()) return false;

  // The host model: the decode signature's constants by key. The package is the one whose `sources` contract they fulfil
  // (every tensor, type, shape and constant; npudsl.dll decides), its weights converted from them into one NPUDSL bundle.
  const auto tensors = HostTensors(decode.Value());
  std::string why;
  const npudsl_host_api* api = HostApi(why);
  if (!api) {
    LITERT_LOG(LITERT_WARNING, "NPU DSL compiler: %s; falling back to OpenVINO", why.c_str());
    return false;
  }
  npudsl_catalog* catalog = api->catalog_create();
  for (const auto& path : paths) api->catalog_add_path(catalog, path.c_str());
  npudsl_tensor_source source{sizeof(npudsl_tensor_source), const_cast<std::map<std::string, HostTensor>*>(&tensors), "tflite",
                              &FindTensor, 0};
  const npudsl_model* pick = nullptr;
  std::string err(4096, '\0');
  if (api->catalog_pick(catalog, &source, &pick, err.data(), err.size()) != NPUDSL_OK) {
    LITERT_LOG(LITERT_INFO,
               "NPU DSL compiler: no package in NPUDSL_MODELS was made for this model (%zu host tensors): %s; "
               "falling back to OpenVINO",
               tensors.size(), err.c_str());
    api->catalog_free(catalog);
    return false;
  }
  LITERT_LOG(LITERT_INFO, "NPU DSL compiler: %s fits this model (%zu host tensors); converting its weights",
             api->model_origin(pick), tensors.size());
  std::string bundle;
  const int rc = api->bundle_from_sources(pick, &source, &GrowString, &bundle, err.data(), err.size());
  api->catalog_free(catalog);
  if (rc != NPUDSL_OK) {
    LITERT_LOG(LITERT_ERROR, "NPU DSL compiler: %s; falling back to OpenVINO", err.c_str());
    return false;
  }

  // One shared NPUDSL bundle in byte_code[0]; every partition's call_info points at it (one session for prefill and decode).
  byte_code->assign(1, std::move(bundle));
  graph_names->clear();
  for (const auto& info : matched) graph_names->push_back(FormatCallInfo(info));
  LITERT_LOG(LITERT_INFO, "NPU DSL compiler: %zu partitions on one NPUDSL bundle of %zu bytes", num_partitions,
             (*byte_code)[0].size());
  *status = kLiteRtStatusOk;
  return true;
}

}  // namespace litert::openvino::npudsl
