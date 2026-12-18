// Vulkan compute backend for L1 streams and single-image mmax training.
#include "lossless_gpu.hpp"
#include "mmax_gpu.hpp"
#if defined(IPL_VK_BACKEND) && !defined(IPL_MINI)
#define NOMINMAX
#include <windows.h>
#include "activity.hpp"
#endif
#include <vulkan/vulkan_core.h>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <immintrin.h>
#include <memory>
#include <sstream>
#include <zlib.h>
#include <future>
#include "lossless_spv.hpp"
#include <string>
#include <iostream>
#include <cstring>
#include <stdexcept>
using namespace std;
using UINT = uint32_t;
static void ok(VkResult r) {
  if (r != VK_SUCCESS) throw runtime_error("Vulkan error " + to_string(int(r)));
}
struct Buffer {
  VkBuffer buf{};
  VkDeviceMemory mem{};
  void* ptr = nullptr;
  size_t size{};
};
struct Vulkan {
  VkInstance instance{};
  VkPhysicalDevice gpu;
  VkDevice device{};
  VkQueue queue;
  VkCommandPool pool{};
  VkCommandBuffer cmd;
  VkDescriptorSetLayout setLayout{};
  VkPipelineLayout layout{};
  VkDescriptorPool descriptors{};
  struct Kernel {
    const char* name;
    const uint32_t* code;
    size_t bytes;
    VkPipeline pipeline{};
  };
  Kernel lift = SPV(lift), classify = SPV(classify), gather = SPV(gather), reweight = SPV(reweight), gram = SPV(gram),
         reduce = SPV(reduceGram), emit = SPV(emit), avg = SPV(waveAvg), activity = SPV(activityMap),
         tokens = SPV(tokens);
  Kernel neural[4] = {SPV(mmForward), SPV(mmLoss), SPV(mmBackward), SPV(mmAdam)};
  vector<Kernel*> kernels;
  struct {
    Buffer upload, staging, planes, result, partial, models, moments, weights, samples[4];
  } buffers;
  vector<Buffer> owned;
  Buffer params;
  uint32_t slot = 0, sampleLimit = 0;
  string init(const string& adapter, bool training, size_t frameBytes = 0) {
    VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ok(vkCreateInstance(&ic, nullptr, &instance));
    uint32_t n = 0;
    ok(vkEnumeratePhysicalDevices(instance, &n, nullptr));
    vector<VkPhysicalDevice> dev(n);
    ok(vkEnumeratePhysicalDevices(instance, &n, dev.data()));
    if (!n) throw runtime_error("No Vulkan device");
    // Device order may change after power or driver transitions.
    gpu = adapter.empty() ? dev[0] : VK_NULL_HANDLE;
    for (auto candidate : dev) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(candidate, &p);
      const string name = p.deviceName;
      auto equal = [](unsigned char a, unsigned char b) { return tolower(a) == tolower(b); };
      if (adapter.empty() ? p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                          : search(name.begin(), name.end(), adapter.begin(), adapter.end(), equal) != name.end()) {
        gpu = candidate;
        break;
      }
    }
    if (!gpu) throw runtime_error("Vulkan device not found: " + adapter);
    VkPhysicalDeviceProperties info;
    vkGetPhysicalDeviceProperties(gpu, &info);
    cerr << info.deviceName << endl;
    // Some Vulkan implementations expose a 128 MiB storage range.
    sampleLimit = min(ilb::maxSamples, info.limits.maxStorageBufferRange / (32 * 192 * 2) / 128 * 128);
    const UINT lanes = frameBytes ? 64 : 288;
    if (info.limits.maxStorageBufferRange < (frameBytes ? frameBytes : 3840 * 2160 * 12) ||
        info.limits.maxComputeWorkGroupInvocations < lanes || info.limits.maxComputeWorkGroupSize[0] < lanes ||
        info.limits.minUniformBufferOffsetAlignment > 256)
      throw runtime_error("Unsupported compute limits");
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, nullptr);
    vector<VkQueueFamilyProperties> qp(n);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, qp.data());
    UINT f = 0;
    while (f < n && !(qp[f].queueFlags & VK_QUEUE_COMPUTE_BIT)) f++;
    if (f == n) throw runtime_error("No compute queue");
    float priority = 1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = f;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    ok(vkCreateDevice(gpu, &di, nullptr, &device));
    vkGetDeviceQueue(device, f, 0, &queue);
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.queueFamilyIndex = f;
    ok(vkCreateCommandPool(device, &cp, nullptr, &pool));
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = pool;
    ca.commandBufferCount = 1;
    ok(vkAllocateCommandBuffers(device, &ca, &cmd));
    VkDescriptorSetLayoutBinding binding[4]{};
    for (UINT i = 0; i < 4; i++)
      binding[i] = {i, i == 3 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                    VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = 4;
    ci.pBindings = binding;
    ok(vkCreateDescriptorSetLayout(device, &ci, nullptr, &setLayout));
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &setLayout;
    ok(vkCreatePipelineLayout(device, &pi, nullptr, &layout));
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 96},
                                    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 32}};
    VkDescriptorPoolCreateInfo ds{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    ds.maxSets = 32;
    ds.poolSizeCount = 2;
    ds.pPoolSizes = sizes;
    ok(vkCreateDescriptorPool(device, &ds, nullptr, &descriptors));
    params = alloc(256 * (training ? 256 : 32), 1);
    if (!frameBytes) kernels = {&lift, &classify, &gather, &reweight, &gram, &reduce, &emit, &avg, &activity, &tokens};
    if (training)
      for (auto& k : neural) kernels.push_back(&k);
    vector<future<void>> tasks;
    for (auto k : kernels) tasks.push_back(async(launch::async, [this, k] { create(*k); }));
    for (auto& task : tasks) task.get();
    return info.deviceName;
  }
  ~Vulkan() {
    if (!device) {
      if (instance) vkDestroyInstance(instance, nullptr);
      return;
    }
    vkDeviceWaitIdle(device);
    for (auto b : owned) {
      if (b.ptr) vkUnmapMemory(device, b.mem);
      vkDestroyBuffer(device, b.buf, nullptr);
      vkFreeMemory(device, b.mem, nullptr);
    }
    for (auto p : kernels) vkDestroyPipeline(device, p->pipeline, nullptr);
    vkDestroyDescriptorPool(device, descriptors, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
  }
  Buffer alloc(size_t bytes, int host = 0) {
    Buffer b{};
    b.size = bytes;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    ok(vkCreateBuffer(device, &bi, nullptr, &b.buf));
    owned.push_back(b);
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    UINT flags = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    // Prefer cached coherent memory for the large CPU readbacks. Uploads are write-only.
    UINT k = mp.memoryTypeCount;
    for (UINT i = 0; i < mp.memoryTypeCount; i++) {
      auto properties = mp.memoryTypes[i].propertyFlags;
      if (!((1u << i) & req.memoryTypeBits) || (properties & flags) != flags) continue;
      if (k == mp.memoryTypeCount) k = i;
      if (host == 2 && (properties & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
        k = i;
        break;
      }
    }
    if (k == mp.memoryTypeCount) throw runtime_error("No heap");
    VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    a.allocationSize = req.size;
    a.memoryTypeIndex = k;
    ok(vkAllocateMemory(device, &a, nullptr, &b.mem));
    owned.back().mem = b.mem;
    ok(vkBindBufferMemory(device, b.buf, b.mem, 0));
    if (host) ok(vkMapMemory(device, b.mem, 0, bytes, 0, &b.ptr));
    owned.back().ptr = b.ptr;
    return b;
  }
  void begin() {
    ok(vkResetCommandPool(device, pool, 0));
    ok(vkResetDescriptorPool(device, descriptors, 0));
    slot = 0;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    ok(vkBeginCommandBuffer(cmd, &begin));
  }
  void barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }
  void copy(Buffer src, Buffer dst, size_t offset, size_t bytes, size_t target = 0) {
    VkBufferCopy reg{offset, target, bytes};
    vkCmdCopyBuffer(cmd, src.buf, dst.buf, 1, &reg);
  }
  void submit() {
    barrier();
    ok(vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    ok(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    ok(vkQueueWaitIdle(queue));
  }
  void create(Kernel& k) {
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = k.bytes;
    sm.pCode = k.code;
    VkShaderModule m;
    ok(vkCreateShaderModule(device, &sm, nullptr, &m));
    VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pi.layout = layout;
    pi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pi.stage.module = m;
    pi.stage.pName = k.name;
    auto r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pi, nullptr, &k.pipeline);
    vkDestroyShaderModule(device, m, nullptr);
    ok(r);
  }
  VkDescriptorSet bind(Buffer a, Buffer b, Buffer out, UINT offset) {
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool = descriptors;
    da.descriptorSetCount = 1;
    da.pSetLayouts = &setLayout;
    VkDescriptorSet set;
    ok(vkAllocateDescriptorSets(device, &da, &set));
    VkDescriptorBufferInfo info[] = {
        {a.buf, 0, a.size}, {b.buf, 0, b.size}, {out.buf, offset, out.size - offset}, {params.buf, 0, 48}};
    VkWriteDescriptorSet write[4]{};
    for (UINT i = 0; i < 4; i++) {
      write[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write[i].dstSet = set;
      write[i].dstBinding = i;
      write[i].descriptorCount = 1;
      write[i].descriptorType = i == 3 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      write[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(device, 4, write, 0, nullptr);
    return set;
  }
  void run(const UINT* words, VkPipeline p, VkDescriptorSet set, UINT x, UINT y, UINT z, const UINT* shape = nullptr) {
    if (slot >= params.size / 256) throw runtime_error("Too many dispatches per Vulkan submission");
    const UINT offset = 256 * slot++;
    memcpy(static_cast<char*>(params.ptr) + offset, words, 32);
    if (shape) memcpy(static_cast<char*>(params.ptr) + offset + 32, shape, 16);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 1, &offset);
    vkCmdDispatch(cmd, x, y, z);
  }
};

#if defined(IPL_VK_BACKEND) && !defined(IPL_MINI)
FrontTimes analyzeVk(const uint8_t* source, size_t bytes, Activity& out) {
  static HMODULE loader = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!loader) throw runtime_error("Vulkan runtime unavailable");
  Vulkan::Kernel cells{"main", activityCode, sizeof(activityCode)}, lines{"main", fineCode, sizeof(fineCode)};
  Vulkan v;
  v.kernels = {&cells, &lines};
  const auto start = FrameClock::now();
  const size_t padded = (bytes + 3) & ~size_t(3), size = out.readBytes(false);
  const char* adapter = getenv("INK_GPU_ADAPTER");
  FrontTimes times;
  times.device = v.init(adapter ? adapter : "", false, max(padded, size));
  auto upload = v.alloc(padded, 1), result = v.alloc(size), staging = v.alloc(size, 2);
  times.init = msSince(start);
  memcpy(upload.ptr, source, bytes);
  v.begin();
  auto set = v.bind(upload, upload, result, 0);
  for (int i = 0; i < 3; ++i) {
    const auto& p = out.planes[i];
    v.run(out.constants(i, false).data(), cells.pipeline, set, p.cols(), p.rows(), 1);
  }
  v.barrier();
  for (int i = 0; i < 3; ++i) {
    auto plane = out.constants(i, false);
    for (const auto& g : out.grids[i])
      if (g.cols && g.rows)
        v.run(plane.data(), lines.pipeline, set, g.cols, g.rows, 1, out.fitConstants(i, g, false).data());
  }
  v.barrier();
  v.copy(result, staging, 0, size);
  v.submit();
  out.unpack(staging.ptr, nullptr);
  return times;
}
#endif

static unique_ptr<Vulkan> context;
void losslessVk(const uint8_t* src, int width, int height, int bits, int nx, int ny, const SolveLossless& solve,
                 vector<uint32_t>& outSymbols) {
  using namespace ilb;
  auto& cache = *context;
  const auto sampleLimit = cache.sampleLimit;
  constexpr int uploadHeap = 1, readHeap = 2;
  auto buffer = [&](Buffer& b, size_t size, int type = 0) {
    if (!b.buf) b = cache.alloc(size, type);
    if (b.size < size) throw runtime_error("Vulkan frame size changed");
  };
#include "lossless_buffers.inc"
  auto mapped = upload.ptr, read = staging.ptr;
  auto begin = [&]() { cache.begin(); };
  auto copyModels = [&](UINT offset) { cache.copy(upload, models, offset, modelBytes); };
  enum { srv, uav, copied };
  auto transition = [&](Buffer, int, int) { cache.barrier(); };
  auto submit = [&](Buffer out, UINT bytes) {
    cache.barrier();
    cache.copy(out, staging, 0, bytes);
    cache.submit();
  };
  auto dispatch = [&](const Vulkan::Kernel& k, Buffer input, Buffer aux, Buffer output, UINT x, UINT y = 1, UINT z = 1,
                      UINT offset = 0) {
    cache.run(constants, k.pipeline, cache.bind(input, aux, output, offset), x, y, z);
  };
  constexpr bool packedGram = false;
#include "lossless_dispatch.inc"
}

void trainMmaxVk(const vector<uint16_t>& samples, vector<float>& weights) {
  auto& v = *context;
  const size_t bytes = samples.size() * sizeof(uint16_t), models = weights.size() * sizeof(float);
  // The linear fit is complete. Reuse its device scratch and coherent staging memory.
  auto& input = v.buffers.samples[2];
  auto& upload = v.buffers.upload;
  auto state = v.buffers.partial, host = v.buffers.staging;
  state.size = mmax::scratchBytes;
  const size_t first = min(bytes, host.size), rest = bytes - first;
  if (input.size < bytes) input = v.alloc(bytes);
  if (upload.size < rest + state.size) upload = v.alloc(rest + state.size, 1);
  memcpy(host.ptr, samples.data(), first);
  if (rest) memcpy(upload.ptr, reinterpret_cast<const char*>(samples.data()) + first, rest);
  auto init = static_cast<char*>(upload.ptr) + rest;
  memcpy(init, weights.data(), models);
  memset(init + models, 0, state.size - models);
  v.begin();
  v.copy(host, input, 0, first);
  if (rest) v.copy(upload, input, 0, rest, first);
  v.copy(upload, state, rest, state.size);
  // One descriptor set per submission. Only the constants change between dispatches.
  VkDescriptorSet set{};
  auto dispatch = [&](UINT kernel, const uint32_t* p, UINT x, UINT y, UINT z) {
    if (!v.slot) set = v.bind(input, input, state, 0);
    v.barrier();
    v.run(p, v.neural[kernel].pipeline, set, x, y, z);
  };
  mmax::train(samples.size(), dispatch, [&] {
    v.submit();
    v.begin();
  });
  v.barrier();
  v.copy(state, host, 0, models);
  v.submit();
  memcpy(weights.data(), host.ptr, models);
}

#ifdef IPL_VK_BACKEND
void openLosslessVk(bool neural) {
  context = make_unique<Vulkan>();
  const char* adapter = getenv("INK_GPU_ADAPTER");
  context->init(adapter ? adapter : "", neural);
}
void closeLosslessVk() { context.reset(); }
#else
namespace {
#include "lossless_standalone.inc"
void save(const string& file, const V& data) {
  ofstream f(file, ios::binary);
  f.write(reinterpret_cast<const char*>(data.data()), data.size());
  f.close();
  ck(f.good());
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (frameAlpha::command(argc, argv, save)) return 0;
    if (argc == 5 && string(argv[1]) == "dec") {
      ck(string(argv[3]) != argv[4]);
      V stream = lossless::readFile(argv[3]);
      int w, h;
      V alpha = frameAlpha::split(stream, w, h);
      V rgb = lossless::unpackBlocks(stream, stoi(argv[2]));
      if (!alpha.empty()) rgb = frameAlpha::interleave(rgb, alpha);
      save(argv[4], rgb);
      return 0;
    }
    const bool batch = argc >= 2 && string(argv[1]) == "batch-lossless-vulkan";
    const string mode = !batch && argc >= 6 ? argv[5] : "l1-vulkan";
    const bool neural = mode == "mmax" || mode == "mmax-cpu", gpu = mode == "mmax" || mode == "l1-vulkan";
    const int preset = neural ? 4 : mode == "l3" ? 3 : mode == "l2" ? 2 : 1;
    if (!(batch ? (argc == 4 || argc == 5)
                : ((argc == 8 || (gpu && argc == 9)) && string(argv[1]) == "enc-lossless" &&
                   (string(argv[4]) == "16" || string(argv[4]) == "10" || string(argv[4]) == "8") &&
                   (gpu || mode == "mmax-cpu" || mode == "l1-cpu" || mode == "l2" || mode == "l3"))))
      throw runtime_error(
          "enc-lossless W H 8|10|16 l1-vulkan|mmax input.rgb output.ipl [name] | "
          "enc-lossless W H 8|10|16 l1-cpu|mmax-cpu|l2|l3 input.rgb output.ipl | "
          "batch-lossless-vulkan W H [name] | dec workers input.ipl output.rgb");
    int w = stoi(argv[2]), h = stoi(argv[3]);
    const int bits = batch ? 16 : stoi(argv[4]);
    if (gpu) ck(lossless::supportsGpu(w, h, bits, preset));
    const char* selected = getenv("INK_GPU_ADAPTER");
    string adapter = argc == (batch ? 5 : 9) ? argv[argc - 1] : selected ? selected : "";
    auto encode = [&](const string& in, const string& out) {
      ck(in != out);
      auto start = chrono::steady_clock::now();
      V raw;
      if (gpu && !context) {
        auto input = async(launch::async, lossless::readFile, in.c_str());
        context = make_unique<Vulkan>();
        context->init(adapter, neural);
        raw = input.get();
      } else
        raw = lossless::readFile(in.c_str());
      void (*release)() = nullptr;
      if (gpu && !batch) release = []() { context.reset(); };
      const auto backend = gpu ? lossless::Backend::GPU : lossless::Backend::CPU;
      auto packet = lossless::packBlocks(move(raw), w, h, bits, preset, backend, release, losslessVk,
                                         neural && gpu ? trainMmaxVk : nullptr);
      save(out, packet);
      cout << packet.size() << " " << chrono::duration<double, milli>(chrono::steady_clock::now() - start).count()
           << endl;
    };
    if (!batch)
      encode(argv[6], argv[7]);
    else
      for (string line; getline(cin, line);) {
        if (line.empty()) continue;
        istringstream row(line);
        string in, out;
        ck(bool(row >> quoted(in) >> quoted(out)));
        row >> ws;
        ck(row.eof());
        encode(in, out);
      }
  } catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
  }
}
#endif
