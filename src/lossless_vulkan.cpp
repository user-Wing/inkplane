// Vulkan compute backend for a fixed-size stream of ILB1 frames.
#include "lossless_gpu.hpp"
#include <vulkan/vulkan_core.h>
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
  Kernel* kernels[10] = {&lift, &classify, &gather, &reweight, &gram, &reduce, &emit, &avg, &activity, &tokens};
  struct {
    Buffer upload, staging, planes, result, partial, models, moments, weights, samples[4];
  } buffers;
  vector<Buffer> owned;
  Buffer params;
  uint32_t slot = 0, sampleLimit = 0;
  void init(const string& adapter) {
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
      if (adapter.empty() ? p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                          : string(p.deviceName).find(adapter) != string::npos) {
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
    if (info.limits.maxStorageBufferRange < 3840 * 2160 * 12 || info.limits.maxComputeWorkGroupInvocations < 288 ||
        info.limits.maxComputeWorkGroupSize[0] < 288 || info.limits.minUniformBufferOffsetAlignment > 256)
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
      binding[i] = {i, i == 3 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                    VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = 4;
    ci.pBindings = binding;
    ok(vkCreateDescriptorSetLayout(device, &ci, nullptr, &setLayout));
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &setLayout;
    ok(vkCreatePipelineLayout(device, &pi, nullptr, &layout));
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 96}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32}};
    VkDescriptorPoolCreateInfo ds{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    ds.maxSets = 32;
    ds.poolSizeCount = 2;
    ds.pPoolSizes = sizes;
    ok(vkCreateDescriptorPool(device, &ds, nullptr, &descriptors));
    params = alloc(256 * 32, 1);
    vector<future<void>> tasks;
    for (auto k : kernels) tasks.push_back(async(launch::async, [this, k] { create(*k); }));
    for (auto& task : tasks) task.get();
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
  void copy(Buffer src, Buffer dst, size_t offset, size_t bytes) {
    VkBufferCopy reg{offset, 0, bytes};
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
  void run(const UINT* words, VkPipeline p, Buffer a, Buffer b, Buffer out, UINT x, UINT y, UINT z, UINT offset) {
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool = descriptors;
    da.descriptorSetCount = 1;
    da.pSetLayouts = &setLayout;
    VkDescriptorSet set;
    ok(vkAllocateDescriptorSets(device, &da, &set));
    memcpy((char*)params.ptr + 256 * slot, words, 32);
    VkDescriptorBufferInfo info[] = {
        {a.buf, 0, a.size}, {b.buf, 0, b.size}, {out.buf, offset, out.size - offset}, {params.buf, 256 * slot++, 32}};
    VkWriteDescriptorSet write[4]{};
    for (UINT i = 0; i < 4; i++) {
      write[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write[i].dstSet = set;
      write[i].dstBinding = i;
      write[i].descriptorCount = 1;
      write[i].descriptorType = i == 3 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      write[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(device, 4, write, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(cmd, x, y, z);
  }
};

static unique_ptr<Vulkan> context;
void losslessGpu(const uint8_t* src, int width, int height, int nx, int ny, const SolveLossless& solve,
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
                      UINT offset = 0) { cache.run(constants, k.pipeline, input, aux, output, x, y, z, offset); };
#include "lossless_dispatch.inc"
}

namespace {
using V = vector<uint8_t>;
using I = int64_t;
void ck(bool valid) {
  if (!valid) throw runtime_error("invalid ILB1 data or arguments");
}
void putLE(V& v, uint32_t a, int n) {
  while (n--) {
    v.push_back(uint8_t(a));
    a >>= 8;
  }
}
uint32_t getLE(const V& v, size_t offset, int n) {
  uint32_t val = 0;
  while (n--) val = (val << 8) | v.at(offset + n);
  return val;
}
void append(V& out, const V& data) { out.insert(out.end(), data.begin(), data.end()); }
#include "image_jobs.inc"
#define IPL_ILB_ONLY
#include "lossless.inc"
#include "lossless_blocks.inc"
void save(const string& file, const V& data) {
  ofstream f(file, ios::binary);
  f.write(reinterpret_cast<const char*>(data.data()), data.size());
  f.close();
  ck(f.good());
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc == 5 && string(argv[1]) == "dec") {
      ck(string(argv[3]) != argv[4]);
      save(argv[4], lossless::unpackBlocks(lossless::readFile(argv[3]), stoi(argv[2])));
      return 0;
    }
    bool batch = argc >= 2 && string(argv[1]) == "batch-lossless-vulkan";
    if (!(batch ? (argc == 4 || argc == 5)
                : ((argc == 8 || argc == 9) && string(argv[1]) == "enc-lossless" && string(argv[4]) == "16" &&
                   string(argv[5]) == "l1-vulkan")))
      throw runtime_error(
          "enc-lossless W H 16 l1-vulkan input.rgb output.ipl [name] | batch-lossless-vulkan W H [name] | dec "
          "workers input.ipl output.rgb");
    int w = stoi(argv[2]), h = stoi(argv[3]);
    ck(lossless::supportsGpu(w, h, 16, 1));
    string adapter = argc == (batch ? 5 : 9) ? argv[argc - 1] : "";
    auto encode = [&](const string& in, const string& out) {
      ck(in != out);
      auto start = chrono::steady_clock::now();
      V raw;
      if (!context) {
        auto input = async(launch::async, lossless::readFile, in.c_str());
        context = make_unique<Vulkan>();
        context->init(adapter);
        raw = input.get();
      } else
        raw = lossless::readFile(in.c_str());
      void (*release)() = nullptr;
      if (!batch) release = []() { context.reset(); };
      auto packet = lossless::packBlocks(move(raw), w, h, 16, 1, lossless::Backend::GPU, release);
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
