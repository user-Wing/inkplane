// Native activity and STEP proposals. Based on InkPlane-Merge's Vulkan compute front end.
#define NOMINMAX
#include <windows.h>
#include "activity.hpp"
#include <vulkan/vulkan_core.h>
#include <memory>
#include <mutex>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>
#include "activity.spv.h"
#include "fine.spv.h"
namespace {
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
  Kernel cells{"main", activityCode, sizeof(activityCode)}, lines{"main", fineCode, sizeof(fineCode)};
  Buffer upload, local, result, staging, params;
  vector<Buffer> owned;
  VkQueryPool queries{};
  VkFence fence{};
  float period=0;
  UINT slot=0;
  string name;
  void init(const string& adapter, size_t frameBytes, size_t outputBytes) {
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
    name=info.deviceName;
    const UINT lanes=64;
    if (info.limits.maxStorageBufferRange < max(frameBytes,outputBytes) ||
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
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    ok(vkCreateFence(device,&fi,nullptr,&fence));
    if (qp[f].timestampValidBits==64) {
      VkQueryPoolCreateInfo query{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      query.queryType=VK_QUERY_TYPE_TIMESTAMP;
      query.queryCount=5;
      ok(vkCreateQueryPool(device,&query,nullptr,&queries));
      period=info.limits.timestampPeriod;
    }
    create(cells); create(lines);
    params=alloc(256*32,1);
    upload=alloc(frameBytes,1);
    local=alloc(frameBytes);
    result=alloc(outputBytes);
    staging=alloc(outputBytes,2);
  }
  void mark(UINT i) {
    if (queries) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,i);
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
    vkDestroyPipeline(device,cells.pipeline,nullptr);
    vkDestroyPipeline(device,lines.pipeline,nullptr);
    vkDestroyQueryPool(device,queries,nullptr);
    vkDestroyFence(device,fence,nullptr);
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

}  // namespace
using namespace std;

FrontTimes analyzeVk(const uint8_t* source, size_t bytes, Activity& out) {
  static HMODULE loader=LoadLibraryExW(L"vulkan-1.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!loader) throw runtime_error("Vulkan runtime unavailable");
  static mutex lock;
  lock_guard<mutex> guard(lock);
  static unique_ptr<Vulkan> cache;
  const auto start=FrameClock::now();
  const size_t padded=(bytes+3)&~size_t(3),size=out.readBytes(false);
  const bool cold=getenv("INK_VK_COLD")!=nullptr;
  if (cold || !cache || cache->upload.size!=padded || cache->result.size!=size) {
    cache=make_unique<Vulkan>();
    const char* adapter=getenv("INK_GPU_ADAPTER");
    cache->init(adapter ? adapter : "", padded, size);
  }
  Vulkan& v=*cache;
  FrontTimes times;
  times.device=v.name;
  times.init=msSince(start);
  auto t=FrameClock::now();
  memcpy(v.upload.ptr,source,bytes);
  times.upload=msSince(t);
  t=FrameClock::now();
  v.begin();
  if (v.queries) vkCmdResetQueryPool(v.cmd,v.queries,0,5);
  v.mark(0);
  v.copy(v.upload,v.local,0,padded);
  v.barrier();
  v.mark(1);
  auto set=v.bind(v.local,v.local,v.result,0);
  for (int i = 0; i < 3; ++i) {
    const auto& p = out.planes[i];
    v.run(out.constants(i, false).data(), v.cells.pipeline, set, p.cols(), p.rows(), 1);
  }
  v.barrier();
  v.mark(2);
  for (int i = 0; i < 3; ++i) {
    auto plane = out.constants(i, false);
    for (const auto& g : out.grids[i])
      if (g.cols && g.rows)
        v.run(plane.data(), v.lines.pipeline, set, g.cols, g.rows, 1, out.fitConstants(i, g, false).data());
  }
  v.barrier();
  v.mark(3);
  v.copy(v.result,v.staging,0,size);
  v.mark(4);
  ok(vkEndCommandBuffer(v.cmd));
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount=1;
  si.pCommandBuffers=&v.cmd;
  ok(vkResetFences(v.device,1,&v.fence));
  ok(vkQueueSubmit(v.queue,1,&si,v.fence));
  times.submit=msSince(t);
  t=FrameClock::now();
  ok(vkWaitForFences(v.device,1,&v.fence,VK_TRUE,UINT64_MAX));
  times.wait=msSince(t);
  if (v.queries) {
    uint64_t tick[5];
    ok(vkGetQueryPoolResults(v.device,v.queries,0,5,sizeof(tick),tick,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
    auto dt=[&](int i) {return (tick[i+1]-tick[i])*double(v.period)*1.e-6;};
    times.copyIn=dt(0); times.kernel=dt(1); times.fit=dt(2); times.copyOut=dt(3);
  }
  t=FrameClock::now();
  out.unpack(v.staging.ptr,nullptr);
  times.unpack=msSince(t);
  times.read=times.wait+times.unpack;
  return times;
}
