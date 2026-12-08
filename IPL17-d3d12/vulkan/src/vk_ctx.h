// Minimal Vulkan compute-only backend for IPL17.
//
// Scope: exactly what the two kernels (convt, gemm) need, and nothing else:
//   instance (no surface) -> physical device pick -> device -> compute queue -> command
//   pool -> device-local buffers + host-visible staging buffers -> descriptor set +
//   pipeline layout -> SPIR-V module -> compute pipeline -> command buffer -> submit +
//   fence wait -> explicit timing.
//
// Deliberately NOT here (see vulkan/REPORT.zh.md "limitations"):
//   descriptor management beyond a single set, pipeline caching, validation layers,
//   multi-GPU, swapchains, error-scoped objects, allocation helpers.
//
// The Vulkan loader is resolved dynamically (vkGetInstanceProcAddr / vkGetDeviceProcAddr)
// so that the binary does not need vulkan-1.lib at link time and still runs on a machine
// with no Vulkan at all (it fails cleanly with "no Vulkan loader").
#pragma once

#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace ipl {

inline double vk_now_ms() {
  using clock = std::chrono::high_resolution_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// Loader
// ---------------------------------------------------------------------------

// Every Vulkan entry point we use. Loaded by name so we never link vulkan-1.lib.
struct VkApi {
  HMODULE dll = nullptr;
  PFN_vkGetInstanceProcAddr GetInstanceProcAddr = nullptr;
  PFN_vkCreateInstance CreateInstance = nullptr;
  PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
  PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
  PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2 = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
  PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
  PFN_vkGetDeviceProcAddr GetDeviceProcAddr = nullptr;
  PFN_vkCreateDevice CreateDevice = nullptr;
  PFN_vkDestroyInstance DestroyInstance = nullptr;
  PFN_vkDestroyDevice DestroyDevice = nullptr;
  PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
  PFN_vkCreateCommandPool CreateCommandPool = nullptr;
  PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
  PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
  PFN_vkFreeCommandBuffers FreeCommandBuffers = nullptr;
  PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
  PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
  PFN_vkResetCommandPool ResetCommandPool = nullptr;
  PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
  PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
  PFN_vkCmdDispatch CmdDispatch = nullptr;
  PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
  PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
  PFN_vkQueueSubmit QueueSubmit = nullptr;
  PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;
  PFN_vkCreateFence CreateFence = nullptr;
  PFN_vkDestroyFence DestroyFence = nullptr;
  PFN_vkWaitForFences WaitForFences = nullptr;
  PFN_vkResetFences ResetFences = nullptr;
  PFN_vkCreateBuffer CreateBuffer = nullptr;
  PFN_vkDestroyBuffer DestroyBuffer = nullptr;
  PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
  PFN_vkAllocateMemory AllocateMemory = nullptr;
  PFN_vkFreeMemory FreeMemory = nullptr;
  PFN_vkBindBufferMemory BindBufferMemory = nullptr;
  PFN_vkMapMemory MapMemory = nullptr;
  PFN_vkUnmapMemory UnmapMemory = nullptr;
  PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges = nullptr;
  PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges = nullptr;
  PFN_vkCreateShaderModule CreateShaderModule = nullptr;
  PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
  PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
  PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
  PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
  PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
  PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
  PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
  PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
  PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
  PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
  PFN_vkDestroyPipeline DestroyPipeline = nullptr;
  PFN_vkCreatePipelineCache CreatePipelineCache = nullptr;
  PFN_vkDestroyPipelineCache DestroyPipelineCache = nullptr;

  // Instance-level (device extensions only).
  PFN_vkEnumeratePhysicalDeviceGroups EnumeratePhysicalDeviceGroups = nullptr;

  bool load() {
    dll = LoadLibraryW(L"vulkan-1.dll");
    if (!dll) {
      // Try the loader next to the executable, then a few common install locations.
      const char* candidates[] = {
          "vulkan-1.dll",
          "C:\\Windows\\System32\\vulkan-1.dll",
          "C:\\Program Files\\AMD\\AMD Software\\Adrenalin Edition\\vulkan-1.dll"};
      for (const char* c : candidates) {
        dll = LoadLibraryA(c);
        if (dll) break;
      }
    }
    if (!dll) return false;
    GetInstanceProcAddr =
        (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, "vkGetInstanceProcAddr");
    if (!GetInstanceProcAddr) return false;
    GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, "vkGetInstanceProcAddr");
    CreateInstance = (PFN_vkCreateInstance)GetProcAddress(dll, "vkCreateInstance");
    CreateDevice = (PFN_vkCreateDevice)GetProcAddress(dll, "vkCreateDevice");
    EnumeratePhysicalDevices =
        (PFN_vkEnumeratePhysicalDevices)GetProcAddress(dll, "vkEnumeratePhysicalDevices");
    GetPhysicalDeviceProperties =
        (PFN_vkGetPhysicalDeviceProperties)GetProcAddress(dll, "vkGetPhysicalDeviceProperties");
    GetPhysicalDeviceProperties2 =
        (PFN_vkGetPhysicalDeviceProperties2)GetProcAddress(dll, "vkGetPhysicalDeviceProperties2");
    GetPhysicalDeviceMemoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)GetProcAddress(
        dll, "vkGetPhysicalDeviceMemoryProperties");
    GetPhysicalDeviceQueueFamilyProperties =
        (PFN_vkGetPhysicalDeviceQueueFamilyProperties)GetProcAddress(
            dll, "vkGetPhysicalDeviceQueueFamilyProperties");
    EnumerateDeviceExtensionProperties = (PFN_vkEnumerateDeviceExtensionProperties)GetProcAddress(
        dll, "vkEnumerateDeviceExtensionProperties");
    DestroyInstance = (PFN_vkDestroyInstance)GetProcAddress(dll, "vkDestroyInstance");
    EnumeratePhysicalDeviceGroups = (PFN_vkEnumeratePhysicalDeviceGroups)GetProcAddress(
        dll, "vkEnumeratePhysicalDeviceGroups");
    return CreateInstance && CreateDevice && EnumeratePhysicalDevices;
  }
};

inline const char* vk_result_name(VkResult r) {
  switch (r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
    case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
    case VK_ERROR_UNKNOWN: return "VK_ERROR_UNKNOWN";
    default: return "VK_ERROR_<other>";
  }
}

#define VK_CHECK(expr)                                                      \
  do {                                                                      \
    VkResult _r = (expr);                                                  \
    if (_r != VK_SUCCESS) {                                                \
      std::fprintf(stderr, "%s failed: %s (%d) at %s:%d\n", #expr,          \
                   vk_result_name(_r), (int)_r, __FILE__, __LINE__);        \
      return false;                                                        \
    }                                                                       \
  } while (0)

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------

enum class Mem { DeviceLocal, HostVisible };

// A GPU buffer wrapper: the Vulkan handle plus its backing memory and (for host-visible
// allocations) the mapped pointer. Named VkBuf to avoid clashing with the VkBuffer handle
// type from the Vulkan headers.
struct VkBuf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize bytes = 0;
  void* mapped = nullptr;  // non-null only for HostVisible
};

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

class Context {
 public:
  VkApi api;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family = 0;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
  VkPhysicalDeviceMemoryProperties mem_props{};
  VkPhysicalDeviceProperties props{};
  std::string device_name;
  std::string api_version_str;

  uint32_t memory_type_bits = 0;
  uint32_t host_visible_bits = 0;
  uint32_t host_cached_bits = 0;

  bool create(bool verbose = true) {
    if (!api.load()) {
      std::fprintf(stderr, "[vulkan] cannot load vulkan-1.dll (no Vulkan runtime?)\n");
      return false;
    }
    if (verbose) {
      std::fprintf(stderr, "[vulkan] loader: %p\n", (void*)api.dll);
      std::fflush(stderr);
    }

    // Optional validation layer: enable with IPL_VULKAN_VALIDATION=1. It turns silent
    // device aborts into named error messages, which is how the descriptor-type
    // mismatch (storage buffer vs texel buffer) was diagnosed.
    const bool want_validation = std::getenv("IPL_VULKAN_VALIDATION") != nullptr;
    std::vector<const char*> layers;
    std::vector<const char*> exts;
    if (want_validation) {
      uint32_t layer_count = 0;
      auto eilp = (PFN_vkEnumerateInstanceLayerProperties)GetProcAddress(
          api.dll, "vkEnumerateInstanceLayerProperties");
      if (eilp) eilp(&layer_count, nullptr);
      std::vector<VkLayerProperties> props(layer_count);
      if (layer_count) eilp(&layer_count, props.data());
      for (const auto& p : props) {
        if (std::strcmp(p.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
          layers.push_back("VK_LAYER_KHRONOS_validation");
        }
      }
      uint32_t ext_count = 0;
      auto eiep = (PFN_vkEnumerateInstanceExtensionProperties)GetProcAddress(
          api.dll, "vkEnumerateInstanceExtensionProperties");
      if (eiep) eiep(nullptr, &ext_count, nullptr);
      std::vector<VkExtensionProperties> eprops(ext_count);
      if (ext_count) eiep(nullptr, &ext_count, eprops.data());
      for (const auto& e : eprops) {
        if (std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0)
          exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
      }
      std::fprintf(stderr, "[vulkan] validation layer: %s, debug utils: %s\n",
                   layers.empty() ? "NOT FOUND" : "enabled",
                   exts.empty() ? "NOT FOUND" : "enabled");
    }
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "ipl17_vulkan";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "ipl17";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (!layers.empty()) {
      ici.enabledLayerCount = (uint32_t)layers.size();
      ici.ppEnabledLayerNames = layers.data();
    }
    if (verbose) { std::fprintf(stderr, "[vulkan] creating instance...\n"); std::fflush(stderr); }
    VK_CHECK(api.CreateInstance(&ici, nullptr, &instance));
    if (verbose) { std::fprintf(stderr, "[vulkan] instance ok\n"); std::fflush(stderr); }

    uint32_t n = 0;
    VK_CHECK(api.EnumeratePhysicalDevices(instance, &n, nullptr));
    if (!n) {
      std::fprintf(stderr, "[vulkan] no physical devices\n");
      return false;
    }
    std::vector<VkPhysicalDevice> devs(n);
    VK_CHECK(api.EnumeratePhysicalDevices(instance, &n, devs.data()));
    if (verbose) { std::fprintf(stderr, "[vulkan] %u physical devices\n", n); std::fflush(stderr); }

    // Prefer a discrete GPU, then an integrated one; fall back to whatever exists.
    int best_score = -1;
    for (VkPhysicalDevice d : devs) {
      if (verbose) {
        std::fprintf(stderr, "[vulkan] probing device %p\n", (void*)d);
        std::fflush(stderr);
      }
      VkPhysicalDeviceProperties p{};
      api.GetPhysicalDeviceProperties(d, &p);
      if (verbose) {
        std::fprintf(stderr, "[vulkan]   -> %s\n", p.deviceName);
        std::fflush(stderr);
      }
      int score = 0;
      if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 3;
      else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 2;
      else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 1;
      else score = 0;
      if (score > best_score) {
        best_score = score;
        phys = d;
        props = p;
      }
    }
    device_name = props.deviceName;
    api_version_str = std::to_string(VK_VERSION_MAJOR(props.apiVersion)) + "." +
                      std::to_string(VK_VERSION_MINOR(props.apiVersion)) + "." +
                      std::to_string(VK_VERSION_PATCH(props.apiVersion));
    if (verbose)
      std::printf("[vulkan] device: %s  apiVersion=%s  type=%d  driverVersion=%u\n",
                  device_name.c_str(), api_version_str.c_str(), (int)props.deviceType,
                  props.driverVersion);

    // Find a compute-capable queue family.
    uint32_t qn = 0;
    if (verbose) { std::fprintf(stderr, "[vulkan] queue families...\n"); std::fflush(stderr); }
    api.GetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn);
    api.GetPhysicalDeviceQueueFamilyProperties(phys, &qn, qf.data());
    if (verbose) {
      std::fprintf(stderr, "[vulkan]   %u queue families\n", qn);
      std::fflush(stderr);
    }
    bool found = false;
    for (uint32_t i = 0; i < qn; ++i) {
      if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        queue_family = i;
        found = true;
        break;
      }
    }
    if (!found) {
      std::fprintf(stderr, "[vulkan] no compute queue family\n");
      return false;
    }

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (verbose) { std::fprintf(stderr, "[vulkan] CreateDevice...\n"); std::fflush(stderr); }
    VK_CHECK(api.CreateDevice(phys, &dci, nullptr, &device));
    if (verbose) { std::fprintf(stderr, "[vulkan] device created\n"); std::fflush(stderr); }

// LOAD_DEV(field, vkName) -> api.field = (PFN_vkName)GetDeviceProcAddr(device, "vkName")
#define LOAD_DEV(field, vkName) \
  api.field = (PFN_##vkName)api.GetDeviceProcAddr(device, #vkName)

    // GetDeviceProcAddr itself:
    // IMPORTANT: vkGetDeviceProcAddr must be fetched from the LOADER (GetProcAddress on
    // the DLL), not from vkGetInstanceProcAddr(instance, ...). The instance-level
    // GetInstanceProcAddr only resolves the four global commands plus instance-level
    // extensions; asking it for a device command returns NULL, and calling through a
    // NULL function pointer is an access violation.
    api.GetDeviceProcAddr =
        (PFN_vkGetDeviceProcAddr)GetProcAddress(api.dll, "vkGetDeviceProcAddr");
    if (!api.GetDeviceProcAddr) {
      std::fprintf(stderr, "[vulkan] vkGetDeviceProcAddr missing\n");
      return false;
    }
    if (verbose) { std::fprintf(stderr, "[vulkan] GetDeviceProcAddr ok\n"); std::fflush(stderr); }

    LOAD_DEV(DestroyDevice, vkDestroyDevice);
    LOAD_DEV(GetDeviceQueue, vkGetDeviceQueue);
    LOAD_DEV(CreateCommandPool, vkCreateCommandPool);
    LOAD_DEV(DestroyCommandPool, vkDestroyCommandPool);
    LOAD_DEV(AllocateCommandBuffers, vkAllocateCommandBuffers);
    LOAD_DEV(FreeCommandBuffers, vkFreeCommandBuffers);
    LOAD_DEV(BeginCommandBuffer, vkBeginCommandBuffer);
    LOAD_DEV(EndCommandBuffer, vkEndCommandBuffer);
    LOAD_DEV(ResetCommandPool, vkResetCommandPool);
    LOAD_DEV(CmdBindPipeline, vkCmdBindPipeline);
    LOAD_DEV(CmdBindDescriptorSets, vkCmdBindDescriptorSets);
    LOAD_DEV(CmdDispatch, vkCmdDispatch);
    LOAD_DEV(CmdPipelineBarrier, vkCmdPipelineBarrier);
    LOAD_DEV(CmdCopyBuffer, vkCmdCopyBuffer);
    LOAD_DEV(QueueSubmit, vkQueueSubmit);
    LOAD_DEV(QueueWaitIdle, vkQueueWaitIdle);
    LOAD_DEV(CreateFence, vkCreateFence);
    LOAD_DEV(DestroyFence, vkDestroyFence);
    LOAD_DEV(WaitForFences, vkWaitForFences);
    LOAD_DEV(ResetFences, vkResetFences);
    LOAD_DEV(CreateBuffer, vkCreateBuffer);
    LOAD_DEV(DestroyBuffer, vkDestroyBuffer);
    LOAD_DEV(GetBufferMemoryRequirements, vkGetBufferMemoryRequirements);
    LOAD_DEV(AllocateMemory, vkAllocateMemory);
    LOAD_DEV(FreeMemory, vkFreeMemory);
    LOAD_DEV(BindBufferMemory, vkBindBufferMemory);
    LOAD_DEV(MapMemory, vkMapMemory);
    LOAD_DEV(UnmapMemory, vkUnmapMemory);
    LOAD_DEV(FlushMappedMemoryRanges, vkFlushMappedMemoryRanges);
    LOAD_DEV(InvalidateMappedMemoryRanges, vkInvalidateMappedMemoryRanges);
    LOAD_DEV(CreateShaderModule, vkCreateShaderModule);
    LOAD_DEV(DestroyShaderModule, vkDestroyShaderModule);
    LOAD_DEV(CreateDescriptorSetLayout, vkCreateDescriptorSetLayout);
    LOAD_DEV(DestroyDescriptorSetLayout, vkDestroyDescriptorSetLayout);
    LOAD_DEV(CreatePipelineLayout, vkCreatePipelineLayout);
    LOAD_DEV(DestroyPipelineLayout, vkDestroyPipelineLayout);
    LOAD_DEV(CreateDescriptorPool, vkCreateDescriptorPool);
    LOAD_DEV(DestroyDescriptorPool, vkDestroyDescriptorPool);
    LOAD_DEV(AllocateDescriptorSets, vkAllocateDescriptorSets);
    LOAD_DEV(UpdateDescriptorSets, vkUpdateDescriptorSets);
    LOAD_DEV(CreateComputePipelines, vkCreateComputePipelines);
    LOAD_DEV(DestroyPipeline, vkDestroyPipeline);
    LOAD_DEV(CreatePipelineCache, vkCreatePipelineCache);
    LOAD_DEV(DestroyPipelineCache, vkDestroyPipelineCache);
#undef LOAD_DEV

    api.GetDeviceQueue(device, queue_family, 0, &queue);

    VkCommandPoolCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = queue_family;
    VK_CHECK(api.CreateCommandPool(device, &cpi, nullptr, &cmd_pool));

    VkCommandBufferAllocateInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbi.commandPool = cmd_pool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    VK_CHECK(api.AllocateCommandBuffers(device, &cbi, &cmd));

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VK_CHECK(api.CreateFence(device, &fci, nullptr, &fence));

    api.GetPhysicalDeviceMemoryProperties(phys, &mem_props);

    // Report the texel-buffer limits, because dxc maps HLSL Buffer<float> onto a
    // Vulkan texel buffer and the backend therefore depends on them.
    {
      std::fprintf(stderr,
                   "[vulkan] limits: maxTexelBufferElements=%u "
                   "maxStorageBufferRange=%u\n",
                   props.limits.maxTexelBufferElements, props.limits.maxStorageBufferRange);
    }
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      const VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
      if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) memory_type_bits |= (1u << i);
      if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) host_visible_bits |= (1u << i);
      if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) host_cached_bits |= (1u << i);
    }
    if (std::getenv("IPL_VULKAN_TRACE")) {
      std::fprintf(stderr, "[vulkan] memory types: %u\n", mem_props.memoryTypeCount);
      for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
        std::fprintf(stderr, "  [%u] deviceLocal=%d hostVisible=%d hostCached=%d\n", i,
                     (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? 1 : 0,
                     (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? 1 : 0,
                     (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 1 : 0);
      }
    }
    return true;
  }

  void destroy() {
    if (device) {
      api.QueueWaitIdle(queue);
      if (fence) api.DestroyFence(device, fence, nullptr);
      if (cmd_pool) api.DestroyCommandPool(device, cmd_pool, nullptr);
      if (device) api.DestroyDevice(device, nullptr);
    }
    if (instance && api.DestroyInstance) api.DestroyInstance(instance, nullptr);
    if (api.dll) FreeLibrary(api.dll);
  }

  // --- buffers ------------------------------------------------------------

  // Pick a memory type.
  //
  // Preference order:
  //   1. HOST_CACHED     -- the fast host-visible memory; without it a host write may
  //                         not be visible to the device without an explicit flush, and
  //                         a host read of a device write may return stale bytes.
  //   2. HOST_VISIBLE + DEVICE_LOCAL -- on this UMA laptop the integrated GPU shares
  //                         system memory, so these are the device-local buffers that
  //                         the CPU can also reach.
  //   3. HOST_VISIBLE
  //   4. DEVICE_LOCAL
  uint32_t pick_memory_type(uint32_t required_bits, uint32_t preferred_bits,
                            uint32_t allowed_bits) const {
    for (uint32_t pass = 0; pass < 2; ++pass) {
      const uint32_t want = (pass == 0) ? preferred_bits : required_bits;
      for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if (!(allowed_bits & (1u << i))) continue;
        if (!(required_bits & (1u << i))) continue;
        if (!(want & (1u << i))) continue;
        return i;
      }
    }
    return UINT32_MAX;
  }

  bool create_buffer(VkDeviceSize bytes, Mem kind, VkBuf& out) {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(api.CreateBuffer(device, &bci, nullptr, &out.buf));

    VkMemoryRequirements mr{};
    api.GetBufferMemoryRequirements(device, out.buf, &mr);
    uint32_t idx = UINT32_MAX;
    if (kind == Mem::DeviceLocal) {
      idx = pick_memory_type(memory_type_bits, memory_type_bits & host_visible_bits,
                              mr.memoryTypeBits);
    } else {
      idx = pick_memory_type(host_visible_bits, host_cached_bits, mr.memoryTypeBits);
    }
    if (idx == UINT32_MAX) {
      std::fprintf(stderr, "[vulkan] no suitable memory type (bytes=%llu)\n",
                   (unsigned long long)bytes);
      return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = idx;
    VK_CHECK(api.AllocateMemory(device, &mai, nullptr, &out.mem));
    VK_CHECK(api.BindBufferMemory(device, out.buf, out.mem, 0));

    if (kind == Mem::HostVisible) {
      VK_CHECK(api.MapMemory(device, out.mem, 0, VK_WHOLE_SIZE, 0, &out.mapped));
    }
    out.bytes = bytes;
    return true;
  }

  // A dedicated uniform buffer (the cbuffer). It is a real SPIR-V uniform buffer, so
  // it needs VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT and must NOT be created with the
  // texel-buffer usage bits: on the AMD RDNA3 driver a buffer carrying BOTH the
  // uniform-buffer bit and a UNIFORM_TEXEL_BUFFER descriptor aborts the process.
  bool create_uniform_buffer(VkDeviceSize bytes, VkBuf& out) {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(api.CreateBuffer(device, &bci, nullptr, &out.buf));

    VkMemoryRequirements mr{};
    api.GetBufferMemoryRequirements(device, out.buf, &mr);
    uint32_t idx = pick_memory_type(host_visible_bits, host_cached_bits, mr.memoryTypeBits);
    if (idx == UINT32_MAX) {
      std::fprintf(stderr, "[vulkan] no host-visible memory type for the uniform buffer\n");
      return false;
    }
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = idx;
    VK_CHECK(api.AllocateMemory(device, &mai, nullptr, &out.mem));
    VK_CHECK(api.BindBufferMemory(device, out.buf, out.mem, 0));
    VK_CHECK(api.MapMemory(device, out.mem, 0, VK_WHOLE_SIZE, 0, &out.mapped));
    out.bytes = bytes;
    return true;
  }
  void destroy_buffer(VkBuf& b) {
    if (b.mapped) {
      api.UnmapMemory(device, b.mem);
      b.mapped = nullptr;
    }
    if (b.buf) api.DestroyBuffer(device, b.buf, nullptr);
    if (b.mem) api.FreeMemory(device, b.mem, nullptr);
    b.buf = VK_NULL_HANDLE;
    b.mem = VK_NULL_HANDLE;
  }

  void upload(const VkBuf& dst, const void* data, VkDeviceSize bytes) {
    std::memcpy(dst.mapped, data, (size_t)bytes);
    VkMappedMemoryRange r{};
    r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    r.memory = dst.mem;
    r.offset = 0;
    r.size = VK_WHOLE_SIZE;
    api.FlushMappedMemoryRanges(device, 1, &r);
  }

  void download(const VkBuf& src, void* data, VkDeviceSize bytes) {
    VkMappedMemoryRange r{};
    r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    r.memory = src.mem;
    r.offset = 0;
    r.size = VK_WHOLE_SIZE;
    api.InvalidateMappedMemoryRanges(device, 1, &r);
    std::memcpy(data, src.mapped, (size_t)bytes);
  }

  // --- descriptors / pipeline ---------------------------------------------

  // One storage buffer at binding 0/1/2 (read-only, read-only, read-write) plus one
  // uniform buffer at binding 3. This mirrors the D3D12 layout (t0, t1, u0, b0).
  bool create_set_layout() {
    // IMPORTANT -- descriptor types must match what dxc actually emits.
    //
    // With ByteAddressBuffer / RWByteAddressBuffer (see shaders/convt.hlsl for why the
    // shaders use byte-addressed buffers), dxc emits the classic SPIR-V storage
    // buffer:
    //
    //     OpTypeStruct { OpTypeRuntimeArray float }    decorated BufferBlock
    //     OpTypePointer Uniform type.ByteAddressBuffer
    //
    // which binds with VK_DESCRIPTOR_TYPE_STORAGE_BUFFER for all three data
    // resources. The cbuffer is a genuine SPIR-V uniform buffer (OpTypeStruct
    // decorated Block, Uniform storage class) and binds with UNIFORM_BUFFER.
    //
    // (For the record: dxc maps a HLSL typed buffer Buffer<float> onto a Vulkan TEXEL
    // BUFFER instead, which would need UNIFORM/STORAGE_TEXEL_BUFFER descriptors; the
    // AMD RDNA3 driver on this machine aborts the process on a UNIFORM_TEXEL_BUFFER
    // descriptor, so the byte-addressed form is used deliberately.)
    VkDescriptorSetLayoutBinding b[4]{};
    for (uint32_t i = 0; i < 3; ++i) {
      b[i].binding = i;
      b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      b[i].descriptorCount = 1;
      b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    b[3].binding = 3;
    b[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    b[3].descriptorCount = 1;
    b[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    di.bindingCount = 4;
    di.pBindings = b;
    VK_CHECK(api.CreateDescriptorSetLayout(device, &di, nullptr, &set_layout));

    VkPipelineLayoutCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &set_layout;
    pi.pushConstantRangeCount = 0;
    VK_CHECK(api.CreatePipelineLayout(device, &pi, nullptr, &pipe_layout));

    VkDescriptorPoolSize ps[2]{};
    // The pool must be able to hold several descriptor sets: the benchmarks allocate one
    // set per kernel variant, and a pool with maxSets==1 fails the second allocation with
    // VK_ERROR_OUT_OF_POOL_MEMORY (the VK_CHECK macro mislabels it).
    ps[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps[0].descriptorCount = 3 * 32;
    ps[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    ps[1].descriptorCount = 32;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 32;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = ps;
    VK_CHECK(api.CreateDescriptorPool(device, &dpi, nullptr, &desc_pool));
    return true;
  }

  VkDescriptorSet alloc_set() {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &set_layout;
    VkDescriptorSet s = VK_NULL_HANDLE;
    VK_CHECK(api.AllocateDescriptorSets(device, &ai, &s));
    return s;
  }

  void write_set(VkDescriptorSet s, const VkBuf& b0, const VkBuf& b1, const VkBuf& b2,
                 const VkBuf& ubo) {
    // For a texel-buffer descriptor the range is given in TEXELS, not bytes, and
    // VK_WHOLE_SIZE is NOT valid: it is defined as 0xFFFFFFFF, which for a texel
    // buffer means 4G texels and makes the driver read out of bounds (a device
    // abort on the RDNA3 driver). Use the actual element count instead.
    VkDescriptorBufferInfo bi[4]{};
    bi[0] = {b0.buf, 0, b0.bytes / 4};   // float elements
    bi[1] = {b1.buf, 0, b1.bytes / 4};
    bi[2] = {b2.buf, 0, b2.bytes / 4};
    bi[3] = {ubo.buf, 0, ubo.bytes};     // uniform buffer: range in bytes
    VkBuffer bi_buf[4] = {b0.buf, b1.buf, b2.buf, ubo.buf};
    VkDeviceSize bi_range[4] = {b0.bytes, b1.bytes, b2.bytes, ubo.bytes};
    VkDescriptorType types[4] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,   // binding 0: g_in  (read-only)
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,   // binding 1: g_wt  (read-only)
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,   // binding 2: g_out (read-write)
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,   // binding 3: Params (cbuffer)
    };
    // Debug override: IPL_VK_DESC=storage|uniform lets the descriptor types be chosen
    // from the environment while diagnosing the texel-buffer path.
    if (const char* ov = std::getenv("IPL_VK_DESC")) {
      if (std::strcmp(ov, "uniform") == 0) {
        types[0] = types[1] = types[2] = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      }
    }
    // Update one binding at a time. A single vkUpdateDescriptorSets call carrying
    // several descriptors of DIFFERENT types is legal, but the AMD RDNA3 driver
    // aborts the process on it in this configuration; one call per binding avoids
    // that and costs nothing (the driver does the work on the same fence).
    // Update one binding at a time. A single vkUpdateDescriptorSets call carrying
    // several descriptors of DIFFERENT types is legal, but the AMD RDNA3 driver
    // aborts the process on it in this configuration; one call per binding avoids
    // that and costs nothing (the driver does the work on the same fence).
    for (uint32_t i = 0; i < 4; ++i) {
      VkDescriptorBufferInfo bi{};
      bi.buffer = bi_buf[i];
      bi.offset = 0;
      bi.range = bi_range[i];
      VkWriteDescriptorSet w{};
      w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w.dstSet = s;
      w.dstBinding = i;
      w.descriptorCount = 1;
      w.descriptorType = types[i];
      w.pBufferInfo = &bi;
      std::fprintf(stderr, "[vulkan]   update binding %u type=%d buf=%p range=%llu\n", i,
                   (int)types[i], (void*)bi.buffer, (unsigned long long)bi.range);
      std::fflush(stderr);
      api.UpdateDescriptorSets(device, 1, &w, 0, nullptr);
      std::fprintf(stderr, "[vulkan]   binding %u updated\n", i);
      std::fflush(stderr);
    }
  }
  bool load_spirv(const std::string& path, std::vector<uint32_t>& code) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
      std::fprintf(stderr, "[vulkan] cannot open SPIR-V '%s'\n", path.c_str());
      return false;
    }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0 || (n % 4) != 0) {
      std::fprintf(stderr, "[vulkan] bad SPIR-V size %ld for '%s'\n", n, path.c_str());
      std::fclose(f);
      return false;
    }
    code.resize((size_t)n / 4);
    size_t got = std::fread(code.data(), 1, (size_t)n, f);
    std::fclose(f);
    if (got != (size_t)n) {
      std::fprintf(stderr, "[vulkan] short read on '%s'\n", path.c_str());
      return false;
    }
    return true;
  }

  bool create_pipeline(const std::string& spv_path, VkPipeline& out,
                       const char* entry_name = "main") {
    std::vector<uint32_t> code;
    if (!load_spirv(spv_path, code)) return false;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = code.size() * 4;
    smi.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(api.CreateShaderModule(device, &smi, nullptr, &mod));

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = mod;
    stage.pName = entry_name;

    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage = stage;
    cpi.layout = pipe_layout;

    VkPipelineCache cache = VK_NULL_HANDLE;
    VkPipelineCacheCreateInfo pcci{};
    pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    if (api.CreatePipelineCache) api.CreatePipelineCache(device, &pcci, nullptr, &cache);

    VkResult r = VK_SUCCESS;
    if (cache) {
      r = api.CreateComputePipelines(device, cache, 1, &cpi, nullptr, &out);
    } else {
      r = api.CreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &out);
    }
    if (cache) api.DestroyPipelineCache(device, cache, nullptr);
    api.DestroyShaderModule(device, mod, nullptr);
    if (r != VK_SUCCESS) {
      std::fprintf(stderr, "[vulkan] CreateComputePipelines failed: %s (%d) for %s\n",
                   vk_result_name(r), (int)r, spv_path.c_str());
      return false;
    }
    return true;
  }

  // --- recording / submit -------------------------------------------------

  void cmd_barrier(VkBuffer buf, VkAccessFlags src_access, VkAccessFlags dst_access,
                   VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
    VkBufferMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buf;
    b.offset = 0;
    b.size = VK_WHOLE_SIZE;
    api.CmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 1, &b, 0, nullptr);
  }

  void cmd_copy(VkBuffer dst, VkBuffer src, VkDeviceSize size) {
    VkBufferCopy c{};
    c.size = size;
    api.CmdCopyBuffer(cmd, src, dst, 1, &c);
  }

  // Record a complete frame: optional upload copies, the dispatch, optional download
  // copies, with the memory barriers that make each stage visible to the next.
  //
  //   uploads   : (dst device buffer, src staging buffer, size)
  //   out_copy  : (dst staging buffer, src device buffer, size)
  //
  // BARRIER ORDERING (this is the part that is easy to get wrong):
  //   * a barrier that publishes the SOURCE of a copy must come BEFORE the copy;
  //   * a barrier that publishes the DESTINATION of a copy must come AFTER the copy.
  // Putting the destination barrier before the copy leaves the copy unordered with
  // respect to the shader, and the shader then reads whatever was in the buffer before
  // the copy -- i.e. uninitialised device memory.
  struct Copy {
    VkBuffer dst;
    VkBuffer src;
    VkDeviceSize size;
  };

  // Upload copies only (no dispatch). Done once, outside the timed region, so that
  // the Vulkan timing measures the same thing the D3D12 benchmark measures:
  // dispatch + output copy + fence wait.
  void record_uploads(const std::vector<Copy>& uploads) {
    api.ResetCommandPool(device, cmd_pool, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    api.BeginCommandBuffer(cmd, &bi);
    for (const Copy& c : uploads) {
      // Host writes -> transfer reads (before the copy).
      cmd_barrier(c.src, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                  VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      VkBufferCopy bc{};
      bc.size = c.size;
      api.CmdCopyBuffer(cmd, c.src, c.dst, 1, &bc);
      // Transfer writes -> shader reads (AFTER the copy).
      cmd_barrier(c.dst, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    api.EndCommandBuffer(cmd);
  }

  // The timed frame: dispatch, then copy the output back to the staging buffer.
  // The uniform buffer (the cbuffer) is host-visible and written directly by the CPU.
  // The host write must be made visible to the shader: the flush publishes it to the
  // host cache, and the barrier below turns it into a shader-visible write.
  void record_frame(VkPipeline pipe, VkDescriptorSet set, uint32_t gx, uint32_t gy,
                    uint32_t gz, const std::vector<Copy>& downloads,
                    VkBuffer uniform_buf = VK_NULL_HANDLE) {
    api.ResetCommandPool(device, cmd_pool, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    api.BeginCommandBuffer(cmd, &bi);

    api.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    api.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &set, 0,
                              nullptr);

    if (uniform_buf != VK_NULL_HANDLE) {
      cmd_barrier(uniform_buf, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                  VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    api.CmdDispatch(cmd, gx, gy, gz);

    for (const Copy& c : downloads) {
      // Shader writes -> transfer reads (before the copy).
      cmd_barrier(c.src, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
      VkBufferCopy bc{};
      bc.size = c.size;
      api.CmdCopyBuffer(cmd, c.src, c.dst, 1, &bc);
      // Transfer writes -> host reads (after the copy).
      cmd_barrier(c.dst, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
    }

    api.EndCommandBuffer(cmd);
  }

  // Submit the recorded command buffer and wait on the fence. Returns the wall time of
  // the submit->fence-signalled window, i.e. the same quantity bench_convt.cpp measures
  // on the D3D12 side.
  bool submit_and_wait(double* out_ms) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    api.ResetFences(device, 1, &fence);
    const double t0 = vk_now_ms();
    VK_CHECK(api.QueueSubmit(queue, 1, &si, fence));
    VkResult r = api.WaitForFences(device, 1, &fence, VK_TRUE, 60ull * 1000 * 1000 * 1000);
    const double t1 = vk_now_ms();
    if (r != VK_SUCCESS) {
      std::fprintf(stderr, "[vulkan] WaitForFences: %s\n", vk_result_name(r));
      return false;
    }
    if (out_ms) *out_ms = t1 - t0;
    return true;
  }
};

}  // namespace ipl
