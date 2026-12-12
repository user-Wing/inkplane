// Isolate the texel-buffer descriptor path: create a device, a buffer, and update a
// descriptor set with each candidate descriptor type, one at a time, reporting which
// call crashes the driver.
#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#define TR(msg)                       \
  do {                                \
    std::fprintf(stderr, "%s\n", msg); \
    std::fflush(stderr);              \
  } while (0)

int main(int argc, char** argv) {
  const VkDescriptorType type = (argc > 1) ? (VkDescriptorType)atoi(argv[1])
                                            : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
  const uint32_t range_mode = (argc > 2) ? (uint32_t)atoi(argv[2]) : 0;
  // 0 = element count, 1 = VK_WHOLE_SIZE
  TR("load");
  HMODULE dll = LoadLibraryW(L"vulkan-1.dll");
  if (!dll) { TR("no dll"); return 1; }
  auto GIPA = (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, "vkGetInstanceProcAddr");
  auto CreateInstance = (PFN_vkCreateInstance)GetProcAddress(dll, "vkCreateInstance");
  auto EnumeratePhysicalDevices =
      (PFN_vkEnumeratePhysicalDevices)GetProcAddress(dll, "vkEnumeratePhysicalDevices");
  auto GetPhysicalDeviceProperties =
      (PFN_vkGetPhysicalDeviceProperties)GetProcAddress(dll, "vkGetPhysicalDeviceProperties");
  auto GetPhysicalDeviceQueueFamilyProperties =
      (PFN_vkGetPhysicalDeviceQueueFamilyProperties)GetProcAddress(
          dll, "vkGetPhysicalDeviceQueueFamilyProperties");

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "probe_texel";
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  VkInstance inst = VK_NULL_HANDLE;
  if (CreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) { TR("CreateInstance failed"); return 2; }

  uint32_t n = 0;
  EnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> devs(n);
  EnumeratePhysicalDevices(inst, &n, devs.data());
  VkPhysicalDevice phys = devs[0];
  uint32_t qn = 0;
  GetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
  std::vector<VkQueueFamilyProperties> qf(qn);
  GetPhysicalDeviceQueueFamilyProperties(phys, &qn, qf.data());
  uint32_t family = 0;
  for (uint32_t i = 0; i < qn; ++i)
    if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family = i; break; }

  auto GetDeviceProcAddr = (PFN_vkGetDeviceProcAddr)GetProcAddress(dll, "vkGetDeviceProcAddr");
  auto CreateDevice = (PFN_vkCreateDevice)GetProcAddress(dll, "vkCreateDevice");
  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{};
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  VkDevice dev = VK_NULL_HANDLE;
  if (CreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) { TR("CreateDevice failed"); return 4; }

  auto CreateBuffer = (PFN_vkCreateBuffer)GetDeviceProcAddr(dev, "vkCreateBuffer");
  auto GetBufferMemoryRequirements =
      (PFN_vkGetBufferMemoryRequirements)GetDeviceProcAddr(dev, "vkGetBufferMemoryRequirements");
  auto AllocateMemory = (PFN_vkAllocateMemory)GetDeviceProcAddr(dev, "vkAllocateMemory");
  auto FreeMemory = (PFN_vkFreeMemory)GetDeviceProcAddr(dev, "vkFreeMemory");
  auto BindBufferMemory = (PFN_vkBindBufferMemory)GetDeviceProcAddr(dev, "vkBindBufferMemory");
  auto GetPhysicalDeviceMemoryProperties =
      (PFN_vkGetPhysicalDeviceMemoryProperties)GetProcAddress(
          dll, "vkGetPhysicalDeviceMemoryProperties");
  auto CreateDescriptorSetLayout =
      (PFN_vkCreateDescriptorSetLayout)GetDeviceProcAddr(dev, "vkCreateDescriptorSetLayout");
  auto CreateDescriptorPool =
      (PFN_vkCreateDescriptorPool)GetDeviceProcAddr(dev, "vkCreateDescriptorPool");
  auto AllocateDescriptorSets =
      (PFN_vkAllocateDescriptorSets)GetDeviceProcAddr(dev, "vkAllocateDescriptorSets");
  auto UpdateDescriptorSets =
      (PFN_vkUpdateDescriptorSets)GetDeviceProcAddr(dev, "vkUpdateDescriptorSets");

  VkPhysicalDeviceMemoryProperties mp{};
  GetPhysicalDeviceMemoryProperties(phys, &mp);
  uint32_t mtype = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
    if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
      mtype = i;
      break;
    }
  }

  const VkDeviceSize bytes = 1024;
  VkBufferCreateInfo bci{};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = bytes;
  bci.usage = VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
              VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
              VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer buf = VK_NULL_HANDLE;
  TR("CreateBuffer");
  if (CreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) { TR("CreateBuffer failed"); return 5; }
  VkMemoryRequirements mr{};
  GetBufferMemoryRequirements(dev, buf, &mr);
  VkMemoryAllocateInfo mai{};
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = mr.size;
  mai.memoryTypeIndex = mtype;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  TR("AllocateMemory");
  if (AllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) { TR("AllocateMemory failed"); return 6; }
  TR("BindBufferMemory");
  BindBufferMemory(dev, buf, mem, 0);

  // Optionally add a second binding of a different type (the real layout mixes a
  // texel buffer with a uniform buffer in one set).
  const int mix = (argc > 3) ? atoi(argv[3]) : 0;
  VkDescriptorSetLayoutBinding binds[4]{};
  uint32_t nbinds = 1;
  binds[0].binding = 0;
  binds[0].descriptorType = type;
  binds[0].descriptorCount = 1;
  binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  VkDescriptorPoolSize pool_sizes[3]{};
  uint32_t npool = 1;
  pool_sizes[0].type = type;
  pool_sizes[0].descriptorCount = 4;
  if (mix == 1) {
    // one texel + one uniform buffer
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    nbinds = 2;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    pool_sizes[1].descriptorCount = 4;
    npool = 2;
  } else if (mix == 2) {
    // the exact layout the backend uses:
    //   0,1 = read-only texel buffers, 2 = read-write texel buffer, 3 = uniform buffer
    binds[1].binding = 1;
    binds[1].descriptorType = type;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[2].binding = 2;
    binds[2].descriptorType = (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)
                                 ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                                 : type;
    binds[2].descriptorCount = 1;
    binds[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[3].binding = 3;
    binds[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binds[3].descriptorCount = 1;
    binds[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    nbinds = 4;
    pool_sizes[1].type = binds[2].descriptorType;
    pool_sizes[1].descriptorCount = 4;
    pool_sizes[2].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    pool_sizes[2].descriptorCount = 4;
    npool = 3;
  }

  VkDescriptorSetLayoutCreateInfo dslc{};
  dslc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dslc.bindingCount = nbinds;
  dslc.pBindings = binds;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  TR("CreateDescriptorSetLayout");
  if (CreateDescriptorSetLayout(dev, &dslc, nullptr, &dsl) != VK_SUCCESS) {
    TR("CreateDescriptorSetLayout failed");
    return 7;
  }

  VkDescriptorPoolSize ps[3]{};
  ps[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
  ps[0].descriptorCount = 2 * 32;
  ps[1].type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
  ps[1].descriptorCount = 32;
  ps[2].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  ps[2].descriptorCount = 32;
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = 32;
  dpci.poolSizeCount = 3;
  dpci.pPoolSizes = ps;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  TR("CreateDescriptorPool");
  if (CreateDescriptorPool(dev, &dpci, nullptr, &pool) != VK_SUCCESS) {
    TR("CreateDescriptorPool failed");
    return 8;
  }

  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = pool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &dsl;
  VkDescriptorSet set = VK_NULL_HANDLE;
  TR("AllocateDescriptorSets");
  if (AllocateDescriptorSets(dev, &dsai, &set) != VK_SUCCESS) {
    TR("AllocateDescriptorSets failed");
    return 9;
  }

  // Optionally bind the SAME buffer to two different bindings, which is what the
  // probe_gemm harness does (it passes in_dev for both binding 0 and binding 1).
  const bool same_buf = (argc > 5) ? atoi(argv[5]) != 0 : false;

  VkDescriptorBufferInfo bi{};
  bi.buffer = buf;
  bi.offset = 0;
  bi.range = (range_mode == 0) ? (bytes / 4) : VK_WHOLE_SIZE;

  if (same_buf) {
    VkDescriptorBufferInfo bi2 = bi;
    VkWriteDescriptorSet w2{};
    w2.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w2.dstSet = set;
    w2.dstBinding = 1;
    w2.descriptorCount = 1;
    w2.descriptorType = type;
    w2.pBufferInfo = &bi2;
    TR("UpdateDescriptorSets (same buffer, second binding)");
    UpdateDescriptorSets(dev, 1, &w2, 0, nullptr);
    TR("second binding OK");
  }

  // Write EVERY binding with its own descriptor type, one call per binding.
  for (uint32_t i = 0; i < nbinds; ++i) {
    VkDescriptorBufferInfo bi_i{};
    bi_i.buffer = buf;
    bi_i.offset = 0;
    bi_i.range = (binds[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                     ? (VkDeviceSize)bytes
                     : (VkDeviceSize)(bytes / 4);
    VkWriteDescriptorSet w_i{};
    w_i.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w_i.dstSet = set;
    w_i.dstBinding = i;
    w_i.descriptorCount = 1;
    w_i.descriptorType = binds[i].descriptorType;
    w_i.pBufferInfo = &bi_i;
    std::fprintf(stderr, "  update binding %u type=%d range=%llu\n", i,
                 (int)binds[i].descriptorType, (unsigned long long)bi_i.range);
    std::fflush(stderr);
    UpdateDescriptorSets(dev, 1, &w_i, 0, nullptr);
    std::fprintf(stderr, "  binding %u OK\n", i);
    std::fflush(stderr);
  }
  TR("all bindings updated OK");
  return 0;
}
