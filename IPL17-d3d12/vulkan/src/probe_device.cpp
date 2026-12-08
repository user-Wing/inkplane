// Minimal Vulkan device-creation probe, used to isolate a vkCreateDevice crash on this
// machine from any logic in vk_ctx.h. Prints a trace before every step.
#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#define TR(msg)                    \
  do {                             \
    std::fprintf(stderr, "%s\n", msg); \
    std::fflush(stderr);           \
  } while (0)

int main(int argc, char** argv) {
  const uint32_t api_ver = (argc > 1) ? (uint32_t)atoi(argv[1]) : (uint32_t)VK_API_VERSION_1_1;
  const int with_features = (argc > 2) ? atoi(argv[2]) : 0;
  TR("load");
  HMODULE dll = LoadLibraryW(L"vulkan-1.dll");
  if (!dll) { TR("no dll"); return 1; }
  auto GetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, "vkGetInstanceProcAddr");
  auto CreateInstance = (PFN_vkCreateInstance)GetProcAddress(dll, "vkCreateInstance");
  auto EnumeratePhysicalDevices =
      (PFN_vkEnumeratePhysicalDevices)GetProcAddress(dll, "vkEnumeratePhysicalDevices");
  auto GetPhysicalDeviceProperties =
      (PFN_vkGetPhysicalDeviceProperties)GetProcAddress(dll, "vkGetPhysicalDeviceProperties");
  auto GetPhysicalDeviceQueueFamilyProperties =
      (PFN_vkGetPhysicalDeviceQueueFamilyProperties)GetProcAddress(
          dll, "vkGetPhysicalDeviceQueueFamilyProperties");
  auto GetPhysicalDeviceFeatures =
      (PFN_vkGetPhysicalDeviceFeatures)GetProcAddress(dll, "vkGetPhysicalDeviceFeatures");
  auto CreateDevice = (PFN_vkCreateDevice)GetProcAddress(dll, "vkCreateDevice");
  TR("proc addrs ok");

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "probe";
  app.applicationVersion = 1;
  app.pEngineName = "probe";
  app.engineVersion = 1;
  app.apiVersion = api_ver;

  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  TR("CreateInstance");
  VkInstance inst = VK_NULL_HANDLE;
  VkResult r = CreateInstance(&ici, nullptr, &inst);
  std::fprintf(stderr, "CreateInstance -> %d\n", (int)r);
  if (r != VK_SUCCESS) return 2;

  uint32_t n = 0;
  EnumeratePhysicalDevices(inst, &n, nullptr);
  std::vector<VkPhysicalDevice> devs(n);
  EnumeratePhysicalDevices(inst, &n, devs.data());
  std::fprintf(stderr, "%u devices\n", n);
  if (!n) return 3;
  VkPhysicalDevice phys = devs[0];

  VkPhysicalDeviceProperties p{};
  GetPhysicalDeviceProperties(phys, &p);
  std::fprintf(stderr, "device: %s api=%u.%u.%u\n", p.deviceName,
               VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion),
               VK_VERSION_PATCH(p.apiVersion));

  uint32_t qn = 0;
  GetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
  std::vector<VkQueueFamilyProperties> qf(qn);
  GetPhysicalDeviceQueueFamilyProperties(phys, &qn, qf.data());
  uint32_t family = UINT32_MAX;
  for (uint32_t i = 0; i < qn; ++i) {
    std::fprintf(stderr, "  family %u flags=0x%x count=%u\n", i, qf[i].queueFlags,
                 qf[i].queueCount);
    if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && family == UINT32_MAX) family = i;
  }
  if (family == UINT32_MAX) { TR("no compute family"); return 4; }

  VkPhysicalDeviceFeatures feats{};
  GetPhysicalDeviceFeatures(phys, &feats);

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
  if (with_features) dci.pEnabledFeatures = &feats;

  TR("CreateDevice");
  VkDevice dev = VK_NULL_HANDLE;
  r = CreateDevice(phys, &dci, nullptr, &dev);
  std::fprintf(stderr, "CreateDevice -> %d (dev=%p)\n", (int)r, (void*)dev);
  if (r != VK_SUCCESS) return 5;
  TR("OK");
  return 0;
}
