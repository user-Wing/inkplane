// Some Vulkan implementations expose only 128 MiB per storage descriptor.
// Device addresses let the same graph access its full 810 MiB tensors.
struct Tensor {
    uint64_t address;
    uint Load(uint p) { return vk::RawBufferLoad<uint>(address+p,4); }
    uint2 Load2(uint p) { return vk::RawBufferLoad<uint2>(address+p,4); }
    uint4 Load4(uint p) { return vk::RawBufferLoad<uint4>(address+p,4); }
    void Store(uint p,uint v) { vk::RawBufferStore<uint>(address+p,v,4); }
    void Store2(uint p,uint2 v) { vk::RawBufferStore<uint2>(address+p,v,4); }
    void Store4(uint p,uint4 v) { vk::RawBufferStore<uint4>(address+p,v,4); }
};
#define IPL_INPUT Tensor
static Tensor input={args.buffers[0]},aux={args.buffers[1]},prior={args.buffers[2]};
static Tensor constants={args.buffers[3]},residual={args.buffers[4]},output={args.buffers[5]};
