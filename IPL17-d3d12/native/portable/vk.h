#pragma once
#include <vulkan/vulkan.h>
namespace address {
#include <address/shaders.h>
}
static_assert(std::size(kernels)==22 && std::size(address::kernels)==std::size(kernels),
              "rebuild Vulkan shaders with shaders.py vk address");

class Device {
    struct Buffer {
        VkBuffer data{};
        VkDeviceMemory memory{};
        UINT bytes{};
        VkDeviceAddress address{};
    };
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkDevice dev{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkDescriptorSetLayout layout{};
    VkDescriptorPool descriptors{};
    VkPipelineLayout pipelineLayout{};
    VkPipeline pipelinesById[std::size(kernels)]{};
    VkQueryPool timestamps{};
    UINT64 clockMask=0;
    PFN_vkGetBufferDeviceAddress getAddress=nullptr;
    bool windowed=false;
    std::vector<Buffer> buffers;
    Buffer stage;
    void* mapped=nullptr;
    std::map<Slots,VkDescriptorSet> sets;

    static void check(VkResult result,const char* where) {
        if(result!=VK_SUCCESS) throw std::runtime_error(std::string(where)+" VkResult "+std::to_string(result));
    }
    void make(Buffer& b,UINT bytes,bool host) {
        b.bytes=bytes;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size=bytes;
        ci.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if(!host) ci.usage|=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if(!host && getAddress) ci.usage|=VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        check(vkCreateBuffer(dev,&ci,nullptr,&b.data),"vkCreateBuffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev,b.data,&req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        VkMemoryAllocateFlagsInfo flagsInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flagsInfo.flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        if(getAddress && !host) ai.pNext=&flagsInfo;
        ai.allocationSize=req.size;
        UINT need=host?VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT:VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        // rANS reads this mapping after every group. Uncached host-visible
        // memory can cost far more than the device copy itself.
        UINT index=NoBuffer;
        for(UINT i=0;i<memory.memoryTypeCount;++i) {
            auto flags=memory.memoryTypes[i].propertyFlags;
            if(!(req.memoryTypeBits&(1u<<i)) || (flags&need)!=need) continue;
            index=i;
            if(!host || (flags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) break;
        }
        require(index!=NoBuffer,"Vulkan memory type");
        ai.memoryTypeIndex=index;
        check(vkAllocateMemory(dev,&ai,nullptr,&b.memory),"vkAllocateMemory");
        check(vkBindBufferMemory(dev,b.data,b.memory,0),"vkBindBufferMemory");
        if(getAddress && !host) {
            VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            info.buffer=b.data;
            b.address=getAddress(dev,&info);
            require(b.address,"Vulkan buffer address");
        }
        if(host) check(vkMapMemory(dev,b.memory,0,bytes,0,&mapped),"vkMapMemory");
    }
    void release(Buffer& b) {
        vkDestroyBuffer(dev,b.data,nullptr);
        vkFreeMemory(dev,b.memory,nullptr);
        b={};
    }
    void start() {
        check(vkResetCommandPool(dev,pool,0),"vkResetCommandPool");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd,&bi),"vkBeginCommandBuffer");
    }
    void submit() {
        check(vkEndCommandBuffer(cmd),"vkEndCommandBuffer");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount=1;
        si.pCommandBuffers=&cmd;
        check(vkResetFences(dev,1,&fence),"vkResetFences");
        check(vkQueueSubmit(queue,1,&si,fence),"vkQueueSubmit");
        check(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"vkWaitForFences");
    }
    void barrier() {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,
                             1,&b,0,nullptr,0,nullptr);
    }
    void stamp(UINT i) {
        if(timestamps) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,i);
    }
    VkDescriptorSet bindings(const Slots& slots) {
        auto& set=sets[slots];
        if(set) return set;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool=descriptors;
        ai.descriptorSetCount=1;
        ai.pSetLayouts=&layout;
        check(vkAllocateDescriptorSets(dev,&ai,&set),"vkAllocateDescriptorSets");
        VkDescriptorBufferInfo info[6]{};
        VkWriteDescriptorSet writes[6]{};
        for(UINT i=0;i<6;++i) {
            const auto& b=buffers[slots[i]];
            info[i]={b.data,0,b.bytes};
            auto& w=writes[i];
            w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet=set;
            w.dstBinding=i;
            w.descriptorCount=1;
            w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo=&info[i];
        }
        vkUpdateDescriptorSets(dev,6,writes,0,nullptr);
        return set;
    }
public:
    std::string adapter_name;
    UINT64 dedicated_vram=0;
    void create(bool high,UINT largest) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName="IPL17";
        app.apiVersion=VK_API_VERSION_1_2;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo=&app;
        check(vkCreateInstance(&ci,nullptr,&instance),"vkCreateInstance");
        UINT n=0;
        check(vkEnumeratePhysicalDevices(instance,&n,nullptr),"enumerate");
        std::vector<VkPhysicalDevice> devices(n);
        check(vkEnumeratePhysicalDevices(instance,&n,devices.data()),"devices");
        int best=-1;
        UINT family=0;
        for(auto candidate:devices) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(candidate,&p);
            if(p.apiVersion<VK_API_VERSION_1_1) continue;
            int rank=p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU?(high?3:2):
                     p.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU?(high?2:3):1;
            if(rank<=best) continue;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate,&n,nullptr);
            std::vector<VkQueueFamilyProperties> families(n);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate,&n,families.data());
            for(UINT i=0;i<n;i++) if(families[i].queueFlags&VK_QUEUE_COMPUTE_BIT) {
                physical=candidate;
                props=p;
                family=i;
                best=rank;
                UINT bits=families[i].timestampValidBits;
                clockMask=bits?UINT64_MAX>>(64-bits):0;
                break;
            }
        }
        require(physical,"no Vulkan 1.1 compute queue");
        // The windowed kernel uses 64*21 float2 plus (64+4)*64 floats.
        windowed=props.limits.maxComputeSharedMemorySize>=28160 && props.limits.maxComputeWorkGroupSize[0]>=256;
        adapter_name=props.deviceName;
        vkGetPhysicalDeviceMemoryProperties(physical,&memory);
        for(UINT i=0;i<memory.memoryHeapCount;++i)
            if(memory.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                dedicated_vram=std::max<UINT64>(dedicated_vram,memory.memoryHeaps[i].size);
        float priority=1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex=family;
        qi.queueCount=1;
        qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        VkPhysicalDeviceBufferDeviceAddressFeatures features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceFeatures base{};
        if(largest>props.limits.maxStorageBufferRange) {
            require(props.apiVersion>=VK_API_VERSION_1_2,"large tensors require Vulkan 1.2 buffer addresses on this device");
            features.bufferDeviceAddress=base.shaderInt64=VK_TRUE;
            di.pNext=&features;
            di.pEnabledFeatures=&base;
        }
        di.queueCreateInfoCount=1;
        di.pQueueCreateInfos=&qi;
        check(vkCreateDevice(physical,&di,nullptr,&dev),"vkCreateDevice");
        if(features.bufferDeviceAddress) {
            getAddress=reinterpret_cast<PFN_vkGetBufferDeviceAddress>(vkGetDeviceProcAddr(dev,"vkGetBufferDeviceAddress"));
            require(getAddress,"Vulkan device address unavailable");
        }
        vkGetDeviceQueue(dev,family,0,&queue);
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex=family;
        check(vkCreateCommandPool(dev,&pi,nullptr,&pool),"vkCreateCommandPool");
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool=pool;
        ai.commandBufferCount=1;
        check(vkAllocateCommandBuffers(dev,&ai,&cmd),"vkAllocateCommandBuffers");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(dev,&fi,nullptr,&fence),"vkCreateFence");
        if(clockMask) {
            VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            q.queryType=VK_QUERY_TYPE_TIMESTAMP;
            q.queryCount=4;
            check(vkCreateQueryPool(dev,&q,nullptr,&timestamps),"vkCreateQueryPool");
        }
    }
    void pipelines() {
        VkDescriptorSetLayoutBinding b[6]{};
        for(UINT i=0;i<6;++i) b[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount=6;
        li.pBindings=b;
        check(vkCreateDescriptorSetLayout(dev,&li,nullptr,&layout),"vkCreateDescriptorSetLayout");
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,6*1024};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets=1024;
        dp.poolSizeCount=1;
        dp.pPoolSizes=&size;
        check(vkCreateDescriptorPool(dev,&dp,nullptr,&descriptors),"vkCreateDescriptorPool");
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,UINT(sizeof(Pass::args)+(getAddress?6*sizeof(VkDeviceAddress):0))};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount=getAddress?0:1;
        pl.pushConstantRangeCount=1;
        pl.pSetLayouts=&layout;
        pl.pPushConstantRanges=&range;
        check(vkCreatePipelineLayout(dev,&pl,nullptr,&pipelineLayout),"vkCreatePipelineLayout");
        for(UINT i=0;i<std::size(kernels);++i) if(kernels[i].size) {
            if((windowed && i==21) || (!windowed && i==12)) continue;
            VkShaderModuleCreateInfo sc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sc.codeSize=getAddress?address::kernels[i].size:kernels[i].size;
            sc.pCode=reinterpret_cast<const uint32_t*>(getAddress?address::kernels[i].code:kernels[i].code);
            VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cp.layout=pipelineLayout;
            cp.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cp.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
            cp.stage.pName="main";
            check(vkCreateShaderModule(dev,&sc,nullptr,&cp.stage.module),"vkCreateShaderModule");
            auto result=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&cp,nullptr,&pipelinesById[i]);
            vkDestroyShaderModule(dev,cp.stage.module,nullptr);
            check(result,"vkCreateComputePipelines");
        }
    }
    void allocate(const std::vector<UINT>& sizes) {
        constexpr UINT stageBytes=3840*2160*6;
#ifndef _WIN32
        // On llvmpipe all device buffers compete with the OS for system RAM.
        if(props.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU) {
            UINT64 required=stageBytes;
            for(UINT bytes:sizes) required+=bytes;
            if(required>dedicated_vram)
                throw std::runtime_error("software Vulkan heap too small: need "+
                    std::to_string(required)+" bytes, device reports "+std::to_string(dedicated_vram));
        }
#endif
        buffers.resize(sizes.size());
        for(UINT i=0;i<sizes.size();++i) {
            make(buffers[i],sizes[i],false);
        }
        make(stage,stageBytes,true);
    }
    void upload(UINT slot,const void* data,UINT n) {
        for(UINT at=0;at<n;at+=stage.bytes) {
            UINT len=std::min(n-at,stage.bytes);
            memcpy(mapped,static_cast<const char*>(data)+at,len);
            start();
            VkBufferCopy copy{0,at,len};
            vkCmdCopyBuffer(cmd,stage.data,buffers[slot].data,1,&copy);
            submit();
        }
    }
    void begin(UINT in,const void* data,UINT n) {
        start();
        if(timestamps) vkCmdResetQueryPool(cmd,timestamps,0,4);
        stamp(0);
        if(n) {
            require(n<=stage.bytes,"stage input");
            memcpy(mapped,data,n);
            VkBufferCopy copy{0,0,n};
            vkCmdCopyBuffer(cmd,stage.data,buffers[in].data,1,&copy);
        }
        stamp(1);
    }
    void dispatch(Pass p,const Slots& slots) {
        if(p.kernel==12 && !windowed) {
            p.kernel=21;
            p.groupsX*=p.args[10]*p.args[10];
        }
        barrier();
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipelinesById[p.kernel]);
        if(getAddress) {
            VkDeviceAddress ptr[6];
            for(UINT i=0;i<6;++i) ptr[i]=buffers[slots[i]].address;
            vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,sizeof(p.args),sizeof(ptr),ptr);
        } else {
            auto set=bindings(slots);
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipelineLayout,0,1,&set,0,nullptr);
        }
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p.args),p.args);
        vkCmdDispatch(cmd,p.groupsX,p.groupsY,p.groupsZ);
    }
    void copy(UINT dst,UINT src,UINT n) {
        barrier();
        VkBufferCopy part{0,0,n};
        vkCmdCopyBuffer(cmd,buffers[src].data,buffers[dst].data,1,&part);
    }
    Timings finish(UINT out,void* dst,UINT n) {
        stamp(2);
        if(n) {
            require(n<=stage.bytes,"stage output");
            barrier();
            VkBufferCopy part{0,0,n};
            vkCmdCopyBuffer(cmd,buffers[out].data,stage.data,1,&part);
        }
        stamp(3);
        submit();
        if(n) memcpy(dst,mapped,n);
        Timings times{};
        if(timestamps) {
            UINT64 t[4]{};
            check(vkGetQueryPoolResults(dev,timestamps,0,4,sizeof(t),t,sizeof(t[0]),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamps");
            auto ms=[&](UINT i){return ((t[i+1]-t[i])&clockMask)*double(props.limits.timestampPeriod)*1e-6;};
            times.gpuUpload=ms(0);
            times.gpuCompute=ms(1);
            times.gpuRead=ms(2);
        }
        return times;
    }
    ~Device() {
        if(dev) {
            vkDeviceWaitIdle(dev);
            vkDestroyCommandPool(dev,pool,nullptr);
            vkDestroyDescriptorPool(dev,descriptors,nullptr);
            for(auto pipe:pipelinesById) vkDestroyPipeline(dev,pipe,nullptr);
            vkDestroyPipelineLayout(dev,pipelineLayout,nullptr);
            vkDestroyDescriptorSetLayout(dev,layout,nullptr);
            vkDestroyQueryPool(dev,timestamps,nullptr);
            vkDestroyFence(dev,fence,nullptr);
            if(mapped) vkUnmapMemory(dev,stage.memory);
            release(stage);
            for(auto& b:buffers) release(b);
            vkDestroyDevice(dev,nullptr);
        }
        if(instance) vkDestroyInstance(instance,nullptr);
    }
};
