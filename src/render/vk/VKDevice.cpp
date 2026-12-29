#include "VKDevice.hpp"
#include "VKFormats.hpp"
#include "shaders/VKShaders.hpp"
#include "../RenderStats.hpp"
#include "../../Compositor.hpp"
#include "../../debug/log/Logger.hpp"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <set>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

using namespace Render::VK;

static inline size_t alignUp(size_t value, size_t alignment) {
    if (alignment <= 1)
        return value;
    return (value + alignment - 1) & ~(alignment - 1);
}

CVKDevice::CVKDevice() {
    const auto initStart = CRenderStats::Clock::now();

    if (!initInstance())
        return;
    if (!selectPhysicalDevice())
        return;
    if (!initLogicalDevice())
        return;
    if (!initHeaps())
        return;
    if (!initFrameRing())
        return;

    queryDRMFormats();

    VkPipelineCacheCreateInfo cacheCI{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
    };
    vkCreatePipelineCache(m_device, &cacheCI, nullptr, &m_pipelineCache);

    // Pre-warm common 8-bit & 10-bit HDR swapchain pipelines so runtime HDR toggle has zero compile hitch!
    for (VkFormat fmt : {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_A2R10G10B10_UNORM_PACK32}) {
        for (int k = 0; k <= PIPELINE_UBER; ++k) {
            getPipeline(static_cast<eVKPipelineKind>(k), fmt, false);
            getPipeline(static_cast<eVKPipelineKind>(k), fmt, true);
        }
    }

    m_ok = true;
    const double initUs = std::chrono::duration<double, std::micro>(CRenderStats::Clock::now() - initStart).count();
    renderStats().recordInitTimeUs(initUs);
    LOG(Log::DEBUG, "[VK14] Initialized on {} (Vulkan {}.{}.{}, unifiedLayouts={}, highPrioQueue={}, init={:.2f}ms)", m_props.deviceName,
        VK_API_VERSION_MAJOR(m_props.apiVersion), VK_API_VERSION_MINOR(m_props.apiVersion), VK_API_VERSION_PATCH(m_props.apiVersion), m_unifiedImageLayouts, m_highPriorityQueue,
        initUs / 1000.0);
}

CVKDevice::~CVKDevice() {
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
        flushDeferredDeletes(true);

        if (m_computePipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(m_device, m_computePipeline, nullptr);
        for (auto& [key, pipe] : m_pipelines) {
            if (pipe != VK_NULL_HANDLE)
                vkDestroyPipeline(m_device, pipe, nullptr);
        }
        m_pipelines.clear();

        if (m_pipelineCache != VK_NULL_HANDLE)
            vkDestroyPipelineCache(m_device, m_pipelineCache, nullptr);
        if (m_timestampPool != VK_NULL_HANDLE)
            vkDestroyQueryPool(m_device, m_timestampPool, nullptr);
        if (m_timelineSem != VK_NULL_HANDLE)
            vkDestroySemaphore(m_device, m_timelineSem, nullptr);

        for (auto& f : m_frames) {
            for (VkSemaphore s : f.waitSems) {
                if (s != VK_NULL_HANDLE)
                    vkDestroySemaphore(m_device, s, nullptr);
            }
            f.waitSems.clear();
            if (f.exportSem != VK_NULL_HANDLE)
                vkDestroySemaphore(m_device, f.exportSem, nullptr);
            if (f.cmdPool != VK_NULL_HANDLE)
                vkDestroyCommandPool(m_device, f.cmdPool, nullptr);
        }

        if (m_immFence != VK_NULL_HANDLE)
            vkDestroyFence(m_device, m_immFence, nullptr);
        if (m_immCmdPool != VK_NULL_HANDLE)
            vkDestroyCommandPool(m_device, m_immCmdPool, nullptr);

        auto destroyBuf = [&](VkBuffer& buf, VkDeviceMemory& mem) {
            if (buf != VK_NULL_HANDLE)
                vkDestroyBuffer(m_device, buf, nullptr);
            if (mem != VK_NULL_HANDLE)
                vkFreeMemory(m_device, mem, nullptr);
            buf = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
        };

        destroyBuf(m_readbackBuf, m_readbackMem);
        destroyBuf(m_asyncStagingBuf, m_asyncStagingMem);
        destroyBuf(m_stagingBuf, m_stagingMem);
        destroyBuf(m_gpuHeapBuf, m_gpuHeapMem);
        destroyBuf(m_samplerHeapBuf, m_samplerHeapMem);
        destroyBuf(m_resourceHeapBuf, m_resourceHeapMem);

        vkDestroyDevice(m_device, nullptr);
    }

    if (m_instance != VK_NULL_HANDLE)
        vkDestroyInstance(m_instance, nullptr);
}

bool CVKDevice::ok() const {
    return m_ok;
}

VkDevice CVKDevice::device() const {
    return m_device;
}

VkPhysicalDevice CVKDevice::physDevice() const {
    return m_physDevice;
}

VkQueue CVKDevice::queue() const {
    return m_queue;
}

uint32_t CVKDevice::queueFamilyIndex() const {
    return m_queueFamily;
}

const SVKDeviceProcs& CVKDevice::procs() const {
    return m_procs;
}

const VkPhysicalDeviceProperties& CVKDevice::props() const {
    return m_props;
}

bool CVKDevice::unifiedImageLayouts() const {
    return m_unifiedImageLayouts;
}

bool CVKDevice::fp16Supported() const {
    return m_fp16Supported;
}

VkImageLayout CVKDevice::generalLayout() const {
    return VK_IMAGE_LAYOUT_GENERAL;
}

std::string CVKDevice::deviceName() const {
    return m_props.deviceName;
}

bool CVKDevice::isNvidia() const {
    return m_props.vendorID == 0x10DE;
}

bool CVKDevice::isIntel() const {
    return m_props.vendorID == 0x8086;
}

bool CVKDevice::isSoftware() const {
    return m_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
}

bool CVKDevice::initInstance() {
    VkApplicationInfo appInfo{
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "Hyprland",
        .applicationVersion = VK_MAKE_API_VERSION(0, 0, 57, 0),
        .pEngineName        = "Hyprland-VK14",
        .engineVersion      = VK_MAKE_API_VERSION(0, 1, 0, 0),
        .apiVersion         = VK_API_VERSION_1_4,
    };

    std::vector<const char*> layers;
    const char*              valEnv = std::getenv("HYPRLAND_VK_VALIDATION");
    if (valEnv && std::string_view(valEnv) == "1")
        layers.push_back("VK_LAYER_KHRONOS_validation");

    VkInstanceCreateInfo ci{
        .sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo        = &appInfo,
        .enabledLayerCount       = static_cast<uint32_t>(layers.size()),
        .ppEnabledLayerNames     = layers.data(),
        .enabledExtensionCount   = 0,
        .ppEnabledExtensionNames = nullptr,
    };

    if (const VkResult res = vkCreateInstance(&ci, nullptr, &m_instance); res != VK_SUCCESS) {
        LOG(Log::CRIT, "[VK14] vkCreateInstance failed: {}", static_cast<int>(res));
        return false;
    }

    return true;
}

static bool hasDeviceExtension(VkPhysicalDevice pd, const char* extName) {
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, exts.data());
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, extName) == 0)
            return true;
    }
    return false;
}

bool CVKDevice::selectPhysicalDevice() {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(m_instance, &count, nullptr);
    if (count == 0) {
        LOG(Log::CRIT, "[VK14] No Vulkan physical devices found");
        return false;
    }

    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(m_instance, &count, devices.data());

    // Match Aquamarine's DRM device major/minor if available
    bool    haveDrmDev = false;
    int64_t targetMaj  = -1;
    int64_t targetMin  = -1;
    if (Core::compositor()) {
        const int fd = Core::compositor()->m_drmRenderNode.fd >= 0 ? Core::compositor()->m_drmRenderNode.fd : Core::compositor()->m_drm.fd;
        if (fd >= 0) {
            struct stat st{};
            if (fstat(fd, &st) == 0) {
                haveDrmDev = true;
                targetMaj  = major(st.st_rdev);
                targetMin  = minor(st.st_rdev);
            }
        }
    }

    VkPhysicalDevice fallback = VK_NULL_HANDLE;
    for (auto pd : devices) {
        VkPhysicalDeviceDrmPropertiesEXT drmProps{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
        };
        VkPhysicalDeviceProperties2 props2{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = hasDeviceExtension(pd, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME) ? &drmProps : nullptr,
        };
        vkGetPhysicalDeviceProperties2(pd, &props2);

        if (props2.properties.apiVersion < VK_API_VERSION_1_4)
            continue;
        if (!hasDeviceExtension(pd, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME))
            continue;
        if (!hasDeviceExtension(pd, VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME))
            continue;

        if (haveDrmDev && props2.pNext) {
            const bool matchPrimary = drmProps.hasPrimary && drmProps.primaryMajor == targetMaj && drmProps.primaryMinor == targetMin;
            const bool matchRender  = drmProps.hasRender && drmProps.renderMajor == targetMaj && drmProps.renderMinor == targetMin;
            if (matchPrimary || matchRender) {
                m_physDevice = pd;
                break;
            }
        }

        if (fallback == VK_NULL_HANDLE || props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            fallback = pd;
    }

    if (m_physDevice == VK_NULL_HANDLE)
        m_physDevice = fallback;

    if (m_physDevice == VK_NULL_HANDLE) {
        LOG(Log::CRIT, "[VK14] No Vulkan 1.4 device with VK_EXT_descriptor_heap found");
        return false;
    }

    m_heapProps = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT,
    };
    VkPhysicalDeviceProperties2 props2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &m_heapProps,
    };
    vkGetPhysicalDeviceProperties2(m_physDevice, &props2);
    m_props = props2.properties;
    vkGetPhysicalDeviceMemoryProperties(m_physDevice, &m_memProps);

    // Check FP16 render target support
    VkFormatProperties fp16Props{};
    vkGetPhysicalDeviceFormatProperties(m_physDevice, VK_FORMAT_R16G16B16A16_SFLOAT, &fp16Props);
    m_fp16Supported = (fp16Props.optimalTilingFeatures & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) ==
        (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);

    return true;
}

bool CVKDevice::initLogicalDevice() {
    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(m_physDevice, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> qProps(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(m_physDevice, &qCount, qProps.data());

    bool foundQueue = false;
    for (uint32_t i = 0; i < qCount; ++i) {
        if ((qProps[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            m_queueFamily = i;
            foundQueue    = true;
            break;
        }
    }
    if (!foundQueue) {
        LOG(Log::CRIT, "[VK14] No graphics+compute queue family found");
        return false;
    }

    std::vector<const char*> exts = {
        VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME,
        VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME,
        VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
        VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME,
    };

    m_unifiedImageLayouts = hasDeviceExtension(m_physDevice, VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME);
    if (m_unifiedImageLayouts)
        exts.push_back(VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME);

    VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR unifiedFeatures{
        .sType               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR,
        .unifiedImageLayouts = VK_TRUE,
    };
    VkPhysicalDeviceShaderUntypedPointersFeaturesKHR untypedFeatures{
        .sType                 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR,
        .pNext                 = m_unifiedImageLayouts ? &unifiedFeatures : nullptr,
        .shaderUntypedPointers = VK_TRUE,
    };
    VkPhysicalDeviceDescriptorHeapFeaturesEXT heapFeatures{
        .sType          = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT,
        .pNext          = &untypedFeatures,
        .descriptorHeap = VK_TRUE,
    };
    VkPhysicalDeviceVulkan14Features vk14Features{
        .sType        = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
        .pNext        = &heapFeatures,
        .maintenance5 = VK_TRUE,
    };
    VkPhysicalDeviceVulkan13Features vk13Features{
        .sType            = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext            = &vk14Features,
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE,
        .maintenance4     = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features vk12Features{
        .sType                                     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext                                     = &vk13Features,
        .descriptorIndexing                        = VK_TRUE,
        .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
        .runtimeDescriptorArray                    = VK_TRUE,
        .scalarBlockLayout                         = VK_TRUE,
        .timelineSemaphore                         = VK_TRUE,
        .bufferDeviceAddress                       = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features vk11Features{
        .sType                = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext                = &vk12Features,
        .shaderDrawParameters = VK_TRUE,
    };
    VkPhysicalDeviceFeatures2 features2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &vk11Features,
    };

    const float                           queuePriority = 1.0f;
    VkDeviceQueueGlobalPriorityCreateInfo prioCI{
        .sType          = VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO,
        .globalPriority = VK_QUEUE_GLOBAL_PRIORITY_HIGH,
    };
    VkDeviceQueueCreateInfo qCI{
        .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .pNext            = &prioCI,
        .queueFamilyIndex = m_queueFamily,
        .queueCount       = 1,
        .pQueuePriorities = &queuePriority,
    };

    VkDeviceCreateInfo devCI{
        .sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext                   = &features2,
        .queueCreateInfoCount    = 1,
        .pQueueCreateInfos       = &qCI,
        .enabledExtensionCount   = static_cast<uint32_t>(exts.size()),
        .ppEnabledExtensionNames = exts.data(),
    };

    VkResult devRes = vkCreateDevice(m_physDevice, &devCI, nullptr, &m_device);
    if (devRes == VK_SUCCESS) {
        m_highPriorityQueue = true;
    } else if (devRes == VK_ERROR_NOT_PERMITTED || devRes == VK_ERROR_INITIALIZATION_FAILED) {
        LOG(Log::DEBUG, "[VK14] High-priority GPU queue not permitted (res={}), falling back to default priority", static_cast<int>(devRes));
        qCI.pNext = nullptr;
        devRes    = vkCreateDevice(m_physDevice, &devCI, nullptr, &m_device);
    }

    if (devRes != VK_SUCCESS) {
        LOG(Log::CRIT, "[VK14] vkCreateDevice failed: {}", static_cast<int>(devRes));
        return false;
    }

    vkGetDeviceQueue(m_device, m_queueFamily, 0, &m_queue);

    auto loadProc = [&]<typename T>(T& fn, const char* name) {
        fn = reinterpret_cast<T>(vkGetDeviceProcAddr(m_device, name));
        if (!fn)
            LOG(Log::CRIT, "[VK14] Failed to load device proc: {}", name);
        return fn != nullptr;
    };

    bool okProcs = true;
    okProcs &= loadProc(m_procs.vkWriteSamplerDescriptorsEXT, "vkWriteSamplerDescriptorsEXT");
    okProcs &= loadProc(m_procs.vkWriteResourceDescriptorsEXT, "vkWriteResourceDescriptorsEXT");
    okProcs &= loadProc(m_procs.vkCmdBindSamplerHeapEXT, "vkCmdBindSamplerHeapEXT");
    okProcs &= loadProc(m_procs.vkCmdBindResourceHeapEXT, "vkCmdBindResourceHeapEXT");
    okProcs &= loadProc(m_procs.vkCmdPushDataEXT, "vkCmdPushDataEXT");
    okProcs &= loadProc(m_procs.vkGetSemaphoreFdKHR, "vkGetSemaphoreFdKHR");
    okProcs &= loadProc(m_procs.vkImportSemaphoreFdKHR, "vkImportSemaphoreFdKHR");
    okProcs &= loadProc(m_procs.vkGetMemoryFdPropertiesKHR, "vkGetMemoryFdPropertiesKHR");

    return okProcs;
}

uint32_t CVKDevice::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const {
    const VkMemoryPropertyFlags combined = required | preferred;
    for (uint32_t i = 0; i < m_memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && (m_memProps.memoryTypes[i].propertyFlags & combined) == combined)
            return i;
    }
    for (uint32_t i = 0; i < m_memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && (m_memProps.memoryTypes[i].propertyFlags & required) == required)
            return i;
    }
    return UINT32_MAX;
}

bool CVKDevice::initHeaps() {
    auto createMappedBuffer = [&](VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref, VkBuffer& outBuf, VkDeviceMemory& outMem,
                                  uint8_t*& outCpu, VkDeviceAddress* outAddr) -> bool {
        VkBufferCreateInfo bci{
            .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size        = size,
            .usage       = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        if (vkCreateBuffer(m_device, &bci, nullptr, &outBuf) != VK_SUCCESS)
            return false;

        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(m_device, outBuf, &mr);

        const uint32_t memType = findMemoryType(mr.memoryTypeBits, req, pref);
        if (memType == UINT32_MAX)
            return false;

        VkMemoryAllocateFlagsInfo flagsInfo{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .flags = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ? static_cast<VkMemoryAllocateFlags>(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT) : 0u,
        };
        VkMemoryAllocateInfo mai{
            .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext           = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ? &flagsInfo : nullptr,
            .allocationSize  = mr.size,
            .memoryTypeIndex = memType,
        };
        if (vkAllocateMemory(m_device, &mai, nullptr, &outMem) != VK_SUCCESS)
            return false;
        if (vkBindBufferMemory(m_device, outBuf, outMem, 0) != VK_SUCCESS)
            return false;

        void* mapped = nullptr;
        if (vkMapMemory(m_device, outMem, 0, size, 0, &mapped) != VK_SUCCESS)
            return false;
        outCpu = static_cast<uint8_t*>(mapped);

        if (outAddr) {
            VkBufferDeviceAddressInfo bdai{
                .sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                .buffer = outBuf,
            };
            *outAddr = vkGetBufferDeviceAddress(m_device, &bdai);
        }
        return true;
    };

    const VkMemoryPropertyFlags hostCoherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags deviceLocal  = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    // 1. Resource Descriptor Heap
    m_imageDescStride  = alignUp(m_heapProps.imageDescriptorSize, m_heapProps.imageDescriptorAlignment);
    m_resReservedOff   = alignUp(static_cast<VkDeviceSize>(MAX_RESOURCE_DESCRIPTORS) * m_imageDescStride, m_heapProps.resourceHeapAlignment);
    m_resReservedSize  = alignUp(m_heapProps.minResourceHeapReservedRange, m_heapProps.resourceHeapAlignment);
    m_resourceHeapSize = m_resReservedOff + m_resReservedSize;

    if (!createMappedBuffer(m_resourceHeapSize, VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, hostCoherent, deviceLocal, m_resourceHeapBuf,
                            m_resourceHeapMem, m_resourceHeapCpu, &m_resourceHeapAddr)) {
        LOG(Log::CRIT, "[VK14] Failed to create resource descriptor heap");
        return false;
    }

    // 2. Sampler Descriptor Heap
    m_samplerDescStride = alignUp(m_heapProps.samplerDescriptorSize, m_heapProps.samplerDescriptorAlignment);
    m_sampReservedOff   = alignUp(static_cast<VkDeviceSize>(MAX_SAMPLER_DESCRIPTORS) * m_samplerDescStride, m_heapProps.samplerHeapAlignment);
    m_sampReservedSize  = alignUp(m_heapProps.minSamplerHeapReservedRange, m_heapProps.samplerHeapAlignment);
    m_samplerHeapSize   = m_sampReservedOff + m_sampReservedSize;

    if (!createMappedBuffer(m_samplerHeapSize, VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, hostCoherent, deviceLocal, m_samplerHeapBuf,
                            m_samplerHeapMem, m_samplerHeapCpu, &m_samplerHeapAddr)) {
        LOG(Log::CRIT, "[VK14] Failed to create sampler descriptor heap");
        return false;
    }

    // Populate the 4 built-in samplers directly into the sampler descriptor heap
    auto writeSampler = [&](uint32_t idx, VkFilter filter, VkSamplerAddressMode addr) {
        VkSamplerCreateInfo sci{
            .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter    = filter,
            .minFilter    = filter,
            .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = addr,
            .addressModeV = addr,
            .addressModeW = addr,
            .maxLod       = 0.0f,
        };
        std::vector<uint8_t> tmp(m_heapProps.samplerDescriptorSize, 0);
        VkHostAddressRangeEXT dst{
            .address = tmp.data(),
            .size    = tmp.size(),
        };
        m_procs.vkWriteSamplerDescriptorsEXT(m_device, 1, &sci, &dst);
        std::memcpy(m_samplerHeapCpu + static_cast<size_t>(idx) * m_samplerDescStride, tmp.data(), tmp.size());
    };

    writeSampler(SAMPLER_LINEAR_CLAMP, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    writeSampler(SAMPLER_NEAREST_CLAMP, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    writeSampler(SAMPLER_LINEAR_REPEAT, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT);
    writeSampler(SAMPLER_NEAREST_REPEAT, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT);

    // 3. Persistent Mapped GPU BDA Bump Heap (roots & batched draw arrays)
    if (!createMappedBuffer(m_gpuHeapTotalSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, hostCoherent,
                            deviceLocal, m_gpuHeapBuf, m_gpuHeapMem, m_gpuHeapCpu, &m_gpuHeapAddr)) {
        LOG(Log::CRIT, "[VK14] Failed to create GPU BDA heap");
        return false;
    }

    // 4. Initial 16 MB immediate upload staging buffer + 32 MB zero-stall async SHM upload ring
    if (!ensureUploadBuffer(16 * 1024 * 1024)) {
        LOG(Log::CRIT, "[VK14] Failed to create upload staging buffer");
        return false;
    }
    if (!createMappedBuffer(m_asyncStagingSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostCoherent, 0, m_asyncStagingBuf, m_asyncStagingMem, m_asyncStagingCpu, nullptr)) {
        LOG(Log::CRIT, "[VK14] Failed to create async SHM upload ring");
        return false;
    }

    return true;
}

bool CVKDevice::initFrameRing() {
    VkSemaphoreTypeCreateInfo typeCI{
        .sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue  = 0,
    };
    VkSemaphoreCreateInfo semCI{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &typeCI,
    };
    if (vkCreateSemaphore(m_device, &semCI, nullptr, &m_timelineSem) != VK_SUCCESS)
        return false;

    const size_t gpuSlice     = (m_gpuHeapTotalSize / MAX_FRAMES_IN_FLIGHT) & ~255ULL;
    const size_t stagingSlice = (m_stagingTotalSize / MAX_FRAMES_IN_FLIGHT) & ~255ULL;

    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        VkCommandPoolCreateInfo poolCI{
            .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = m_queueFamily,
        };
        if (vkCreateCommandPool(m_device, &poolCI, nullptr, &m_frames[i].cmdPool) != VK_SUCCESS)
            return false;

        VkCommandBufferAllocateInfo allocCI{
            .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool        = m_frames[i].cmdPool,
            .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        if (vkAllocateCommandBuffers(m_device, &allocCI, &m_frames[i].cmd) != VK_SUCCESS)
            return false;

        VkExportSemaphoreCreateInfo expCI{
            .sType       = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        VkSemaphoreCreateInfo binSemCI{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &expCI,
        };
        if (vkCreateSemaphore(m_device, &binSemCI, nullptr, &m_frames[i].exportSem) != VK_SUCCESS)
            return false;

        m_frames[i].gpuHeapBase   = i * gpuSlice;
        m_frames[i].gpuHeapSize   = gpuSlice;
        m_frames[i].stagingBase   = i * stagingSlice;
        m_frames[i].stagingSize   = stagingSlice;
    }

    VkCommandPoolCreateInfo immPoolCI{
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = m_queueFamily,
    };
    if (vkCreateCommandPool(m_device, &immPoolCI, nullptr, &m_immCmdPool) != VK_SUCCESS)
        return false;

    VkFenceCreateInfo fenceCI{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    if (vkCreateFence(m_device, &fenceCI, nullptr, &m_immFence) != VK_SUCCESS)
        return false;

    VkQueryPoolCreateInfo qpCI{
        .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType  = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT * 2),
    };
    vkCreateQueryPool(m_device, &qpCI, nullptr, &m_timestampPool);

    return true;
}

void CVKDevice::queryDRMFormats() {
    static constexpr uint32_t CANDIDATES[] = {
        DRM_FORMAT_ARGB8888,
        DRM_FORMAT_XRGB8888,
        DRM_FORMAT_ABGR8888,
        DRM_FORMAT_XBGR8888,
        DRM_FORMAT_ARGB2101010,
        DRM_FORMAT_XRGB2101010,
        DRM_FORMAT_ABGR2101010,
        DRM_FORMAT_XBGR2101010,
        DRM_FORMAT_ABGR16161616F,
        DRM_FORMAT_XBGR16161616F,
        DRM_FORMAT_ABGR16161616,
        DRM_FORMAT_XBGR16161616,
    };

    for (uint32_t drmFmt : CANDIDATES) {
        const auto info = drmToVkFormat(drmFmt);
        if (info.vkFormat == VK_FORMAT_UNDEFINED)
            continue;

        VkDrmFormatModifierPropertiesListEXT modList{
            .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
        };
        VkFormatProperties2 fp2{
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
            .pNext = &modList,
        };
        vkGetPhysicalDeviceFormatProperties2(m_physDevice, info.vkFormat, &fp2);

        if (modList.drmFormatModifierCount == 0)
            continue;

        std::vector<VkDrmFormatModifierPropertiesEXT> modProps(modList.drmFormatModifierCount);
        modList.pDrmFormatModifierProperties = modProps.data();
        vkGetPhysicalDeviceFormatProperties2(m_physDevice, info.vkFormat, &fp2);

        SDRMFormat fmtEntry;
        fmtEntry.drmFormat = drmFmt;
        for (const auto& mp : modProps) {
            if ((mp.drmFormatModifierTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0)
                continue;
            // For now, keep single-plane modifiers cleanly supported
            if (mp.drmFormatModifierPlaneCount > 4)
                continue;
            fmtEntry.modifiers.push_back(mp.drmFormatModifier);
        }

        if (!fmtEntry.modifiers.empty())
            m_drmFormats.push_back(std::move(fmtEntry));
    }

    LOG(Log::DEBUG, "[VK14] Advertised {} DRM formats with modifiers", m_drmFormats.size());
}

std::vector<SDRMFormat> CVKDevice::getDRMFormats() const {
    return m_drmFormats;
}

std::vector<uint64_t> CVKDevice::getDRMFormatModifiers(DRMFormat format) const {
    for (const auto& f : m_drmFormats) {
        if (f.drmFormat == format)
            return f.modifiers;
    }
    return {};
}

uint32_t CVKDevice::allocImageDescriptor(const VkImageViewCreateInfo& viewCI, VkImageLayout layout, VkDescriptorType type) {
    uint32_t slot = 0;
    if (!m_freeImageSlots.empty()) {
        slot = m_freeImageSlots.back();
        m_freeImageSlots.pop_back();
    } else if (m_nextImageSlot < MAX_RESOURCE_DESCRIPTORS) {
        slot = m_nextImageSlot++;
    } else {
        LOG(Log::ERR, "[VK14] Resource descriptor heap exhausted ({} slots)", MAX_RESOURCE_DESCRIPTORS);
        return 0;
    }

    VkImageDescriptorInfoEXT imgDesc{
        .sType  = VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT,
        .pView  = &viewCI,
        .layout = layout,
    };
    VkResourceDescriptorInfoEXT resInfo{
        .sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
        .type  = type,
        .data  = {.pImage = &imgDesc},
    };

    std::vector<uint8_t> tmp(m_heapProps.imageDescriptorSize, 0);
    VkHostAddressRangeEXT dst{
        .address = tmp.data(),
        .size    = tmp.size(),
    };
    if (const VkResult res = m_procs.vkWriteResourceDescriptorsEXT(m_device, 1, &resInfo, &dst); res != VK_SUCCESS) {
        LOG(Log::ERR, "[VK14] vkWriteResourceDescriptorsEXT failed: {}", static_cast<int>(res));
        m_freeImageSlots.push_back(slot);
        return 0;
    }

    std::memcpy(m_resourceHeapCpu + static_cast<size_t>(slot) * m_imageDescStride, tmp.data(), tmp.size());
    return slot;
}

void CVKDevice::freeImageDescriptor(uint32_t slot) {
    if (slot == 0)
        return;
    deferDelete([this, slot]() { m_freeImageSlots.push_back(slot); });
}

void CVKDevice::bindDescriptorHeaps(VkCommandBuffer cmd) const {
    VkBindHeapInfoEXT resBind{
        .sType               = VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT,
        .heapRange           = {.address = m_resourceHeapAddr, .size = m_resourceHeapSize},
        .reservedRangeOffset = m_resReservedOff,
        .reservedRangeSize   = m_resReservedSize,
    };
    m_procs.vkCmdBindResourceHeapEXT(cmd, &resBind);

    VkBindHeapInfoEXT sampBind{
        .sType               = VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT,
        .heapRange           = {.address = m_samplerHeapAddr, .size = m_samplerHeapSize},
        .reservedRangeOffset = m_sampReservedOff,
        .reservedRangeSize   = m_sampReservedSize,
    };
    m_procs.vkCmdBindSamplerHeapEXT(cmd, &sampBind);
}

void CVKDevice::pushRootAddress(VkCommandBuffer cmd, VkDeviceAddress rootAddr) const {
    VkPushDataInfoEXT pushInfo{
        .sType  = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
        .offset = 0,
        .data   = {.address = &rootAddr, .size = sizeof(VkDeviceAddress)},
    };
    m_procs.vkCmdPushDataEXT(cmd, &pushInfo);
}

SVKBumpAlloc CVKDevice::allocFrameBytes(size_t bytes, size_t alignment) {
    auto&        f   = m_frames[m_frameCursor];
    const size_t off = alignUp(f.gpuHeapOffset, std::max<size_t>(alignment, 16));
    if (off + bytes > f.gpuHeapSize) {
        LOG(Log::ERR, "[VK14] Frame GPU bump heap overflow (requested {}, remaining {})", bytes, f.gpuHeapSize - off);
        return {};
    }
    f.gpuHeapOffset = off + bytes;
    const size_t absOff = f.gpuHeapBase + off;
    return {m_gpuHeapCpu + absOff, m_gpuHeapAddr + absOff};
}

bool CVKDevice::ensureUploadBuffer(size_t bytes) {
    if (m_stagingBuf != VK_NULL_HANDLE && m_stagingTotalSize >= bytes)
        return true;

    if (m_stagingBuf != VK_NULL_HANDLE) {
        vkDestroyBuffer(m_device, m_stagingBuf, nullptr);
        vkFreeMemory(m_device, m_stagingMem, nullptr);
        m_stagingBuf       = VK_NULL_HANDLE;
        m_stagingMem       = VK_NULL_HANDLE;
        m_stagingCpu       = nullptr;
        m_stagingTotalSize = 0;
    }

    const size_t allocSize = std::max<size_t>(bytes, 16 * 1024 * 1024);
    VkBufferCreateInfo bci{
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = allocSize,
        .usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(m_device, &bci, nullptr, &m_stagingBuf) != VK_SUCCESS)
        return false;

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(m_device, m_stagingBuf, &mr);
    const uint32_t memType = findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memType == UINT32_MAX)
        return false;

    VkMemoryAllocateInfo mai{
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = mr.size,
        .memoryTypeIndex = memType,
    };
    if (vkAllocateMemory(m_device, &mai, nullptr, &m_stagingMem) != VK_SUCCESS)
        return false;
    if (vkBindBufferMemory(m_device, m_stagingBuf, m_stagingMem, 0) != VK_SUCCESS)
        return false;

    void* mapped = nullptr;
    if (vkMapMemory(m_device, m_stagingMem, 0, allocSize, 0, &mapped) != VK_SUCCESS)
        return false;

    m_stagingCpu       = static_cast<uint8_t*>(mapped);
    m_stagingTotalSize = allocSize;
    return true;
}

VkBuffer CVKDevice::uploadBuffer() const {
    return m_stagingBuf;
}

void* CVKDevice::uploadMapped() const {
    return m_stagingCpu;
}

SVKStagingAlloc CVKDevice::allocAsyncUpload(size_t bytes, size_t alignment) {
    if (!m_asyncStagingCpu || bytes == 0 || bytes > m_asyncStagingSize / 2)
        return {};

    size_t off = alignUp(m_asyncStagingHead, std::max<size_t>(alignment, 16));
    if (off + bytes > m_asyncStagingSize)
        off = 0;

    m_asyncStagingHead = off + bytes;
    return {m_asyncStagingCpu + off, m_asyncStagingBuf, off};
}

void CVKDevice::queueImageUpload(VkImage image, bool needsInitTransition, std::vector<VkBufferImageCopy> regions) {
    if (image == VK_NULL_HANDLE || regions.empty())
        return;
    m_pendingUploads.push_back({image, needsInitTransition, std::move(regions)});
}

void CVKDevice::cancelPendingUploads(VkImage image) {
    if (image == VK_NULL_HANDLE || m_pendingUploads.empty())
        return;
    std::erase_if(m_pendingUploads, [image](const SVKPendingUpload& u) { return u.image == image; });
}

bool CVKDevice::hasPendingUploads() const {
    return !m_pendingUploads.empty();
}

void CVKDevice::flushPendingUploads(VkCommandBuffer cmd) {
    if (m_pendingUploads.empty())
        return;

    std::vector<VkImageMemoryBarrier2> initBarriers;
    std::vector<VkImageMemoryBarrier2> postBarriers;
    postBarriers.reserve(m_pendingUploads.size());

    for (const auto& u : m_pendingUploads) {
        if (u.needsInitTransition) {
            initBarriers.push_back({
                .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask     = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .srcAccessMask    = 0,
                .dstStageMask     = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .dstAccessMask    = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .oldLayout        = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout        = VK_IMAGE_LAYOUT_GENERAL,
                .image            = u.image,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            });
        }
    }

    if (!initBarriers.empty()) {
        VkDependencyInfo dep{
            .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = static_cast<uint32_t>(initBarriers.size()),
            .pImageMemoryBarriers    = initBarriers.data(),
        };
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    for (const auto& u : m_pendingUploads) {
        vkCmdCopyBufferToImage(cmd, m_asyncStagingBuf, u.image, VK_IMAGE_LAYOUT_GENERAL, static_cast<uint32_t>(u.regions.size()), u.regions.data());
        postBarriers.push_back({
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask     = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask    = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask     = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask    = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout        = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout        = VK_IMAGE_LAYOUT_GENERAL,
            .image            = u.image,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        });
    }

    VkDependencyInfo postDep{
        .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = static_cast<uint32_t>(postBarriers.size()),
        .pImageMemoryBarriers    = postBarriers.data(),
    };
    vkCmdPipelineBarrier2(cmd, &postDep);

    m_pendingUploads.clear();
}

VkCommandBuffer CVKDevice::beginImmediateCmd() {
    VkCommandBufferAllocateInfo allocCI{
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = m_immCmdPool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(m_device, &allocCI, &cmd);

    VkCommandBufferBeginInfo bi{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cmd, &bi);
    return cmd;
}

void CVKDevice::endImmediateCmd(VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);
    vkResetFences(m_device, 1, &m_immFence);

    VkCommandBufferSubmitInfo cmdInfo{
        .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSubmitInfo2 submit{
        .sType                    = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount   = 1,
        .pCommandBufferInfos      = &cmdInfo,
    };
    vkQueueSubmit2(m_queue, 1, &submit, m_immFence);
    vkWaitForFences(m_device, 1, &m_immFence, VK_TRUE, UINT64_MAX);
    vkFreeCommandBuffers(m_device, m_immCmdPool, 1, &cmd);
}

bool CVKDevice::ensureReadbackBuffer(size_t bytes) {
    if (m_readbackBuf != VK_NULL_HANDLE && m_readbackSize >= bytes)
        return true;

    if (m_readbackBuf != VK_NULL_HANDLE) {
        vkDestroyBuffer(m_device, m_readbackBuf, nullptr);
        vkFreeMemory(m_device, m_readbackMem, nullptr);
        m_readbackBuf  = VK_NULL_HANDLE;
        m_readbackMem  = VK_NULL_HANDLE;
        m_readbackCpu  = nullptr;
        m_readbackSize = 0;
    }

    VkBufferCreateInfo bci{
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = bytes,
        .usage       = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(m_device, &bci, nullptr, &m_readbackBuf) != VK_SUCCESS)
        return false;

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(m_device, m_readbackBuf, &mr);
    const uint32_t memType = findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (memType == UINT32_MAX)
        return false;

    VkMemoryAllocateInfo mai{
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = mr.size,
        .memoryTypeIndex = memType,
    };
    if (vkAllocateMemory(m_device, &mai, nullptr, &m_readbackMem) != VK_SUCCESS)
        return false;
    if (vkBindBufferMemory(m_device, m_readbackBuf, m_readbackMem, 0) != VK_SUCCESS)
        return false;
    if (vkMapMemory(m_device, m_readbackMem, 0, bytes, 0, &m_readbackCpu) != VK_SUCCESS)
        return false;

    m_readbackSize = bytes;
    return true;
}

VkBuffer CVKDevice::readbackBuffer() const {
    return m_readbackBuf;
}

void* CVKDevice::readbackMapped() const {
    return m_readbackCpu;
}

SVKFrameContext& CVKDevice::beginFrame(uint64_t statsFrameIndex) {
    m_frameCursor = (m_frameCursor + 1) % MAX_FRAMES_IN_FLIGHT;
    auto& f       = m_frames[m_frameCursor];

    if (f.timelineValue > 0) {
        VkSemaphoreWaitInfo waitInfo{
            .sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores    = &m_timelineSem,
            .pValues        = &f.timelineValue,
        };
        vkWaitSemaphores(m_device, &waitInfo, UINT64_MAX);
    }

    harvestTimestamps();
    flushDeferredDeletes(false);

    vkResetCommandPool(m_device, f.cmdPool, 0);
    f.gpuHeapOffset     = 0;
    f.stagingOffset     = 0;
    f.statsFrameIndex   = statsFrameIndex;
    f.hasTimestampQuery = false;

    VkCommandBufferBeginInfo bi{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(f.cmd, &bi);

    if (m_timestampPool != VK_NULL_HANDLE && statsFrameIndex != 0) {
        const uint32_t qBase = static_cast<uint32_t>(m_frameCursor * 2);
        vkCmdResetQueryPool(f.cmd, m_timestampPool, qBase, 2);
    }

    return f;
}

SVKFrameContext& CVKDevice::currentFrame() {
    return m_frames[m_frameCursor];
}

void CVKDevice::writeTimestamp(VkCommandBuffer cmd, VkPipelineStageFlagBits2 stage, bool isEnd) {
    auto& f = m_frames[m_frameCursor];
    if (m_timestampPool == VK_NULL_HANDLE || f.statsFrameIndex == 0)
        return;

    const uint32_t qIdx = static_cast<uint32_t>(m_frameCursor * 2 + (isEnd ? 1 : 0));
    vkCmdWriteTimestamp2(cmd, stage, m_timestampPool, qIdx);
    if (isEnd)
        f.hasTimestampQuery = true;
}

void CVKDevice::harvestTimestamps() {
    if (m_timestampPool == VK_NULL_HANDLE)
        return;

    const uint64_t done = completedTimeline();
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        auto& f = m_frames[i];
        if (!f.hasTimestampQuery || f.statsFrameIndex == 0 || f.timelineValue == 0 || f.timelineValue > done)
            continue;

        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(m_device, m_timestampPool, static_cast<uint32_t>(i * 2), 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            const double ns = static_cast<double>(ts[1] >= ts[0] ? (ts[1] - ts[0]) : 0ULL) * static_cast<double>(m_props.limits.timestampPeriod);
            renderStats().recordGpuTimeUs(f.statsFrameIndex, ns / 1000.0);
        }
        f.hasTimestampQuery = false;
    }
}

uint64_t CVKDevice::submitFrame(VkCommandBuffer cmd, int& outSyncFD, const std::vector<int>& waitSyncFDs) {
    outSyncFD = -1;
    vkEndCommandBuffer(cmd);

    const uint64_t nextVal = ++m_timelineValue;
    m_frames[m_frameCursor].timelineValue = nextVal;

    // Import client explicit-sync wait FDs into this frame slot's pooled semaphores (zero per-frame allocs once warmed)
    auto&                              waitPool = m_frames[m_frameCursor].waitSems;
    std::vector<VkSemaphoreSubmitInfo> waitInfos;
    waitInfos.reserve(waitSyncFDs.size());
    size_t                             waitUsed = 0;

    for (int fd : waitSyncFDs) {
        if (fd < 0)
            continue;
        const int dupFd = dup(fd);
        if (dupFd < 0)
            continue;

        if (waitUsed >= waitPool.size()) {
            VkSemaphoreCreateInfo sci{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VkSemaphore           sem = VK_NULL_HANDLE;
            if (vkCreateSemaphore(m_device, &sci, nullptr, &sem) != VK_SUCCESS) {
                close(dupFd);
                continue;
            }
            waitPool.push_back(sem);
        }

        VkSemaphore                sem = waitPool[waitUsed];
        VkImportSemaphoreFdInfoKHR imp{
            .sType      = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
            .semaphore  = sem,
            .flags      = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            .fd         = dupFd,
        };
        if (m_procs.vkImportSemaphoreFdKHR(m_device, &imp) != VK_SUCCESS) {
            close(dupFd);
            continue;
        }
        ++waitUsed;
        waitInfos.push_back({
            .sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = sem,
            .stageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        });
    }

    // Reuse this frame slot's pre-created exportable SYNC_FD binary semaphore (zero per-frame kernel allocs)
    VkSemaphore exportSem = m_frames[m_frameCursor].exportSem;
    const bool  hasExport = exportSem != VK_NULL_HANDLE;

    std::array<VkSemaphoreSubmitInfo, 2> signalInfos{};
    uint32_t                             signalCount = 0;
    signalInfos[signalCount++]                       = {
                              .sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                              .semaphore = m_timelineSem,
                              .value     = nextVal,
                              .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
    };
    if (hasExport) {
        signalInfos[signalCount++] = {
            .sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = exportSem,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        };
    }

    VkCommandBufferSubmitInfo cmdInfo{
        .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    VkSubmitInfo2 submitInfo{
        .sType                    = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount   = static_cast<uint32_t>(waitInfos.size()),
        .pWaitSemaphoreInfos      = waitInfos.data(),
        .commandBufferInfoCount   = 1,
        .pCommandBufferInfos      = &cmdInfo,
        .signalSemaphoreInfoCount = signalCount,
        .pSignalSemaphoreInfos    = signalInfos.data(),
    };

    if (const VkResult res = vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE); res != VK_SUCCESS)
        LOG(Log::ERR, "[VK14] vkQueueSubmit2 failed: {}", static_cast<int>(res));

    if (hasExport) {
        VkSemaphoreGetFdInfoKHR getFdInfo{
            .sType      = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
            .semaphore  = exportSem,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        if (m_procs.vkGetSemaphoreFdKHR(m_device, &getFdInfo, &outSyncFD) != VK_SUCCESS)
            outSyncFD = -1;
    }

    return nextVal;
}

void CVKDevice::waitIdle() {
    if (m_device != VK_NULL_HANDLE)
        vkDeviceWaitIdle(m_device);
}

uint64_t CVKDevice::completedTimeline() const {
    uint64_t val = 0;
    if (m_timelineSem != VK_NULL_HANDLE)
        vkGetSemaphoreCounterValue(m_device, m_timelineSem, &val);
    return val;
}

uint64_t CVKDevice::currentTimeline() const {
    return m_timelineValue;
}

void CVKDevice::deferDelete(std::function<void()> fn) {
    // Always wait for at least the next submitted timeline so resources referenced by
    // an in-progress (not-yet-submitted) command buffer are never freed prematurely.
    m_deferredDeletes.push_back({m_timelineValue + 1ULL, std::move(fn)});
}

void CVKDevice::flushDeferredDeletes(bool forceAll) {
    const uint64_t done = forceAll ? UINT64_MAX : completedTimeline();
    while (!m_deferredDeletes.empty() && m_deferredDeletes.front().readyTimeline <= done) {
        auto fn = std::move(m_deferredDeletes.front().fn);
        m_deferredDeletes.pop_front();
        if (fn)
            fn();
    }
}

bool CVKDevice::supportsStorageForModifier(VkFormat fmt, uint64_t modifier) const {
    if (modifier == DRM_FORMAT_MOD_INVALID) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(m_physDevice, fmt, &fp);
        return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    }

    VkDrmFormatModifierPropertiesListEXT modList{.sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT};
    VkFormatProperties2                  fp2{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &modList};
    vkGetPhysicalDeviceFormatProperties2(m_physDevice, fmt, &fp2);
    if (modList.drmFormatModifierCount == 0)
        return false;

    std::vector<VkDrmFormatModifierPropertiesEXT> props(modList.drmFormatModifierCount);
    modList.pDrmFormatModifierProperties = props.data();
    vkGetPhysicalDeviceFormatProperties2(m_physDevice, fmt, &fp2);
    for (const auto& mp : props) {
        if (mp.drmFormatModifier == modifier)
            return (mp.drmFormatModifierTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    }
    return false;
}

VkPipeline CVKDevice::computePipeline() {
    if (m_computePipeline != VK_NULL_HANDLE)
        return m_computePipeline;

    VkDescriptorSetAndBindingMappingEXT rootMapping{
        .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
        .descriptorSet = 0,
        .firstBinding  = 0,
        .bindingCount  = 1,
        .resourceMask  = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT,
        .source        = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT,
        .sourceData    = {.pushAddressOffset = 0},
    };
    VkShaderDescriptorSetAndBindingMappingInfoEXT mappingInfo{
        .sType        = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
        .mappingCount = 1,
        .pMappings    = &rootMapping,
    };
    VkShaderModuleCreateInfo csModCI{
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext    = &mappingInfo,
        .codeSize = Shaders::COMPOSE_COMP_SPV.size() * sizeof(uint32_t),
        .pCode    = Shaders::COMPOSE_COMP_SPV.data(),
    };
    VkPipelineCreateFlags2CreateInfo flags2CI{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT,
    };
    VkComputePipelineCreateInfo cpCI{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = &flags2CI,
        .stage = {
            .sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext  = &csModCI,
            .stage  = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = VK_NULL_HANDLE,
            .pName  = "composeCompute",
        },
        .layout = VK_NULL_HANDLE,
    };

    if (const VkResult res = vkCreateComputePipelines(m_device, m_pipelineCache, 1, &cpCI, nullptr, &m_computePipeline); res != VK_SUCCESS)
        LOG(Log::ERR, "[VK14] vkCreateComputePipelines failed: {}", static_cast<int>(res));

    return m_computePipeline;
}

VkPipeline CVKDevice::getPipeline(eVKPipelineKind kind, VkFormat colorFormat, bool blendEnabled) {
    const uint64_t key = (static_cast<uint64_t>(kind) << 40) | (static_cast<uint64_t>(colorFormat) << 8) | (blendEnabled ? 1ULL : 0ULL);
    if (const auto it = m_pipelines.find(key); it != m_pipelines.end())
        return it->second;

    VkPipeline pipe  = createPipeline(kind, colorFormat, blendEnabled);
    m_pipelines[key] = pipe;
    return pipe;
}

VkPipeline CVKDevice::createPipeline(eVKPipelineKind kind, VkFormat colorFormat, bool blendEnabled) {
    const uint32_t* vsCode = nullptr;
    size_t          vsSize = 0;
    const char*     vsEntry = nullptr;
    const uint32_t* fsCode = nullptr;
    size_t          fsSize = 0;
    const char*     fsEntry = nullptr;

    switch (kind) {
        case PIPELINE_RECT:
            vsCode  = Shaders::RECT_VERT_SPV.data();
            vsSize  = Shaders::RECT_VERT_SPV.size() * sizeof(uint32_t);
            vsEntry = "rectVert";
            fsCode  = Shaders::RECT_FRAG_SPV.data();
            fsSize  = Shaders::RECT_FRAG_SPV.size() * sizeof(uint32_t);
            fsEntry = "rectFrag";
            break;
        case PIPELINE_TEX:
            vsCode  = Shaders::TEX_VERT_SPV.data();
            vsSize  = Shaders::TEX_VERT_SPV.size() * sizeof(uint32_t);
            vsEntry = "texVert";
            fsCode  = Shaders::TEX_FRAG_SPV.data();
            fsSize  = Shaders::TEX_FRAG_SPV.size() * sizeof(uint32_t);
            fsEntry = "texFrag";
            break;
        case PIPELINE_BORDER:
            vsCode  = Shaders::BORDER_VERT_SPV.data();
            vsSize  = Shaders::BORDER_VERT_SPV.size() * sizeof(uint32_t);
            vsEntry = "borderVert";
            fsCode  = Shaders::BORDER_FRAG_SPV.data();
            fsSize  = Shaders::BORDER_FRAG_SPV.size() * sizeof(uint32_t);
            fsEntry = "borderFrag";
            break;
        case PIPELINE_UBER:
            vsCode  = Shaders::UBER_VERT_SPV.data();
            vsSize  = Shaders::UBER_VERT_SPV.size() * sizeof(uint32_t);
            vsEntry = "uberVert";
            fsCode  = Shaders::UBER_FRAG_SPV.data();
            fsSize  = Shaders::UBER_FRAG_SPV.size() * sizeof(uint32_t);
            fsEntry = "uberFrag";
            break;
    }

    // NoGraphicsAPI root ABI: binding (set=0, binding=0) ConstantBuffer mapped to 64-bit GPU address in push data offset 0
    VkDescriptorSetAndBindingMappingEXT rootMapping{
        .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
        .descriptorSet = 0,
        .firstBinding  = 0,
        .bindingCount  = 1,
        .resourceMask  = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT,
        .source        = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT,
        .sourceData    = {.pushAddressOffset = 0},
    };
    VkShaderDescriptorSetAndBindingMappingInfoEXT mappingInfo{
        .sType        = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
        .mappingCount = 1,
        .pMappings    = &rootMapping,
    };

    VkShaderModuleCreateInfo vsModCI{
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext    = &mappingInfo,
        .codeSize = vsSize,
        .pCode    = vsCode,
    };
    VkShaderModuleCreateInfo fsModCI{
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext    = &mappingInfo,
        .codeSize = fsSize,
        .pCode    = fsCode,
    };

    std::array<VkPipelineShaderStageCreateInfo, 2> stages = {
        VkPipelineShaderStageCreateInfo{
            .sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext  = &vsModCI,
            .stage  = VK_SHADER_STAGE_VERTEX_BIT,
            .module = VK_NULL_HANDLE,
            .pName  = vsEntry,
        },
        VkPipelineShaderStageCreateInfo{
            .sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext  = &fsModCI,
            .stage  = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = VK_NULL_HANDLE,
            .pName  = fsEntry,
        },
    };

    // No vertex input bindings — vertex shaders generate quads from SV_VertexID and fetch draw data via GPU pointers!
    VkPipelineVertexInputStateCreateInfo   vertexInput{.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo inputAsm{
        .sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
    };
    VkPipelineViewportStateCreateInfo viewportState{
        .sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount  = 1,
    };
    VkPipelineRasterizationStateCreateInfo raster{
        .sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode    = VK_CULL_MODE_NONE,
        .frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth   = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo msaa{
        .sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineColorBlendAttachmentState blendAtt{
        .blendEnable         = blendEnabled ? VK_TRUE : VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp        = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .alphaBlendOp        = VK_BLEND_OP_ADD,
        .colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo blendState{
        .sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments    = &blendAtt,
    };

    std::array<VkDynamicState, 2>    dynStates = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynState{
        .sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = static_cast<uint32_t>(dynStates.size()),
        .pDynamicStates    = dynStates.data(),
    };

    VkPipelineRenderingCreateInfo renderingCI{
        .sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount    = 1,
        .pColorAttachmentFormats = &colorFormat,
    };
    VkPipelineCreateFlags2CreateInfo flags2CI{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .pNext = &renderingCI,
        .flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT,
    };

    VkGraphicsPipelineCreateInfo pipeCI{
        .sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext               = &flags2CI,
        .stageCount          = static_cast<uint32_t>(stages.size()),
        .pStages             = stages.data(),
        .pVertexInputState   = &vertexInput,
        .pInputAssemblyState = &inputAsm,
        .pViewportState      = &viewportState,
        .pRasterizationState = &raster,
        .pMultisampleState   = &msaa,
        .pColorBlendState    = &blendState,
        .pDynamicState       = &dynState,
        .layout              = VK_NULL_HANDLE,
    };

    VkPipeline pipe = VK_NULL_HANDLE;
    if (const VkResult res = vkCreateGraphicsPipelines(m_device, m_pipelineCache, 1, &pipeCI, nullptr, &pipe); res != VK_SUCCESS)
        LOG(Log::ERR, "[VK14] vkCreateGraphicsPipelines failed (kind={}, fmt={}, blend={}): {}", static_cast<int>(kind), static_cast<int>(colorFormat), blendEnabled,
            static_cast<int>(res));

    return pipe;
}
