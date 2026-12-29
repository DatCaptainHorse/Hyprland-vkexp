#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan.h>

#include "../../helpers/Format.hpp"

namespace Render::VK {
    static constexpr size_t   MAX_FRAMES_IN_FLIGHT     = 3;
    static constexpr uint32_t MAX_RESOURCE_DESCRIPTORS = 4096;
    static constexpr uint32_t MAX_SAMPLER_DESCRIPTORS  = 16;

    enum eVKSamplerIndex : uint32_t {
        SAMPLER_LINEAR_CLAMP  = 0,
        SAMPLER_NEAREST_CLAMP = 1,
        SAMPLER_LINEAR_REPEAT = 2,
        SAMPLER_NEAREST_REPEAT = 3,
    };

    enum eVKPipelineKind : uint8_t {
        PIPELINE_RECT   = 0,
        PIPELINE_TEX    = 1,
        PIPELINE_BORDER = 2,
        PIPELINE_UBER   = 3,
    };

    struct SVKBumpAlloc {
        void*           cpu = nullptr;
        VkDeviceAddress gpu = 0;
    };

    struct SVKStagingAlloc {
        void*        cpu    = nullptr;
        VkBuffer     buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
    };

    struct SVKPendingUpload {
        VkImage                        image               = VK_NULL_HANDLE;
        bool                           needsInitTransition = false;
        std::vector<VkBufferImageCopy> regions;
    };

    struct SVKDeferredDelete {
        uint64_t              readyTimeline = 0;
        std::function<void()> fn;
    };

    struct SVKFrameContext {
        VkCommandPool            cmdPool           = VK_NULL_HANDLE;
        VkCommandBuffer          cmd               = VK_NULL_HANDLE;
        VkSemaphore              exportSem         = VK_NULL_HANDLE;
        std::vector<VkSemaphore> waitSems;
        uint64_t                 timelineValue     = 0;
        uint64_t                 statsFrameIndex   = 0;
        bool                     hasTimestampQuery = false;

        // Per-frame slice of the persistent mapped BDA GPU heap
        size_t          gpuHeapBase   = 0;
        size_t          gpuHeapOffset = 0;
        size_t          gpuHeapSize   = 0;

        // Per-frame slice of the upload staging heap
        size_t          stagingBase   = 0;
        size_t          stagingOffset = 0;
        size_t          stagingSize   = 0;
    };

    struct SVKDeviceProcs {
        PFN_vkWriteSamplerDescriptorsEXT  vkWriteSamplerDescriptorsEXT  = nullptr;
        PFN_vkWriteResourceDescriptorsEXT vkWriteResourceDescriptorsEXT = nullptr;
        PFN_vkCmdBindSamplerHeapEXT       vkCmdBindSamplerHeapEXT       = nullptr;
        PFN_vkCmdBindResourceHeapEXT      vkCmdBindResourceHeapEXT      = nullptr;
        PFN_vkCmdPushDataEXT              vkCmdPushDataEXT              = nullptr;
        PFN_vkGetSemaphoreFdKHR           vkGetSemaphoreFdKHR           = nullptr;
        PFN_vkImportSemaphoreFdKHR        vkImportSemaphoreFdKHR        = nullptr;
        PFN_vkGetMemoryFdPropertiesKHR    vkGetMemoryFdPropertiesKHR    = nullptr;
    };

    class CVKDevice {
      public:
        CVKDevice();
        ~CVKDevice();

        CVKDevice(const CVKDevice&)            = delete;
        CVKDevice& operator=(const CVKDevice&) = delete;

        bool                                ok() const;
        VkDevice                            device() const;
        VkPhysicalDevice                    physDevice() const;
        VkQueue                             queue() const;
        uint32_t                            queueFamilyIndex() const;
        const SVKDeviceProcs&               procs() const;
        const VkPhysicalDeviceProperties&   props() const;
        bool                                unifiedImageLayouts() const;
        bool                                fp16Supported() const;
        VkImageLayout                       generalLayout() const;

        uint32_t                            findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = 0) const;

        // DRM format & modifier queries (for linux-dmabuf-v1 and Aquamarine)
        std::vector<SDRMFormat>             getDRMFormats() const;
        std::vector<uint64_t>               getDRMFormatModifiers(DRMFormat format) const;

        // Descriptor heap management (NoGraphicsAPI style)
        uint32_t                            allocImageDescriptor(const VkImageViewCreateInfo& viewCI, VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL,
                                                                 VkDescriptorType type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        void                                freeImageDescriptor(uint32_t slot);
        void                                bindDescriptorHeaps(VkCommandBuffer cmd) const;
        void                                pushRootAddress(VkCommandBuffer cmd, VkDeviceAddress rootAddr) const;

        // Per-frame GPU pointer bump allocation (permanently mapped device-local host-visible heap)
        SVKBumpAlloc                        allocFrameBytes(size_t bytes, size_t alignment = 16);

        template <typename T>
        struct STypedAlloc {
            T*              cpu = nullptr;
            VkDeviceAddress gpu = 0;
        };

        template <typename T>
        STypedAlloc<T> allocFrame(size_t count = 1, size_t alignment = 16) {
            const auto raw = allocFrameBytes(sizeof(T) * count, alignment);
            return {static_cast<T*>(raw.cpu), raw.gpu};
        }

        // Immediate staging buffer (reset to 0 per immediate upload; grows on demand)
        bool                                ensureUploadBuffer(size_t bytes);
        VkBuffer                            uploadBuffer() const;
        void*                               uploadMapped() const;

        // Zero-stall async SHM upload ring (flushed into frame command buffer before rendering)
        SVKStagingAlloc                     allocAsyncUpload(size_t bytes, size_t alignment = 16);
        void                                queueImageUpload(VkImage image, bool needsInitTransition, std::vector<VkBufferImageCopy> regions);
        void                                cancelPendingUploads(VkImage image);
        void                                flushPendingUploads(VkCommandBuffer cmd);
        bool                                hasPendingUploads() const;

        // One-shot immediate command buffer (for texture uploads outside a frame or readPixels)
        VkCommandBuffer                     beginImmediateCmd();
        void                                endImmediateCmd(VkCommandBuffer cmd);

        // Readback buffer (host-cached coherent)
        bool                                ensureReadbackBuffer(size_t bytes);
        VkBuffer                            readbackBuffer() const;
        void*                               readbackMapped() const;

        // Frame ring lifecycle
        SVKFrameContext&                    beginFrame(uint64_t statsFrameIndex = 0);
        SVKFrameContext&                    currentFrame();
        uint64_t                            submitFrame(VkCommandBuffer cmd, int& outSyncFD, const std::vector<int>& waitSyncFDs = {});
        void                                waitIdle();
        uint64_t                            completedTimeline() const;
        uint64_t                            currentTimeline() const;

        // Deferred resource destruction (runs once GPU passes current timeline)
        void                                deferDelete(std::function<void()> fn);
        void                                flushDeferredDeletes(bool forceAll = false);

        // Graphics & Compute pipelines (VK_EXT_descriptor_heap + Dynamic Rendering)
        VkPipeline                          getPipeline(eVKPipelineKind kind, VkFormat colorFormat, bool blendEnabled);
        VkPipeline                          computePipeline();
        bool                                supportsStorageForModifier(VkFormat fmt, uint64_t modifier) const;

        // Timestamp query helpers
        void                                writeTimestamp(VkCommandBuffer cmd, VkPipelineStageFlagBits2 stage, bool isEnd);
        void                                harvestTimestamps();

        std::string                         deviceName() const;
        bool                                isNvidia() const;
        bool                                isIntel() const;
        bool                                isSoftware() const;

      private:
        bool                                initInstance();
        bool                                selectPhysicalDevice();
        bool                                initLogicalDevice();
        bool                                initHeaps();
        bool                                initFrameRing();
        void                                queryDRMFormats();
        VkPipeline                          createPipeline(eVKPipelineKind kind, VkFormat colorFormat, bool blendEnabled);

        bool                                m_ok                  = false;
        bool                                m_unifiedImageLayouts = false;
        bool                                m_fp16Supported       = false;
        bool                                m_highPriorityQueue   = false;

        VkInstance                          m_instance   = VK_NULL_HANDLE;
        VkPhysicalDevice                    m_physDevice = VK_NULL_HANDLE;
        VkDevice                            m_device     = VK_NULL_HANDLE;
        VkQueue                             m_queue      = VK_NULL_HANDLE;
        uint32_t                            m_queueFamily = 0;

        SVKDeviceProcs                      m_procs;
        VkPhysicalDeviceProperties          m_props{};
        VkPhysicalDeviceMemoryProperties    m_memProps{};
        VkPhysicalDeviceDescriptorHeapPropertiesEXT m_heapProps{};

        // Descriptor heaps
        VkBuffer                            m_resourceHeapBuf  = VK_NULL_HANDLE;
        VkDeviceMemory                      m_resourceHeapMem  = VK_NULL_HANDLE;
        VkDeviceAddress                     m_resourceHeapAddr = 0;
        uint8_t*                            m_resourceHeapCpu  = nullptr;
        VkDeviceSize                        m_resourceHeapSize = 0;
        VkDeviceSize                        m_imageDescStride  = 0;
        VkDeviceSize                        m_resReservedOff   = 0;
        VkDeviceSize                        m_resReservedSize  = 0;
        std::vector<uint32_t>               m_freeImageSlots;
        uint32_t                            m_nextImageSlot = 1; // slot 0 reserved as null/invalid

        VkBuffer                            m_samplerHeapBuf  = VK_NULL_HANDLE;
        VkDeviceMemory                      m_samplerHeapMem  = VK_NULL_HANDLE;
        VkDeviceAddress                     m_samplerHeapAddr = 0;
        uint8_t*                            m_samplerHeapCpu  = nullptr;
        VkDeviceSize                        m_samplerHeapSize = 0;
        VkDeviceSize                        m_samplerDescStride = 0;
        VkDeviceSize                        m_sampReservedOff   = 0;
        VkDeviceSize                        m_sampReservedSize  = 0;

        // Persistent mapped GPU BDA bump heap (for roots & batched draw arrays)
        VkBuffer                            m_gpuHeapBuf  = VK_NULL_HANDLE;
        VkDeviceMemory                      m_gpuHeapMem  = VK_NULL_HANDLE;
        VkDeviceAddress                     m_gpuHeapAddr = 0;
        uint8_t*                            m_gpuHeapCpu  = nullptr;
        size_t                              m_gpuHeapTotalSize = 16 * 1024 * 1024;

        // Persistent mapped upload staging buffer (grows on demand for immediate SHM uploads)
        VkBuffer                            m_stagingBuf  = VK_NULL_HANDLE;
        VkDeviceMemory                      m_stagingMem  = VK_NULL_HANDLE;
        uint8_t*                            m_stagingCpu  = nullptr;
        size_t                              m_stagingTotalSize = 0;

        // Zero-stall async upload ring (32 MB, flushed into frame cmd buffer)
        VkBuffer                            m_asyncStagingBuf  = VK_NULL_HANDLE;
        VkDeviceMemory                      m_asyncStagingMem  = VK_NULL_HANDLE;
        uint8_t*                            m_asyncStagingCpu  = nullptr;
        size_t                              m_asyncStagingSize = 32 * 1024 * 1024;
        size_t                              m_asyncStagingHead = 0;
        std::vector<SVKPendingUpload>       m_pendingUploads;

        // Host-cached readback buffer
        VkBuffer                            m_readbackBuf  = VK_NULL_HANDLE;
        VkDeviceMemory                      m_readbackMem  = VK_NULL_HANDLE;
        void*                               m_readbackCpu  = nullptr;
        size_t                              m_readbackSize = 0;

        // Immediate command pool for out-of-frame uploads / readPixels
        VkCommandPool                       m_immCmdPool = VK_NULL_HANDLE;
        VkFence                             m_immFence   = VK_NULL_HANDLE;

        // Frame ring & timeline sync
        std::array<SVKFrameContext, MAX_FRAMES_IN_FLIGHT> m_frames;
        size_t                              m_frameCursor   = 0;
        VkSemaphore                         m_timelineSem   = VK_NULL_HANDLE;
        uint64_t                            m_timelineValue = 0;

        // Timestamp query pool (2 queries per frame in flight)
        VkQueryPool                         m_timestampPool = VK_NULL_HANDLE;

        // Deferred deletion queue
        std::deque<SVKDeferredDelete>       m_deferredDeletes;

        // Pipeline cache
        VkPipelineCache                     m_pipelineCache   = VK_NULL_HANDLE;
        VkPipeline                          m_computePipeline = VK_NULL_HANDLE;
        std::unordered_map<uint64_t, VkPipeline> m_pipelines;

        // Cached supported DRM formats & modifiers
        std::vector<SDRMFormat>             m_drmFormats;
    };
}
