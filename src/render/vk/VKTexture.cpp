#include "VKTexture.hpp"
#include "VKFormats.hpp"
#include "../../debug/log/Logger.hpp"

#include <algorithm>
#include <cstring>
#include <drm_fourcc.h>
#include <unistd.h>

using namespace Render::VK;

static void transitionToGeneral(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout) {
    VkImageMemoryBarrier2 barrier{
        .sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .oldLayout     = oldLayout,
        .newLayout     = VK_IMAGE_LAYOUT_GENERAL,
        .image         = image,
        .subresourceRange = {
            .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel   = 0,
            .levelCount     = 1,
            .baseArrayLayer = 0,
            .layerCount     = 1,
        },
    };
    VkDependencyInfo dep{
        .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers    = &barrier,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

CVKTexture::CVKTexture(SP<CVKDevice> dev, bool opaque) : m_dev(std::move(dev)) {
    m_opaque = opaque;
    m_type   = opaque ? TEXTURE_RGBX : TEXTURE_RGBA;
}

CVKTexture::CVKTexture(SP<CVKDevice> dev, uint32_t drmFormat, uint8_t* pixels, uint32_t stride, const Vector2D& size, bool keepDataCopy, bool opaque) :
    ITexture(drmFormat, pixels, stride, size, keepDataCopy, opaque), m_dev(std::move(dev)) {
    if (!m_dev || !m_dev->ok() || size.x <= 0 || size.y <= 0)
        return;

    const auto fmtInfo = drmToVkFormat(drmFormat);
    if (fmtInfo.vkFormat == VK_FORMAT_UNDEFINED) {
        LOG(Log::ERR, "[VK14] Unsupported SHM DRM format: 0x{:x}", drmFormat);
        return;
    }

    m_opaque        = opaque || !fmtInfo.hasAlpha;
    m_type          = m_opaque ? TEXTURE_RGBX : TEXTURE_RGBA;
    m_drmFormat     = drmFormat;
    m_size          = size;
    m_isSynchronous = true;

    const uint32_t w = static_cast<uint32_t>(size.x);
    const uint32_t h = static_cast<uint32_t>(size.y);
    if (!createInternal2D(w, h, fmtInfo.vkFormat, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
        return;

    if (pixels)
        uploadPixels(pixels, stride, 0, 0, w, h, fmtInfo.bytesPerPixel);

    registerSampledDescriptor();
}

CVKTexture::CVKTexture(SP<CVKDevice> dev, const Aquamarine::SDMABUFAttrs& attrs, bool opaque, const NColorManagement::SColorRepresentation& representation, bool forRenderTarget) :
    m_dev(std::move(dev)) {
    if (!m_dev || !m_dev->ok() || attrs.size.x <= 0 || attrs.size.y <= 0 || attrs.planes <= 0)
        return;

    const auto fmtInfo = drmToVkFormat(attrs.format);
    if (fmtInfo.vkFormat == VK_FORMAT_UNDEFINED) {
        LOG(Log::ERR, "[VK14] Unsupported DMA-BUF DRM format: 0x{:x}", attrs.format);
        return;
    }

    m_isDMA     = true;
    m_opaque    = opaque || !fmtInfo.hasAlpha;
    m_type      = m_opaque ? TEXTURE_RGBX : TEXTURE_RGBA;
    m_drmFormat = attrs.format;
    m_size      = attrs.size;
    m_vkFormat  = fmtInfo.vkFormat;

    const bool hasModifier = attrs.modifier != DRM_FORMAT_MOD_INVALID;

    std::array<VkSubresourceLayout, 4> planeLayouts{};
    for (int i = 0; i < attrs.planes && i < 4; ++i) {
        planeLayouts[i] = {
            .offset   = attrs.offsets[i],
            .size     = 0,
            .rowPitch = attrs.strides[i],
        };
    }

    VkExternalMemoryImageCreateInfo extImgCI{
        .sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };

    VkImageDrmFormatModifierExplicitCreateInfoEXT modCI{
        .sType                       = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        .pNext                       = &extImgCI,
        .drmFormatModifier           = attrs.modifier,
        .drmFormatModifierPlaneCount = static_cast<uint32_t>(attrs.planes),
        .pPlaneLayouts               = planeLayouts.data(),
    };

    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (forRenderTarget) {
        usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (m_dev->supportsStorageForModifier(m_vkFormat, hasModifier ? attrs.modifier : DRM_FORMAT_MOD_INVALID)) {
            usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            m_supportsStorage = true;
        }
    }

    // Check if planes share the same underlying DMA-BUF (non-disjoint) or separate FDs
    bool disjoint = false;
    if (attrs.planes > 1) {
        // Check if fds differ (conservative: if more than 1 plane and offsets are 0, treat as disjoint)
        for (int i = 1; i < attrs.planes; ++i) {
            if (attrs.fds[i] != attrs.fds[0] && attrs.offsets[i] == 0) {
                disjoint = true;
                break;
            }
        }
    }

    VkImageCreateInfo imgCI{
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext         = hasModifier ? static_cast<const void*>(&modCI) : static_cast<const void*>(&extImgCI),
        .flags         = disjoint ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_DISJOINT_BIT) : 0u,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = m_vkFormat,
        .extent        = {static_cast<uint32_t>(attrs.size.x), static_cast<uint32_t>(attrs.size.y), 1},
        .mipLevels     = 1,
        .arrayLayers   = 1,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = hasModifier ? VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT : VK_IMAGE_TILING_OPTIMAL,
        .usage         = usage,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };

    if (const VkResult res = vkCreateImage(m_dev->device(), &imgCI, nullptr, &m_image); res != VK_SUCCESS) {
        LOG(Log::ERR, "[VK14] DMA-BUF vkCreateImage failed (fmt=0x{:x}, mod=0x{:x}, rt={}): {}", attrs.format, attrs.modifier, forRenderTarget, static_cast<int>(res));
        return;
    }

    auto importPlaneMem = [&](int planeIdx, VkImageAspectFlagBits aspect, VkDeviceMemory& outMem) -> bool {
        const int dupFd = dup(attrs.fds[planeIdx]);
        if (dupFd < 0)
            return false;

        VkMemoryFdPropertiesKHR fdProps{
            .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
        };
        if (m_dev->procs().vkGetMemoryFdPropertiesKHR(m_dev->device(), VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dupFd, &fdProps) != VK_SUCCESS) {
            close(dupFd);
            return false;
        }

        VkImagePlaneMemoryRequirementsInfo planeReqInfo{
            .sType       = VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO,
            .planeAspect = aspect,
        };
        VkImageMemoryRequirementsInfo2 reqInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
            .pNext = disjoint ? &planeReqInfo : nullptr,
            .image = m_image,
        };
        VkMemoryRequirements2 req2{
            .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
        };
        vkGetImageMemoryRequirements2(m_dev->device(), &reqInfo, &req2);

        const uint32_t memType = m_dev->findMemoryType(req2.memoryRequirements.memoryTypeBits & fdProps.memoryTypeBits, 0);
        if (memType == UINT32_MAX) {
            close(dupFd);
            return false;
        }

        VkMemoryDedicatedAllocateInfo dedInfo{
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            .image = m_image,
        };
        VkImportMemoryFdInfoKHR impInfo{
            .sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            .pNext      = &dedInfo,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            .fd         = dupFd,
        };
        VkMemoryAllocateInfo allocInfo{
            .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext           = &impInfo,
            .allocationSize  = req2.memoryRequirements.size,
            .memoryTypeIndex = memType,
        };
        if (const VkResult res = vkAllocateMemory(m_dev->device(), &allocInfo, nullptr, &outMem); res != VK_SUCCESS) {
            close(dupFd);
            LOG(Log::ERR, "[VK14] DMA-BUF vkAllocateMemory failed: {}", static_cast<int>(res));
            return false;
        }
        return true;
    };

    if (!disjoint) {
        if (!importPlaneMem(0, VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT, m_memories[0])) {
            destroyResources();
            return;
        }
        m_memoryCount = 1;
        if (vkBindImageMemory(m_dev->device(), m_image, m_memories[0], 0) != VK_SUCCESS) {
            destroyResources();
            return;
        }
    } else {
        static constexpr VkImageAspectFlagBits PLANE_ASPECTS[4] = {
            VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
            VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT,
            VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT,
            VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT,
        };
        std::array<VkBindImageMemoryInfo, 4>      binds{};
        std::array<VkBindImagePlaneMemoryInfo, 4> planeBinds{};
        for (int i = 0; i < attrs.planes && i < 4; ++i) {
            if (!importPlaneMem(i, PLANE_ASPECTS[i], m_memories[i])) {
                destroyResources();
                return;
            }
            m_memoryCount = static_cast<uint32_t>(i + 1);
            planeBinds[i] = {
                .sType       = VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO,
                .planeAspect = PLANE_ASPECTS[i],
            };
            binds[i] = {
                .sType        = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                .pNext        = &planeBinds[i],
                .image        = m_image,
                .memory       = m_memories[i],
                .memoryOffset = 0,
            };
        }
        if (vkBindImageMemory2(m_dev->device(), m_memoryCount, binds.data()) != VK_SUCCESS) {
            destroyResources();
            return;
        }
    }

    registerSampledDescriptor();
}

CVKTexture::CVKTexture(SP<CVKDevice> dev, std::span<const float> lut3D, size_t N) : ITexture(lut3D, N), m_dev(std::move(dev)), m_is3DLut(true), m_lutSize(N) {
    if (!m_dev || !m_dev->ok() || N == 0 || lut3D.size() < N * N * N * 3)
        return;

    m_type     = TEXTURE_3D_LUT;
    m_vkFormat = VK_FORMAT_R32G32B32A32_SFLOAT;

    VkImageCreateInfo imgCI{
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_3D,
        .format        = m_vkFormat,
        .extent        = {static_cast<uint32_t>(N), static_cast<uint32_t>(N), static_cast<uint32_t>(N)},
        .mipLevels     = 1,
        .arrayLayers   = 1,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(m_dev->device(), &imgCI, nullptr, &m_image) != VK_SUCCESS)
        return;

    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(m_dev->device(), m_image, &mr);
    const uint32_t memType = m_dev->findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memType == UINT32_MAX) {
        destroyResources();
        return;
    }

    VkMemoryAllocateInfo mai{
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = mr.size,
        .memoryTypeIndex = memType,
    };
    if (vkAllocateMemory(m_dev->device(), &mai, nullptr, &m_memories[0]) != VK_SUCCESS) {
        destroyResources();
        return;
    }
    m_memoryCount = 1;
    vkBindImageMemory(m_dev->device(), m_image, m_memories[0], 0);

    const size_t texels = N * N * N;
    const size_t bytes  = texels * 4 * sizeof(float);
    if (m_dev->ensureUploadBuffer(bytes)) {
        auto* dst = static_cast<float*>(m_dev->uploadMapped());
        for (size_t i = 0; i < texels; ++i) {
            dst[i * 4 + 0] = lut3D[i * 3 + 0];
            dst[i * 4 + 1] = lut3D[i * 3 + 1];
            dst[i * 4 + 2] = lut3D[i * 3 + 2];
            dst[i * 4 + 3] = 1.0f;
        }
        VkCommandBuffer cmd = m_dev->beginImmediateCmd();
        transitionToGeneral(cmd, m_image, VK_IMAGE_LAYOUT_UNDEFINED);
        VkBufferImageCopy region{
            .bufferOffset      = 0,
            .imageSubresource  = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
            .imageExtent       = {static_cast<uint32_t>(N), static_cast<uint32_t>(N), static_cast<uint32_t>(N)},
        };
        vkCmdCopyBufferToImage(cmd, m_dev->uploadBuffer(), m_image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        transitionToGeneral(cmd, m_image, VK_IMAGE_LAYOUT_GENERAL);
        m_dev->endImmediateCmd(cmd);
        m_layoutInitialized = true;
    }

    registerSampledDescriptor();
}

CVKTexture::~CVKTexture() {
    destroyResources();
}

void CVKTexture::destroyResources() {
    if (!m_dev)
        return;

    if (m_descriptorIndex != 0) {
        m_dev->freeImageDescriptor(m_descriptorIndex);
        m_descriptorIndex = 0;
    }
    if (m_storageDescriptorIndex != 0) {
        m_dev->freeImageDescriptor(m_storageDescriptorIndex);
        m_storageDescriptorIndex = 0;
    }
    m_supportsStorage = false;

    VkImage                       img  = m_image;
    VkImageView                   view = m_attachmentView;
    std::array<VkDeviceMemory, 4> mems = m_memories;
    uint32_t                      mc   = m_memoryCount;
    VkDevice                      dev  = m_dev->device();

    m_image          = VK_NULL_HANDLE;
    m_attachmentView = VK_NULL_HANDLE;
    m_memories       = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    m_memoryCount    = 0;

    if (img != VK_NULL_HANDLE)
        m_dev->cancelPendingUploads(img);

    if (img != VK_NULL_HANDLE || view != VK_NULL_HANDLE || mc > 0) {
        m_dev->deferDelete([dev, img, view, mems, mc]() {
            if (view != VK_NULL_HANDLE)
                vkDestroyImageView(dev, view, nullptr);
            if (img != VK_NULL_HANDLE)
                vkDestroyImage(dev, img, nullptr);
            for (uint32_t i = 0; i < mc; ++i) {
                if (mems[i] != VK_NULL_HANDLE)
                    vkFreeMemory(dev, mems[i], nullptr);
            }
        });
    }
}

bool CVKTexture::createInternal2D(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
    m_vkFormat = fmt;
    VkImageCreateInfo imgCI{
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = fmt,
        .extent        = {w, h, 1},
        .mipLevels     = 1,
        .arrayLayers   = 1,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = usage,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(m_dev->device(), &imgCI, nullptr, &m_image) != VK_SUCCESS)
        return false;

    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(m_dev->device(), m_image, &mr);
    const uint32_t memType = m_dev->findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memType == UINT32_MAX) {
        destroyResources();
        return false;
    }

    VkMemoryAllocateInfo mai{
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = mr.size,
        .memoryTypeIndex = memType,
    };
    if (vkAllocateMemory(m_dev->device(), &mai, nullptr, &m_memories[0]) != VK_SUCCESS) {
        destroyResources();
        return false;
    }
    m_memoryCount = 1;
    vkBindImageMemory(m_dev->device(), m_image, m_memories[0], 0);
    m_layoutInitialized = false;
    return true;
}

void CVKTexture::registerSampledDescriptor() {
    if (m_image == VK_NULL_HANDLE || m_vkFormat == VK_FORMAT_UNDEFINED)
        return;

    VkImageViewCreateInfo viewCI{
        .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image    = m_image,
        .viewType = m_is3DLut ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D,
        .format   = m_vkFormat,
        .subresourceRange = {
            .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel   = 0,
            .levelCount     = 1,
            .baseArrayLayer = 0,
            .layerCount     = 1,
        },
    };
    m_descriptorIndex = m_dev->allocImageDescriptor(viewCI, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    if (m_supportsStorage && !m_is3DLut)
        m_storageDescriptorIndex = m_dev->allocImageDescriptor(viewCI, VK_IMAGE_LAYOUT_GENERAL, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
}

void CVKTexture::uploadPixels(uint8_t* pixels, uint32_t stride, uint32_t dstX, uint32_t dstY, uint32_t copyW, uint32_t copyH, uint32_t bpp) {
    if (!pixels || copyW == 0 || copyH == 0 || bpp == 0 || m_image == VK_NULL_HANDLE)
        return;

    const size_t rowBytes = static_cast<size_t>(copyW) * bpp;
    const size_t total    = rowBytes * copyH;

    // Fast path: zero-stall async SHM upload queued directly into the next frame's command buffer
    if (const auto asyncStg = m_dev->allocAsyncUpload(total, 16); asyncStg.cpu) {
        auto* dst = static_cast<uint8_t*>(asyncStg.cpu);
        for (uint32_t y = 0; y < copyH; ++y) {
            const uint8_t* srcRow = pixels + static_cast<size_t>(dstY + y) * stride + static_cast<size_t>(dstX) * bpp;
            std::memcpy(dst + static_cast<size_t>(y) * rowBytes, srcRow, rowBytes);
        }
        VkBufferImageCopy region{
            .bufferOffset     = asyncStg.offset,
            .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
            .imageOffset      = {static_cast<int32_t>(dstX), static_cast<int32_t>(dstY), 0},
            .imageExtent      = {copyW, copyH, 1},
        };
        const bool needsInit = !m_layoutInitialized;
        m_layoutInitialized  = true;
        m_dev->queueImageUpload(m_image, needsInit, {region});
        return;
    }

    // Fallback for oversized (>16MB) single uploads: synchronous immediate upload
    if (!m_dev->ensureUploadBuffer(total))
        return;

    auto* dst = static_cast<uint8_t*>(m_dev->uploadMapped());
    for (uint32_t y = 0; y < copyH; ++y) {
        const uint8_t* srcRow = pixels + static_cast<size_t>(dstY + y) * stride + static_cast<size_t>(dstX) * bpp;
        std::memcpy(dst + static_cast<size_t>(y) * rowBytes, srcRow, rowBytes);
    }

    VkCommandBuffer cmd = m_dev->beginImmediateCmd();
    if (!m_layoutInitialized) {
        transitionToGeneral(cmd, m_image, VK_IMAGE_LAYOUT_UNDEFINED);
        m_layoutInitialized = true;
    }
    VkBufferImageCopy region{
        .bufferOffset     = 0,
        .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
        .imageOffset      = {static_cast<int32_t>(dstX), static_cast<int32_t>(dstY), 0},
        .imageExtent      = {copyW, copyH, 1},
    };
    vkCmdCopyBufferToImage(cmd, m_dev->uploadBuffer(), m_image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    transitionToGeneral(cmd, m_image, VK_IMAGE_LAYOUT_GENERAL);
    m_dev->endImmediateCmd(cmd);
}

void CVKTexture::allocate(const Vector2D& size, uint32_t drmFormat) {
    destroyResources();
    if (!m_dev || !m_dev->ok() || size.x <= 0 || size.y <= 0)
        return;

    const uint32_t fmt     = drmFormat != 0 ? drmFormat : DRM_FORMAT_ARGB8888;
    const auto     fmtInfo = drmToVkFormat(fmt);
    if (fmtInfo.vkFormat == VK_FORMAT_UNDEFINED)
        return;

    m_drmFormat = fmt;
    m_size      = size;
    m_opaque    = !fmtInfo.hasAlpha;
    m_type      = m_opaque ? TEXTURE_RGBX : TEXTURE_RGBA;

    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (m_dev->supportsStorageForModifier(fmtInfo.vkFormat, DRM_FORMAT_MOD_INVALID)) {
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        m_supportsStorage = true;
    }
    if (!createInternal2D(static_cast<uint32_t>(size.x), static_cast<uint32_t>(size.y), fmtInfo.vkFormat, usage))
        return;

    registerSampledDescriptor();
}

void CVKTexture::update(uint32_t drmFormat, uint8_t* pixels, uint32_t stride, const CRegion& damage) {
    if (!pixels || m_image == VK_NULL_HANDLE || damage.empty())
        return;

    const auto fmtInfo = drmToVkFormat(drmFormat);
    if (fmtInfo.bytesPerPixel == 0)
        return;

    const int maxW = static_cast<int>(m_size.x);
    const int maxH = static_cast<int>(m_size.y);

    struct SCopyRect {
        uint32_t x, y, w, h;
        size_t   offset;
    };
    std::vector<SCopyRect> copies;
    size_t                 totalBytes = 0;

    damage.forEachRect([&](const auto& r) {
        const int x1 = std::clamp(r.x1, 0, maxW);
        const int y1 = std::clamp(r.y1, 0, maxH);
        const int x2 = std::clamp(r.x2, 0, maxW);
        const int y2 = std::clamp(r.y2, 0, maxH);
        if (x2 > x1 && y2 > y1) {
            const uint32_t cw  = static_cast<uint32_t>(x2 - x1);
            const uint32_t ch  = static_cast<uint32_t>(y2 - y1);
            const size_t   off = (totalBytes + 15ULL) & ~15ULL;
            copies.push_back({static_cast<uint32_t>(x1), static_cast<uint32_t>(y1), cw, ch, off});
            totalBytes = off + static_cast<size_t>(cw) * ch * fmtInfo.bytesPerPixel;
        }
    });

    if (copies.empty())
        return;

    // Fast path: zero-stall async upload queued into next frame's command buffer
    if (const auto asyncStg = m_dev->allocAsyncUpload(totalBytes, 16); asyncStg.cpu) {
        auto*                          dstBase = static_cast<uint8_t*>(asyncStg.cpu);
        std::vector<VkBufferImageCopy> regions;
        regions.reserve(copies.size());

        for (const auto& c : copies) {
            const size_t rowBytes = static_cast<size_t>(c.w) * fmtInfo.bytesPerPixel;
            uint8_t*     dst      = dstBase + c.offset;
            for (uint32_t y = 0; y < c.h; ++y) {
                const uint8_t* srcRow = pixels + static_cast<size_t>(c.y + y) * stride + static_cast<size_t>(c.x) * fmtInfo.bytesPerPixel;
                std::memcpy(dst + static_cast<size_t>(y) * rowBytes, srcRow, rowBytes);
            }
            regions.push_back({
                .bufferOffset     = asyncStg.offset + c.offset,
                .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
                .imageOffset      = {static_cast<int32_t>(c.x), static_cast<int32_t>(c.y), 0},
                .imageExtent      = {c.w, c.h, 1},
            });
        }
        const bool needsInit = !m_layoutInitialized;
        m_layoutInitialized  = true;
        m_dev->queueImageUpload(m_image, needsInit, std::move(regions));
        return;
    }

    if (!m_dev->ensureUploadBuffer(totalBytes))
        return;

    auto*                          dstBase = static_cast<uint8_t*>(m_dev->uploadMapped());
    std::vector<VkBufferImageCopy> regions;
    regions.reserve(copies.size());

    for (const auto& c : copies) {
        const size_t rowBytes = static_cast<size_t>(c.w) * fmtInfo.bytesPerPixel;
        uint8_t*     dst      = dstBase + c.offset;
        for (uint32_t y = 0; y < c.h; ++y) {
            const uint8_t* srcRow = pixels + static_cast<size_t>(c.y + y) * stride + static_cast<size_t>(c.x) * fmtInfo.bytesPerPixel;
            std::memcpy(dst + static_cast<size_t>(y) * rowBytes, srcRow, rowBytes);
        }
        regions.push_back({
            .bufferOffset     = c.offset,
            .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
            .imageOffset      = {static_cast<int32_t>(c.x), static_cast<int32_t>(c.y), 0},
            .imageExtent      = {c.w, c.h, 1},
        });
    }

    VkCommandBuffer cmd = m_dev->beginImmediateCmd();
    if (!m_layoutInitialized) {
        transitionToGeneral(cmd, m_image, VK_IMAGE_LAYOUT_UNDEFINED);
        m_layoutInitialized = true;
    }
    vkCmdCopyBufferToImage(cmd, m_dev->uploadBuffer(), m_image, VK_IMAGE_LAYOUT_GENERAL, static_cast<uint32_t>(regions.size()), regions.data());
    transitionToGeneral(cmd, m_image, VK_IMAGE_LAYOUT_GENERAL);
    m_dev->endImmediateCmd(cmd);
}

bool CVKTexture::ok() {
    return m_image != VK_NULL_HANDLE && m_descriptorIndex != 0;
}

bool CVKTexture::isDMA() {
    return m_isDMA;
}

VkImage CVKTexture::vkImage() const {
    return m_image;
}

VkImageView CVKTexture::attachmentView() {
    if (m_attachmentView != VK_NULL_HANDLE || m_image == VK_NULL_HANDLE)
        return m_attachmentView;

    VkImageViewCreateInfo viewCI{
        .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image    = m_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format   = m_vkFormat,
        .subresourceRange = {
            .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel   = 0,
            .levelCount     = 1,
            .baseArrayLayer = 0,
            .layerCount     = 1,
        },
    };
    vkCreateImageView(m_dev->device(), &viewCI, nullptr, &m_attachmentView);
    return m_attachmentView;
}

VkFormat CVKTexture::vkFormat() const {
    return m_vkFormat;
}

uint32_t CVKTexture::descriptorIndex() const {
    return m_descriptorIndex;
}

uint32_t CVKTexture::storageDescriptorIndex() const {
    return m_storageDescriptorIndex;
}

size_t CVKTexture::lutSize() const {
    return m_lutSize;
}

bool CVKTexture::layoutInitialized() const {
    return m_layoutInitialized;
}

void CVKTexture::markLayoutInitialized() {
    m_layoutInitialized = true;
}
