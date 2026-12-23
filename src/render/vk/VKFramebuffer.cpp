#include "VKFramebuffer.hpp"
#include "VKFormats.hpp"
#include "../../protocols/types/Buffer.hpp"
#include "../../debug/log/Logger.hpp"

#include <cstring>

using namespace Render::VK;

CVKFramebuffer::CVKFramebuffer(SP<CVKDevice> dev, const std::string& name) : IFramebuffer(name), m_dev(std::move(dev)) {
    ;
}

CVKFramebuffer::~CVKFramebuffer() {
    release();
}

void CVKFramebuffer::release() {
    m_vkTex.reset();
    m_tex.reset();
    m_stencilTex.reset();
    m_fbAllocated = false;
    m_size        = {};
}

bool CVKFramebuffer::internalAlloc(int w, int h, DRMFormat format) {
    if (!m_dev || !m_dev->ok() || w <= 0 || h <= 0)
        return false;

    auto tex = makeShared<CVKTexture>(m_dev, isDrmFormatOpaque(format));
    tex->allocate({static_cast<double>(w), static_cast<double>(h)}, format);
    if (!tex->ok())
        return false;

    m_vkTex       = tex;
    m_tex         = tex;
    m_size        = {static_cast<double>(w), static_cast<double>(h)};
    m_drmFormat   = format;
    m_fbAllocated = true;
    return true;
}

void CVKFramebuffer::attachExisting(SP<CVKTexture> tex) {
    m_vkTex       = tex;
    m_tex         = tex;
    m_size        = tex ? tex->m_size : Vector2D{};
    m_drmFormat   = tex ? tex->m_drmFormat : DRM_FORMAT_INVALID;
    m_fbAllocated = tex && tex->ok();
}

SP<CVKTexture> CVKFramebuffer::vkTexture() const {
    return m_vkTex;
}

void CVKFramebuffer::bind() {
    // Dynamic Rendering binds the attachment lazily when drawing begins.
    ;
}

void CVKFramebuffer::addStencil(SP<ITexture> tex) {
    m_stencilTex = std::move(tex);
}

bool CVKFramebuffer::readPixels(CHLBufferReference buffer, uint32_t offsetX, uint32_t offsetY, uint32_t width, uint32_t height) {
    if (!m_dev || !m_dev->ok() || !m_vkTex || !m_vkTex->ok() || !buffer)
        return false;

    const auto shm = buffer->shm();
    if (!shm.success || shm.stride <= 0) {
        LOG(Log::ERR, "[VK14] readPixels: buffer is not valid shm");
        return false;
    }

    const uint32_t fbW   = static_cast<uint32_t>(m_size.x);
    const uint32_t fbH   = static_cast<uint32_t>(m_size.y);
    const uint32_t copyW = width > 0 ? width : fbW;
    const uint32_t copyH = height > 0 ? height : fbH;
    if (copyW == 0 || copyH == 0)
        return false;

    const uint32_t shmW = static_cast<uint32_t>(shm.size.x);
    const uint32_t shmH = static_cast<uint32_t>(shm.size.y);
    if (offsetX > fbW || offsetY > fbH || copyW > fbW - offsetX || copyH > fbH - offsetY || offsetX > shmW || offsetY > shmH || copyW > shmW - offsetX ||
        copyH > shmH - offsetY) {
        LOG(Log::ERR, "[VK14] readPixels: copy rect exceeds framebuffer/shm bounds");
        return false;
    }

    auto [dstPtr, dstFmt, bufLen] = buffer->beginDataPtr(0);
    if (!dstPtr)
        return false;

    const auto   srcFmtInfo  = drmToVkFormat(m_drmFormat);
    const size_t bpp         = srcFmtInfo.bytesPerPixel > 0 ? srcFmtInfo.bytesPerPixel : 4;
    const size_t strideBytes = static_cast<size_t>(shm.stride);
    const size_t rowOffset   = static_cast<size_t>(offsetX) * bpp;
    const size_t rowBytes    = static_cast<size_t>(copyW) * bpp;
    const size_t totalBytes  = rowBytes * copyH;

    if (rowOffset + rowBytes > strideBytes || static_cast<size_t>(offsetY + copyH - 1) * strideBytes + rowOffset + rowBytes > bufLen) {
        LOG(Log::ERR, "[VK14] readPixels: shm buffer too small (bufLen={}, stride={})", bufLen, strideBytes);
        return false;
    }

    if (!m_dev->ensureReadbackBuffer(totalBytes))
        return false;

    // Ensure prior rendering has completed before reading back
    m_dev->waitIdle();

    VkCommandBuffer cmd = m_dev->beginImmediateCmd();
    VkImageMemoryBarrier2 preBarrier{
        .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask     = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask    = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask     = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask    = VK_ACCESS_2_TRANSFER_READ_BIT,
        .oldLayout        = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout        = VK_IMAGE_LAYOUT_GENERAL,
        .image            = m_vkTex->vkImage(),
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &preBarrier};
    vkCmdPipelineBarrier2(cmd, &dep);

    VkBufferImageCopy region{
        .bufferOffset     = 0,
        .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1},
        .imageOffset      = {static_cast<int32_t>(offsetX), static_cast<int32_t>(offsetY), 0},
        .imageExtent      = {copyW, copyH, 1},
    };
    vkCmdCopyImageToBuffer(cmd, m_vkTex->vkImage(), VK_IMAGE_LAYOUT_GENERAL, m_dev->readbackBuffer(), 1, &region);
    m_dev->endImmediateCmd(cmd);

    const auto* srcBytes = static_cast<const uint8_t*>(m_dev->readbackMapped());
    auto*       dstBytes = static_cast<uint8_t*>(dstPtr);
    for (uint32_t y = 0; y < copyH; ++y)
        std::memcpy(dstBytes + static_cast<size_t>(offsetY + y) * strideBytes + rowOffset, srcBytes + static_cast<size_t>(y) * rowBytes, rowBytes);

    return true;
}
