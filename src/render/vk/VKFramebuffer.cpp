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

    const uint32_t copyW = width > 0 ? width : static_cast<uint32_t>(m_size.x);
    const uint32_t copyH = height > 0 ? height : static_cast<uint32_t>(m_size.y);
    if (copyW == 0 || copyH == 0)
        return false;

    auto [dstPtr, dstFmt, dstStride] = buffer->beginDataPtr(0);
    if (!dstPtr)
        return false;

    const auto   srcFmtInfo = drmToVkFormat(m_drmFormat);
    const size_t bpp        = srcFmtInfo.bytesPerPixel > 0 ? srcFmtInfo.bytesPerPixel : 4;
    const size_t rowBytes   = static_cast<size_t>(copyW) * bpp;
    const size_t totalBytes = rowBytes * copyH;

    if (!m_dev->ensureReadbackBuffer(totalBytes)) {
        buffer->endDataPtr();
        return false;
    }

    // Ensure prior rendering has completed before reading back
    m_dev->waitIdle();

    VkCommandBuffer cmd = m_dev->beginImmediateCmd();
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
    const size_t copyLen = std::min<size_t>(rowBytes, dstStride);
    for (uint32_t y = 0; y < copyH; ++y)
        std::memcpy(dstBytes + static_cast<size_t>(y) * dstStride, srcBytes + static_cast<size_t>(y) * rowBytes, copyLen);

    buffer->endDataPtr();
    return true;
}
