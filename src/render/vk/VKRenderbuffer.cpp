#include "VKRenderbuffer.hpp"
#include "VKTexture.hpp"
#include "../Renderer.hpp"
#include "../../debug/log/Logger.hpp"

using namespace Render::VK;

CVKRenderbuffer::CVKRenderbuffer(SP<CVKDevice> dev, SP<Aquamarine::IBuffer> buffer, uint32_t format) : IRenderbuffer(buffer, format), m_dev(std::move(dev)) {
    if (!m_dev || !m_dev->ok() || !buffer)
        return;

    auto dma = buffer->dmabuf();
    auto tex = makeShared<CVKTexture>(m_dev, dma, false, NColorManagement::SColorRepresentation{}, true);
    if (!tex->ok()) {
        LOG(Log::ERR, "[VK14] CVKRenderbuffer: failed to import swapchain DMA-BUF (fmt=0x{:x})", dma.format);
        return;
    }

    auto fb = makeShared<CVKFramebuffer>(m_dev, "swapchain rb");
    fb->attachExisting(tex);
    m_framebuffer = fb;

    m_listeners.destroyBuffer = buffer->events.destroy.listen([this] { Render::renderer()->onRenderbufferDestroy(this); });
    m_good                    = true;
}

CVKRenderbuffer::~CVKRenderbuffer() {
    if (m_framebuffer)
        m_framebuffer->release();
}

void CVKRenderbuffer::bind() {
    ;
}

void CVKRenderbuffer::unbind() {
    ;
}
