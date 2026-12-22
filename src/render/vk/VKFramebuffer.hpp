#pragma once

#include "../Framebuffer.hpp"
#include "VKDevice.hpp"
#include "VKTexture.hpp"

namespace Render::VK {
    class CVKFramebuffer : public Render::IFramebuffer {
      public:
        CVKFramebuffer(CVKDevice* dev, const std::string& name = "");
        ~CVKFramebuffer() override;

        void           release() override;
        bool           readPixels(CHLBufferReference buffer, uint32_t offsetX = 0, uint32_t offsetY = 0, uint32_t width = 0, uint32_t height = 0) override;
        void           bind() override;
        void           addStencil(SP<ITexture> tex) override;

        void           attachExisting(SP<CVKTexture> tex);
        SP<CVKTexture> vkTexture() const;

      protected:
        bool internalAlloc(int w, int h, DRMFormat format = DRM_FORMAT_ARGB8888) override;

      private:
        CVKDevice*     m_dev = nullptr;
        SP<CVKTexture> m_vkTex;
    };
}
