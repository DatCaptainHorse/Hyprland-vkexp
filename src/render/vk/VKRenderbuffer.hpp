#pragma once

#include "../Renderbuffer.hpp"
#include "VKDevice.hpp"
#include "VKFramebuffer.hpp"

namespace Render::VK {
    class CVKRenderbuffer : public Render::IRenderbuffer {
      public:
        CVKRenderbuffer(CVKDevice* dev, SP<Aquamarine::IBuffer> buffer, uint32_t format);
        ~CVKRenderbuffer() override;

        void bind() override;
        void unbind() override;

      private:
        CVKDevice* m_dev = nullptr;
    };
}
