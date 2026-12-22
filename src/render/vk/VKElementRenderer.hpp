#pragma once

#include "../ElementRenderer.hpp"

namespace Render::VK {
    class CHyprVKRenderer;

    class CVKElementRenderer : public Render::IElementRenderer {
      public:
        explicit CVKElementRenderer(CHyprVKRenderer* renderer);
        ~CVKElementRenderer() override = default;

      protected:
        void draw(CRenderContext& ctx, WP<CBorderPassElement> element, const CRegion& damage) override;
        void draw(CRenderContext& ctx, WP<CClearPassElement> element, const CRegion& damage) override;
        void draw(CRenderContext& ctx, WP<CFramebufferElement> element, const CRegion& damage) override;
        void draw(CRenderContext& ctx, WP<CPreBlurElement> element, const CRegion& damage) override;
        void draw(CRenderContext& ctx, WP<CRectPassElement> element, const CRegion& damage) override;
        void draw(CRenderContext& ctx, WP<CShadowPassElement> element, const CRegion& damage) override;
        void draw(CRenderContext& ctx, WP<CInnerGlowPassElement> element, const CRegion& damage) override;
        void draw(CRenderContext& ctx, WP<CTexPassElement> element, const CRegion& damage) override;
        void draw(CRenderContext& ctx, WP<CTextureMatteElement> element, const CRegion& damage) override;

      private:
        CHyprVKRenderer* m_renderer = nullptr;
    };
}
