#pragma once

#include "../Renderer.hpp"
#include "VKDevice.hpp"
#include "VKElementRenderer.hpp"
#include "VKFramebuffer.hpp"
#include "shaders/SharedTypes.h"

#include <vector>

namespace Render::VK {
    class CHyprVKRenderer : public Render::IHyprRenderer {
      public:
        CHyprVKRenderer();
        ~CHyprVKRenderer() override;

        eType                   type() override;
        Vector2D                maxTextureSize() const override;
        bool                    blendEnabled() const override;

        SRenderResult           endRender(const std::function<void()>& renderingDoneCallback = {}) override;
        void                    submitImplicitSync() override;
        void                    abortRender() override;
        void                    syncPendingBufferUses() override;

        UP<ISyncFDManager>      createSyncFDManager() override;
        WP<IElementRenderer>    elementRenderer() override;
        SP<ITexture>            createStencilTexture(const int width, const int height) override;
        SP<ITexture>            createTexture(bool opaque = false) override;
        SP<ITexture>            createTexture(uint32_t drmFormat, uint8_t* pixels, uint32_t stride, const Vector2D& size, bool keepDataCopy = false, bool opaque = false) override;
        SP<ITexture>            createTexture(const Aquamarine::SDMABUFAttrs&, bool opaque = false, const NColorManagement::SColorRepresentation& representation = {}) override;
        SP<ITexture>            createTexture(const int width, const int height, unsigned char* const data) override;
        SP<ITexture>            createTexture(cairo_surface_t* cairo) override;
        SP<ITexture>            createTexture(std::span<const float> lut3D, size_t N) override;

        bool                    explicitSyncSupported() override;
        bool                    fp16Supported() override;
        std::vector<SDRMFormat> getDRMFormats() override;
        std::vector<uint64_t>   getDRMFormatModifiers(DRMFormat format) override;
        SP<IFramebuffer>        createFB(const std::string& name = "") override;
        void                    disableScissor() override;
        void                    blend(bool enabled) override;

        void drawShadow(CRenderContext& ctx, const CBox& box, Math::SCornerRadii round, float roundingPower, int range, const Config::CGradientValueData& color, float a,
                        const SWindowRenderPresentation& presentation) override;
        void drawShadow(CRenderContext& ctx, const CBox& box, Math::SCornerRadii round, float roundingPower, int range, const Config::CGradientValueData& grad1,
                        const Config::CGradientValueData& grad2, float lerp, float a, const SWindowRenderPresentation& presentation) override;
        void drawGlow(CRenderContext& ctx, const CBox& box, Math::SCornerRadii round, float roundingPower, int range, const Config::CGradientValueData& color, float a) override;
        void drawGlow(CRenderContext& ctx, const CBox& box, Math::SCornerRadii round, float roundingPower, int range, const Config::CGradientValueData& grad1,
                      const Config::CGradientValueData& grad2, float lerp, float a) override;

        SP<IFramebuffer> blurFramebuffer(CRenderContext& ctx, SP<IFramebuffer> source, float strength, const CRegion& originalDamage,
                                         const Render::SBlurContext& context = {}) override;
        void             refreshBlurProvider() override;
        void             expandBlurDamage(CRegion& damage, float multiplier = 1.F) const override;
        bool             blurProviderIsAnimated(CRenderContext& ctx) const override;
        bool             blurProviderRequiresLiveBlur() const override;
        void             setViewport(int x, int y, int width, int height) override;
        bool             reloadShaders(const std::string& path = "") override;

        void             bindFB(CRenderContext& ctx, SP<IFramebuffer> fb) override;

        // Element drawing entry points (called by CVKElementRenderer)
        void             vkDrawClear(CRenderContext& ctx, const CClearPassElement::SClearData& data, const CRegion& damage);
        void             vkDrawRect(CRenderContext& ctx, const CRectPassElement::SRectData& data, const CRegion& damage);
        void             vkDrawTex(CRenderContext& ctx, const CTexPassElement::SRenderData& data, const CRegion& damage);
        void             vkDrawBorder(CRenderContext& ctx, const CBorderPassElement::SBorderData& data, const CRegion& damage);

      private:
        void              renderOffToMain(CRenderContext& ctx, SP<IFramebuffer> off) override;
        SP<IRenderbuffer> getOrCreateRenderbufferInternal(SP<Aquamarine::IBuffer> buffer, uint32_t fmt) override;
        bool              beginRenderInternal(CRenderContext& ctx, PHLMONITOR pMonitor, CRegion& damage, bool simple = false) override;
        bool              beginFullFakeRenderInternal(CRenderContext& ctx, PHLMONITOR pMonitor, CRegion& damage, SP<IFramebuffer> fb, bool simple = false) override;
        void              initRender() override;
        bool              initRenderBuffer(CRenderContext& ctx, SP<Aquamarine::IBuffer> buffer, uint32_t fmt) override;

        // Dynamic rendering & batching helpers
        void              ensureCommandBufferOpen(uint64_t statsFrameIdx = 0);
        void              ensureRenderingOpen(CVKFramebuffer* fb);
        void              closeRenderingIfOpen();
        void              flushBatches();
        void              setPipelineIfNeeded(eVKPipelineKind kind, VkFormat fmt, bool blend);
        VkRect2D          computeScissor(CRenderContext& ctx, const pixman_box32* rect, CVKFramebuffer* fb) const;
        void              setScissor(const VkRect2D& sc);
        void              submitBufferUses(int outSyncFD, std::vector<SSurfaceBufferUse> uses, PHLMONITOR inFenceMonitor, const std::function<void()>& renderingDoneCallback);

        UP<CVKDevice>                  m_dev;
        UP<CVKElementRenderer>         m_elementRenderer;

        VkCommandBuffer                m_cmd            = VK_NULL_HANDLE;
        bool                           m_cmdOpen        = false;
        bool                           m_renderingOpen  = false;
        bool                           m_heapsBound     = false;
        bool                           m_blendEnabled   = true;
        CVKFramebuffer*                m_activeTarget   = nullptr;
        VkPipeline                     m_boundPipeline  = VK_NULL_HANDLE;
        VkRect2D                       m_lastScissor    = {};
        bool                           m_hasLastScissor = false;

        // Pending GPU-pointer draw batches (coalesce consecutive rects/textures into 1 instanced draw!)
        enum class eBatchKind : uint8_t {
            NONE = 0,
            RECT,
            TEX,
        };
        eBatchKind                         m_batchKind    = eBatchKind::NONE;
        bool                               m_batchBlend   = true;
        VkRect2D                           m_batchScissor = {};
        std::vector<Shaders::SVKRectItem>  m_rectBatch;
        std::vector<Shaders::SVKTexItem>   m_texBatch;

        std::vector<SSurfaceBufferUse>     m_pendingBufferUses;
    };
}
