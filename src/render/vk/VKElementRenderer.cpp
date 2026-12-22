#include "VKElementRenderer.hpp"
#include "VKRenderer.hpp"

using namespace Render::VK;

CVKElementRenderer::CVKElementRenderer(CHyprVKRenderer* renderer) : m_renderer(renderer) {
    ;
}

void CVKElementRenderer::draw(CRenderContext& ctx, WP<CBorderPassElement> element, const CRegion& damage) {
    if (!m_renderer || !element)
        return;
    m_renderer->vkDrawBorder(ctx, element->m_data, damage);
}

void CVKElementRenderer::draw(CRenderContext& ctx, WP<CClearPassElement> element, const CRegion& damage) {
    if (!m_renderer || !element)
        return;
    m_renderer->vkDrawClear(ctx, element->m_data, damage);
}

void CVKElementRenderer::draw(CRenderContext& ctx, WP<CFramebufferElement> element, const CRegion& damage) {
    ;
}

void CVKElementRenderer::draw(CRenderContext& ctx, WP<CPreBlurElement> element, const CRegion& damage) {
    ;
}

void CVKElementRenderer::draw(CRenderContext& ctx, WP<CRectPassElement> element, const CRegion& damage) {
    if (!m_renderer || !element)
        return;
    m_renderer->vkDrawRect(ctx, element->m_data, damage);
}

void CVKElementRenderer::draw(CRenderContext& ctx, WP<CShadowPassElement> element, const CRegion& damage) {
    ;
}

void CVKElementRenderer::draw(CRenderContext& ctx, WP<CInnerGlowPassElement> element, const CRegion& damage) {
    ;
}

void CVKElementRenderer::draw(CRenderContext& ctx, WP<CTexPassElement> element, const CRegion& damage) {
    if (!m_renderer || !element)
        return;
    m_renderer->vkDrawTex(ctx, element->m_data, damage);
}

void CVKElementRenderer::draw(CRenderContext& ctx, WP<CTextureMatteElement> element, const CRegion& damage) {
    if (!m_renderer || !element)
        return;
    const auto& d = element->m_data;
    CTexPassElement::SRenderData texData;
    texData.tex    = d.tex;
    texData.box    = d.box;
    texData.damage = damage;
    m_renderer->vkDrawTex(ctx, texData, damage);
}
