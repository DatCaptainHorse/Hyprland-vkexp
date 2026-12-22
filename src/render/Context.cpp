#include "Context.hpp"
#include "Renderbuffer.hpp"
#include "SceneResources.hpp"
#include "pass/BackdropScopePassElement.hpp"
#include "../output/Monitor.hpp"
#include "../debug/log/Logger.hpp"
#include <cmath>

using namespace Render;

CRenderContext::CRenderContext() = default;
CRenderContext::~CRenderContext() {
    RASSERT(m_usedAsyncBuffers.empty(), "Render context destroyed with untransferred source buffer uses");
}

bool CRenderContext::begin(SP<CSceneResources> resources) {
    if (m_active)
        return false;

    reset();
    m_sceneResources = std::move(resources);
    m_frameTime      = Time::steadyNow();
    m_active         = true;
    return true;
}

bool CRenderContext::active() const {
    return m_active;
}

const SP<CSceneResources>& CRenderContext::sceneResources() const {
    return m_sceneResources;
}

bool CRenderContext::readOnlyEffects() const {
    return m_sceneResources && m_sceneResources->isolated();
}

bool CRenderContext::shouldRenderContent(bool noScreenShare) const {
    return !m_renderingCapture || !noScreenShare;
}

Time::steady_tp CRenderContext::effectTime() const {
    return readOnlyEffects() ? m_frameTime : Time::steadyNow();
}

CRenderDataScope CRenderContext::saveDrawState() {
    return CRenderDataScope{*this};
}

CRenderDataScope::CRenderDataScope(CRenderContext& ctx) :
    m_ctx(ctx), m_data(ctx.m_data), m_backdropDepth(ctx.m_backdropCaptures.size()),
    m_blurShouldRender(ctx.sceneResources() ? ctx.sceneResources()->blurQueued() : m_data.pMonitor && m_data.pMonitor->m_blurFBShouldRender) {
    ;
}

CRenderDataScope::~CRenderDataScope() {
    // Nested draws may only pop captures they pushed, never inherited captures.
    RASSERT(m_ctx.m_backdropCaptures.size() >= m_backdropDepth, "Nested draw popped an inherited backdrop capture");
    m_ctx.m_data = std::move(m_data);
    m_ctx.m_backdropCaptures.resize(m_backdropDepth);
    if (m_ctx.sceneResources())
        m_ctx.sceneResources()->setBlurQueued(m_blurShouldRender);
    else if (m_ctx.m_data.pMonitor)
        m_ctx.m_data.pMonitor->m_blurFBShouldRender = m_blurShouldRender;
}

void CRenderContext::reset() {
    RASSERT(m_usedAsyncBuffers.empty(), "Render context reset with untransferred source buffer uses");

    // Keep the scratch vector's allocation, but release the values it contains.
    auto modifs = std::move(m_data.renderModif.modifs);
    modifs.clear();
    m_data                    = {};
    m_data.renderModif.modifs = std::move(modifs);

    m_pass.clear();
    m_currentPass = nullptr;
    m_mode        = RENDER_MODE_NORMAL;
    m_currentBuffer.reset();
    m_currentRenderbuffer.reset();
    m_backdropCaptures.clear();
    m_cmSettingsCache.clear();
    m_sceneResources.reset();
    m_frameTime            = {};
    m_blockSurfaceFeedback = false;
    m_renderingSnapshot    = false;
    m_renderingCapture     = false;
    m_captureTonemap       = false;
    m_swapchainAcquired    = false;
    m_gl                   = {};
    m_active               = false;
}

void SRenderModifData::applyToBox(CBox& box) {
    if (!enabled)
        return;

    for (auto const& [type, val] : modifs) {
        try {
            switch (type) {
                case RMOD_TYPE_SCALE: box.scale(std::any_cast<float>(val)); break;
                case RMOD_TYPE_SCALECENTER: box.scaleFromCenter(std::any_cast<float>(val)); break;
                case RMOD_TYPE_TRANSLATE: box.translate(std::any_cast<Vector2D>(val)); break;
                case RMOD_TYPE_ROTATE: box.rot += std::any_cast<float>(val); break;
                case RMOD_TYPE_ROTATECENTER: {
                    const auto   THETA = std::any_cast<float>(val);
                    const double COS   = std::cos(THETA);
                    const double SIN   = std::sin(THETA);
                    box.rot += THETA;
                    const auto OLDPOS = box.pos();
                    box.x             = OLDPOS.x * COS - OLDPOS.y * SIN;
                    box.y             = OLDPOS.y * COS + OLDPOS.x * SIN;
                }
            }
        } catch (std::bad_any_cast& e) { LOG(Log::ERR, "BUG THIS OR PLUGIN ERROR: caught a bad_any_cast in SRenderModifData::applyToBox!"); }
    }
}

void SRenderModifData::applyToRegion(CRegion& rg) {
    if (!enabled)
        return;

    for (auto const& [type, val] : modifs) {
        try {
            switch (type) {
                case RMOD_TYPE_SCALE: rg.scale(std::any_cast<float>(val)); break;
                case RMOD_TYPE_SCALECENTER: rg.scale(std::any_cast<float>(val)); break;
                case RMOD_TYPE_TRANSLATE: rg.translate(std::any_cast<Vector2D>(val)); break;
                case RMOD_TYPE_ROTATE:
                case RMOD_TYPE_ROTATECENTER: break;
            }
        } catch (std::bad_any_cast& e) { LOG(Log::ERR, "BUG THIS OR PLUGIN ERROR: caught a bad_any_cast in SRenderModifData::applyToRegion!"); }
    }
}

float SRenderModifData::combinedScale() {
    float scale = 1.f;
    if (!enabled)
        return scale;

    for (auto const& [type, val] : modifs) {
        try {
            if (type == RMOD_TYPE_SCALE || type == RMOD_TYPE_SCALECENTER)
                scale *= std::any_cast<float>(val);
        } catch (std::bad_any_cast& e) { LOG(Log::ERR, "BUG THIS OR PLUGIN ERROR: caught a bad_any_cast in SRenderModifData::combinedScale!"); }
    }
    return scale;
}
