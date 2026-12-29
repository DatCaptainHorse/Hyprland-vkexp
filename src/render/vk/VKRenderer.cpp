#include "VKRenderer.hpp"
#include "VKFormats.hpp"
#include "VKFramebuffer.hpp"
#include "VKRenderbuffer.hpp"
#include "VKSyncFDManager.hpp"
#include "VKTexture.hpp"
#include "../RenderStats.hpp"
#include "../../Compositor.hpp"
#include "../../debug/log/Logger.hpp"
#include "../../output/Monitor.hpp"
#include "../../output/MonitorResources.hpp"
#include "../../config/ConfigValue.hpp"
#include "../../helpers/cm/ColorManagement.hpp"
#include "../../protocols/ColorManagement.hpp"
#include "../../helpers/math/Math.hpp"
#include "../../helpers/sync/SyncTimeline.hpp"
#include "../../protocols/core/Compositor.hpp"

#include <aquamarine/output/Output.hpp>
#include <cairo/cairo.h>
#include <algorithm>
#include <cmath>
#include <cstring>

using namespace Render;
using namespace Render::VK;

static inline Shaders::float4 rowFromMat(const std::array<float, 9>& m, int row) {
    return {m[row * 3 + 0], m[row * 3 + 1], m[row * 3 + 2], 0.f};
}

static inline bool rectEq(const VkRect2D& a, const VkRect2D& b) {
    return a.offset.x == b.offset.x && a.offset.y == b.offset.y && a.extent.width == b.extent.width && a.extent.height == b.extent.height;
}

static inline bool hasRounding(const Math::SCornerRadii& r) {
    return r.topLeft > 0.f || r.topRight > 0.f || r.bottomRight > 0.f || r.bottomLeft > 0.f;
}

static inline bool invert3x3(const std::array<std::array<double, 3>, 3>& m, std::array<std::array<double, 3>, 3>& inv) {
    const double c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    const double c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    const double c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    const double det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if (std::abs(det) < 1e-12)
        return false;
    const double invDet = 1.0 / det;
    inv[0][0]           = c00 * invDet;
    inv[0][1]           = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * invDet;
    inv[0][2]           = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * invDet;
    inv[1][0]           = c01 * invDet;
    inv[1][1]           = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * invDet;
    inv[1][2]           = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * invDet;
    inv[2][0]           = c02 * invDet;
    inv[2][1]           = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * invDet;
    inv[2][2]           = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * invDet;
    return true;
}

CHyprVKRenderer::CHyprVKRenderer() : IHyprRenderer(), m_dev(makeShared<CVKDevice>()), m_elementRenderer(makeUnique<CVKElementRenderer>(this)) {
    RASSERT(m_dev && m_dev->ok(), "[VK14] Failed to initialize Vulkan 1.4 device");

    m_nvidia   = m_dev->isNvidia();
    m_intel    = m_dev->isIntel();
    m_software = m_dev->isSoftware();

    const char* compEnv = std::getenv("HYPRLAND_VK_COMPUTE");
    m_useComputePath    = compEnv && std::string_view(compEnv) == "1";

    renderStats().setBackend(m_useComputePath ? "VK14-COMPUTE" : "VK14");
    LOG(Log::DEBUG, "[VK14] CHyprVKRenderer ready on {} (computeCompositor={})", m_dev->deviceName(), m_useComputePath);
}

CHyprVKRenderer::~CHyprVKRenderer() {
    if (m_dev) {
        m_dev->waitIdle();
        m_dev->flushDeferredDeletes(true);
    }
    m_context.m_usedAsyncBuffers.clear();
    m_pendingBufferUses.clear();
}

IHyprRenderer::eType CHyprVKRenderer::type() {
    return RT_VK;
}

Vector2D CHyprVKRenderer::maxTextureSize() const {
    const float maxDim = m_dev ? static_cast<float>(m_dev->props().limits.maxImageDimension2D) : 16384.f;
    return {maxDim, maxDim};
}

bool CHyprVKRenderer::blendEnabled() const {
    return m_blendEnabled;
}

void CHyprVKRenderer::initRender() {
    ;
}

bool CHyprVKRenderer::initRenderBuffer(CRenderContext& ctx, SP<Aquamarine::IBuffer> buffer, uint32_t fmt) {
    try {
        ctx.m_currentRenderbuffer = getOrCreateRenderbuffer(buffer, fmt);
    } catch (std::exception& e) {
        LOG(Log::ERR, "[VK14] getOrCreateRenderbuffer failed for {}", NFormatUtils::drmFormatName(fmt));
        return false;
    }
    return !!ctx.m_currentRenderbuffer;
}

void CHyprVKRenderer::ensureCommandBufferOpen(uint64_t statsFrameIdx) {
    if (m_cmdOpen)
        return;

    auto& frame      = m_dev->beginFrame(statsFrameIdx);
    m_cmd            = frame.cmd;
    m_cmdOpen        = true;
    m_renderingOpen  = false;
    m_heapsBound     = false;
    m_activeTarget   = nullptr;
    m_boundPipeline  = VK_NULL_HANDLE;
    m_hasLastScissor = false;

    m_dev->writeTimestamp(m_cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, false);
    m_dev->flushPendingUploads(m_cmd);
}

bool CHyprVKRenderer::beginRenderInternal(CRenderContext& ctx, PHLMONITOR pMonitor, CRegion& damage, bool simple) {
    ctx.m_data.pMonitor        = pMonitor;
    ctx.m_data.currentFB       = ctx.m_currentRenderbuffer->getFB();
    if (ctx.m_mode == RENDER_MODE_NORMAL && pMonitor && ctx.m_data.currentFB)
        ctx.m_data.currentFB->setImageDescription(pMonitor->m_imageDescription);
    ctx.m_data.mainFB          = ctx.m_data.currentFB;
    ctx.m_data.outFB           = ctx.m_data.currentFB;
    ctx.m_data.fbSize          = ctx.m_data.currentFB->m_size;
    ctx.m_data.transformDamage = true;

    setProjectionType(ctx, RPT_OUTPUT);

    const uint64_t statsIdx = ctx.m_mode == RENDER_MODE_NORMAL ? renderStats().currentFrameIndex() : 0;
    ensureCommandBufferOpen(statsIdx);

    return true;
}

bool CHyprVKRenderer::beginFullFakeRenderInternal(CRenderContext& ctx, PHLMONITOR pMonitor, CRegion& damage, SP<IFramebuffer> fb, bool simple) {
    RASSERT(fb, "[VK14] Cannot render FULL_FAKE without a provided fb!");
    ctx.m_data.pMonitor        = pMonitor;
    ctx.m_data.currentFB       = fb;
    ctx.m_data.mainFB          = fb;
    ctx.m_data.outFB           = fb;
    ctx.m_data.fbSize          = fb->m_size;
    ctx.m_data.transformDamage = false;

    setProjectionType(ctx, RPT_EXPORT);
    ensureCommandBufferOpen(0);

    return true;
}

void CHyprVKRenderer::bindFB(CRenderContext& ctx, SP<IFramebuffer> fb) {
    if (ctx.m_data.currentFB == fb)
        return;

    flushBatches();
    closeRenderingIfOpen();
    ctx.m_data.currentFB = fb;
    if (fb)
        ctx.m_data.fbSize = fb->m_size;
}

void CHyprVKRenderer::ensureRenderingOpen(CVKFramebuffer* fb) {
    if (!fb || !fb->vkTexture() || !fb->vkTexture()->ok())
        return;

    ensureCommandBufferOpen(0);

    if (m_renderingOpen && m_activeTarget == fb)
        return;

    closeRenderingIfOpen();

    auto tex = fb->vkTexture();
    // Ensure imported/new render target image is in GENERAL layout before dynamic rendering
    VkImageMemoryBarrier2 preBarrier{
        .sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
        .oldLayout     = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout     = VK_IMAGE_LAYOUT_GENERAL,
        .image         = tex->vkImage(),
        .subresourceRange = {
            .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel   = 0,
            .levelCount     = 1,
            .baseArrayLayer = 0,
            .layerCount     = 1,
        },
    };
    // Preserve previous swapchain contents after first use; first use transitions UNDEFINED -> GENERAL
    preBarrier.oldLayout = tex->layoutInitialized() ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
    tex->markLayoutInitialized();
    VkDependencyInfo dep{
        .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers    = &preBarrier,
    };
    vkCmdPipelineBarrier2(m_cmd, &dep);

    VkRenderingAttachmentInfo colorAtt{
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = tex->attachmentView(),
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
    };
    VkRenderingInfo renderInfo{
        .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea           = {{0, 0}, {static_cast<uint32_t>(fb->m_size.x), static_cast<uint32_t>(fb->m_size.y)}},
        .layerCount           = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments    = &colorAtt,
    };

    vkCmdBeginRendering(m_cmd, &renderInfo);
    renderStats().countFBBind();

    if (!m_heapsBound) {
        m_dev->bindDescriptorHeaps(m_cmd);
        m_heapsBound = true;
    }

    VkViewport vp{
        .x        = 0.f,
        .y        = 0.f,
        .width    = static_cast<float>(fb->m_size.x),
        .height   = static_cast<float>(fb->m_size.y),
        .minDepth = 0.f,
        .maxDepth = 1.f,
    };
    vkCmdSetViewport(m_cmd, 0, 1, &vp);

    m_renderingOpen  = true;
    m_activeTarget   = fb;
    m_boundPipeline  = VK_NULL_HANDLE;
    m_hasLastScissor = false;
}

void CHyprVKRenderer::closeRenderingIfOpen() {
    if (!m_renderingOpen)
        return;

    vkCmdEndRendering(m_cmd);

    // Make writes visible to subsequent sampling (e.g. offscreen snapshot -> main pass) or DRM scanout
    if (m_activeTarget && m_activeTarget->vkTexture()) {
        VkImageMemoryBarrier2 postBarrier{
            .sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT,
            .oldLayout     = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout     = VK_IMAGE_LAYOUT_GENERAL,
            .image         = m_activeTarget->vkTexture()->vkImage(),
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
            .pImageMemoryBarriers    = &postBarrier,
        };
        vkCmdPipelineBarrier2(m_cmd, &dep);
    }

    m_renderingOpen = false;
    m_activeTarget  = nullptr;
}

void CHyprVKRenderer::setPipelineIfNeeded(eVKPipelineKind kind, VkFormat fmt, bool blend) {
    VkPipeline pipe = m_dev->getPipeline(kind, fmt, blend);
    if (pipe != m_boundPipeline) {
        vkCmdBindPipeline(m_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        m_boundPipeline = pipe;
        renderStats().countShaderBind();
    }
}

void CHyprVKRenderer::setScissor(const VkRect2D& sc) {
    if (m_hasLastScissor && rectEq(m_lastScissor, sc))
        return;

    vkCmdSetScissor(m_cmd, 0, 1, &sc);
    m_lastScissor    = sc;
    m_hasLastScissor = true;
}

void CHyprVKRenderer::flushBatches() {
    auto* target = m_batchTarget ? m_batchTarget : m_activeTarget;
    if (m_uberBatch.empty() || !target || !target->vkTexture()) {
        m_uberBatch.clear();
        m_uberCanCompute = true;
        m_batchTarget    = nullptr;
        return;
    }

    // CPU opaque occlusion culling: drop any earlier item whose clipRect is completely
    // covered by a later axis-aligned, unrounded, fully-opaque item.
    if (m_uberBatch.size() > 1) {
        const auto isFullOccluder = [](const Shaders::SVKUberItem& oc) -> bool {
            if ((oc.flags & Shaders::VK_TEX_FLAG_AXIS_ALIGNED) == 0u)
                return false;
            if (oc.radii.x > 0.f || oc.radii.y > 0.f || oc.radii.z > 0.f || oc.radii.w > 0.f)
                return false;
            if (oc.alpha < 1.f)
                return false;
            if (oc.topLeft.x > oc.clipRect.x || oc.topLeft.y > oc.clipRect.y || (oc.topLeft.x + oc.fullSize.x) < oc.clipRect.z ||
                (oc.topLeft.y + oc.fullSize.y) < oc.clipRect.w)
                return false;
            if (oc.kind == Shaders::VK_UBER_KIND_RECT)
                return oc.color.w >= 1.f;
            if (oc.kind == Shaders::VK_UBER_KIND_TEX)
                return (oc.flags & Shaders::VK_TEX_FLAG_OPAQUE) != 0u && (oc.flags & Shaders::VK_TEX_FLAG_DISCARD_A) == 0u;
            return false;
        };

        size_t writeIdx = 0;
        const size_t n  = m_uberBatch.size();
        for (size_t i = 0; i < n; ++i) {
            const auto& it       = m_uberBatch[i];
            bool        occluded = false;
            for (size_t j = i + 1; j < n; ++j) {
                const auto& oc = m_uberBatch[j];
                if (oc.clipRect.x <= it.clipRect.x && oc.clipRect.y <= it.clipRect.y && oc.clipRect.z >= it.clipRect.z && oc.clipRect.w >= it.clipRect.w &&
                    isFullOccluder(oc)) {
                    occluded = true;
                    break;
                }
            }
            if (!occluded) {
                if (writeIdx != i)
                    m_uberBatch[writeIdx] = it;
                ++writeIdx;
            }
        }
        m_uberBatch.resize(writeIdx);
    }

    auto           dstTex     = target->vkTexture();
    const VkFormat fmt        = dstTex->vkFormat();
    const auto     itemsAlloc = m_dev->allocFrame<Shaders::SVKUberItem>(m_uberBatch.size());

    // Compute tight union scissor across all items in the batch
    int32_t minX = static_cast<int32_t>(target->m_size.x);
    int32_t minY = static_cast<int32_t>(target->m_size.y);
    int32_t maxX = 0;
    int32_t maxY = 0;
    for (const auto& it : m_uberBatch) {
        minX = std::min(minX, static_cast<int32_t>(it.clipRect.x));
        minY = std::min(minY, static_cast<int32_t>(it.clipRect.y));
        maxX = std::max(maxX, static_cast<int32_t>(it.clipRect.z));
        maxY = std::max(maxY, static_cast<int32_t>(it.clipRect.w));
    }
    minX = std::clamp(minX, 0, static_cast<int32_t>(target->m_size.x));
    minY = std::clamp(minY, 0, static_cast<int32_t>(target->m_size.y));
    maxX = std::clamp(maxX, minX, static_cast<int32_t>(target->m_size.x));
    maxY = std::clamp(maxY, minY, static_cast<int32_t>(target->m_size.y));

    if (itemsAlloc.cpu && maxX > minX && maxY > minY) {
        std::memcpy(itemsAlloc.cpu, m_uberBatch.data(), m_uberBatch.size() * sizeof(Shaders::SVKUberItem));

        // Flush any SHM uploads queued mid-frame (e.g. HW cursor / notifications) before sampling them
        if (m_dev->hasPendingUploads()) {
            closeRenderingIfOpen();
            ensureCommandBufferOpen(0);
            m_dev->flushPendingUploads(m_cmd);
        }

        // Optional front-to-back 8x8 tile compute compositor (zero-overdraw early-out, zero vkCmdBeginRendering!)
        const bool canRunCompute = m_useComputePath && m_uberCanCompute && !m_renderingOpen && dstTex->storageDescriptorIndex() != 0;
        if (canRunCompute) {
            ensureCommandBufferOpen(0);
            VkPipeline compPipe = m_dev->computePipeline();
            const auto rootAlloc = m_dev->allocFrame<Shaders::SVKComputeRoot>(1);
            if (compPipe != VK_NULL_HANDLE && rootAlloc.cpu) {
                VkImageMemoryBarrier2 preBarrier{
                    .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask     = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    .srcAccessMask    = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT,
                    .dstStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .dstAccessMask    = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    .oldLayout        = dstTex->layoutInitialized() ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout        = VK_IMAGE_LAYOUT_GENERAL,
                    .image            = dstTex->vkImage(),
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                };
                dstTex->markLayoutInitialized();
                VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &preBarrier};
                vkCmdPipelineBarrier2(m_cmd, &dep);

                if (!m_heapsBound) {
                    m_dev->bindDescriptorHeaps(m_cmd);
                    m_heapsBound = true;
                }

                const uint32_t extW = static_cast<uint32_t>(maxX - minX);
                const uint32_t extH = static_cast<uint32_t>(maxY - minY);
                rootAlloc.cpu->items           = itemsAlloc.gpu;
                rootAlloc.cpu->itemCount       = static_cast<uint32_t>(m_uberBatch.size());
                rootAlloc.cpu->dstStorageIndex = dstTex->storageDescriptorIndex();
                rootAlloc.cpu->originX         = static_cast<uint32_t>(minX);
                rootAlloc.cpu->originY         = static_cast<uint32_t>(minY);
                rootAlloc.cpu->extentW         = extW;
                rootAlloc.cpu->extentH         = extH;

                vkCmdBindPipeline(m_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compPipe);
                renderStats().countShaderBind();
                m_dev->pushRootAddress(m_cmd, rootAlloc.gpu);
                vkCmdDispatch(m_cmd, (extW + 7u) / 8u, (extH + 7u) / 8u, 1u);
                renderStats().countDrawCall();

                VkImageMemoryBarrier2 postBarrier{
                    .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask     = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .srcAccessMask    = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    .dstStageMask     = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    .dstAccessMask    = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                    .oldLayout        = VK_IMAGE_LAYOUT_GENERAL,
                    .newLayout        = VK_IMAGE_LAYOUT_GENERAL,
                    .image            = dstTex->vkImage(),
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                };
                VkDependencyInfo postDep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &postBarrier};
                vkCmdPipelineBarrier2(m_cmd, &postDep);

                m_uberBatch.clear();
                m_uberCanCompute = true;
                m_batchTarget    = nullptr;
                return;
            }
        }

        // Default single-draw graphics uber pipeline
        ensureRenderingOpen(target);
        const auto rootAlloc = m_dev->allocFrame<Shaders::SVKUberRoot>(1);
        if (rootAlloc.cpu) {
            rootAlloc.cpu->items     = itemsAlloc.gpu;
            rootAlloc.cpu->baseIndex = 0;
            rootAlloc.cpu->itemCount = static_cast<uint32_t>(m_uberBatch.size());

            setPipelineIfNeeded(PIPELINE_UBER, fmt, m_uberBlend);
            setScissor({{minX, minY}, {static_cast<uint32_t>(maxX - minX), static_cast<uint32_t>(maxY - minY)}});
            m_dev->pushRootAddress(m_cmd, rootAlloc.gpu);
            vkCmdDraw(m_cmd, 4, static_cast<uint32_t>(m_uberBatch.size()), 0, 0);
            renderStats().countDrawCall();
        }
    }

    m_uberBatch.clear();
    m_uberCanCompute = true;
    m_batchTarget    = nullptr;
}

VkRect2D CHyprVKRenderer::computeScissor(CRenderContext& ctx, const pixman_box32* rect, CVKFramebuffer* fb) const {
    const int fbW = static_cast<int>(fb->m_size.x);
    const int fbH = static_cast<int>(fb->m_size.y);

    if (!rect)
        return {{0, 0}, {static_cast<uint32_t>(std::max(fbW, 0)), static_cast<uint32_t>(std::max(fbH, 0))}};

    CBox box{static_cast<double>(rect->x1), static_cast<double>(rect->y1), static_cast<double>(rect->x2 - rect->x1), static_cast<double>(rect->y2 - rect->y1)};

    if (ctx.m_data.transformDamage && ctx.m_data.pMonitor) {
        const auto TRANSFORM = Math::invertTransform(ctx.m_data.pMonitor->m_transform);
        box.transform(Math::wlTransformToHyprutils(TRANSFORM), ctx.m_data.pMonitor->m_transformedSize.x, ctx.m_data.pMonitor->m_transformedSize.y);
    }

    const int x1 = std::clamp(static_cast<int>(std::floor(box.x)), 0, fbW);
    const int y1 = std::clamp(static_cast<int>(std::floor(box.y)), 0, fbH);
    const int x2 = std::clamp(static_cast<int>(std::ceil(box.x + box.w)), x1, fbW);
    const int y2 = std::clamp(static_cast<int>(std::ceil(box.y + box.h)), y1, fbH);

    return {{x1, y1}, {static_cast<uint32_t>(x2 - x1), static_cast<uint32_t>(y2 - y1)}};
}

void CHyprVKRenderer::vkDrawClear(CRenderContext& ctx, const CClearPassElement::SClearData& data, const CRegion& damage) {
    auto* fb = dynamic_cast<CVKFramebuffer*>(ctx.m_data.currentFB.get());
    if (!fb || !fb->vkTexture() || !fb->vkTexture()->ok())
        return;

    flushBatches();
    ensureRenderingOpen(fb);

    VkClearAttachment clearAtt{
        .aspectMask      = VK_IMAGE_ASPECT_COLOR_BIT,
        .colorAttachment = 0,
        .clearValue      = {.color = {.float32 = {static_cast<float>(data.color.r), static_cast<float>(data.color.g), static_cast<float>(data.color.b),
                                                  static_cast<float>(data.color.a)}}},
    };

    std::vector<VkClearRect> rects;
    if (!ctx.m_data.damage.empty()) {
        ctx.m_data.damage.forEachRect([&](const auto& r) {
            const auto sc = computeScissor(ctx, &r, fb);
            if (sc.extent.width > 0 && sc.extent.height > 0)
                rects.push_back({sc, 0, 1});
        });
    } else {
        rects.push_back({{{0, 0}, {static_cast<uint32_t>(fb->m_size.x), static_cast<uint32_t>(fb->m_size.y)}}, 0, 1});
    }

    if (!rects.empty()) {
        vkCmdClearAttachments(m_cmd, 1, &clearAtt, static_cast<uint32_t>(rects.size()), rects.data());
        renderStats().countDrawCall();
    }
}

void CHyprVKRenderer::vkDrawRect(CRenderContext& ctx, const CRectPassElement::SRectData& data, const CRegion& damage) {
    auto* fb = dynamic_cast<CVKFramebuffer*>(ctx.m_data.currentFB.get());
    if (!fb || !fb->vkTexture() || !fb->vkTexture()->ok())
        return;

    CBox box = data.box;
    ctx.m_data.renderModif.applyToBox(box);
    if (box.w <= 0 || box.h <= 0)
        return;

    const bool itemBlend = m_blendEnabled && (data.color.a < 1.0f || hasRounding(data.round));
    const bool axisAligned = box.rot == 0.f && (!ctx.m_data.pMonitor || ctx.m_data.pMonitor->m_transform == WL_OUTPUT_TRANSFORM_NORMAL);

    if (m_batchTarget && m_batchTarget != fb)
        flushBatches();
    if (!m_uberBatch.empty() && m_uberBlend != itemBlend)
        flushBatches();
    m_batchTarget = fb;
    m_uberBlend   = itemBlend;
    if (!axisAligned)
        m_uberCanCompute = false;

    const auto proj = projectBoxToTarget(ctx, box).getMatrix();
    const auto col  = getConvertedColor(ctx, data.color);

    Shaders::SVKUberItem item{};
    item.kind          = Shaders::VK_UBER_KIND_RECT;
    item.flags         = axisAligned ? Shaders::VK_TEX_FLAG_AXIS_ALIGNED : 0u;
    item.projRow0      = rowFromMat(proj, 0);
    item.projRow1      = rowFromMat(proj, 1);
    item.projRow2      = rowFromMat(proj, 2);
    item.color         = {static_cast<float>(col.r), static_cast<float>(col.g), static_cast<float>(col.b), static_cast<float>(col.a)};
    item.topLeft       = {static_cast<float>(box.x), static_cast<float>(box.y)};
    item.fullSize      = {static_cast<float>(box.w), static_cast<float>(box.h)};
    item.radii         = {data.round.topLeft, data.round.topRight, data.round.bottomRight, data.round.bottomLeft};
    item.roundingPower = data.roundingPower;

    const CRegion& dmg = damage.empty() ? ctx.m_data.damage : damage;
    auto           emitForScissor = [&](const VkRect2D& sc) {
        if (sc.extent.width == 0 || sc.extent.height == 0)
            return;
        item.clipRect = {
            static_cast<float>(sc.offset.x),
            static_cast<float>(sc.offset.y),
            static_cast<float>(sc.offset.x + static_cast<int32_t>(sc.extent.width)),
            static_cast<float>(sc.offset.y + static_cast<int32_t>(sc.extent.height)),
        };
        m_uberBatch.push_back(item);
    };

    if (!dmg.empty()) {
        dmg.forEachRect([&](const auto& r) { emitForScissor(computeScissor(ctx, &r, fb)); });
    } else {
        emitForScissor(computeScissor(ctx, nullptr, fb));
    }
}

void CHyprVKRenderer::vkDrawTex(CRenderContext& ctx, const CTexPassElement::SRenderData& data, const CRegion& damage) {
    auto* fb = dynamic_cast<CVKFramebuffer*>(ctx.m_data.currentFB.get());
    if (!fb || !fb->vkTexture() || !fb->vkTexture()->ok())
        return;

    auto* vkTex = dynamic_cast<CVKTexture*>(data.tex.get());
    if (!vkTex || !vkTex->ok())
        return;

    CBox box = data.box;
    ctx.m_data.renderModif.applyToBox(box);
    if (box.w <= 0 || box.h <= 0)
        return;

    const bool isOpaque    = vkTex->m_opaque || vkTex->m_type == TEXTURE_RGBX;
    const bool itemBlend   = m_blendEnabled && (!isOpaque || data.a < 1.0f || hasRounding(data.round) || data.discardActive || data.ignoreAlpha.has_value());
    const bool axisAligned = box.rot == 0.f && vkTex->m_transform == HYPRUTILS_TRANSFORM_NORMAL &&
        (!ctx.m_data.pMonitor || ctx.m_data.pMonitor->m_transform == WL_OUTPUT_TRANSFORM_NORMAL);

    if (m_batchTarget && m_batchTarget != fb)
        flushBatches();
    if (!m_uberBatch.empty() && m_uberBlend != itemBlend)
        flushBatches();
    m_batchTarget = fb;
    m_uberBlend   = itemBlend;
    if (!axisAligned)
        m_uberCanCompute = false;

    const auto proj     = projectBoxToTarget(ctx, box, vkTex->m_transform).getMatrix();

    const bool nearest = ctx.m_data.useNearestNeighbor;
    const bool repeat  = data.wrapX || data.wrapY;
    uint32_t   sampIdx = SAMPLER_LINEAR_CLAMP;
    if (nearest && repeat)
        sampIdx = SAMPLER_NEAREST_REPEAT;
    else if (nearest)
        sampIdx = SAMPLER_NEAREST_CLAMP;
    else if (repeat)
        sampIdx = SAMPLER_LINEAR_REPEAT;

    Shaders::SVKUberItem item{};
    item.kind     = Shaders::VK_UBER_KIND_TEX;
    item.projRow0 = rowFromMat(proj, 0);
    item.projRow1 = rowFromMat(proj, 1);
    item.projRow2 = rowFromMat(proj, 2);

    if (data.allowCustomUV && ctx.m_data.primarySurfaceUVTopLeft.x != -1.0) {
        item.uvRect = {
            static_cast<float>(ctx.m_data.primarySurfaceUVTopLeft.x),
            static_cast<float>(ctx.m_data.primarySurfaceUVTopLeft.y),
            static_cast<float>(ctx.m_data.primarySurfaceUVBottomRight.x),
            static_cast<float>(ctx.m_data.primarySurfaceUVBottomRight.y),
        };
    } else {
        item.uvRect = {0.f, 0.f, 1.f, 1.f};
    }

    item.topLeft       = {static_cast<float>(box.x), static_cast<float>(box.y)};
    item.fullSize      = {static_cast<float>(box.w), static_cast<float>(box.h)};
    item.radii         = {data.round.topLeft, data.round.topRight, data.round.bottomRight, data.round.bottomLeft};
    item.roundingPower = data.roundingPower;
    item.alpha         = data.a;
    item.texIndex      = vkTex->descriptorIndex();
    item.samplerIndex  = sampIdx;
    item.flags         = (isOpaque ? Shaders::VK_TEX_FLAG_OPAQUE : 0u) | (axisAligned ? Shaders::VK_TEX_FLAG_AXIS_ALIGNED : 0u);
    if (data.discardActive || data.ignoreAlpha.has_value()) {
        item.flags |= Shaders::VK_TEX_FLAG_DISCARD_A;
        item.discardOpacity = data.ignoreAlpha.value_or(data.discardOpacity);
    }

    // Wire Hyprland Color Management (wide gamut primaries, transfer functions, SDR mod, ICC 3D LUT)
    static auto PENABLECM = CConfigValue<Config::BOOL>("render:cm_enabled");
    if (*PENABLECM && ctx.m_data.pMonitor && !ctx.m_data.pMonitor->doesNoShaderCM()) {
        const auto srcDesc = (data.surface && data.surface->m_colorManagement && data.surface->m_colorManagement->hasImageDescription()) ?
            NColorManagement::CImageDescription::from(data.surface->m_colorManagement->imageDescription()) :
            (vkTex->m_imageDescription ? vkTex->m_imageDescription : NColorManagement::CImageDescription::from(NColorManagement::SImageDescription{}));
        const auto dstDesc = data.cmBackToSRGB ? NColorManagement::CImageDescription::from(NColorManagement::SImageDescription{}) :
            (ctx.m_data.currentFB && ctx.m_data.currentFB->imageDescription() ? ctx.m_data.currentFB->imageDescription() : ctx.m_data.pMonitor->m_imageDescription);

        if (srcDesc && dstDesc && srcDesc->needsCM(dstDesc)) {
            const auto cm = getCMSettings(ctx, srcDesc, dstDesc, data.surface, true, ctx.m_data.pMonitor->m_sdrMinLuminance, ctx.m_data.pMonitor->m_sdrMaxLuminance, true);
            item.flags |= Shaders::VK_TEX_FLAG_HAS_CM;
            item.srcTF       = static_cast<uint32_t>(cm.sourceTF);
            item.dstTF       = static_cast<uint32_t>(cm.targetTF);
            item.srcTFRange  = Shaders::float2{cm.srcTFRange.min, cm.srcTFRange.max};
            item.dstTFRange  = Shaders::float2{cm.dstTFRange.min, cm.dstTFRange.max};
            item.bt1886Black = cm.bt1886Black;

            if (dstDesc->value().icc.present && dstDesc->value().icc.lutTexture) {
                if (auto* lutTex = dynamic_cast<CVKTexture*>(dstDesc->value().icc.lutTexture.get()); lutTex && lutTex->ok()) {
                    item.flags |= Shaders::VK_TEX_FLAG_HAS_LUT3D;
                    item.lut3DIndex = lutTex->descriptorIndex();
                    item.lut3DSize  = static_cast<float>(dstDesc->value().icc.lutSize);
                }
            } else {
                const auto& m  = cm.convertMatrix;
                item.colorMat0 = Shaders::float4{static_cast<float>(m[0][0]), static_cast<float>(m[0][1]), static_cast<float>(m[0][2]), 0.f};
                item.colorMat1 = Shaders::float4{static_cast<float>(m[1][0]), static_cast<float>(m[1][1]), static_cast<float>(m[1][2]), 0.f};
                item.colorMat2 = Shaders::float4{static_cast<float>(m[2][0]), static_cast<float>(m[2][1]), static_cast<float>(m[2][2]), 0.f};
                if (cm.needsTonemap && cm.tonemapMode > 0) {
                    std::array<std::array<double, 3>, 3> invXYZ{};
                    if (invert3x3(cm.dstPrimaries2XYZ, invXYZ)) {
                        if (const auto tmAlloc = m_dev->allocFrame<Shaders::SVKTonemapData>(1); tmAlloc.cpu) {
                            const auto& xyz            = cm.dstPrimaries2XYZ;
                            tmAlloc.cpu->dstXYZ0       = {static_cast<float>(xyz[0][0]), static_cast<float>(xyz[0][1]), static_cast<float>(xyz[0][2]), 0.f};
                            tmAlloc.cpu->dstXYZ1       = {static_cast<float>(xyz[1][0]), static_cast<float>(xyz[1][1]), static_cast<float>(xyz[1][2]), 0.f};
                            tmAlloc.cpu->dstXYZ2       = {static_cast<float>(xyz[2][0]), static_cast<float>(xyz[2][1]), static_cast<float>(xyz[2][2]), 0.f};
                            tmAlloc.cpu->dstXYZInv0    = {static_cast<float>(invXYZ[0][0]), static_cast<float>(invXYZ[0][1]), static_cast<float>(invXYZ[0][2]), 0.f};
                            tmAlloc.cpu->dstXYZInv1    = {static_cast<float>(invXYZ[1][0]), static_cast<float>(invXYZ[1][1]), static_cast<float>(invXYZ[1][2]), 0.f};
                            tmAlloc.cpu->dstXYZInv2    = {static_cast<float>(invXYZ[2][0]), static_cast<float>(invXYZ[2][1]), static_cast<float>(invXYZ[2][2]), 0.f};
                            tmAlloc.cpu->maxLuminance  = cm.maxLuminance;
                            tmAlloc.cpu->dstMaxLuminance = cm.dstMaxLuminance;
                            tmAlloc.cpu->dstRefLuminance = cm.dstRefLuminance;
                            tmAlloc.cpu->tonemapMode   = static_cast<uint32_t>(cm.tonemapMode);
                            item.tonemapData           = tmAlloc.gpu;
                            item.flags |= Shaders::VK_TEX_FLAG_HAS_TONEMAP;
                        }
                    }
                }
                if (cm.needsSDRmod) {
                    item.flags |= Shaders::VK_TEX_FLAG_HAS_SDR_MOD;
                    item.sdrSaturation = cm.sdrSaturation;
                    item.sdrBrightness = cm.sdrBrightnessMultiplier;
                    const auto& xyz    = cm.dstPrimaries2XYZ;
                    item.dstPrimariesY = Shaders::float4{static_cast<float>(xyz[1][0]), static_cast<float>(xyz[1][1]), static_cast<float>(xyz[1][2]), 0.f};
                }
            }
        }
    }

    const CRegion& dmg = !data.damage.empty() ? data.damage : (!damage.empty() ? damage : ctx.m_data.damage);
    auto           emitForScissor = [&](const VkRect2D& sc) {
        if (sc.extent.width == 0 || sc.extent.height == 0)
            return;
        item.clipRect = {
            static_cast<float>(sc.offset.x),
            static_cast<float>(sc.offset.y),
            static_cast<float>(sc.offset.x + static_cast<int32_t>(sc.extent.width)),
            static_cast<float>(sc.offset.y + static_cast<int32_t>(sc.extent.height)),
        };
        m_uberBatch.push_back(item);
    };

    if (!dmg.empty()) {
        dmg.forEachRect([&](const auto& r) { emitForScissor(computeScissor(ctx, &r, fb)); });
    } else {
        emitForScissor(computeScissor(ctx, nullptr, fb));
    }
}

void CHyprVKRenderer::vkDrawBorder(CRenderContext& ctx, const CBorderPassElement::SBorderData& data, const CRegion& damage) {
    auto* fb = dynamic_cast<CVKFramebuffer*>(ctx.m_data.currentFB.get());
    if (!fb || !fb->vkTexture() || !fb->vkTexture()->ok())
        return;

    CBox box = data.box;
    ctx.m_data.renderModif.applyToBox(box);
    if (box.w <= 0 || box.h <= 0 || data.borderSize <= 0)
        return;

    if (m_batchTarget && m_batchTarget != fb)
        flushBatches();
    if (!m_uberBatch.empty() && m_uberBlend != m_blendEnabled)
        flushBatches();
    m_batchTarget = fb;
    m_uberBlend   = m_blendEnabled;
    if (box.rot != 0.f || (ctx.m_data.pMonitor && ctx.m_data.pMonitor->m_transform != WL_OUTPUT_TRANSFORM_NORMAL))
        m_uberCanCompute = false;

    const auto gradAlloc = m_dev->allocFrame<Shaders::SVKBorderGradData>(1);
    if (!gradAlloc.cpu)
        return;

    Shaders::SVKBorderGradData bg{};
    bg.outerRadii = {data.outerRound.topLeft, data.outerRound.topRight, data.outerRound.bottomRight, data.outerRound.bottomLeft};
    bg.borderSize = static_cast<float>(data.borderSize);
    bg.lerp       = data.hasGrad2 ? data.lerp : 0.f;
    bg.angle1     = data.grad1.m_angle;
    bg.angle2     = data.grad2.m_angle;
    bg.grad1Count = static_cast<uint32_t>(std::min<size_t>(data.grad1.m_colors.size(), 8));
    for (uint32_t i = 0; i < bg.grad1Count; ++i) {
        const auto c = getConvertedColor(ctx, data.grad1.m_colors[i]);
        bg.grad1[i]  = {static_cast<float>(c.r), static_cast<float>(c.g), static_cast<float>(c.b), static_cast<float>(c.a)};
    }
    if (data.hasGrad2) {
        bg.grad2Count = static_cast<uint32_t>(std::min<size_t>(data.grad2.m_colors.size(), 8));
        for (uint32_t i = 0; i < bg.grad2Count; ++i) {
            const auto c = getConvertedColor(ctx, data.grad2.m_colors[i]);
            bg.grad2[i]  = {static_cast<float>(c.r), static_cast<float>(c.g), static_cast<float>(c.b), static_cast<float>(c.a)};
        }
    }
    *gradAlloc.cpu = bg;

    const auto           proj = projectBoxToTarget(ctx, box).getMatrix();
    Shaders::SVKUberItem item{};
    item.kind          = Shaders::VK_UBER_KIND_BORDER;
    item.projRow0      = rowFromMat(proj, 0);
    item.projRow1      = rowFromMat(proj, 1);
    item.projRow2      = rowFromMat(proj, 2);
    item.topLeft       = {static_cast<float>(box.x), static_cast<float>(box.y)};
    item.fullSize      = {static_cast<float>(box.w), static_cast<float>(box.h)};
    item.radii         = {data.round.topLeft, data.round.topRight, data.round.bottomRight, data.round.bottomLeft};
    item.roundingPower = data.roundingPower;
    item.alpha         = data.a;
    item.borderGrad    = gradAlloc.gpu;

    const CRegion& dmg = damage.empty() ? ctx.m_data.damage : damage;
    auto           emitForScissor = [&](const VkRect2D& sc) {
        if (sc.extent.width == 0 || sc.extent.height == 0)
            return;
        item.clipRect = {
            static_cast<float>(sc.offset.x),
            static_cast<float>(sc.offset.y),
            static_cast<float>(sc.offset.x + static_cast<int32_t>(sc.extent.width)),
            static_cast<float>(sc.offset.y + static_cast<int32_t>(sc.extent.height)),
        };
        m_uberBatch.push_back(item);
    };

    if (!dmg.empty()) {
        dmg.forEachRect([&](const auto& r) { emitForScissor(computeScissor(ctx, &r, fb)); });
    } else {
        emitForScissor(computeScissor(ctx, nullptr, fb));
    }
}

SRenderResult CHyprVKRenderer::endRender(const std::function<void()>& renderingDoneCallback) {
    if (!m_context.active()) {
        LOG(Log::ERR, "[VK14] Cannot end rendering without an active render context");
        return {};
    }

    bool              finished = false;
    const CScopeGuard cleanup([&] {
        if (!finished)
            abortRender();
    });

    const auto PMONITOR = m_context.m_data.pMonitor;
    const auto mode     = m_context.m_mode;

    m_context.m_data.damage = m_context.m_pass.render(m_context, m_context.m_data.damage);

    flushBatches();
    closeRenderingIfOpen();

    // Update monitor mirror FB for PipeWire screensharing / mirroring when requested
    if (mode == RENDER_MODE_NORMAL && PMONITOR && PMONITOR->needsACopyFB() && m_cmdOpen) {
        auto mirror = PMONITOR->resources()->mirrorFB();
        auto* srcFB = dynamic_cast<CVKFramebuffer*>(m_context.m_data.outFB.get());
        auto* dstFB = dynamic_cast<CVKFramebuffer*>(mirror.get());
        if (srcFB && srcFB->vkTexture() && srcFB->vkTexture()->ok() && dstFB && dstFB->vkTexture() && dstFB->vkTexture()->ok()) {
            auto srcTex = srcFB->vkTexture();
            auto dstTex = dstFB->vkTexture();
            dstTex->m_imageDescription = PMONITOR->m_imageDescription;

            VkImageMemoryBarrier2 barriers[2] = {
                {
                    .sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                    .dstStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                    .oldLayout     = srcTex->layoutInitialized() ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout     = VK_IMAGE_LAYOUT_GENERAL,
                    .image         = srcTex->vkImage(),
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                },
                {
                    .sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                    .dstStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    .oldLayout     = dstTex->layoutInitialized() ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout     = VK_IMAGE_LAYOUT_GENERAL,
                    .image         = dstTex->vkImage(),
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                },
            };
            const bool firstMirrorCopy = !dstTex->layoutInitialized();
            srcTex->markLayoutInitialized();
            dstTex->markLayoutInitialized();

            VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2, .pImageMemoryBarriers = barriers};
            vkCmdPipelineBarrier2(m_cmd, &dep);

            const bool canDirectCopy = srcFB->m_size == dstFB->m_size && srcTex->vkFormat() == dstTex->vkFormat();
            if (canDirectCopy) {
                std::vector<VkImageCopy> copies;
                if (!firstMirrorCopy && !m_context.m_data.damage.empty()) {
                    m_context.m_data.damage.forEachRect([&](const auto& r) {
                        const auto sc = computeScissor(m_context, &r, srcFB);
                        if (sc.extent.width > 0 && sc.extent.height > 0) {
                            copies.push_back({
                                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                .srcOffset      = {sc.offset.x, sc.offset.y, 0},
                                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                .dstOffset      = {sc.offset.x, sc.offset.y, 0},
                                .extent         = {sc.extent.width, sc.extent.height, 1},
                            });
                        }
                    });
                } else {
                    copies.push_back({
                        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                        .srcOffset      = {0, 0, 0},
                        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                        .dstOffset      = {0, 0, 0},
                        .extent         = {static_cast<uint32_t>(srcFB->m_size.x), static_cast<uint32_t>(srcFB->m_size.y), 1},
                    });
                }

                if (!copies.empty())
                    vkCmdCopyImage(m_cmd, srcTex->vkImage(), VK_IMAGE_LAYOUT_GENERAL, dstTex->vkImage(), VK_IMAGE_LAYOUT_GENERAL, static_cast<uint32_t>(copies.size()),
                                   copies.data());
            } else {
                VkImageBlit blit{
                    .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                    .srcOffsets     = {{0, 0, 0}, {static_cast<int32_t>(srcFB->m_size.x), static_cast<int32_t>(srcFB->m_size.y), 1}},
                    .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                    .dstOffsets     = {{0, 0, 0}, {static_cast<int32_t>(dstFB->m_size.x), static_cast<int32_t>(dstFB->m_size.y), 1}},
                };
                vkCmdBlitImage(m_cmd, srcTex->vkImage(), VK_IMAGE_LAYOUT_GENERAL, dstTex->vkImage(), VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_LINEAR);
            }

            VkImageMemoryBarrier2 postDst{
                .sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                .oldLayout     = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout     = VK_IMAGE_LAYOUT_GENERAL,
                .image         = dstTex->vkImage(),
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            VkDependencyInfo postDep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &postDst};
            vkCmdPipelineBarrier2(m_cmd, &postDep);

            PMONITOR->resources()->markMirrorFBUpdated();
        }
    }

    if (m_cmdOpen)
        m_dev->writeTimestamp(m_cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, true);

    if (mode == RENDER_MODE_NORMAL)
        renderStats().markRecordDone();

    SRenderResult result{
        .finalDamage = m_context.m_data.damage,
    };

    if (mode == RENDER_MODE_NORMAL)
        PMONITOR->m_output->state->setBuffer(m_context.m_currentBuffer);

    mergeSurfaceBufferUses(m_pendingBufferUses, m_context.m_usedAsyncBuffers);
    auto completedBuffers = mode == RENDER_MODE_FULL_FAKE ? std::vector<SSurfaceBufferUse>{} : std::exchange(m_pendingBufferUses, {});

    finishRender();
    finished = true;

    if (mode == RENDER_MODE_FULL_FAKE)
        return result;

    int outSyncFD = -1;
    if (m_cmdOpen) {
        m_dev->submitFrame(m_cmd, outSyncFD);
        m_cmdOpen = false;
        m_cmd     = VK_NULL_HANDLE;
    }

    submitBufferUses(outSyncFD, std::move(completedBuffers), mode == RENDER_MODE_NORMAL ? PMONITOR.lock() : PHLMONITOR{}, renderingDoneCallback);

    return result;
}

void CHyprVKRenderer::submitBufferUses(int outSyncFD, std::vector<SSurfaceBufferUse> uses, PHLMONITOR inFenceMonitor, const std::function<void()>& renderingDoneCallback) {
    if (outSyncFD >= 0) {
        auto syncMgr = makeUnique<CVKSyncFDManager>(outSyncFD);
        if (syncMgr && syncMgr->isValid()) {
            auto       completionFD      = syncMgr->fd().duplicate();
            const bool asyncReleaseReady = completionFD.isValid() && attachSurfaceBufferReleaseFences(uses, syncMgr->fd());
            if (inFenceMonitor) {
                inFenceMonitor->m_inFence = syncMgr->takeFd();
                inFenceMonitor->m_output->state->setExplicitInFence(inFenceMonitor->m_inFence.get());
            }
            syncMgr.reset();
            if (asyncReleaseReady) {
                releaseSurfaceBuffersOnReadable(std::move(completionFD), std::move(uses), renderingDoneCallback);
                return;
            }
        }
    }

    // Fallback: wait idle if explicit sync FD export failed
    m_dev->waitIdle();
    if (inFenceMonitor) {
        inFenceMonitor->m_inFence.reset();
        inFenceMonitor->m_output->state->resetExplicitFences();
    }
    uses.clear();
    if (renderingDoneCallback)
        renderingDoneCallback();
}

void CHyprVKRenderer::submitImplicitSync() {
    m_dev->waitIdle();
}

void CHyprVKRenderer::abortRender() {
    flushBatches();
    closeRenderingIfOpen();
    if (m_cmdOpen) {
        int ignoredFd = -1;
        m_dev->submitFrame(m_cmd, ignoredFd);
        if (ignoredFd >= 0)
            close(ignoredFd);
        m_cmdOpen = false;
        m_cmd     = VK_NULL_HANDLE;
    }
    mergeSurfaceBufferUses(m_pendingBufferUses, m_context.m_usedAsyncBuffers);
    IHyprRenderer::abortRender();
}

void CHyprVKRenderer::syncPendingBufferUses() {
    if (m_context.active())
        return;

    if (!m_cmdOpen && m_pendingBufferUses.empty())
        return;

    int outSyncFD = -1;
    if (m_cmdOpen) {
        flushBatches();
        closeRenderingIfOpen();
        m_dev->submitFrame(m_cmd, outSyncFD);
        m_cmdOpen = false;
        m_cmd     = VK_NULL_HANDLE;
    }
    if (!m_pendingBufferUses.empty()) {
        submitBufferUses(outSyncFD, std::exchange(m_pendingBufferUses, {}), nullptr, {});
    } else if (outSyncFD >= 0) {
        close(outSyncFD);
    }
}

UP<ISyncFDManager> CHyprVKRenderer::createSyncFDManager() {
    return makeUnique<CVKSyncFDManager>(-1);
}

WP<IElementRenderer> CHyprVKRenderer::elementRenderer() {
    return m_elementRenderer;
}

SP<ITexture> CHyprVKRenderer::createStencilTexture(const int width, const int height) {
    return makeShared<CVKTexture>(m_dev, false);
}

SP<ITexture> CHyprVKRenderer::createTexture(bool opaque) {
    return makeShared<CVKTexture>(m_dev, opaque);
}

SP<ITexture> CHyprVKRenderer::createTexture(uint32_t drmFormat, uint8_t* pixels, uint32_t stride, const Vector2D& size, bool keepDataCopy, bool opaque) {
    return makeShared<CVKTexture>(m_dev, drmFormat, pixels, stride, size, keepDataCopy, opaque);
}

SP<ITexture> CHyprVKRenderer::createTexture(const Aquamarine::SDMABUFAttrs& attrs, bool opaque, const NColorManagement::SColorRepresentation& representation) {
    return makeShared<CVKTexture>(m_dev, attrs, opaque, representation, false);
}

SP<ITexture> CHyprVKRenderer::createTexture(const int width, const int height, unsigned char* const data) {
    return makeShared<CVKTexture>(m_dev, DRM_FORMAT_ABGR8888, data, static_cast<uint32_t>(width * 4), Vector2D{static_cast<double>(width), static_cast<double>(height)},
                                  false, false);
}

SP<ITexture> CHyprVKRenderer::createTexture(cairo_surface_t* cairo) {
    if (!cairo)
        return makeShared<CVKTexture>(m_dev, false);

    cairo_surface_flush(cairo);
    const int      w      = cairo_image_surface_get_width(cairo);
    const int      h      = cairo_image_surface_get_height(cairo);
    const uint32_t stride = static_cast<uint32_t>(cairo_image_surface_get_stride(cairo));
    auto*          data   = cairo_image_surface_get_data(cairo);
    return makeShared<CVKTexture>(m_dev, DRM_FORMAT_ARGB8888, data, stride, Vector2D{static_cast<double>(w), static_cast<double>(h)}, false, false);
}

SP<ITexture> CHyprVKRenderer::createTexture(std::span<const float> lut3D, size_t N) {
    return makeShared<CVKTexture>(m_dev, lut3D, N);
}

bool CHyprVKRenderer::explicitSyncSupported() {
    return true;
}

bool CHyprVKRenderer::fp16Supported() {
    return m_dev && m_dev->fp16Supported();
}

std::vector<SDRMFormat> CHyprVKRenderer::getDRMFormats() {
    return m_dev ? m_dev->getDRMFormats() : std::vector<SDRMFormat>{};
}

std::vector<uint64_t> CHyprVKRenderer::getDRMFormatModifiers(DRMFormat format) {
    return m_dev ? m_dev->getDRMFormatModifiers(format) : std::vector<uint64_t>{};
}

SP<IFramebuffer> CHyprVKRenderer::createFB(const std::string& name) {
    return makeShared<CVKFramebuffer>(m_dev, name);
}

void CHyprVKRenderer::disableScissor() {
    m_hasLastScissor = false;
}

void CHyprVKRenderer::blend(bool enabled) {
    m_blendEnabled = enabled;
}

void CHyprVKRenderer::drawShadow(CRenderContext&, const CBox&, Math::SCornerRadii, float, int, const Config::CGradientValueData&, float, const SWindowRenderPresentation&) {
    ;
}

void CHyprVKRenderer::drawShadow(CRenderContext&, const CBox&, Math::SCornerRadii, float, int, const Config::CGradientValueData&, const Config::CGradientValueData&, float, float,
                                 const SWindowRenderPresentation&) {
    ;
}

void CHyprVKRenderer::drawGlow(CRenderContext&, const CBox&, Math::SCornerRadii, float, int, const Config::CGradientValueData&, float) {
    ;
}

void CHyprVKRenderer::drawGlow(CRenderContext&, const CBox&, Math::SCornerRadii, float, int, const Config::CGradientValueData&, const Config::CGradientValueData&, float, float) {
    ;
}

SP<IFramebuffer> CHyprVKRenderer::blurFramebuffer(CRenderContext&, SP<IFramebuffer> source, float, const CRegion&, const Render::SBlurContext&) {
    return source;
}

void CHyprVKRenderer::refreshBlurProvider() {
    ;
}

void CHyprVKRenderer::expandBlurDamage(CRegion&, float) const {
    ;
}

bool CHyprVKRenderer::blurProviderIsAnimated(CRenderContext&) const {
    return false;
}

bool CHyprVKRenderer::blurProviderRequiresLiveBlur() const {
    return false;
}

void CHyprVKRenderer::setViewport(int x, int y, int width, int height) {
    if (!m_renderingOpen)
        return;

    VkViewport vp{
        .x        = static_cast<float>(x),
        .y        = static_cast<float>(y),
        .width    = static_cast<float>(width),
        .height   = static_cast<float>(height),
        .minDepth = 0.f,
        .maxDepth = 1.f,
    };
    vkCmdSetViewport(m_cmd, 0, 1, &vp);
}

bool CHyprVKRenderer::reloadShaders(const std::string&) {
    return true;
}

void CHyprVKRenderer::renderOffToMain(CRenderContext& ctx, SP<IFramebuffer> off) {
    if (!off || !off->getTexture())
        return;
    CTexPassElement::SRenderData data;
    data.tex = off->getTexture();
    data.box = {0, 0, ctx.m_data.pMonitor->m_transformedSize.x, ctx.m_data.pMonitor->m_transformedSize.y};
    vkDrawTex(ctx, data, ctx.m_data.damage);
}

SP<IRenderbuffer> CHyprVKRenderer::getOrCreateRenderbufferInternal(SP<Aquamarine::IBuffer> buffer, uint32_t fmt) {
    return makeShared<CVKRenderbuffer>(m_dev, buffer, fmt);
}
