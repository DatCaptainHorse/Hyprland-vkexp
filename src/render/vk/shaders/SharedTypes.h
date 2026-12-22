#pragma once

#ifdef __SLANG__
typedef uint     vk_u32;
typedef uint64_t vk_u64;
#define VK_PTR(T) T*
#else
#include <cstdint>
typedef uint32_t vk_u32;
typedef uint64_t vk_u64;
#define VK_PTR(T) uint64_t
namespace Render::VK::Shaders {
struct float2 {
    float x = 0.f, y = 0.f;
};
struct float4 {
    float x = 0.f, y = 0.f, z = 0.f, w = 0.f;
};
#endif

static const vk_u32 VK_TEX_FLAG_OPAQUE       = 1u << 0;
static const vk_u32 VK_TEX_FLAG_DISCARD_A    = 1u << 1;
static const vk_u32 VK_TEX_FLAG_HAS_CM       = 1u << 2;
static const vk_u32 VK_TEX_FLAG_HAS_LUT3D    = 1u << 3;
static const vk_u32 VK_TEX_FLAG_HAS_SDR_MOD  = 1u << 4;
static const vk_u32 VK_TEX_FLAG_AXIS_ALIGNED = 1u << 5;
static const vk_u32 VK_TEX_FLAG_HAS_TONEMAP  = 1u << 6;

struct SVKRectItem {
    float4 projRow0;
    float4 projRow1;
    float4 projRow2;
    float4 color;
    float2 topLeft;
    float2 fullSize;
    float4 radii; // tl, tr, br, bl
    float  roundingPower;
    float  pad0;
    float  pad1;
    float  pad2;
};

struct SVKTonemapData {
    float4 dstXYZ0;
    float4 dstXYZ1;
    float4 dstXYZ2;
    float4 dstXYZInv0;
    float4 dstXYZInv1;
    float4 dstXYZInv2;
    float  maxLuminance;
    float  dstMaxLuminance;
    float  dstRefLuminance;
    vk_u32 tonemapMode;
};

struct SVKTexItem {
    float4 projRow0;
    float4 projRow1;
    float4 projRow2;
    float4 uvRect; // u0, v0, u1, v1
    float2 topLeft;
    float2 fullSize;
    float4 radii; // tl, tr, br, bl
    float  roundingPower;
    float  alpha;
    vk_u32 texIndex;
    vk_u32 samplerIndex;
    vk_u32 flags;
    float  discardOpacity;
    vk_u32 lut3DIndex;
    float  lut3DSize;
    vk_u32 srcTF;
    vk_u32 dstTF;
    float2 srcTFRange;
    float2 dstTFRange;
    float  sdrSaturation;
    float  sdrBrightness;
    float  bt1886Black;
    float  cmPad;
    float4 colorMat0;
    float4 colorMat1;
    float4 colorMat2;
    float4 dstPrimariesY;
    VK_PTR(SVKTonemapData) tonemapData;
};

struct SVKBorderItem {
    float4 projRow0;
    float4 projRow1;
    float4 projRow2;
    float2 topLeft;
    float2 fullSize;
    float4 radii;      // inner radii: tl, tr, br, bl
    float4 outerRadii; // outer radii: tl, tr, br, bl
    float  borderSize;
    float  roundingPower;
    float  alpha;
    float  lerp;
    float  angle1;
    float  angle2;
    vk_u32 grad1Count;
    vk_u32 grad2Count;
    float4 grad1[8];
    float4 grad2[8];
};

struct SVKRectRoot {
    VK_PTR(SVKRectItem) items;
    vk_u32              baseIndex;
    vk_u32              pad;
};

struct SVKTexRoot {
    VK_PTR(SVKTexItem) items;
    vk_u32             baseIndex;
    vk_u32             pad;
};

struct SVKBorderRoot {
    VK_PTR(SVKBorderItem) items;
    vk_u32                baseIndex;
    vk_u32                pad;
};

static const vk_u32 VK_UBER_KIND_RECT   = 0u;
static const vk_u32 VK_UBER_KIND_TEX    = 1u;
static const vk_u32 VK_UBER_KIND_BORDER = 2u;

struct SVKBorderGradData {
    float4 outerRadii;
    float  borderSize;
    float  lerp;
    float  angle1;
    float  angle2;
    vk_u32 grad1Count;
    vk_u32 grad2Count;
    vk_u32 pad0;
    vk_u32 pad1;
    float4 grad1[8];
    float4 grad2[8];
};

struct SVKUberItem {
    float4                   projRow0;
    float4                   projRow1;
    float4                   projRow2;
    float4                   clipRect; // x1, y1, x2, y2 in output pixels
    float4                   uvRect;   // u0, v0, u1, v1
    float4                   color;    // solid color (RECT)
    float2                   topLeft;
    float2                   fullSize;
    float4                   radii;    // tl, tr, br, bl
    float                    roundingPower;
    float                    alpha;
    vk_u32                   kind;
    vk_u32                   flags;
    vk_u32                   texIndex;
    vk_u32                   samplerIndex;
    float                    discardOpacity;
    vk_u32                   lut3DIndex;
    float                    lut3DSize;
    vk_u32                   srcTF;
    vk_u32                   dstTF;
    float                    bt1886Black;
    float2                   srcTFRange;
    float2                   dstTFRange;
    float                    sdrSaturation;
    float                    sdrBrightness;
    VK_PTR(SVKBorderGradData) borderGrad;
    VK_PTR(SVKTonemapData)    tonemapData;
    float4                    colorMat0;
    float4                   colorMat1;
    float4                   colorMat2;
    float4                   dstPrimariesY;
};

struct SVKUberRoot {
    VK_PTR(SVKUberItem) items;
    vk_u32              baseIndex;
    vk_u32              itemCount;
};

struct SVKComputeRoot {
    VK_PTR(SVKUberItem) items;
    vk_u32              itemCount;
    vk_u32              dstStorageIndex;
    vk_u32              originX;
    vk_u32              originY;
    vk_u32              extentW;
    vk_u32              extentH;
};

#ifndef __SLANG__
static_assert(sizeof(SVKRectRoot) == 16);
static_assert(sizeof(SVKTexRoot) == 16);
static_assert(sizeof(SVKBorderRoot) == 16);
static_assert(sizeof(SVKUberRoot) == 16);
static_assert(sizeof(SVKComputeRoot) == 32);
} // namespace Render::VK::Shaders
#endif
