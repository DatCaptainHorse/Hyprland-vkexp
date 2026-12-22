#include "SharedTypes.h"

// Native VK_EXT_descriptor_heap helpers (from NoGraphicsAPI)
[ForceInline]
T gpu_texture<T : IOpaqueDescriptor>(uint index) {
    return getDescriptorFromHandle(DescriptorHandle<T>(uint2(index, 0)));
}

[ForceInline]
SamplerState gpu_sampler(uint index) {
    return getDescriptorFromHandle(DescriptorHandle<SamplerState>(uint2(index, 0)));
}

static const float2 QUAD_POS[4] = {
    float2(0.0, 0.0),
    float2(0.0, 1.0),
    float2(1.0, 0.0),
    float2(1.0, 1.0),
};

float2 projectPos(float4 r0, float4 r1, float4 r2, float2 p) {
    float x = r0.x * p.x + r0.y * p.y + r0.z;
    float y = r1.x * p.x + r1.y * p.y + r1.z;
    return float2(x, y);
}

// Smooth superellipse rounded-rectangle alpha (matching Hyprland's rounding.glsl)
float roundedRectAlpha(float2 fragCoord, float2 topLeft, float2 fullSize, float4 radii, float roundingPower) {
    if (radii.x <= 0.0 && radii.y <= 0.0 && radii.z <= 0.0 && radii.w <= 0.0)
        return 1.0;

    float2 halfSize = fullSize * 0.5;
    float2 p        = fragCoord - topLeft - halfSize;

    // Pick corner radius: x=tl, y=tr, z=br, w=bl
    float r = (p.x < 0.0) ? ((p.y < 0.0) ? radii.x : radii.w) : ((p.y < 0.0) ? radii.y : radii.z);
    if (r <= 0.0)
        return 1.0;

    float2 q = abs(p) - (halfSize - float2(r, r));
    if (q.x <= 0.0 || q.y <= 0.0)
        return 1.0;

    float power = max(roundingPower, 1.0);
    float dist;
    if (abs(power - 2.0) < 0.01)
        dist = length(q) - r;
    else
        dist = pow(pow(q.x, power) + pow(q.y, power), 1.0 / power) - r;

    return 1.0 - smoothstep(-0.5, 0.5, dist);
}

// ============================================================================
// RECT SHADER (Instanced via GPU pointer)
// ============================================================================
#ifdef SHADER_RECT
[[vk::binding(0, 0)]] ConstantBuffer<SVKRectRoot> rectRoot;

struct RectVSOut {
    float4               pos      : SV_Position;
    nointerpolation uint itemIdx  : TEXCOORD0;
};

[shader("vertex")]
RectVSOut rectVert(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID) {
    uint        idx  = rectRoot.baseIndex + instanceId;
    SVKRectItem item = rectRoot.items[idx];
    float2      ndc  = projectPos(item.projRow0, item.projRow1, item.projRow2, QUAD_POS[vertexId]);

    RectVSOut o;
    o.pos     = float4(ndc, 0.0, 1.0);
    o.itemIdx = idx;
    return o;
}

[shader("fragment")]
float4 rectFrag(RectVSOut i) : SV_Target {
    SVKRectItem item = rectRoot.items[i.itemIdx];
    float       a    = roundedRectAlpha(i.pos.xy, item.topLeft, item.fullSize, item.radii, item.roundingPower);
    if (a <= 0.0)
        discard;
    return item.color * a;
}
#endif

// ============================================================================
// TEXTURE / SURFACE SHADER (Instanced via GPU pointer + Descriptor Heap)
// ============================================================================
#if defined(SHADER_TEX) || defined(SHADER_UBER) || defined(SHADER_COMPUTE)
static const uint CM_TF_LINEAR     = 0u;
static const uint CM_TF_BT1886     = 1u;
static const uint CM_TF_GAMMA22    = 2u;
static const uint CM_TF_GAMMA28    = 3u;
static const uint CM_TF_ST240      = 4u;
static const uint CM_TF_EXT_LINEAR = 5u;
static const uint CM_TF_LOG_100    = 6u;
static const uint CM_TF_LOG_316    = 7u;
static const uint CM_TF_XVYCC      = 8u;
static const uint CM_TF_SRGB       = 9u;
static const uint CM_TF_EXT_SRGB   = 10u;
static const uint CM_TF_ST2084_PQ  = 11u;
static const uint CM_TF_ST428      = 12u;
static const uint CM_TF_HLG        = 13u;

float3 tfInvLinPow(float3 c, float gamma, float thres, float scale, float alpha) {
    float3 lo = c / scale;
    float3 hi = pow(max((c + alpha - 1.0) / alpha, float3(0.0)), float3(gamma));
    return select(c <= float3(thres * scale), lo, hi);
}

float3 tfLinPow(float3 c, float gamma, float thres, float scale, float alpha) {
    float3 lo = c * scale;
    float3 hi = pow(max(c, float3(0.0)), float3(1.0 / gamma)) * alpha - (alpha - 1.0);
    return select(c <= float3(thres), lo, hi);
}

float3 tfInvPQ(float3 c) {
    static const float PQ_M1 = 0.1593017578125;
    static const float PQ_M2 = 78.84375;
    static const float PQ_C1 = 0.8359375;
    static const float PQ_C2 = 18.8515625;
    static const float PQ_C3 = 18.6875;
    float3 E = pow(clamp(c, float3(0.0), float3(1.0)), float3(1.0 / PQ_M2));
    return pow(max(E - PQ_C1, float3(0.0)) / (PQ_C2 - PQ_C3 * E), float3(1.0 / PQ_M1));
}

float3 tfPQ(float3 c) {
    static const float PQ_M1 = 0.1593017578125;
    static const float PQ_M2 = 78.84375;
    static const float PQ_C1 = 0.8359375;
    static const float PQ_C2 = 18.8515625;
    static const float PQ_C3 = 18.6875;
    float3 E = pow(clamp(c, float3(0.0), float3(1.0)), float3(PQ_M1));
    return pow((PQ_C1 + PQ_C2 * E) / (1.0 + PQ_C3 * E), float3(PQ_M2));
}

float3 tfInvHLG(float3 c) {
    static const float A = 0.17883277;
    static const float B = 0.28466892;
    static const float C = 0.55991073;
    float3 lo = c * c / 3.0;
    float3 hi = (exp((c - C) / A) + B) / 12.0;
    return select(c <= float3(0.5), lo, hi);
}

float3 tfHLG(float3 c) {
    static const float A = 0.17883277;
    static const float B = 0.28466892;
    static const float C = 0.55991073;
    float3 lo = sqrt(max(c, float3(0.0)) * 3.0);
    float3 hi = A * log(max(12.0 * c - B, float3(0.0001))) + C;
    return select(c <= float3(1.0 / 12.0), lo, hi);
}

float3 toLinearRGB(float3 c, uint tf, float bt1886Black) {
    switch (tf) {
        case CM_TF_LINEAR:
        case CM_TF_EXT_LINEAR: return c;
        case CM_TF_ST2084_PQ:  return tfInvPQ(c);
        case CM_TF_GAMMA22:    return pow(max(c, float3(0.0)), float3(2.2));
        case CM_TF_GAMMA28:    return pow(max(c, float3(0.0)), float3(2.8));
        case CM_TF_HLG:        return tfInvHLG(c);
        case CM_TF_BT1886: {
            float LB = pow(bt1886Black, 2.4);
            float3 L = pow(max(c * (1.0 - bt1886Black) + bt1886Black, float3(0.0)), float3(2.4));
            return (L - LB) / (1.0 - LB);
        }
        case CM_TF_ST240:      return tfInvLinPow(c, 1.0 / 0.45, 0.0228, 4.0, 1.1115);
        case CM_TF_XVYCC:      return sign(c) * tfInvLinPow(abs(c), 1.0 / 0.45, 0.0180539685, 4.5, 1.0992968268);
        case CM_TF_ST428:      return pow(max(c, float3(0.0)), float3(2.6)) * (52.37 / 48.0);
        case CM_TF_SRGB:
        default:               return tfInvLinPow(c, 2.4, 0.0031308, 12.92, 1.055);
    }
}

float3 fromLinearRGB(float3 c, uint tf, float bt1886Black) {
    switch (tf) {
        case CM_TF_LINEAR:
        case CM_TF_EXT_LINEAR: return c;
        case CM_TF_ST2084_PQ:  return tfPQ(c);
        case CM_TF_GAMMA22:    return pow(max(c, float3(0.0)), float3(1.0 / 2.2));
        case CM_TF_GAMMA28:    return pow(max(c, float3(0.0)), float3(1.0 / 2.8));
        case CM_TF_HLG:        return tfHLG(c);
        case CM_TF_BT1886: {
            float LB = pow(bt1886Black, 2.4);
            float3 L = max(c * (1.0 - LB) + LB, float3(0.0));
            return (pow(L, float3(1.0 / 2.4)) - bt1886Black) / (1.0 - bt1886Black);
        }
        case CM_TF_ST240:      return tfLinPow(c, 1.0 / 0.45, 0.0228, 4.0, 1.1115);
        case CM_TF_XVYCC:      return sign(c) * tfLinPow(abs(c), 1.0 / 0.45, 0.0180539685, 4.5, 1.0992968268);
        case CM_TF_ST428:      return pow(max(c, float3(0.0)) / (52.37 / 48.0), float3(1.0 / 2.6));
        case CM_TF_SRGB:
        default:               return tfLinPow(c, 2.4, 0.0031308, 12.92, 1.055);
    }
}

// HDR ICtCp PQ tonemapping (ported from Hyprland's tonemap.glsl; row-major matrices)
static const float3x3 BT2020toLMS = float3x3(
    0.3592,  0.6976, -0.0358,
   -0.1922,  1.1004,  0.0755,
    0.0070,  0.0749,  0.8434
);
static const float3x3 LMStoBT2020 = float3x3(
    2.0701800567, -1.3264568761,  0.2066160068,
    0.3649882500,  0.6804673629, -0.0454217531,
   -0.0495955422, -0.0494211612,  1.1879959417
);
static const float3x3 ICtCpPQ = float3x3(
    0.5,             0.5,            0.0,
    1.61376953125,  -3.323486328125, 1.709716796875,
    4.378173828125, -4.24560546875, -0.132568359375
);
static const float3x3 ICtCpPQInv = float3x3(
    1.0,  0.0086090370,  0.1110296250,
    1.0, -0.0086090370, -0.1110296250,
    1.0,  0.5600313357, -0.3206271750
);
static const float3x3 BT2020toXYZ = float3x3(
    0.6369580483, 0.1446169036, 0.1688809752,
    0.2627002120, 0.6779980715, 0.0593017165,
    0.0000000000, 0.0280726930, 1.0609850577
);
static const float3x3 XYZtoBT2020 = float3x3(
    1.7166511880, -0.3556707838, -0.2533662814,
   -0.6666843518,  1.6164812366,  0.0157685458,
    0.0176398574, -0.0427706133,  0.9421031212
);

float3 clipToLuminance(float3 color, float3x3 dstXYZ, float3x3 dstXYZInv, float maxLum) {
    float3 clipped = clamp(mul(XYZtoBT2020, mul(dstXYZ, color)), float3(0.0), float3(maxLum));
    return mul(dstXYZInv, mul(BT2020toXYZ, clipped));
}

float3 applyTonemap(float3 color, SVKTonemapData tm) {
    float3x3 dstXYZ    = float3x3(tm.dstXYZ0.xyz, tm.dstXYZ1.xyz, tm.dstXYZ2.xyz);
    float3x3 dstXYZInv = float3x3(tm.dstXYZInv0.xyz, tm.dstXYZInv1.xyz, tm.dstXYZInv2.xyz);

    if (tm.maxLuminance < tm.dstMaxLuminance * 1.01 || tm.tonemapMode == 2u)
        return clipToLuminance(color, dstXYZ, dstXYZInv, tm.dstMaxLuminance);

    static const float HDR_MAX_LUM = 10000.0;
    static const float PQ_M1       = 0.1593017578125;
    static const float PQ_M2       = 78.84375;
    static const float PQ_C1       = 0.8359375;
    static const float PQ_C2       = 18.8515625;
    static const float PQ_C3       = 18.6875;

    float3x3 toLMS   = mul(BT2020toLMS, dstXYZ);
    float3x3 fromLMS = mul(dstXYZInv, LMStoBT2020);

    float3 lms   = tfPQ(mul(toLMS, color) / HDR_MAX_LUM);
    float3 ictcp = mul(ICtCpPQ, lms);

    float E         = pow(clamp(ictcp.x, 0.0, 1.0), 1.0 / PQ_M2);
    float luminance = pow(max(E - PQ_C1, 0.0) / (PQ_C2 - PQ_C3 * E), 1.0 / PQ_M1) * HDR_MAX_LUM;

    float newLuminance;
    if (tm.tonemapMode == 3u) {
        newLuminance    = luminance;
        float kneeRatio = clamp(tm.dstMaxLuminance / tm.maxLuminance, 0.5, 0.85);
        float knee      = tm.dstMaxLuminance * kneeRatio;
        if (luminance > knee) {
            float alpha  = (tm.maxLuminance - tm.dstMaxLuminance) / ((tm.maxLuminance - knee) * (tm.dstMaxLuminance - knee));
            newLuminance = knee + (luminance - knee) / (1.0 + alpha * (luminance - knee));
        }
    } else {
        float lumRatio = max(luminance / tm.dstRefLuminance, 0.0);
        float srcScale = tm.maxLuminance / tm.dstRefLuminance;
        float dstScale = tm.dstMaxLuminance / tm.dstRefLuminance;
        float v        = (dstScale * (1.0 + srcScale) - srcScale) / (srcScale * srcScale);
        newLuminance   = (lumRatio * (1.0 + lumRatio * v) / (1.0 + lumRatio)) * tm.dstRefLuminance;
    }

    E       = pow(clamp(newLuminance / HDR_MAX_LUM, 0.0, 1.0), PQ_M1);
    ictcp.x = pow((PQ_C1 + PQ_C2 * E) / (1.0 + PQ_C3 * E), PQ_M2);

    float3 mapped = mul(fromLMS, tfInvPQ(mul(ICtCpPQInv, ictcp)) * HDR_MAX_LUM);
    return clipToLuminance(mapped, dstXYZ, dstXYZInv, tm.dstMaxLuminance);
}
#endif

#ifdef SHADER_TEX
[[vk::binding(0, 0)]] ConstantBuffer<SVKTexRoot> texRoot;

struct TexVSOut {
    float4               pos     : SV_Position;
    float2               uv      : TEXCOORD0;
    nointerpolation uint itemIdx : TEXCOORD1;
};

[shader("vertex")]
TexVSOut texVert(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID) {
    uint       idx  = texRoot.baseIndex + instanceId;
    SVKTexItem item = texRoot.items[idx];
    float2     q    = QUAD_POS[vertexId];
    float2     ndc  = projectPos(item.projRow0, item.projRow1, item.projRow2, q);

    TexVSOut o;
    o.pos     = float4(ndc, 0.0, 1.0);
    o.uv      = lerp(item.uvRect.xy, item.uvRect.zw, q);
    o.itemIdx = idx;
    return o;
}

[shader("fragment")]
float4 texFrag(TexVSOut i) : SV_Target {
    SVKTexItem item = texRoot.items[i.itemIdx];

    Texture2D<float4> tex  = gpu_texture<Texture2D<float4>>(NonUniformResourceIndex(item.texIndex));
    SamplerState      samp = gpu_sampler(NonUniformResourceIndex(item.samplerIndex));

    float4 pix = tex.Sample(samp, i.uv);

    if ((item.flags & VK_TEX_FLAG_OPAQUE) != 0u)
        pix.a = 1.0;

    if ((item.flags & VK_TEX_FLAG_DISCARD_A) != 0u && pix.a <= item.discardOpacity)
        discard;

    float roundA = roundedRectAlpha(i.pos.xy, item.topLeft, item.fullSize, item.radii, item.roundingPower);
    float totalA = item.alpha * roundA;
    if (totalA <= 0.0)
        discard;

    if ((item.flags & VK_TEX_FLAG_HAS_CM) != 0u) {
        float srcA  = pix.a;
        float finA  = srcA * totalA;
        float3 rgb  = pix.rgb / max(srcA, 0.001);
        rgb         = toLinearRGB(rgb, item.srcTF, item.bt1886Black);

        if ((item.flags & VK_TEX_FLAG_HAS_LUT3D) != 0u && item.lut3DIndex != 0u && item.lut3DSize > 1.0) {
            Texture3D<float4> lut   = gpu_texture<Texture3D<float4>>(NonUniformResourceIndex(item.lut3DIndex));
            SamplerState      lSamp = gpu_sampler(0u);
            float3            x     = pow(clamp(rgb, float3(0.0), float3(1.0)), float3(1.0 / 2.2));
            float3            coord = (x * (item.lut3DSize - 1.0) + 0.5) / item.lut3DSize;
            rgb                     = lut.Sample(lSamp, coord).rgb;
            return float4(rgb * finA, finA);
        } else {
            rgb = float3(dot(item.colorMat0.xyz, rgb), dot(item.colorMat1.xyz, rgb), dot(item.colorMat2.xyz, rgb));
            if (item.srcTF != CM_TF_LINEAR)
                rgb = rgb * (item.srcTFRange.y - item.srcTFRange.x) + item.srcTFRange.x;

            if ((item.flags & VK_TEX_FLAG_HAS_TONEMAP) != 0u)
                rgb = applyTonemap(rgb, *item.tonemapData);

            if (item.dstTF != CM_TF_LINEAR) {
                rgb = (rgb - item.dstTFRange.x) / max(item.dstTFRange.y - item.dstTFRange.x, 0.0001);
                rgb = fromLinearRGB(rgb, item.dstTF, item.bt1886Black);
            }

            if ((item.flags & VK_TEX_FLAG_HAS_SDR_MOD) != 0u) {
                if (item.sdrSaturation != 1.0) {
                    float Y = dot(rgb, item.dstPrimariesY.xyz);
                    rgb     = lerp(float3(Y, Y, Y), rgb, item.sdrSaturation);
                }
                rgb *= item.sdrBrightness;
            }
            return float4(rgb * finA, finA);
        }
    }

    return pix * totalA;
}
#endif


// ============================================================================
// BORDER SHADER (Dual-gradient lerp + rounded outer/inner SDF)
// ============================================================================
#if defined(SHADER_BORDER) || defined(SHADER_UBER) || defined(SHADER_COMPUTE)
float4 sampleGradient(float2 uv, float angle, uint count, float4 colors[8]) {
    if (count <= 1u)
        return colors[0];

    float2 centered = uv - float2(0.5, 0.5);
    float  t        = centered.x * cos(angle) + centered.y * sin(angle) + 0.5;
    t               = clamp(t, 0.0, 1.0) * float(count - 1u);
    uint   idx0     = min(uint(floor(t)), count - 1u);
    uint   idx1     = min(idx0 + 1u, count - 1u);
    return lerp(colors[idx0], colors[idx1], frac(t));
}
#endif

#ifdef SHADER_BORDER
[[vk::binding(0, 0)]] ConstantBuffer<SVKBorderRoot> borderRoot;

struct BorderVSOut {
    float4               pos     : SV_Position;
    float2               uv      : TEXCOORD0;
    nointerpolation uint itemIdx : TEXCOORD1;
};

[shader("vertex")]
BorderVSOut borderVert(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID) {
    uint          idx  = borderRoot.baseIndex + instanceId;
    SVKBorderItem item = borderRoot.items[idx];
    float2        q    = QUAD_POS[vertexId];
    float2        ndc  = projectPos(item.projRow0, item.projRow1, item.projRow2, q);

    BorderVSOut o;
    o.pos     = float4(ndc, 0.0, 1.0);
    o.uv      = q;
    o.itemIdx = idx;
    return o;
}

[shader("fragment")]
float4 borderFrag(BorderVSOut i) : SV_Target {
    SVKBorderItem item = borderRoot.items[i.itemIdx];

    float outerA = roundedRectAlpha(i.pos.xy, item.topLeft, item.fullSize, item.outerRadii, item.roundingPower);
    float2 innerTL   = item.topLeft + float2(item.borderSize, item.borderSize);
    float2 innerSize = max(item.fullSize - float2(item.borderSize * 2.0, item.borderSize * 2.0), float2(0.0, 0.0));
    float  innerA    = roundedRectAlpha(i.pos.xy, innerTL, innerSize, item.radii, item.roundingPower);

    float mask = clamp(outerA - innerA, 0.0, 1.0) * item.alpha;
    if (mask <= 0.0)
        discard;

    float4 col = sampleGradient(i.uv, item.angle1, item.grad1Count, item.grad1);
    if (item.grad2Count > 0u && item.lerp > 0.0) {
        float4 col2 = sampleGradient(i.uv, item.angle2, item.grad2Count, item.grad2);
        col         = lerp(col, col2, item.lerp);
    }

    return float4(col.rgb * col.a, col.a) * mask;
}
#endif

// ============================================================================
// SINGLE-DRAW UBER-ELEMENT SHADER (Rect + Tex/CM + Border in 1 vkCmdDraw!)
// ============================================================================
#ifdef SHADER_UBER
[[vk::binding(0, 0)]] ConstantBuffer<SVKUberRoot> uberRoot;

struct UberVSOut {
    float4               pos     : SV_Position;
    float2               uv      : TEXCOORD0;
    nointerpolation uint itemIdx : TEXCOORD1;
};

[shader("vertex")]
UberVSOut uberVert(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID) {
    uint        idx  = uberRoot.baseIndex + instanceId;
    SVKUberItem item = uberRoot.items[idx];
    float2      q    = QUAD_POS[vertexId];

    // Clip axis-aligned quads in the vertex shader so the rasterizer never shades outside clipRect!
    if ((item.flags & VK_TEX_FLAG_AXIS_ALIGNED) != 0u && item.fullSize.x > 0.0 && item.fullSize.y > 0.0) {
        float2 minQ = clamp((item.clipRect.xy - item.topLeft) / item.fullSize, float2(0.0, 0.0), float2(1.0, 1.0));
        float2 maxQ = clamp((item.clipRect.zw - item.topLeft) / item.fullSize, float2(0.0, 0.0), float2(1.0, 1.0));
        q           = lerp(minQ, maxQ, q);
    }

    float2 ndc = projectPos(item.projRow0, item.projRow1, item.projRow2, q);

    UberVSOut o;
    o.pos     = float4(ndc, 0.0, 1.0);
    o.uv      = (item.kind == VK_UBER_KIND_TEX) ? lerp(item.uvRect.xy, item.uvRect.zw, q) : q;
    o.itemIdx = idx;
    return o;
}

[shader("fragment")]
float4 uberFrag(UberVSOut i) : SV_Target {
    SVKUberItem item = uberRoot.items[i.itemIdx];

    // Only run fragment clip check for rotated/transformed quads; axis-aligned quads are already vertex-clipped!
    if ((item.flags & VK_TEX_FLAG_AXIS_ALIGNED) == 0u) {
        if (i.pos.x < item.clipRect.x || i.pos.y < item.clipRect.y || i.pos.x >= item.clipRect.z || i.pos.y >= item.clipRect.w)
            discard;
    }

    if (item.kind == VK_UBER_KIND_RECT) {
        float a = roundedRectAlpha(i.pos.xy, item.topLeft, item.fullSize, item.radii, item.roundingPower);
        if (a <= 0.0)
            discard;
        return item.color * a;
    }

    if (item.kind == VK_UBER_KIND_BORDER) {
        SVKBorderGradData bg = *item.borderGrad;
        float  outerA        = roundedRectAlpha(i.pos.xy, item.topLeft, item.fullSize, bg.outerRadii, item.roundingPower);
        float2 innerTL       = item.topLeft + float2(bg.borderSize, bg.borderSize);
        float2 innerSize     = max(item.fullSize - float2(bg.borderSize * 2.0, bg.borderSize * 2.0), float2(0.0, 0.0));
        float  innerA        = roundedRectAlpha(i.pos.xy, innerTL, innerSize, item.radii, item.roundingPower);
        float  mask          = clamp(outerA - innerA, 0.0, 1.0) * item.alpha;
        if (mask <= 0.0)
            discard;

        float4 col = sampleGradient(i.uv, bg.angle1, bg.grad1Count, bg.grad1);
        if (bg.grad2Count > 0u && bg.lerp > 0.0) {
            float4 col2 = sampleGradient(i.uv, bg.angle2, bg.grad2Count, bg.grad2);
            col         = lerp(col, col2, bg.lerp);
        }
        return float4(col.rgb * col.a, col.a) * mask;
    }

    // VK_UBER_KIND_TEX
    Texture2D<float4> tex  = gpu_texture<Texture2D<float4>>(NonUniformResourceIndex(item.texIndex));
    SamplerState      samp = gpu_sampler(NonUniformResourceIndex(item.samplerIndex));

    float4 pix = tex.Sample(samp, i.uv);

    if ((item.flags & VK_TEX_FLAG_OPAQUE) != 0u)
        pix.a = 1.0;

    if ((item.flags & VK_TEX_FLAG_DISCARD_A) != 0u && pix.a <= item.discardOpacity)
        discard;

    float roundA = roundedRectAlpha(i.pos.xy, item.topLeft, item.fullSize, item.radii, item.roundingPower);
    float totalA = item.alpha * roundA;
    if (totalA <= 0.0)
        discard;

    if ((item.flags & VK_TEX_FLAG_HAS_CM) != 0u) {
        float  srcA = pix.a;
        float  finA = srcA * totalA;
        float3 rgb  = pix.rgb / max(srcA, 0.001);
        rgb         = toLinearRGB(rgb, item.srcTF, item.bt1886Black);

        if ((item.flags & VK_TEX_FLAG_HAS_LUT3D) != 0u && item.lut3DIndex != 0u && item.lut3DSize > 1.0) {
            Texture3D<float4> lut   = gpu_texture<Texture3D<float4>>(NonUniformResourceIndex(item.lut3DIndex));
            SamplerState      lSamp = gpu_sampler(0u);
            float3            x     = pow(clamp(rgb, float3(0.0), float3(1.0)), float3(1.0 / 2.2));
            float3            coord = (x * (item.lut3DSize - 1.0) + 0.5) / item.lut3DSize;
            rgb                     = lut.Sample(lSamp, coord).rgb;
            return float4(rgb * finA, finA);
        } else {
            rgb = float3(dot(item.colorMat0.xyz, rgb), dot(item.colorMat1.xyz, rgb), dot(item.colorMat2.xyz, rgb));
            if (item.srcTF != CM_TF_LINEAR)
                rgb = rgb * (item.srcTFRange.y - item.srcTFRange.x) + item.srcTFRange.x;

            if ((item.flags & VK_TEX_FLAG_HAS_TONEMAP) != 0u)
                rgb = applyTonemap(rgb, *item.tonemapData);

            if (item.dstTF != CM_TF_LINEAR) {
                rgb = (rgb - item.dstTFRange.x) / max(item.dstTFRange.y - item.dstTFRange.x, 0.0001);
                rgb = fromLinearRGB(rgb, item.dstTF, item.bt1886Black);
            }

            if ((item.flags & VK_TEX_FLAG_HAS_SDR_MOD) != 0u) {
                if (item.sdrSaturation != 1.0) {
                    float Y = dot(rgb, item.dstPrimariesY.xyz);
                    rgb     = lerp(float3(Y, Y, Y), rgb, item.sdrSaturation);
                }
                rgb *= item.sdrBrightness;
            }
            return float4(rgb * finA, finA);
        }
    }

    return pix * totalA;
}
#endif

// ============================================================================
// FRONT-TO-BACK 8x8 TILE COMPUTE COMPOSITOR (Zero-overdraw early-out!)
// ============================================================================
#ifdef SHADER_COMPUTE
[[vk::binding(0, 0)]] ConstantBuffer<SVKComputeRoot> compRoot;

[shader("compute")]
[numthreads(8, 8, 1)]
void composeCompute(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= compRoot.extentW || tid.y >= compRoot.extentH)
        return;

    uint2  px   = uint2(compRoot.originX + tid.x, compRoot.originY + tid.y);
    float2 pos  = float2(px) + float2(0.5, 0.5);

    float3 accumRGB = float3(0.0, 0.0, 0.0);
    float  accumA   = 0.0;

    // Walk front-to-back and stop as soon as the pixel becomes opaque!
    for (int idx = int(compRoot.itemCount) - 1; idx >= 0; --idx) {
        SVKUberItem item = compRoot.items[uint(idx)];

        if (pos.x < item.clipRect.x || pos.y < item.clipRect.y || pos.x >= item.clipRect.z || pos.y >= item.clipRect.w)
            continue;
        if (pos.x < item.topLeft.x || pos.y < item.topLeft.y || pos.x >= item.topLeft.x + item.fullSize.x || pos.y >= item.topLeft.y + item.fullSize.y)
            continue;

        float4 src = float4(0.0, 0.0, 0.0, 0.0);
        float2 localUV = (pos - item.topLeft) / max(item.fullSize, float2(1.0, 1.0));

        if (item.kind == VK_UBER_KIND_RECT) {
            float a = roundedRectAlpha(pos, item.topLeft, item.fullSize, item.radii, item.roundingPower);
            if (a <= 0.0)
                continue;
            src = item.color * a;
        } else if (item.kind == VK_UBER_KIND_BORDER) {
            SVKBorderGradData bg = *item.borderGrad;
            float  outerA        = roundedRectAlpha(pos, item.topLeft, item.fullSize, bg.outerRadii, item.roundingPower);
            float2 innerTL       = item.topLeft + float2(bg.borderSize, bg.borderSize);
            float2 innerSize     = max(item.fullSize - float2(bg.borderSize * 2.0, bg.borderSize * 2.0), float2(0.0, 0.0));
            float  innerA        = roundedRectAlpha(pos, innerTL, innerSize, item.radii, item.roundingPower);
            float  mask          = clamp(outerA - innerA, 0.0, 1.0) * item.alpha;
            if (mask <= 0.0)
                continue;

            float4 col = sampleGradient(localUV, bg.angle1, bg.grad1Count, bg.grad1);
            if (bg.grad2Count > 0u && bg.lerp > 0.0) {
                float4 col2 = sampleGradient(localUV, bg.angle2, bg.grad2Count, bg.grad2);
                col         = lerp(col, col2, bg.lerp);
            }
            src = float4(col.rgb * col.a, col.a) * mask;
        } else {
            float2            uv   = lerp(item.uvRect.xy, item.uvRect.zw, localUV);
            Texture2D<float4> tex  = gpu_texture<Texture2D<float4>>(NonUniformResourceIndex(item.texIndex));
            SamplerState      samp = gpu_sampler(NonUniformResourceIndex(item.samplerIndex));
            float4            pix  = tex.SampleLevel(samp, uv, 0.0);

            if ((item.flags & VK_TEX_FLAG_OPAQUE) != 0u)
                pix.a = 1.0;
            if ((item.flags & VK_TEX_FLAG_DISCARD_A) != 0u && pix.a <= item.discardOpacity)
                continue;

            float roundA = roundedRectAlpha(pos, item.topLeft, item.fullSize, item.radii, item.roundingPower);
            float totalA = item.alpha * roundA;
            if (totalA <= 0.0)
                continue;

            if ((item.flags & VK_TEX_FLAG_HAS_CM) != 0u) {
                float  srcA = pix.a;
                float  finA = srcA * totalA;
                float3 rgb  = pix.rgb / max(srcA, 0.001);
                rgb         = toLinearRGB(rgb, item.srcTF, item.bt1886Black);

                if ((item.flags & VK_TEX_FLAG_HAS_LUT3D) != 0u && item.lut3DIndex != 0u && item.lut3DSize > 1.0) {
                    Texture3D<float4> lut   = gpu_texture<Texture3D<float4>>(NonUniformResourceIndex(item.lut3DIndex));
                    SamplerState      lSamp = gpu_sampler(0u);
                    float3            x     = pow(clamp(rgb, float3(0.0), float3(1.0)), float3(1.0 / 2.2));
                    float3            coord = (x * (item.lut3DSize - 1.0) + 0.5) / item.lut3DSize;
                    rgb                     = lut.SampleLevel(lSamp, coord, 0.0).rgb;
                } else {
                    rgb = float3(dot(item.colorMat0.xyz, rgb), dot(item.colorMat1.xyz, rgb), dot(item.colorMat2.xyz, rgb));
                    if (item.srcTF != CM_TF_LINEAR)
                        rgb = rgb * (item.srcTFRange.y - item.srcTFRange.x) + item.srcTFRange.x;
                    if ((item.flags & VK_TEX_FLAG_HAS_TONEMAP) != 0u)
                        rgb = applyTonemap(rgb, *item.tonemapData);
                    if (item.dstTF != CM_TF_LINEAR) {
                        rgb = (rgb - item.dstTFRange.x) / max(item.dstTFRange.y - item.dstTFRange.x, 0.0001);
                        rgb = fromLinearRGB(rgb, item.dstTF, item.bt1886Black);
                    }
                    if ((item.flags & VK_TEX_FLAG_HAS_SDR_MOD) != 0u) {
                        if (item.sdrSaturation != 1.0) {
                            float Y = dot(rgb, item.dstPrimariesY.xyz);
                            rgb     = lerp(float3(Y, Y, Y), rgb, item.sdrSaturation);
                        }
                        rgb *= item.sdrBrightness;
                    }
                }
                src = float4(rgb * finA, finA);
            } else {
                src = pix * totalA;
            }
        }

        // Front-to-back premultiplied alpha accumulation
        float invA = 1.0 - accumA;
        accumRGB += invA * src.rgb;
        accumA   += invA * src.a;
        if (accumA >= 0.999)
            break;
    }

    RWTexture2D<float4> dst = gpu_texture<RWTexture2D<float4>>(compRoot.dstStorageIndex);
    if (accumA < 0.999) {
        float4 bg = dst[px];
        accumRGB += (1.0 - accumA) * bg.rgb;
        accumA   += (1.0 - accumA) * bg.a;
    }
    dst[px] = float4(accumRGB, accumA);
}
#endif
