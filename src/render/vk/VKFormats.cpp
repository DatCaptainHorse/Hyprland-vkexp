#include "VKFormats.hpp"

using namespace Render::VK;

SVKFormatInfo Render::VK::drmToVkFormat(uint32_t drmFormat) {
    switch (drmFormat) {
        case DRM_FORMAT_ARGB8888: return {drmFormat, VK_FORMAT_B8G8R8A8_UNORM, 4, true, false};
        case DRM_FORMAT_XRGB8888: return {drmFormat, VK_FORMAT_B8G8R8A8_UNORM, 4, false, false};
        case DRM_FORMAT_ABGR8888: return {drmFormat, VK_FORMAT_R8G8B8A8_UNORM, 4, true, false};
        case DRM_FORMAT_XBGR8888: return {drmFormat, VK_FORMAT_R8G8B8A8_UNORM, 4, false, false};
        case DRM_FORMAT_ARGB2101010: return {drmFormat, VK_FORMAT_A2R10G10B10_UNORM_PACK32, 4, true, false};
        case DRM_FORMAT_XRGB2101010: return {drmFormat, VK_FORMAT_A2R10G10B10_UNORM_PACK32, 4, false, false};
        case DRM_FORMAT_ABGR2101010: return {drmFormat, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, true, false};
        case DRM_FORMAT_XBGR2101010: return {drmFormat, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, false, false};
        case DRM_FORMAT_ABGR16161616F: return {drmFormat, VK_FORMAT_R16G16B16A16_SFLOAT, 8, true, true};
        case DRM_FORMAT_XBGR16161616F: return {drmFormat, VK_FORMAT_R16G16B16A16_SFLOAT, 8, false, true};
        case DRM_FORMAT_ABGR16161616: return {drmFormat, VK_FORMAT_R16G16B16A16_UNORM, 8, true, false};
        case DRM_FORMAT_XBGR16161616: return {drmFormat, VK_FORMAT_R16G16B16A16_UNORM, 8, false, false};
        case DRM_FORMAT_RGB565: return {drmFormat, VK_FORMAT_R5G6B5_UNORM_PACK16, 2, false, false};
        case DRM_FORMAT_BGR565: return {drmFormat, VK_FORMAT_B5G6R5_UNORM_PACK16, 2, false, false};
        case DRM_FORMAT_R8: return {drmFormat, VK_FORMAT_R8_UNORM, 1, false, false};
        case DRM_FORMAT_GR88: return {drmFormat, VK_FORMAT_R8G8_UNORM, 2, false, false};
        default: return {DRM_FORMAT_INVALID, VK_FORMAT_UNDEFINED, 0, false, false};
    }
}

uint32_t Render::VK::vkToDrmFormat(VkFormat vkFormat) {
    switch (vkFormat) {
        case VK_FORMAT_B8G8R8A8_UNORM: return DRM_FORMAT_ARGB8888;
        case VK_FORMAT_R8G8B8A8_UNORM: return DRM_FORMAT_ABGR8888;
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return DRM_FORMAT_ARGB2101010;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return DRM_FORMAT_ABGR2101010;
        case VK_FORMAT_R16G16B16A16_SFLOAT: return DRM_FORMAT_ABGR16161616F;
        case VK_FORMAT_R16G16B16A16_UNORM: return DRM_FORMAT_ABGR16161616;
        default: return DRM_FORMAT_INVALID;
    }
}

bool Render::VK::isDrmFormatOpaque(uint32_t drmFormat) {
    switch (drmFormat) {
        case DRM_FORMAT_XRGB8888:
        case DRM_FORMAT_XBGR8888:
        case DRM_FORMAT_XRGB2101010:
        case DRM_FORMAT_XBGR2101010:
        case DRM_FORMAT_XBGR16161616F:
        case DRM_FORMAT_XBGR16161616:
        case DRM_FORMAT_RGB565:
        case DRM_FORMAT_BGR565: return true;
        default: return false;
    }
}
