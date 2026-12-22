#pragma once

#include <cstdint>
#include <drm_fourcc.h>
#include <vulkan/vulkan.h>

namespace Render::VK {
    struct SVKFormatInfo {
        uint32_t drmFormat     = DRM_FORMAT_INVALID;
        VkFormat vkFormat      = VK_FORMAT_UNDEFINED;
        uint32_t bytesPerPixel = 4;
        bool     hasAlpha      = true;
        bool     is16BitFloat  = false;
    };

    SVKFormatInfo drmToVkFormat(uint32_t drmFormat);
    uint32_t      vkToDrmFormat(VkFormat vkFormat);
    bool          isDrmFormatOpaque(uint32_t drmFormat);
}
