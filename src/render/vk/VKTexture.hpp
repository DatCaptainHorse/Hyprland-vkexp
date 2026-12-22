#pragma once

#include "../Texture.hpp"
#include "VKDevice.hpp"
#include "../../helpers/cm/ColorRepresentation.hpp"

#include <array>
#include <vulkan/vulkan.h>

namespace Render::VK {
    class CVKTexture : public Render::ITexture {
      public:
        CVKTexture(CVKDevice* dev, bool opaque = false);
        CVKTexture(CVKDevice* dev, uint32_t drmFormat, uint8_t* pixels, uint32_t stride, const Vector2D& size, bool keepDataCopy = false, bool opaque = false);
        CVKTexture(CVKDevice* dev, const Aquamarine::SDMABUFAttrs& attrs, bool opaque = false, const NColorManagement::SColorRepresentation& representation = {},
                   bool forRenderTarget = false);
        CVKTexture(CVKDevice* dev, std::span<const float> lut3D, size_t N);
        ~CVKTexture() override;

        void         allocate(const Vector2D& size, uint32_t drmFormat = 0) override;
        void         update(uint32_t drmFormat, uint8_t* pixels, uint32_t stride, const CRegion& damage) override;
        bool         ok() override;
        bool         isDMA() override;

        VkImage      vkImage() const;
        VkImageView  attachmentView();
        VkFormat     vkFormat() const;
        uint32_t     descriptorIndex() const;
        uint32_t     storageDescriptorIndex() const;
        size_t       lutSize() const;
        bool         layoutInitialized() const;
        void         markLayoutInitialized();

      private:
        void         destroyResources();
        bool         createInternal2D(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage);
        void         registerSampledDescriptor();
        void         uploadPixels(uint8_t* pixels, uint32_t stride, uint32_t dstX, uint32_t dstY, uint32_t copyW, uint32_t copyH, uint32_t bpp);

        CVKDevice*                     m_dev             = nullptr;
        VkImage                        m_image           = VK_NULL_HANDLE;
        std::array<VkDeviceMemory, 4>  m_memories        = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
        uint32_t                       m_memoryCount     = 0;
        VkImageView                    m_attachmentView  = VK_NULL_HANDLE;
        VkFormat                       m_vkFormat        = VK_FORMAT_UNDEFINED;
        uint32_t                       m_descriptorIndex        = 0;
        uint32_t                       m_storageDescriptorIndex = 0;
        bool                           m_supportsStorage        = false;
        bool                           m_isDMA                  = false;
        bool                           m_is3DLut                = false;
        bool                           m_layoutInitialized = false;
        size_t                         m_lutSize           = 0;
    };
}
