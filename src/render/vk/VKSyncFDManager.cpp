#include "VKSyncFDManager.hpp"

using namespace Render::VK;

CVKSyncFDManager::CVKSyncFDManager(int rawFd) {
    if (rawFd >= 0) {
        m_fd    = Hyprutils::OS::CFileDescriptor{rawFd};
        m_valid = m_fd.isValid();
    }
}
