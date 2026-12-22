#pragma once

#include "../SyncFDManager.hpp"

namespace Render::VK {
    class CVKSyncFDManager : public Render::ISyncFDManager {
      public:
        explicit CVKSyncFDManager(int rawFd);
        ~CVKSyncFDManager() override = default;
    };
}
