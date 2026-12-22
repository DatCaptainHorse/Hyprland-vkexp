#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <fstream>
#include <string>
#include <vector>

namespace Render {
    struct SFrameStat {
        uint64_t frameIndex     = 0;
        int64_t  timestampUs    = 0;
        double   frameDtUs      = 0.0;
        double   cpuPassBuildUs = 0.0;
        double   cpuRecordUs    = 0.0;
        double   cpuSubmitUs    = 0.0;
        double   cpuTotalUs     = 0.0;
        double   gpuUs          = -1.0;
        double   e2eLatencyUs   = -1.0;
        uint32_t drawCalls      = 0;
        uint32_t fbBinds        = 0;
        uint32_t shaderBinds    = 0;
        uint64_t damagePx       = 0;
        uint64_t rssKb          = 0;
        uint64_t vramBytes      = 0;
        uint64_t gttBytes       = 0;
        bool     gpuDone        = false;
        bool     e2eDone        = false;
    };

    class CRenderStats {
      public:
        CRenderStats();
        ~CRenderStats();

        bool     enabled() const;

        void     setBackend(const std::string& name);
        void     recordInitTimeUs(double us);

        // Frame lifecycle hooks (called on main compositor thread)
        uint64_t beginFrame();
        void     abortFrame();
        void     markPassBuilt();
        void     markRecordDone();
        void     markDamagePx(uint64_t px);
        void     endFrame();

        uint64_t currentFrameIndex() const;

        // Per-draw counters (called during active frame)
        void     countDrawCall();
        void     countFBBind();
        void     countShaderBind();

        // Async completion hooks (may arrive 1-4 frames later)
        void     recordGpuTimeUs(uint64_t frameIndex, double gpuUs);
        void     recordE2ELatencyUs(uint64_t frameIndex, double e2eUs);

        // Flush completed rows and write periodic summary
        void     flush(bool forceAll = false);
        void     writeSummary();

        using Clock = std::chrono::steady_clock;
        Clock::time_point currentFrameStart() const;

      private:
        void              detectSysfsPaths();
        void              sampleMemory(uint64_t& rssKb, uint64_t& vramBytes, uint64_t& gttBytes);
        void              writeRow(const SFrameStat& s);

        bool              m_enabled = false;
        std::string       m_backend = "UNKNOWN";
        std::string       m_csvPath;
        std::string       m_summaryPath;
        std::ofstream     m_csv;

        std::string       m_vramPath;
        std::string       m_gttPath;

        Clock::time_point m_startTime;
        Clock::time_point m_lastFrameTime;
        Clock::time_point m_lastMemSampleTime;
        Clock::time_point m_lastSummaryTime;
        bool              m_hasLastFrame = false;

        // Cached memory values (refreshed every ~250ms)
        uint64_t          m_cachedRssKb     = 0;
        uint64_t          m_cachedVramBytes = 0;
        uint64_t          m_cachedGttBytes  = 0;

        double            m_initTimeUs = 0.0;

        // Current in-progress frame
        bool              m_inFrame = false;
        uint64_t          m_nextFrameIndex = 1;
        Clock::time_point m_frameStart;
        Clock::time_point m_passBuiltTime;
        Clock::time_point m_recordDoneTime;
        SFrameStat        m_current;

        // Ring of recent frames waiting for async GPU/E2E completion
        std::deque<SFrameStat> m_pending;

        // Rolling history for summary statistics
        std::vector<SFrameStat> m_completed;
    };

    CRenderStats& renderStats();
}
