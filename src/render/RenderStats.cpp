#include "RenderStats.hpp"
#include "../debug/log/Logger.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <numeric>
#include <unistd.h>

using namespace Render;

CRenderStats& Render::renderStats() {
    static CRenderStats instance;
    return instance;
}

static double elapsedUs(CRenderStats::Clock::time_point a, CRenderStats::Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

static uint64_t readUint64File(const std::string& path) {
    if (path.empty())
        return 0;

    std::ifstream f(path);
    uint64_t      val = 0;
    if (f >> val)
        return val;
    return 0;
}

CRenderStats::CRenderStats() {
    const char* envPath = std::getenv("HYPRLAND_RENDER_STATS");
    if (!envPath || !*envPath)
        return;

    m_csvPath     = envPath;
    m_summaryPath = m_csvPath + ".summary.txt";

    m_csv.open(m_csvPath, std::ios::out | std::ios::trunc);
    if (!m_csv.is_open()) {
        LOG(Log::ERR, "[RenderStats] Failed to open CSV path: {}", m_csvPath);
        return;
    }

    m_enabled           = true;
    m_startTime         = Clock::now();
    m_lastMemSampleTime = m_startTime - std::chrono::seconds(10);
    m_lastSummaryTime   = m_startTime;

    detectSysfsPaths();

    m_csv << "frame,ts_us,dt_us,cpu_pass_us,cpu_record_us,cpu_submit_us,cpu_total_us,gpu_us,e2e_us,draws,fb_binds,shader_binds,damage_px,rss_kb,vram_bytes,gtt_bytes\n";
    m_csv.flush();

    LOG(Log::DEBUG, "[RenderStats] Enabled -> {} (VRAM sysfs: {})", m_csvPath, m_vramPath.empty() ? "none" : m_vramPath);
}

CRenderStats::~CRenderStats() {
    if (!m_enabled)
        return;

    flush(true);
    writeSummary();
    if (m_csv.is_open())
        m_csv.close();
}

bool CRenderStats::enabled() const {
    return m_enabled;
}

void CRenderStats::setBackend(const std::string& name) {
    m_backend = name;
}

void CRenderStats::recordInitTimeUs(double us) {
    m_initTimeUs = us;
}

void CRenderStats::detectSysfsPaths() {
    std::error_code ec;
    const auto      drmDir = std::filesystem::path("/sys/class/drm");
    if (!std::filesystem::exists(drmDir, ec))
        return;

    for (const auto& entry : std::filesystem::directory_iterator(drmDir, ec)) {
        const auto name = entry.path().filename().string();
        if (!name.starts_with("card") || name.find('-') != std::string::npos)
            continue;

        const auto devDir   = entry.path() / "device";
        const auto vramFile = devDir / "mem_info_vram_used";
        if (!std::filesystem::exists(vramFile, ec))
            continue;

        // Prefer AMD GPU (0x1002) if multiple GPUs expose mem_info_vram_used
        std::ifstream vf(devDir / "vendor");
        std::string   vendor;
        vf >> vendor;

        const bool isAmd = vendor == "0x1002";
        if (m_vramPath.empty() || isAmd) {
            m_vramPath         = vramFile.string();
            const auto gttFile = devDir / "mem_info_gtt_used";
            if (std::filesystem::exists(gttFile, ec))
                m_gttPath = gttFile.string();
            if (isAmd)
                break;
        }
    }
}

void CRenderStats::sampleMemory(uint64_t& rssKb, uint64_t& vramBytes, uint64_t& gttBytes) {
    const auto now = Clock::now();
    if (elapsedUs(m_lastMemSampleTime, now) >= 250000.0) {
        m_lastMemSampleTime = now;

        std::ifstream statm("/proc/self/statm");
        uint64_t      sizePages = 0;
        uint64_t      rssPages  = 0;
        if (statm >> sizePages >> rssPages) {
            static const long pageSize = sysconf(_SC_PAGESIZE);
            m_cachedRssKb              = (rssPages * static_cast<uint64_t>(pageSize > 0 ? pageSize : 4096)) / 1024ULL;
        }

        m_cachedVramBytes = readUint64File(m_vramPath);
        m_cachedGttBytes  = readUint64File(m_gttPath);
    }

    rssKb     = m_cachedRssKb;
    vramBytes = m_cachedVramBytes;
    gttBytes  = m_cachedGttBytes;
}

uint64_t CRenderStats::beginFrame() {
    if (!m_enabled)
        return 0;

    const auto now   = Clock::now();
    m_inFrame        = true;
    m_frameStart     = now;
    m_passBuiltTime  = now;
    m_recordDoneTime = now;

    m_current             = {};
    m_current.frameIndex  = m_nextFrameIndex++;
    m_current.timestampUs = static_cast<int64_t>(elapsedUs(m_startTime, now));
    m_current.frameDtUs   = m_hasLastFrame ? elapsedUs(m_lastFrameTime, now) : 0.0;
    m_lastFrameTime       = now;
    m_hasLastFrame        = true;

    sampleMemory(m_current.rssKb, m_current.vramBytes, m_current.gttBytes);

    return m_current.frameIndex;
}

void CRenderStats::abortFrame() {
    m_inFrame = false;
}

uint64_t CRenderStats::currentFrameIndex() const {
    return m_inFrame ? m_current.frameIndex : 0;
}

void CRenderStats::markPassBuilt() {
    if (!m_enabled || !m_inFrame)
        return;

    m_passBuiltTime          = Clock::now();
    m_current.cpuPassBuildUs = elapsedUs(m_frameStart, m_passBuiltTime);
}

void CRenderStats::markRecordDone() {
    if (!m_enabled || !m_inFrame)
        return;

    m_recordDoneTime      = Clock::now();
    m_current.cpuRecordUs = elapsedUs(m_passBuiltTime, m_recordDoneTime);
}

void CRenderStats::markDamagePx(uint64_t px) {
    if (!m_enabled || !m_inFrame)
        return;

    m_current.damagePx = px;
}

void CRenderStats::countDrawCall() {
    if (m_enabled && m_inFrame)
        m_current.drawCalls++;
}

void CRenderStats::countFBBind() {
    if (m_enabled && m_inFrame)
        m_current.fbBinds++;
}

void CRenderStats::countShaderBind() {
    if (m_enabled && m_inFrame)
        m_current.shaderBinds++;
}

void CRenderStats::endFrame() {
    if (!m_enabled || !m_inFrame)
        return;

    const auto now        = Clock::now();
    m_current.cpuSubmitUs = elapsedUs(m_recordDoneTime, now);
    m_current.cpuTotalUs  = elapsedUs(m_frameStart, now);
    m_inFrame             = false;

    m_pending.push_back(m_current);
    flush(false);

    if (elapsedUs(m_lastSummaryTime, now) >= 10000000.0) {
        m_lastSummaryTime = now;
        writeSummary();
    }
}

void CRenderStats::recordGpuTimeUs(uint64_t frameIndex, double gpuUs) {
    if (!m_enabled || frameIndex == 0)
        return;

    for (auto& s : m_pending) {
        if (s.frameIndex == frameIndex) {
            s.gpuUs   = gpuUs;
            s.gpuDone = true;
            break;
        }
    }
}

void CRenderStats::recordE2ELatencyUs(uint64_t frameIndex, double e2eUs) {
    if (!m_enabled || frameIndex == 0)
        return;

    for (auto& s : m_pending) {
        if (s.frameIndex == frameIndex) {
            s.e2eLatencyUs = e2eUs;
            s.e2eDone      = true;
            break;
        }
    }
}

void CRenderStats::writeRow(const SFrameStat& s) {
    if (!m_csv.is_open())
        return;

    m_csv << std::format("{},{},{:.1f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{},{},{},{},{},{},{}\n", s.frameIndex, s.timestampUs, s.frameDtUs, s.cpuPassBuildUs,
                         s.cpuRecordUs, s.cpuSubmitUs, s.cpuTotalUs, s.gpuUs, s.e2eLatencyUs, s.drawCalls, s.fbBinds, s.shaderBinds, s.damagePx, s.rssKb, s.vramBytes, s.gttBytes);
}

void CRenderStats::flush(bool forceAll) {
    if (!m_enabled)
        return;

    while (!m_pending.empty()) {
        const auto& front = m_pending.front();
        const bool  ready = forceAll || (front.gpuDone && front.e2eDone) || m_pending.size() > 16;
        if (!ready)
            break;

        writeRow(front);
        m_completed.push_back(front);
        m_pending.pop_front();
    }

    if (m_csv.is_open())
        m_csv.flush();
}

static std::string formatPercentiles(std::vector<double> vals, const char* unit) {
    if (vals.empty())
        return "n/a";

    std::ranges::sort(vals);
    auto pct = [&](double p) {
        const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(std::floor(p * static_cast<double>(vals.size() - 1))));
        return vals[idx];
    };
    const double avg = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
    return std::format("avg={:.1f}{} p50={:.1f}{} p95={:.1f}{} p99={:.1f}{} max={:.1f}{} (n={})", avg, unit, pct(0.50), unit, pct(0.95), unit, pct(0.99), unit, vals.back(), unit,
                       vals.size());
}

void CRenderStats::writeSummary() {
    if (!m_enabled || m_completed.empty())
        return;

    auto summarizeBucket = [](const std::string& label, const std::vector<SFrameStat>& frames) {
        std::string out = std::format("=== {} (frames={}) ===\n", label, frames.size());
        if (frames.empty())
            return out;

        std::vector<double> cpuPass, cpuRec, cpuSub, cpuTot, gpu, e2e, draws, fbs, shaders, rssMb, vramMb;
        cpuPass.reserve(frames.size());
        cpuRec.reserve(frames.size());
        cpuSub.reserve(frames.size());
        cpuTot.reserve(frames.size());
        draws.reserve(frames.size());
        fbs.reserve(frames.size());
        shaders.reserve(frames.size());
        rssMb.reserve(frames.size());
        vramMb.reserve(frames.size());

        for (const auto& f : frames) {
            cpuPass.push_back(f.cpuPassBuildUs);
            cpuRec.push_back(f.cpuRecordUs);
            cpuSub.push_back(f.cpuSubmitUs);
            cpuTot.push_back(f.cpuTotalUs);
            if (f.gpuUs >= 0.0)
                gpu.push_back(f.gpuUs);
            if (f.e2eLatencyUs >= 0.0)
                e2e.push_back(f.e2eLatencyUs);
            draws.push_back(static_cast<double>(f.drawCalls));
            fbs.push_back(static_cast<double>(f.fbBinds));
            shaders.push_back(static_cast<double>(f.shaderBinds));
            rssMb.push_back(static_cast<double>(f.rssKb) / 1024.0);
            if (f.vramBytes > 0)
                vramMb.push_back(static_cast<double>(f.vramBytes) / (1024.0 * 1024.0));
        }

        out += "  CPU pass build: " + formatPercentiles(std::move(cpuPass), "us") + "\n";
        out += "  CPU record:     " + formatPercentiles(std::move(cpuRec), "us") + "\n";
        out += "  CPU submit:     " + formatPercentiles(std::move(cpuSub), "us") + "\n";
        out += "  CPU total:      " + formatPercentiles(std::move(cpuTot), "us") + "\n";
        out += "  GPU elapsed:    " + formatPercentiles(std::move(gpu), "us") + "\n";
        out += "  E2E latency:    " + formatPercentiles(std::move(e2e), "us") + "\n";
        out += "  Draw calls:     " + formatPercentiles(std::move(draws), "") + "\n";
        out += "  FB binds:       " + formatPercentiles(std::move(fbs), "") + "\n";
        out += "  Shader binds:   " + formatPercentiles(std::move(shaders), "") + "\n";
        out += "  Process RSS:    " + formatPercentiles(std::move(rssMb), "MB") + "\n";
        out += "  GPU VRAM used:  " + formatPercentiles(std::move(vramMb), "MB") + "\n";
        return out;
    };

    std::vector<SFrameStat> active, idle;
    for (const auto& f : m_completed) {
        if (f.damagePx > 0 && f.frameDtUs > 0.0 && f.frameDtUs < 50000.0)
            active.push_back(f);
        else
            idle.push_back(f);
    }

    std::string report = std::format("Hyprland Render Stats Summary [Backend: {}]\nInit time: {:.2f} ms\n\n", m_backend, m_initTimeUs / 1000.0);
    report += summarizeBucket("ALL FRAMES", m_completed) + "\n";
    report += summarizeBucket("ACTIVE (<50ms dt, damaged)", active) + "\n";
    report += summarizeBucket("IDLE (>=50ms dt or undamaged)", idle) + "\n";

    std::ofstream sf(m_summaryPath, std::ios::out | std::ios::trunc);
    if (sf.is_open())
        sf << report;
}

CRenderStats::Clock::time_point CRenderStats::currentFrameStart() const {
    return m_frameStart;
}
