// SPDX-FileCopyrightText: © 2026 tt-wind contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

#include "hostdevcommon/dispatch_telemetry_types.hpp"

namespace tt::umd {
class TTDevice;
}

namespace tt::tt_metal {

class SharedMemoryStatsProvider;

// Windows only. Tells the tt-wind driver twice a second how busy the cores of a device are and how much of its
// DRAM is allocated, which neither the driver nor the card's firmware can know. Task Manager and the driver's own
// tools show it. It only reads from the card, and it ends by itself when the driver is too old to take the numbers.
class UseReporter {
public:
    // Both must outlive this object. memory may be nullptr: then the DRAM reads as unused.
    UseReporter(tt::umd::TTDevice& device, const SharedMemoryStatsProvider* memory);
    ~UseReporter();

    UseReporter(const UseReporter&) = delete;
    UseReporter& operator=(const UseReporter&) = delete;

    // Where the dispatch_s core of a command queue (translated coordinates, packed as in SMCDispatchCoreCoords)
    // keeps its DispatchCoreTelemetry.
    void watch(uint8_t cq_id, uint32_t dispatch_s_xy, uint32_t telemetry_addr);

private:
    struct Queue {
        std::atomic<uint32_t> xy = dispatch_telemetry_types::INVALID_SMC_DISPATCH_CORE_COORDS;
        std::atomic<uint32_t> addr = 0;
        uint64_t last_busy = 0;
        uint64_t last_time = 0;
    };

    void run();
    uint32_t busy_per_mille(Queue& queue);

    tt::umd::TTDevice& device_;
    const SharedMemoryStatsProvider* memory_;
    std::array<Queue, dispatch_telemetry_types::RESERVED_CQ_SPACE> queues_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stop_ = false;
    std::thread thread_;  // last: starts when everything else is there
};

}  // namespace tt::tt_metal
