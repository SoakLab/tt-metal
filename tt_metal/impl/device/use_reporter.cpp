// SPDX-FileCopyrightText: © 2026 tt-wind contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/device/use_reporter.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <memory>
#include <string>

#include <fmt/format.h>
#include <tt-kmd-lib/tt_kmd_lib.h>
#include <tt-kmd-lib/tt_kmd_lib_windows.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-umd/tt_device/tt_device.hpp>

#include "impl/memory_tracking/memory_stats_shm.hpp"

namespace tt::tt_metal {

UseReporter::UseReporter(tt::umd::TTDevice& device, const SharedMemoryStatsProvider* memory) :
    device_(device), memory_(memory), thread_(&UseReporter::run, this) {}

UseReporter::~UseReporter() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    wake_.notify_all();
    thread_.join();
}

void UseReporter::watch(uint8_t cq_id, uint32_t dispatch_s_xy, uint32_t telemetry_addr) {
    if (cq_id < queues_.size()) {
        queues_[cq_id].addr = telemetry_addr;
        queues_[cq_id].xy = dispatch_s_xy;
    }
}

// Share of the time since the last call in which at least one worker core was at work. The dispatch_s core counts
// it (impl/dispatch/kernels/cq_telemetry_dispatch_subordinate.hpp): work that has ended is in
// utilization_work_runtime, work under way began at work_runtime_start, and current_timestamp is its clock.
uint32_t UseReporter::busy_per_mille(Queue& queue) {
    const uint32_t xy = queue.xy;
    const uint32_t addr = queue.addr;
    if (xy == dispatch_telemetry_types::INVALID_SMC_DISPATCH_CORE_COORDS || addr == 0) {
        return 0;
    }

    dispatch_telemetry_types::DispatchCoreTelemetry t{};
    const tt::umd::CoreCoord core(
        dispatch_telemetry_types::smc_dispatch_core_x(xy),
        dispatch_telemetry_types::smc_dispatch_core_y(xy),
        tt::CoreType::TENSIX,
        tt::CoordSystem::TRANSLATED);
    device_.read_data(&t, core, addr, sizeof(t));
    if (t.signature != dispatch_telemetry_types::DISPATCH_CORE_TELEMETRY_SIGNATURE ||
        t.version != dispatch_telemetry_types::DISPATCH_TELEMETRY_VERSION) {
        return 0;
    }

    uint64_t busy = t.utilization_work_runtime;
    if (t.work_runtime_start != 0 && t.current_timestamp > t.work_runtime_start) {
        busy += t.current_timestamp - t.work_runtime_start;
    }
    const uint64_t time = t.current_timestamp;
    const uint64_t busy_delta = busy > queue.last_busy ? busy - queue.last_busy : 0;
    const uint64_t time_delta = time > queue.last_time ? time - queue.last_time : 0;
    const bool first = queue.last_time == 0;
    queue.last_busy = busy;
    queue.last_time = time;
    if (first || time_delta == 0) {
        return 0;
    }
    return static_cast<uint32_t>(
        std::min(1.0, static_cast<double>(busy_delta) / static_cast<double>(time_delta)) * 1000.0);
}

void UseReporter::run() {
    try {
        if (device_.get_communication_device_type() != tt::umd::IODeviceType::PCIe) {
            return;
        }
        // The driver keeps the use per open handle and forgets it when the handle closes, so this one is its own.
        tt_device_t* opened = nullptr;
        const std::string path = fmt::format("/dev/tenstorrent/{}", device_.get_communication_device_id());
        if (tt_device_open(path.c_str(), &opened, 0) != 0) {
            return;
        }
        const std::unique_ptr<tt_device_t, int (*)(tt_device_t*)> handle(opened, &tt_device_close);

        std::unique_lock lock(mutex_);
        while (!stop_) {
            lock.unlock();
            uint32_t busy = 0;
            for (auto& queue : queues_) {
                busy = std::max(busy, busy_per_mille(queue));
            }
            uint64_t bytes = 0;
            if (memory_ != nullptr && memory_->is_initialized()) {
                const auto stats = memory_->get_device_stats();
                bytes = stats.dram_allocated + stats.trace_allocated;
            }
            if (tt_windows_report_use(handle.get(), bytes, busy) != 0) {
                return;  // a driver before 100.4.7.0
            }
            lock.lock();
            wake_.wait_for(lock, std::chrono::milliseconds(500), [this] { return stop_; });
        }
        tt_windows_report_use(handle.get(), 0, 0);
    } catch (const std::exception& e) {
        // Only a display depends on this: never take the program down with it.
        log_debug(tt::LogMetal, "The use of the device is no longer reported: {}", e.what());
    }
}

}  // namespace tt::tt_metal
