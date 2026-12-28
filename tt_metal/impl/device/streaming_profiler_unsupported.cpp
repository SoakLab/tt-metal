// SPDX-FileCopyrightText: © 2026 SoakLab
//
// SPDX-License-Identifier: Apache-2.0

// Windows only, in place of impl/streaming_profiler/, which is not built there. The device manager and the fabric call
// these functions only when TT_METAL_STREAMING_PROFILER is set.

#include <tt_stl/assert.hpp>

#include "impl/streaming_profiler/sync/link_sync.hpp"
#include "impl/streaming_profiler/sync/tile_sync.hpp"

namespace tt::tt_metal::streaming_profiler {

namespace {
[[noreturn]] void unsupported() {
    TT_THROW("The streaming profiler is not supported on Windows. Unset TT_METAL_STREAMING_PROFILER.");
}
}  // namespace

void measure_tile_clock_offsets(std::span<Device* const>, ContextId) { unsupported(); }

namespace link_sync {
uint32_t router_l1_limit(const tt_fabric::FabricContext&, uint32_t) { unsupported(); }
void add_router_compile_args(
    const tt_fabric::FabricContext&,
    bool,
    const tt_fabric::FabricNodeId&,
    const CoreCoord&,
    std::unordered_map<std::string, uint32_t>&) {
    unsupported();
}
void clear_port_state(std::span<Device* const>, ContextId) { unsupported(); }
}  // namespace link_sync

}  // namespace tt::tt_metal::streaming_profiler
