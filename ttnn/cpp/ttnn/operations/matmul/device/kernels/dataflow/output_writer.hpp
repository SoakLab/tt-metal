// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "hostdev/dev_msgs.h"

// Writes the output blocks of a matmul to an interleaved tensor, one subblock at a time, from the kernel that also
// receives in1. That kernel calls step() wherever it would wait, so the output of one block leaves while the inputs of
// the next one arrive.
//
// Which NoC: requests on NoC 0 travel along their row first and then down the few DRAM columns, whose links all writes
// of the grid would share. On NoC 1 they go up their own column first and reach the DRAM ports along separate rows. The
// other data movement kernel of a core that receives on NoC 0 owns NoC 1, so this takes it over only where that is
// safe:
//   - Shared: that kernel only sends semaphore increments. They use another command buffer than writes do and count in
//     another hardware counter (NIU_MST_NONPOSTED_ATOMIC_SENT, not NIU_MST_NONPOSTED_WR_REQ_SENT). It must not wait for
//     writes either: the hardware counts the ones made here too, so its write barrier would never return.
//   - once it has returned, when all of its work comes before the first output tile (SingleBlock).
// With the watcher's asserts on, NoC 1 is never shared: at the end of that kernel they compare the hardware's count of
// writes with its own, and the writes made here would trip them.
struct OutputBlockShape {
    uint32_t tile_id;      // first tile of the block in the output tensor
    uint32_t subblocks_h;  // subblocks that hold data
    uint32_t subblocks_w;
    uint32_t last_subblock_h;  // tiles of the last ones that hold data
    uint32_t last_subblock_w;
    uint32_t last_row_skip_bytes;  // padding tiles behind each row of the last subblock across
    uint32_t skip_tiles_w;         // tiles of all-padding subblocks behind each row of subblocks
    uint32_t skip_tiles_h;         // tiles of all-padding subblocks below
    bool write;                    // false: a block of padding only
};

template <
    typename Accessor,
    uint32_t SubblockH,
    uint32_t SubblockW,
    uint32_t StrideW,
    uint32_t StrideH,
    uint32_t NextSubblockW,
    uint32_t NextSubblockH,
    uint32_t TileBytes,
    bool SingleBlock>
class OutputWriter {
public:
    OutputWriter(DataflowBuffer& out, const Accessor& accessor, bool share_noc_1) :
        out_(out), accessor_(accessor), noc_(share_noc_1 ? 1 : noc_index), noc_settled_(true) {
#if defined(COMPILE_FOR_BRISC) && defined(ARCH_BLACKHOLE)
#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT) && !defined(FORCE_WATCHER_OFF)
        constexpr bool may_share = false;
#else
        constexpr bool may_share = true;
#endif
        if (noc_index == 0 && noc_mode == DM_DEDICATED_NOC) {
            if (share_noc_1 && may_share) {
                noc_local_state_init(1);
                return;
            }
            noc_settled_ = !SingleBlock;
        }
#endif
        noc_ = noc_index;
    }

    // Hands over a block. The one before must be finished.
    FORCE_INLINE void begin(const OutputBlockShape& block) {
        block_ = block;
        row_tile_id_ = subblock_tile_id_ = block.tile_id;
        sbh_ = sbw_ = 0;
        state_ = State::WRITE;
    }

    FORCE_INLINE bool busy() const { return state_ != State::IDLE; }

    // Does what can be done without waiting.
    __attribute__((noinline)) void step() {
        switch (state_) {
            case State::IDLE: return;
            case State::WRITE:
                if (!out_.pages_available_at_front(SubblockH * SubblockW) || !settle_noc()) {
                    return;
                }
                write_subblock();
                state_ = State::DEPART;
                return;
            case State::DEPART:
                // Departed is enough: the buffer has been read out, so its space may be filled again.
                if (!ncrisc_noc_nonposted_writes_sent(noc_)) {
                    return;
                }
                out_.pop_front(SubblockH * SubblockW);
                subblock_tile_id_ += NextSubblockW;
                if (++sbw_ < block_.subblocks_w) {
                    state_ = State::WRITE;
                    return;
                }
                state_ = State::SKIP_W;
                [[fallthrough]];
            case State::SKIP_W:
                if (block_.skip_tiles_w != 0) {
                    if (!out_.pages_available_at_front(block_.skip_tiles_w)) {
                        return;
                    }
                    out_.pop_front(block_.skip_tiles_w);
                }
                sbw_ = 0;
                row_tile_id_ += NextSubblockH;
                subblock_tile_id_ = row_tile_id_;
                if (++sbh_ < block_.subblocks_h) {
                    state_ = State::WRITE;
                    return;
                }
                state_ = State::SKIP_H;
                [[fallthrough]];
            case State::SKIP_H:
                if (block_.skip_tiles_h != 0) {
                    if (!out_.pages_available_at_front(block_.skip_tiles_h)) {
                        return;
                    }
                    out_.pop_front(block_.skip_tiles_h);
                }
                state_ = State::IDLE;
        }
    }

    FORCE_INLINE void finish() {
        while (busy()) {
            step();
        }
    }

    // Until every tile has landed.
    FORCE_INLINE void barrier() {
        finish();
        noc_async_write_barrier(noc_);
    }

    FORCE_INLINE void reserve_back(DataflowBuffer& buffer, uint32_t pages) {
        while (!buffer.pages_reservable_at_back(pages)) {
            step();
        }
        buffer.reserve_back(pages);
    }

    template <typename ReceiverPipe>
    FORCE_INLINE void receive(ReceiverPipe& pipe) {
        pipe.receive_while([this] { step(); });
    }

    template <typename SenderPipe>
    FORCE_INLINE void send(SenderPipe& pipe, uint32_t l1_address, uint32_t size) {
        while (!pipe.receivers_ready()) {
            step();
        }
        pipe.send(l1_address, l1_address, size);
    }

    // Until the reads issued so far on the kernel's own NoC have arrived.
    FORCE_INLINE void read_barrier() {
        while (busy() && !ncrisc_noc_reads_flushed(noc_index)) {
            step();
        }
        noc_async_read_barrier();
    }

private:
    enum class State : uint32_t { IDLE, WRITE, DEPART, SKIP_W, SKIP_H };

    FORCE_INLINE bool settle_noc() {
#if defined(COMPILE_FOR_BRISC) && defined(ARCH_BLACKHOLE)
        if (!noc_settled_) {
            volatile tt_l1_ptr uint8_t* ncrisc = GET_MAILBOX_ADDRESS_DEV(subordinate_sync.map[0]);
            invalidate_l1_cache();
            if (*ncrisc != RUN_SYNC_MSG_DONE) {
                return false;
            }
            noc_local_state_init(1);
            noc_ = 1;
            noc_settled_ = true;
        }
#endif
        return true;
    }

    FORCE_INLINE void write_subblock() {
        if (!block_.write) {
            return;
        }
        const Noc noc(noc_);
        const uint32_t h_tiles = sbh_ == block_.subblocks_h - 1 ? block_.last_subblock_h : SubblockH;
        const bool last_w = sbw_ == block_.subblocks_w - 1;
        const uint32_t w_tiles = last_w ? block_.last_subblock_w : SubblockW;
        uint32_t offset = 0;
        uint32_t row = subblock_tile_id_;
        for (uint32_t h = 0; h < h_tiles; ++h) {
            uint32_t tile_id = row;
            for (uint32_t w = 0; w < w_tiles; ++w) {
                noc.async_write(out_, accessor_, TileBytes, {.offset_bytes = offset}, {.page_id = tile_id});
                offset += TileBytes;
                tile_id += StrideW;
            }
            if (last_w) {
                offset += block_.last_row_skip_bytes;
            }
            row += StrideH;
        }
    }

    DataflowBuffer& out_;
    const Accessor& accessor_;
    uint8_t noc_;
    bool noc_settled_;
    State state_ = State::IDLE;
    OutputBlockShape block_{};
    uint32_t sbh_ = 0;
    uint32_t sbw_ = 0;
    uint32_t row_tile_id_ = 0;
    uint32_t subblock_tile_id_ = 0;
};

// Stands in where the output stays in SRAM.
struct NoOutput {
    FORCE_INLINE void barrier() { noc_async_write_barrier(); }
    FORCE_INLINE void reserve_back(DataflowBuffer& buffer, uint32_t pages) { buffer.reserve_back(pages); }
    template <typename ReceiverPipe>
    FORCE_INLINE void receive(ReceiverPipe& pipe) {
        pipe.receive();
    }
    template <typename SenderPipe>
    FORCE_INLINE void send(SenderPipe& pipe, uint32_t l1_address, uint32_t size) {
        pipe.send(l1_address, l1_address, size);
    }
    FORCE_INLINE void read_barrier() { noc_async_read_barrier(); }
};
