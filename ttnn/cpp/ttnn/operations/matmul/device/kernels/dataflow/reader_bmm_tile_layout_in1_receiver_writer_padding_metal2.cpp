// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 fork of reader_bmm_tile_layout_in1_receiver_writer_padding.cpp, which lives beside it.
// Factories ported to Metal 2.0 bind this fork; the original serves the consumers still on the
// legacy ProgramDescriptor API. Until the last of them migrates and the original is retired, changes
// to either copy likely belong in the other too.
//
// The binding and argument names below are this fork's interface: every factory that later ports
// onto it inherits them and cannot rename them.
//
// The reduce-scatter op signaler is gated behind FUSE_OP_REDUCE_SCATTER rather than a compile-time
// arg: OpSignaler consumes *positional* runtime args through an index it advances by reference, and
// it lives outside this op's directory (ttnn/operations/ccl/kernel_common/worker_sync_utils.hpp), so
// it cannot be fed from named arguments without changing a file this port may not touch.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#ifdef FUSE_OP_REDUCE_SCATTER
#include "ttnn/operations/ccl/kernel_common/worker_sync_utils.hpp"
#endif
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args_metal2.hpp"
#include "ttnn/operations/matmul/device/kernels/dataflow/output_writer.hpp"

void kernel_main() {
    // READER
#ifdef FUSE_OP_REDUCE_SCATTER
    uint32_t rt_args_idx = 0;
#endif

    // WRITER
    // out tensor args
    uint32_t out_tensor_start_tile_id = get_arg(args::out_tensor_start_tile_id);

    // padding args (WRITER)
    const uint32_t out_num_nonzero_subblocks_h = get_arg(args::out_num_nonzero_subblocks_h);
    const uint32_t out_last_num_nonzero_subblocks_h = get_arg(args::out_last_num_nonzero_subblocks_h);
    const uint32_t out_last_subblock_h = get_arg(args::out_last_subblock_h);
    const uint32_t padded_block_tiles_h_skip = get_arg(args::padded_block_tiles_h_skip);

    const uint32_t out_num_nonzero_subblocks_w = get_arg(args::out_num_nonzero_subblocks_w);
    const uint32_t out_last_num_nonzero_subblocks_w = get_arg(args::out_last_num_nonzero_subblocks_w);
    const uint32_t out_last_subblock_w = get_arg(args::out_last_subblock_w);
    const uint32_t padded_subblock_tiles_addr_skip = get_arg(args::padded_subblock_tiles_addr_skip);
    const uint32_t padded_block_tiles_w_skip = get_arg(args::padded_block_tiles_w_skip);

#ifndef OUT_SHARDED
    const uint32_t last_num_blocks_h_dim = get_arg(args::last_num_blocks_h_dim);
    const uint32_t last_num_blocks_w_dim = get_arg(args::last_num_blocks_w_dim);
#endif

    // COMPILE TIME ARGS
    // READER
    // in1 block args
    constexpr auto in1_block_num_tiles = get_arg(args::in1_block_num_tiles);
    // in0/in1 common args
    constexpr auto num_blocks_inner_dim = get_arg(args::num_blocks_inner_dim);
    constexpr auto num_blocks_w_dim = get_arg(args::num_blocks_w_dim);
    constexpr auto num_blocks_h_dim = get_arg(args::num_blocks_h_dim);
    // batch args
    constexpr auto batch = get_arg(args::batch);

    // WRITER
    // out tensor args
    constexpr auto out_tensor_stride_w = get_arg(args::out_tensor_stride_w);
    constexpr auto out_tensor_stride_h = get_arg(args::out_tensor_stride_h);
    constexpr auto out_tensor_next_subblock_stride_w = get_arg(args::out_tensor_next_subblock_stride_w);
    constexpr auto out_tensor_next_subblock_stride_h = get_arg(args::out_tensor_next_subblock_stride_h);
    constexpr auto out_tensor_next_w_dim_block_stride = get_arg(args::out_tensor_next_w_dim_block_stride);
    constexpr auto out_tensor_next_h_dim_block_stride = get_arg(args::out_tensor_next_h_dim_block_stride);

    // out subblock args
    constexpr auto out_subblock_w = get_arg(args::out_subblock_w);
    constexpr auto out_subblock_h = get_arg(args::out_subblock_h);
    constexpr auto out_subblock_tile_count = get_arg(args::out_subblock_tile_count);

    // batch args
    constexpr auto MtNt = get_arg(args::MtNt);  // if 0
    // Don't need batch; same as batch from READER args

#ifdef FUSE_BIAS
    // in3 block args
    constexpr auto in3_block_w = get_arg(args::in3_block_w);
#endif

#ifdef FUSE_OP_REDUCE_SCATTER
    OpSignaler op_signaler = OpSignaler(rt_args_idx);
#endif
    // WRITER

    const Noc noc;
    // in1 is filled here from the sender's multicast and drained by the compute kernel; out is filled
    // by the compute kernel's packer and drained here.
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);
    constexpr auto in1_mcast = MCAST_ARGS(in1_mcast);
    auto receiver = in1_mcast.receiver(noc);
#ifdef FUSE_BIAS
    // bias is filled here from the sender's multicast and consumed by the compute kernel's bias add.
    DataflowBuffer dfb_in3(dfb::bias);
#endif

    // WRITER
    // single-tile
    constexpr uint32_t output_single_tile_size_bytes = get_tile_size(dfb::out);

    // WRITER
    const auto s = TensorAccessor(tensor::out);
    // `s` is only consumed inside the `#ifndef OUT_SHARDED` write path below; mark it used so
    // sharded builds don't warn (-Wunused-but-set-variable).
    (void)s;
#if defined(FUSE_OP_ALL_GATHER) || defined(FUSE_OP_REDUCE_SCATTER) || defined(SPARSITY)
    constexpr bool single_output_block = false;
#else
    constexpr bool single_output_block = batch * num_blocks_h_dim * num_blocks_w_dim == 1;
#endif
#ifndef OUT_SHARDED
    using Writer = OutputWriter<
        decltype(s),
        out_subblock_h,
        out_subblock_w,
        out_tensor_stride_w,
        out_tensor_stride_h,
        out_tensor_next_subblock_stride_w,
        out_tensor_next_subblock_stride_h,
        output_single_tile_size_bytes,
        single_output_block>;
#ifdef OUTPUT_NOC_ARG
    Writer writer(dfb_out, s, get_arg(args::noc_1_is_shared) != 0);
#else
    Writer writer(dfb_out, s, false);
#endif
#else
    NoOutput writer;
#endif

    for (uint32_t b = 0; b < batch; ++b) {
        uint32_t out_tensor_current_h_dim_block_tile_id = out_tensor_start_tile_id;
        for (uint32_t bh = 0; bh < num_blocks_h_dim; ++bh) {
            uint32_t out_tensor_current_w_dim_block_tile_id = out_tensor_current_h_dim_block_tile_id;
            for (uint32_t bw = 0; bw < num_blocks_w_dim; ++bw) {
#ifndef OUT_SHARDED
                const bool last_h = bh == last_num_blocks_h_dim - 1;
                const bool last_w = bw == last_num_blocks_w_dim - 1;
                const OutputBlockShape out_block = {
                    .tile_id = out_tensor_current_w_dim_block_tile_id,
                    .subblocks_h = last_h ? out_last_num_nonzero_subblocks_h : out_num_nonzero_subblocks_h,
                    .subblocks_w = last_w ? out_last_num_nonzero_subblocks_w : out_num_nonzero_subblocks_w,
                    .last_subblock_h = last_h ? out_last_subblock_h : out_subblock_h,
                    .last_subblock_w = last_w ? out_last_subblock_w : out_subblock_w,
                    .last_row_skip_bytes = last_w ? padded_subblock_tiles_addr_skip : 0,
                    .skip_tiles_w = last_w ? padded_block_tiles_w_skip : 0,
                    .skip_tiles_h = last_h ? padded_block_tiles_h_skip : 0,
                    .write = bh < last_num_blocks_h_dim && bw < last_num_blocks_w_dim,
                };
#endif
                for (uint32_t block = 0; block < num_blocks_inner_dim; ++block) {
                    // Operand 1
                    writer.reserve_back(dfb_in1, in1_block_num_tiles);

                    writer.receive(receiver);

                    dfb_in1.push_back(in1_block_num_tiles);
                }

#ifdef FUSE_BIAS
                // Only read bias on first batch, or we have multiple output blocks
                if ((b == 0 && bh == 0) || num_blocks_w_dim > 1) {
                    // Operand 2
                    writer.reserve_back(dfb_in3, in3_block_w);

                    writer.receive(receiver);

                    dfb_in3.push_back(in3_block_w);
                }
#endif

#ifndef OUT_SHARDED
                // WRITER
                // The output of the block before leaves while the inputs of this one arrive.
                writer.finish();
                writer.begin(out_block);
#ifndef OUTPUT_HAS_OWN_BUFFER
                // The partial sums of the next block would go into the same buffer.
                writer.finish();
#endif
#endif
                out_tensor_current_w_dim_block_tile_id += out_tensor_next_w_dim_block_stride;
            }
            out_tensor_current_h_dim_block_tile_id += out_tensor_next_h_dim_block_stride;
        }
        out_tensor_start_tile_id += MtNt;

#ifdef FUSE_OP_REDUCE_SCATTER
        writer.barrier();
        // Signal reduce_scatter to go
        op_signaler.synchronize_workers_and_signal_op(0);
#endif
    }

#ifdef OUT_SHARDED
    // Compute pushes out_block_num_tiles tiles for each of the num_blocks_h_dim * num_blocks_w_dim output
    // blocks per batch, so this kernel pops the same number.
    constexpr auto out_block_num_tiles = get_arg(args::out_block_num_tiles);
    const uint16_t out_num_tiles =
        static_cast<uint16_t>(batch * num_blocks_h_dim * num_blocks_w_dim * out_block_num_tiles);
    dfb_out.wait_front(out_num_tiles);
    // Pop the same number of tiles that were waited for.
    dfb_out.pop_front(out_num_tiles);
#endif
    writer.barrier();
}
