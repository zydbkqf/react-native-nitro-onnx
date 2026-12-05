#pragma once

#include "nitro_onnx/core/export.hpp"

#include <cstddef>
#include <functional>

namespace nitro_onnx::core {

// Runs fn(0)..fn(n-1) on the process-wide thread pool.
//
// Contract:
//  * fn is called concurrently for different indices; it must not assume any
//    ordering between indices and must be safe to run on several threads.
//  * Only one batch runs at a time across the whole process: a caller that
//    arrives while another module's loop is running waits for it to finish
//    instead of competing for workers. Every batch still uses every worker.
//  * Nested calls from inside fn run serially on the calling thread, so a
//    parallel loop can safely call another parallel loop without deadlocking.
//  * The first exception thrown by any worker is captured and rethrown on the
//    calling thread after every worker has stopped.
//  * The pool is created on first use and its idle threads exit after five
//    seconds, so a process that never resamples never pays for threads.
//
// NITRO_ONNX_CORE_API
NITRO_ONNX_CORE_API void parallelFor(std::size_t n, const std::function<void(std::size_t)>& fn);

// Same as above for [begin, end), with each work item covering a contiguous
// run of `grain` indices. A zero grain is treated as one.
NITRO_ONNX_CORE_API void parallelFor(std::size_t begin, std::size_t end, std::size_t grain,
                                     const std::function<void(std::size_t)>& fn);

// Number of worker threads the pool will use on this host, 0 when the platform
// reports no usable concurrency. A pure query: it neither starts nor wakes the
// pool, so it is safe to call from a hot path or a static initialiser.
NITRO_ONNX_CORE_API std::size_t parallelWorkerCount();

}  // namespace nitro_onnx::core
