#pragma once

#include <cstdint>

// Counts heap allocations per thread. The counting operator new/delete
// replacements live in zero_alloc_counter.cpp (replaceable functions must
// not be inline) and affect the whole test binary, so only allocation
// deltas between two points in a test are asserted.
extern thread_local std::uint64_t t_alloc_count;
