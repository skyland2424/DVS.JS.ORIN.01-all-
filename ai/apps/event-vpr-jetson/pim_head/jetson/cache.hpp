#pragma once
#include <cstddef>
#include <cstdint>

// The benchmark uses exclusive, 64-byte aligned buffers padded to whole cache
// lines on Orin. These EL0 AArch64 operations model host ownership costs only.
namespace pim_cache {
constexpr std::size_t line_bytes = 64;
inline void clean(const void* pointer, std::size_t bytes) {
    const auto start = reinterpret_cast<std::uintptr_t>(pointer);
    for (auto p = start & ~(line_bytes - 1); p < start + bytes; p += line_bytes)
        asm volatile("dc cvac, %0" :: "r"(p) : "memory");
}
inline void clean_invalidate(const void* pointer, std::size_t bytes) {
    const auto start = reinterpret_cast<std::uintptr_t>(pointer);
    for (auto p = start & ~(line_bytes - 1); p < start + bytes; p += line_bytes)
        asm volatile("dc civac, %0" :: "r"(p) : "memory");
}
inline void finish() { asm volatile("dsb sy" ::: "memory"); }
}
