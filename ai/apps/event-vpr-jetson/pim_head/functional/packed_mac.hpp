#pragma once

#include <cstdint>
#include <stdexcept>

// Project-defined packed GEMV contract. Each 32-byte transfer updates eight
// little-endian 32-bit partial sums. Signed nibbles use low-nibble-first order.
inline int signed_field(unsigned value, unsigned bits)
{
    const int midpoint = 1 << (bits - 1);
    return (int(value) ^ midpoint) - midpoint;
}

inline void packed_mac(std::uint8_t* accumulator, const std::uint8_t* left,
                       const std::uint8_t* right, unsigned bits)
{
    if (bits != 4 && bits != 8) throw std::invalid_argument("expected four or eight bits");
    const unsigned mask = (1U << bits) - 1;
    for (unsigned lane = 0; lane < 8; ++lane) {
        const unsigned offset = 4 * lane;
        std::uint32_t prior = 0;
        int increment = 0;
        for (unsigned byte = 0; byte < 4; ++byte) {
            const unsigned index = offset + byte;
            prior |= std::uint32_t(accumulator[index]) << (8 * byte);
            for (unsigned shift = 0; shift < 8; shift += bits) {
                increment += signed_field((left[index] >> shift) & mask, bits)
                           * signed_field((right[index] >> shift) & mask, bits);
            }
        }
        const std::uint32_t sum = prior + static_cast<std::uint32_t>(increment);
        for (unsigned byte = 0; byte < 4; ++byte)
            accumulator[offset + byte] = static_cast<std::uint8_t>(sum >> (8 * byte));
    }
}
