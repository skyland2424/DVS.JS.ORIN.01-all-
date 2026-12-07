// Functional controller extension for the frozen quantized EventGeM head.
// Bank arithmetic is shared with our link-time extension of Samsung's public simulator.
#include "packed_mac.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace {
constexpr int input_size = 2048, hidden_size = 1638;

template<int bits>
int32_t reduce_row(const uint8_t* weights, const uint8_t* packed) {
    constexpr int row_bytes = input_size * bits / 8;
    std::array<uint8_t,32> accumulator{};
    for (int offset = 0; offset < row_bytes; offset += 32)
        packed_mac(accumulator.data(), weights + offset, packed + offset, bits);
    int32_t lanes[8];
    // The saved Jetson/HBM data use little-endian 32-bit lanes.
    std::memcpy(lanes, accumulator.data(), sizeof(lanes));
    int32_t result = 0;
    for (int32_t lane : lanes) result += lane;
    return result;
}

template<int bits>
float quantize_hidden(const float* values, uint8_t* destination) {
    constexpr int limit = (1 << (bits-1)) - 1;
    float maximum = *std::max_element(values, values + hidden_size);
    float scale = maximum / limit;
    if (scale == 0) scale = 1.0f;
    for (int i = 0; i < hidden_size; ++i) {
        const int q = std::clamp(static_cast<int>(std::nearbyint(values[i] / scale)), 0, limit);
        if constexpr (bits == 8) destination[i] = static_cast<uint8_t>(q);
        else if (i % 2 == 0) destination[i/2] = static_cast<uint8_t>(q);
        else destination[i/2] |= static_cast<uint8_t>(q << 4);
    }
    return scale;
}

template<int bits>
void execute(const uint8_t* input, float input_scale, const uint8_t* first, const uint8_t* second,
             const float* row_scale, const float* bias, int32_t* output, float* scale,
             uint8_t* diagnostic_hidden) {
    constexpr int row_bytes = input_size * bits / 8;
    std::array<float,hidden_size> hidden;
    for (int row = 0; row < hidden_size; ++row) {
        const int32_t dot = reduce_row<bits>(first + row*row_bytes, input);
        hidden[row] = std::max(0.0f, float(dot)*(input_scale*row_scale[row]) + bias[row]);
    }
    // Tail zeros match the padded weight layout. Hidden and its scale stay internal
    // until the packed vector is ready for every bank running the second projection.
    std::array<uint8_t,row_bytes> next{};
    *scale = quantize_hidden<bits>(hidden.data(), next.data());
    for (int row = 0; row < input_size; ++row)
        output[row] = reduce_row<bits>(second + row*row_bytes, next.data());
    if (diagnostic_hidden) std::memcpy(diagnostic_hidden, next.data(), row_bytes);
}
}

extern "C" int chained_head(int bits, const uint8_t* input, float sx, const uint8_t* w1,
                            const uint8_t* w2, const float* sw, const float* bias,
                            int32_t* output, float* scale, uint8_t* optional_trace) {
    if (bits == 8) execute<8>(input,sx,w1,w2,sw,bias,output,scale,optional_trace);
    else if (bits == 4) execute<4>(input,sx,w1,w2,sw,bias,output,scale,optional_trace);
    else return 1;
    return 0;
}

extern "C" float check_hidden_quantization(int bits, const float* v, uint8_t* dest) {
    return bits == 8 ? quantize_hidden<8>(v,dest) : quantize_hidden<4>(v,dest);
}
