#define deepseek41 deepseek41_reference
#include "engram_rows_reference.hpp"
#undef deepseek41
#include "models/deepseek41/engram_rows.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <vector>

using namespace basalt::models::deepseek41;

using Row = std::array<uint8_t, 264>;
using Output = std::array<float, 256>;
using Decode = void (*)(int, const uint8_t*, float*);

#ifdef _MSC_VER
#define BASALT_TEST_NOINLINE __declspec(noinline)
#else
#define BASALT_TEST_NOINLINE __attribute__((noinline))
#endif

BASALT_TEST_NOINLINE static void decode_base(int n, const uint8_t* row, float* out) {
    basalt::models::deepseek41_reference::engram_row_f32(
        basalt::models::deepseek41_reference::kEngramExternalFp8, n, row, out);
}

BASALT_TEST_NOINLINE static void decode_candidate(int n, const uint8_t* row, float* out) {
    engram_row_f32(kEngramExternalFp8, n, row, out);
}

static const char* invalid_case(Decode decode, int width, const Row& row, Output& result) {
    result.fill(-1000.0f);
    try {
        decode(width, row.data(), result.data());
    } catch (const std::invalid_argument& e) {
        if (std::string_view(e.what()) == "external Engram rows have 256 values") return "width";
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()) == "nonfinite Engram E8M0 scale") return "scale";
        if (std::string_view(e.what()) == "nonfinite Engram E4M3 weight") return "weight";
    }
    return "wrong_exception";
}

static Row random_row(std::mt19937& rng, int scale_first, int scale_count) {
    Row row;
    for (int i = 0; i < 256; ++i) {
        auto code = static_cast<uint8_t>(rng());
        row[i] = code - ((code & 127) == 127);
    }
    for (int b = 0; b < 8; ++b) row[256 + b] = static_cast<uint8_t>(scale_first + rng() % scale_count);
    return row;
}

static int parity() {
    Row row{};
    Output older{}, newer{};
    for (int code = 0; code < 256; ++code)
        row[code] = static_cast<uint8_t>(code - ((code & 127) == 127));
    size_t finite = 0, subnormal = 0, overflow = 0, negative_zero = 0;
    for (int scale = 0; scale < 255; ++scale) {
        for (int b = 0; b < 8; ++b) row[256 + b] = static_cast<uint8_t>(scale);
        decode_base(256, row.data(), older.data());
        decode_candidate(256, row.data(), newer.data());
        for (int code = 0; code < 256; ++code) {
            if ((code & 127) == 127) continue;
            const uint32_t expected = std::bit_cast<uint32_t>(older[code]);
            const uint32_t actual = std::bit_cast<uint32_t>(newer[code]);
            if (expected != actual) {
                std::fprintf(stderr, "code=%d scale=%d: %08x != %08x\n", code, scale, actual, expected);
                return 1;
            }
            const uint32_t magnitude = expected & 0x7fffffff;
            subnormal += magnitude && magnitude < 0x00800000;
            overflow += magnitude == 0x7f800000;
            negative_zero += expected == 0x80000000;
            ++finite;
        }
    }
    if (finite != 64770 || !subnormal || !overflow || !negative_zero) return 1;

    std::mt19937 rng(224);
    for (int i = 0; i < 512; ++i) {
        row = random_row(rng, 0, 255);
        decode_base(256, row.data(), older.data());
        decode_candidate(256, row.data(), newer.data());
        if (std::memcmp(older.data(), newer.data(), sizeof(older))) return 1;
    }

    row.fill(17);
    row[33] = 127;
    row[257] = 255;
    const auto matches_error = [&](int width, const char* why) {
        return std::string_view(invalid_case(decode_base, width, row, older)) == why &&
               std::string_view(invalid_case(decode_candidate, width, row, newer)) == why &&
               !std::memcmp(older.data(), newer.data(), sizeof(older));
    };
    if (!matches_error(255, "width") || !matches_error(256, "scale")) return 1;
    row[257] = 126;
    row[258] = 255;
    if (!matches_error(256, "weight")) return 1;
    row[33] = 255;
    if (!matches_error(256, "weight")) return 1;

    std::printf("PASS %zu valid code/scale pairs, %zu subnormal, %zu overflow and %zu negative zero results\n",
                finite, subnormal, overflow, negative_zero);
    std::puts("PASS 512 mixed rows, rejection order and partially written output in four invalid cases");
    return 0;
}

static int measure() {
    constexpr int rows = 16384, passes = 4, pairs = 7;
    std::mt19937 rng(7196);
    std::vector<Row> in(rows);
    std::vector<Output> out(rows);
    for (auto& row : in) row = random_row(rng, 110, 32);
    const auto warm = [&](Decode decode) {
        for (int i = 0; i < rows; ++i) decode(256, in[i].data(), out[i].data());
    };
    warm(decode_base);
    warm(decode_candidate);
    const auto sample = [&](Decode decode) {
        const auto start = std::chrono::steady_clock::now();
        for (int p = 0; p < passes; ++p)
            for (int i = 0; i < rows; ++i) decode(256, in[i].data(), out[i].data());
        const auto elapsed = std::chrono::steady_clock::now() - start;
        return std::chrono::duration<double, std::nano>(elapsed).count() / (rows * passes);
    };
    std::puts("pair,order,baseline_ns_per_row,candidate_ns_per_row");
    for (int i = 0; i < pairs; ++i) {
        const Decode a = (i % 2) ? decode_candidate : decode_base;
        const Decode b = (i % 2) ? decode_base : decode_candidate;
        const double first = sample(a);
        const double second = sample(b);
        std::printf("%d,%s,%.3f,%.3f\n", i + 1, i % 2 ? "BA" : "AB",
                    i % 2 ? second : first, i % 2 ? first : second);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--bench") return measure();
    return parity();
}
