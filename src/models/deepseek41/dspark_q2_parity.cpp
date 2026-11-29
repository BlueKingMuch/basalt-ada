// Local Q2_K DSpark experts through the existing grouped CUDA kernels.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/kernels/test_util.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

int main(int argc, char **argv) {
  cudaStream_t st;
  check(cudaStreamCreate(&st), "stream");
  constexpr int n = 5120, ff = 2304, experts = 2, T = 5, K = 3;
  const auto layout =
      basalt::kernels::native_expert_layout(10, 10, n, ff, 10.f);
  const auto *traits = ggml_get_type_traits(GGML_TYPE_Q2_K);
  std::mt19937 rng(73);
  std::normal_distribution<float> random(0.f, .05f);
  std::vector<uint8_t> blob(layout.bytes * experts);
  std::vector<float> matrix(n * ff);
  for (int e = 0; e < experts; ++e) {
    for (size_t off : {size_t(0), layout.up_off, layout.down_off}) {
      for (float &value : matrix)
        value = random(rng);
      traits->from_float_ref(
          matrix.data(), blob.data() + e * layout.bytes + off, matrix.size());
    }
  }
  if (argc > 1) {
    basalt::GgufFile file(argv[1]);
    const char *names[] = {"blk.0.ffn_gate_exps.weight",
                           "blk.0.ffn_up_exps.weight",
                           "blk.0.ffn_down_exps.weight"};
    const size_t offsets[] = {0, layout.up_off, layout.down_off};
    for (int role = 0; role < 3; ++role) {
      const auto *tensor = file.find(names[role]);
      if (!tensor || tensor->type != 10)
        return 2;
      const auto *raw = static_cast<const uint8_t *>(file.tensor_data(*tensor));
      const size_t one =
          role == 2 ? layout.bytes - layout.down_off : layout.up_off;
      for (int e = 0; e < experts; ++e)
        std::memcpy(blob.data() + e * layout.bytes + offsets[role],
                    raw + (e ? 17 : 0) * one, one);
    }
  }
  Dev<uint8_t> weights(blob);
  Dev<uint8_t> plan(dspark_expert_plan_bytes(T * K));
  Dev<uint8_t> scratch(basalt::kernels::native_expert_scratch_bytes(T * K, ff));
  std::vector<float> x(T * n);
  for (float &value : x)
    value = random(rng) * 10;
  std::copy(x.begin(), x.begin() + n, x.begin() + 3 * n);
  Dev<float> dx(x);
  Dev<float> out(T * K * n);
  Dev<uint8_t> qx(basalt::kernels::native_q8_1_bytes(n, T));
  basalt::kernels::native_quantize_q8_1(dx.p, qx.p, n, T, st);
  std::vector<int32_t> ids(T * K);
  for (int t = 0; t < T; ++t)
    for (int k = 0; k < K; ++k)
      ids[t * K + k] = k % experts;
  Dev<int32_t> did(ids), live(std::vector<int32_t>{2});
  dspark_native_experts(layout, weights.p, qx.p, did.p, T, K, nullptr, plan.p,
                        scratch.p, out.p, st);
  check(cudaDeviceSynchronize(), "Q2_K expert forward");
  const auto full = out.down();
  // Reference uses the exact quantized input and exact Q2_K weights, then the
  // shared q8_1 hidden conversion.
  const auto quantized = qx.down();
  std::vector<float> activation(n), hidden(K * ff), gate(n * ff), up(n * ff),
      down(n * ff);
  for (int b = 0; b < n / 32; ++b) {
    uint16_t bits;
    std::memcpy(&bits, quantized.data() + b * 36, 2);
    float scale = ggml_fp16_to_fp32(bits);
    for (int j = 0; j < 32; ++j)
      activation[b * 32 + j] = scale * int8_t(quantized[b * 36 + 4 + j]);
  }
  std::vector<std::vector<float>> downs;
  for (int k = 0; k < K; ++k) {
    const auto *p = blob.data() + ids[k] * layout.bytes;
    traits->to_float(p, gate.data(), gate.size());
    traits->to_float(p + layout.up_off, up.data(), up.size());
    traits->to_float(p + layout.down_off, down.data(), down.size());
    downs.push_back(down);
    for (int r = 0; r < ff; ++r) {
      double g = 0, u = 0;
      for (int c = 0; c < n; ++c) {
        g += double(gate[r * n + c]) * activation[c];
        u += double(up[r * n + c]) * activation[c];
      }
      g = std::min(g, 10.0);
      u = std::clamp(u, -10.0, 10.0);
      hidden[k * ff + r] = float(g / (1 + std::exp(-g)) * u);
    }
  }
  Dev<float> dh(hidden);
  Dev<uint8_t> qh(basalt::kernels::native_q8_1_bytes(K * ff, 1));
  basalt::kernels::native_quantize_q8_1(dh.p, qh.p, K * ff, 1, st);
  check(cudaDeviceSynchronize(), "hidden quantization");
  auto hq = qh.down();
  std::vector<float> h(K * ff), ref(K * n),
      got(full.begin(), full.begin() + K * n);
  for (int b = 0; b < K * ff / 32; ++b) {
    uint16_t bits;
    std::memcpy(&bits, hq.data() + b * 36, 2);
    float scale = ggml_fp16_to_fp32(bits);
    for (int j = 0; j < 32; ++j)
      h[b * 32 + j] = scale * int8_t(hq[b * 36 + 4 + j]);
  }
  for (int k = 0; k < K; ++k)
    for (int r = 0; r < n; ++r) {
      double sum = 0;
      for (int c = 0; c < ff; ++c)
        sum += double(downs[k][r * ff + c]) * h[k * ff + c];
      ref[k * n + r] = float(sum);
    }
  const auto error = dstest::compare(got, ref);
  bool same = true;
  for (int width : {1, 2, 5}) {
    check(cudaMemset(out.p, 0xff, T * K * n * 4), "poison");
    dspark_native_experts(layout, weights.p, qx.p, did.p, width, K, nullptr,
                          plan.p, scratch.p, out.p, st);
    check(cudaDeviceSynchronize(), "width");
    const auto now = out.down();
    same &= std::memcmp(now.data(), full.data(), width * K * n * 4) == 0;
  }
  same &= std::memcmp(full.data(), full.data() + 3 * K * n, K * n * 4) == 0;
  dspark_native_experts(layout, weights.p, qx.p, did.p, T, K, live.p, plan.p,
                        scratch.p, out.p, st);
  check(cudaDeviceSynchronize(), "live rows");
  const auto partial = out.down();
  same &= std::memcmp(partial.data(), full.data(), 2 * K * n * 4) == 0;
  for (size_t i = 2 * K * n; i < partial.size(); ++i)
    same &= partial[i] == 0.f;
  std::printf("Q2_K %s reference RMS %.8g; widths/positions/live %s\n",
              argc > 1 ? "real" : "random", error.rms_rel,
              same ? "PASS" : "FAIL");
  return same && error.rms_rel < .03 ? 0 : 1;
}
