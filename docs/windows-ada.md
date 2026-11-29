# Windows Ada (SM89) build

This branch runs the `qwen4exp` (Qwen3.8-Flash-Next), `deepseek41` (DeepSeek-V4.1-Flash), `hy4flash` (Hy4-Flash), and `inkling2` (Inkling 2 Mini) model families on NVIDIA Ada Lovelace (`sm_89`) under Windows x64.

## Build

Use the x64 MSVC 14.44 environment and CUDA 13.2. The `windows-ada` CMake preset
builds Release with Ninja, CUDA architecture `89`, and all four model families into a sibling `<repo>-build` directory.

```
cmake --preset windows-ada
cmake --build --preset windows-ada
```

Both `basalt.exe` and `basalt-vision.exe`, the matching `serve` directory and
runtime `data` belong to the same release. Do not mix server and engine versions:
upstream changed the prompt protocol. Models and external tables stay outside
the source/build/release directories.

## Existing local configuration

Qwen uses the external `--ple-gguf` table. Its FP8 metadata, row geometry and
format are validated. `BASALT_ADA_DENSE_TC=1` selects the existing Ada TC paths;
`BASALT_TEST_IQ2_NT1=1` retains the verified MSVC single-row IQ2 implementation.
Equality verification remains the default; the preserved p/q candidate is a
separate Git branch.

DeepSeek supports the existing external FP8 Engram descriptor and optional
`--dspark-file` Q2_K drafter and `--vision-projector` BF16 sidecar.
`BASALT_TEST_POOL_SPIN_US=2000` preserves the DeepSeek launcher setting; Qwen
leaves it unset. `--diag-memory-validate` checks every restored expert byte after
a prompt borrows the GPU expert homes. This diagnostic is excluded from timings.

## Validation

The retained tests cover CPU IQ2 dispatch/unwind, external FP8 reads and all-code
FP8 decoding, positional Windows reads, Ada TC position/window invariance,
Q5_0 against the float reference, the two-stage attention index, DSpark Q2_K,
and compact Prefill residual/Engram calculations. GPU checks require an idle
device and are serialized separately from builds and timed request comparisons.

`ds41_attn_index_parity` has frozen hashes made from Linux normal-distribution
inputs. On Windows pass `--rng-fixtures PATH` with those original input bytes;
MSVC's independently generated normal-distribution values are different inputs.
This does not relax or replace either frozen hash.

Use a release's manifest and evidence for its actual test results. This branch
does not establish support for the unselected dense Qwen family, or numerical
and performance equivalence on additional GPUs.
