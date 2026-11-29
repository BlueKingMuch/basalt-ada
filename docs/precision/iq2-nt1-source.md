# Single-row IQ2 source build

The Windows x64 diagnostic build includes a single-row IQ2_S gate/up override.
It is inactive by default; the private A/B environment switch
`BASALT_TEST_IQ2_NT1=1` enables it once per process.
Its instruction bytes and lookup data are assembled from `iq2_nt1_leaf.asm`;
`iq2_nt1_unwind.asm` supplies runtime-unwind metadata. No object or library from
an earlier build is an input. Other platforms retain the existing C++ path.

CMake renames only `iq_avx2.cpp`'s exported gate/up dispatcher using a source
compile definition. With the diagnostic switch enabled, the wrapper selects the fixed leaf only for IQ2_S, one
activation row, and no AVX-VNNI. All other formats and widths call the original
dispatcher. NT2 is not changed. The assembler contains an unused NT2 leaf because
the preserved code/data image and its unwind metadata cover both entry points.

The assembler objects are direct transitive link inputs so the metadata object
cannot be discarded as an unreferenced static-library member. The wrapper keeps
the original scale, accumulation and SwiGLU arithmetic.

## Checks

`iq2_nt1_dispatch_test` compares dispatch and raw dots against the rebuilt C++
implementation on random/extreme weights, widths 1 through 8, partial ranges and
token positions. It also compares sampled raw dots with dequantized double
references. An optional two-argument invocation accepts the existing real IQ2
fixture followed by the preserved leaf byte image; neither is needed by CTest.
`iq2_nt1_unwind_test` checks runtime lookup and virtual unwinding at every recorded
instruction boundary. Existing `iq_avx2_test` and `pool_native_test` remain enabled.

These checks establish the source integration's arithmetic and unwind contract.
They do not by themselves establish full-request performance or complete engine
identity after rebuilding the rest of the source tree.
