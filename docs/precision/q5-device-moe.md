# Q5_0 down correction

For unsigned five-bit weight codes `w` and signed Q8 activation codes `q`,
the dot uses `d5 * d8 * (sum(w*q) - 16*sum(q))`. The down activation producer
forms the exact integer sum once per block and stores it in private scratch.
The general Q8_1 layout and quantizer contract stay unchanged.

The corrected modern grouped, device-planned and peer down consumers use this
scratch. The old per-entry path selected by `iq_old_kernels(true)`, standalone
MMVQ and gate/up retain their stored-original-activation-sum convention. Their
outputs are therefore not a bitwise oracle for the corrected Q5_0 down path.
Other down formats retain their existing contract.

## Checks

- `native_expert_parity --synthetic iq3_xxs/q5_0 iq4_xs/q5_0 iq3_xxs/iq4_nl`:
  full experts against ggml-dequantized weights and double dot accumulation.
  Both CPU and GPU must be below 3% relative L1 error. The IQ4_NL pair is the
  IQ3 control; the old Q5_0 GPU result is printed separately for information.
- `iq_multi_parity --q5_0`: all upstream device-planned Q5_0 pairs (IQ2_XXS,
  IQ2_S, IQ3_XXS and IQ4_XS gate/up), grouped versus corrected single-entry
  groups, scattered destinations, empty groups, up to 11 entries, and each
  activation at every position and width 1 through 8. The 1024/512 grouped
  geometry additionally exercises the generic down path.
- `iq_multi_parity --q5_0-host-ref`: independent Q5_0 decoding against ggml on
  4096 blocks and the stored-sum dot identity, without GPU execution.
- `dec_moe_parity --q5_0`: the four Q5_0 pairs, routing, publication and output
  combination against the corrected grouped path, widths 1 through 8.
- Unqualified `iq_multi_parity` retains all existing non-Q5 comparisons,
  including the IQ3_S production formats, against their per-entry kernels.

The normal routing test includes deliberately delayed H2D publication.
For the targeted sanitizer invocation only, `--skip-late-h2d` omits the two
late-release variants (counted and uncounted); it does not skip the numerical
kernels. This exclusion is explicit in the test output.

## Local validation, 2026-11-13

The reimport passed all seven normal parity invocations on SM89 at the
unchanged 249.60 W power limit. The full-expert metric is relative L1 error
against the same dequantized-weight, double-accumulation reference:

| Gate/up + down | CPU | Corrected GPU | Old per-entry GPU |
|---|---:|---:|---:|
| IQ3_XXS + Q5_0 | 1.295643% | 1.182138% | 3.004364% |
| IQ4_XS + Q5_0 | 1.175936% | 0.961417% | 1.788996% |
| IQ3_XXS + IQ4_NL control | 1.372361% | 1.205045% | bitwise equal to grouped |

All CPU and corrected GPU results pass the existing 3% gate. These are
synthetic full-expert checks, not an end-to-end model-quality measurement.
The Q5 grouped tests reported zero differing and zero non-finite values for
positions and widths 1 through 8. Normal device-routing checks included the
two delayed-copy cases.

`native_grouped_parity` also verified the V1 implementation: 14 gate/up
formats with Q5_0 down at 512/256 and IQ2_S, IQ3_XXS and IQ4_XS with Q5_0
down at 2560/640, each over 84 calls, were bitwise equal. Its `--glue` run
covered the six supported Q5_0 glue gate/up formats at widths 1 through 8.
Thus V1 and glue are exercised, rather than only inspected statically.

An exact device-text comparison found 80 IQ3-specialized sections and 21
shared sections byte-identical. The multi-format peer/test monoliths include
changed Q5 branches; this comparison does not prove byte identity of their
IQ3 subpaths or equivalence of host scheduling.

Sanitizer results are recorded separately from normal parity. The targeted
checks retain the documented delayed-copy exclusion above.
