# Adaptive expert tier

On Flash-Next, a server with partially resident experts can move work between the CPU, the main GPU and peer GPUs. Fully resident models skip the planner.

## How a round works

One decision covers all layers with compatible slot sizes. Each expert gets one vote per decode window in which it was used. Alternating windows rank candidates and test the predicted savings independently. A prompt can affect rank, but a single burst cannot establish recurring use.

The server prices a move by the exposed work it could save over the remaining windows. At a join, only the gap between the last two producers counts. With no exposed work there is no incentive to swap. GPU work provides time to copy in the background. Transfers on the same PCIe path share a budget. A primary exchange copies the old expert to RAM when necessary, refills the slot, then publishes its new mapping at a window boundary.

CPU and GPU kernels can round differently. For greedy replay use --reproducible, the same initial placement and the same request history. This uses fixed topology and routing costs and waits for each transfer phase at a fixed window. Concurrent requests must be admitted in the same windows.

## Settings

| Setting | Default | Trade-off |
| --- | --- | --- |
| `adapt-every` | 1 on a server, 4 with `gpu-mode split` | Fewer, later rounds cost less link, but a topic change or a fresh engine waits N windows. |
| `adapt-swaps` | automatic in serving | An explicit value limits primary exchanges per round. Zero disables adaptation. |
| `peer-adapt-swaps` | automatic | Each peer uses its own transfer rate and measured free time. Zero freezes peer placement. |
| `adapt-decay` | automatic in serving | Per-window retention derives from routing recurrence and the remaining request length. A smaller value forgets sooner. |
| `expert-profile-save` | off | Saves the placement; a continuing workload starts on it, a different one starts wrong. |

`hit=` in the `done` line counts only the main card's VRAM lookups, so a higher `hit` is not always faster. Compare `tg`.

## Cadence

A long cadence is what hurts: the first round of a fresh engine and every topic change wait for it. Small rounds can win where the card is small, since each round moves fewer experts over the link. [basalt-probe](../probe.md) tries these values on your machine, small rounds included.
