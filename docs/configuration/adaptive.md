# Adaptive expert tier

On Flash-Next, a server with partially resident experts can move work between the CPU, the main GPU and peer GPUs. Fully resident models skip the planner.

## How a round works

At startup the expert profile seeds both the initial placement and the population estimate. Each serving session then learns its own routing probabilities from batched prompt reads, short verify reads and decode windows. Each layer's probabilities sum to the router's top-k. A long prompt gives more weight to the last rows. A change beyond the expected sampling noise reduces the influence of earlier observations. During decode, the remaining token budget bounds how much history the estimate keeps.

For each planned window the engine estimates the chance that at least one of its rows will need an expert. It combines each session's probability with the number of rows that session contributes. The planner accumulates row counts until the next decision or checkpoint. It checks that differences between experts exceed the estimated sampling noise, then chooses the most profitable prefix of compatible exchanges after transfer costs and uncertainty. A peer considers displaced primary experts first.

## Conversation reuse

Checkpoints carry the session estimate with their running state. A branch starts from the estimate at its shared prefix. While restoring a conversation the engine can start profitable transfers from pinned RAM using available link capacity. Parked RAM conversations can break ties between equally useful victims. Their influence falls to half after the time it would take to refill the mapped cache.

The server prices a move by the exposed work it could save over the remaining windows. At a join, only the gap between the last two producers counts. With no exposed work there is no incentive to swap. GPU work provides time to copy in the background. Transfers on the same PCIe path share a budget. A primary exchange copies the old expert to RAM when necessary, refills the slot, then publishes its new mapping at a window boundary.

CPU and GPU kernels can round differently. For greedy replay use `--reproducible`, the same initial placement and the same request history. This uses fixed topology and routing costs and waits for each transfer phase at a fixed window. The age of parked sessions advances with routed rows. Concurrent requests must be admitted in the same windows.

## Settings

| Setting | Default | Trade-off |
| --- | --- | --- |
| `adapt-every` | 1 on a server, 4 with `gpu-mode split` | Fewer, later rounds cost less link, but a topic change or a fresh engine waits N windows. |
| `adapt-swaps` | automatic in serving | An explicit value limits primary exchanges per round. Zero disables adaptation. |
| `peer-adapt-swaps` | automatic | Each peer uses its own transfer rate and measured free time. Zero freezes peer placement. |
| `adapt-decay` | automatic in serving | Controls retention of aggregate routing counts and the migration payback horizon. A smaller value shortens the horizon. |
| `expert-profile-save` | off | Saves a learned ranking for the next start. A different workload may prefer the original ranking. |

`hit=` in the `done` line counts only the main card's VRAM lookups, so a higher `hit` is not always faster. Compare `tg`.

## Cadence

A long cadence is what hurts: the first round of a fresh engine and every topic change wait for it. Small rounds can win where the card is small, since each round moves fewer experts over the link. [basalt-probe](../probe.md) tries these values on your machine, small rounds included.
