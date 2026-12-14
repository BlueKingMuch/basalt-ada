# Adaptive expert tier

On Flash-Next, a server with partially resident experts can move work between the CPU, the main GPU and peer GPUs. Fully resident models skip the planner.

## How a round works

At startup the expert profile seeds both the initial placement and the population estimate. Each serving session then learns its own routing probabilities from batched prompt reads, short verify reads and decode windows. Each layer's probabilities sum to the router's top-k. A long prompt gives more weight to the last rows. A change beyond the expected sampling noise reduces the influence of earlier observations. During decode, the remaining token budget bounds how much history the estimate keeps.

For each planned window the engine estimates the chance that at least one of its rows will need an expert. It combines each session's probability with the number of rows that session contributes. The planner accumulates row counts until the next decision or checkpoint. The planner ranks compatible exchanges by their expected savings after transfer costs. It pools evidence while the remaining candidates and comparable residents show more variation than sampling noise explains. Further exchanges must justify their cost individually. A displaced primary expert gets priority on a peer only if its demand exceeds its layer's mean.

## Conversation reuse

Checkpoints carry the session estimate with their running state. A branch starts from the estimate at its shared prefix. When restoring a conversation the engine uses the prefix to estimate how much host work could extend beyond GPU work. It can start pinned transfers during the read within one observed window of link capacity. A return trip for a displaced expert adds a transfer cost.

Recently used experts and parked conversations raise the cost of evicting an expert for the two windows needed to refill its slot. Recent activity decays over the time needed to refill the mapped cache. The parked profiles share the weight of the most recent one, which falls to half after one cache refill time. Active demand can outweigh this protection.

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
