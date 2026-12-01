# Does a faster tree lookup help Maxcalibur at 400 ms?

The new lookup increased tree visits per millisecond, especially on the last move of a battle. Mean decision latency rose from **507.0 ms to 508.7 ms**. The build missed the predeclared requirement that latency stay at or below the incumbent. The fixed 2× bot remains the default. The experiment produced no new win-rate estimate.

| Phase | Positions | Change in native visits per elapsed millisecond |
| --- | ---: | ---: |
| Opening move, turn 1 | 12 | +2.5% |
| Middle move, turns 11–35 | 12 | +3.0% |
| Last searched move, turns 20–68 | 12 | +21.7% |
| Pooled | 36 | +18.2% (paired 95% interval +15.3% to +21.2%) |

The last searched moves accounted for 83% of the incumbent’s visits in these benchmarks. All three phases had the same configured time. Simple end positions can be visited many times in that time. The pooled figure therefore overstates what an opening or typical middle position gained.

## Measurement

We used the first twelve archived F59 team pairs, alternating player seats by pair number. From each player’s own recorded history, we took the first, median, and last ordinary move that invoked search. We verified the source event hashes and reconstructed the observations up to each request. The incumbent generated 96 serialized possible worlds. Both builds searched precisely those same worlds in the direct comparison.

A ten-second CPU stack sample of the stock native search put tree selection at the top of the stack in 1,314 samples, applying an instruction in 1,302 and reversing one in 894. The standard hash writer also appeared in 368 samples. Search uses a hash table to find children from an internally generated node address and the two players’ move indices. The candidate used a less expensive hash for that table. It still checks the full key for equality on collisions.

The Gen 9 candidate was compiled locally from the archived engine source with the original dependency lock, Rust 1.87, and Terastallization enabled. A fixed-iteration comparison of separate test builds used a shared random seed for 5,000 iterations per world. All 96 comparisons returned identical root moves, visits, and bit-for-bit accumulated scores on both sides, as well as identical returned battle state. The timed builds used ordinary native randomness.

Each of two timed passes alternated stock and candidate order by position, reversing order on the repeat. Both builds used one search thread and 400 ms configured time per decision. For direct native calls we timed the searches through return of the results. In the separate decision-latency benchmark we timed a full choose request and response with prior history loaded, including observation processing and the engine subprocess. The incumbent averaged 2,599 visits per elapsed native millisecond and the challenger 3,073. Across the whole choose request throughput rose 17.5%. The mean wall-time increase was 1.65 ms (95% paired interval +0.68 to +2.45 ms). Intervals resampled whole games 20,000 times. This is a local, serial workload; eight simultaneous matches can have different latencies.

## Decision

The throughput requirement passed, and the wall-time requirement missed. No fresh matchup was launched under that rule. Paid spend was $0.

The next engineering test is to reuse the single search worker across decisions in one battle. The incumbent creates and closes a process pool on each searched request. A persistent worker could return the 1.65 ms while preserving the full 400 ms of native search. Measure full decision latency on separate positions and verify request isolation and cleanup. If the combined build delivers more visits without increasing latency, test it against the incumbent and pinned Foul Play with fresh teams and swapped seats.

[Fixed plan](../artifacts/reviews/f72-search-profile-v1/plan.json) · [Timings and paired intervals](../artifacts/reviews/f72-search-profile-v1/summary.json) · [Per-position measurements and binary hashes](../artifacts/reviews/f72-search-profile-v1/benchmark.json) · [CPU profile](../artifacts/reviews/f72-search-profile-v1/native-stacks.txt) · [Native change](../artifacts/reviews/f72-search-profile-v1/child-table.patch) · [Fixed-iteration parity](../artifacts/reviews/f72-search-profile-v1/parity.json) · [Most recent confirmed incumbent benchmark](F66_EQUAL_BUDGET_CONFIRMATION.md)
