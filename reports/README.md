# reports/

**Nothing in here is checked in.** These are measurements of *your* machine
and *your* runs. Shipping someone else's numbers as though they were yours is
the failure the book spends Chapter 25 on.

| Path | Produced by | Contains |
|---|---|---|
| `reports/hardware.md` | `make bench-hardware` | Measured bandwidth and throughput for this machine, with the roofline position of each operator (Part II, Ch 18) |
| `reports/safety-<hash>.md` | `make safety-eval` | Safety and refusal-calibration results, hashed by eval config (Part II, Ch 26) |
| `reports/eval-*.json` | `make evaluate` | Benchmark results with the pinned config that produced them (Part II, Ch 24–25) |

Everything here is in `.gitignore`.

The book quotes figures from the author's runs as *anchors*, not as values
you should expect to reproduce. Run the benchmarks and compare against your
own hardware.
