# VersaAccel / AdaptAccel — The Short Version

*A one-page summary of what this project did. The full narrative is `PROJECT_STORY.md`;
every number and command is in `PROJECT_REPORT.md`.*

---

## What we started with

A published chip design called **VersaAccel** — a grid of 256 tiny calculators that does the
matrix multiplication neural networks spend all their time on. Its selling point: it can
switch between four different *strategies* for moving numbers through the grid.

On top of it sat a project with an appealing idea: **neural networks have dozens of layers,
each a different shape, so pick the best strategy for each layer instead of using one
everywhere.** A small neural network would predict what each layer needs, in advance.

The claimed results were strong — about **2× faster**, a predictor that was right **99%** of
the time, and another **25%** from a special sparsity pattern.

## What we actually did

We tried to break every one of those claims before a reviewer could. That meant testing
against reality at every level: real neural networks instead of random numbers, real images
instead of noise, working Verilog hardware instead of formulas, and real chip synthesis
instead of estimates.

Most of the claims did not survive. What replaced them turned out to be more interesting.

## The one discovery that changed the project

We built hardware that skips multiplications by zero, and measured it:

| What we fed it | Saving |
|---|---|
| 50% zeros, scattered randomly | **0%** |
| 50% zeros in a 2:4 pattern (what NVIDIA GPUs use) | **0%** |
| 50% zeros, lined up together | **12.8–28%** |

Same quantity of zeros. Completely different outcome.

**Why.** In this kind of grid, one number is shared across a whole row of 16 calculators. You
can only skip a step if it is useless for **all 16 at once**. A lone zero frees nothing — its
fifteen neighbours still need that cycle. Zeros only pay when they line up.

Every cost model in this area counts zeros. The hardware rewards their *arrangement*.

That became the project's thesis: **structure, not count, decides whether sparsity helps.**
At the same density we measured a **170× difference** in benefit depending purely on layout.

## What didn't survive

- **The ~2× speedup** became **1.05×** overall — and only **1.11–1.28×** on pruned image
  networks, nothing on language models.
- **The 99% predictor** was answering a question with one possible answer. On the small grids
  the original work assumed, one strategy always wins, so a predictor that says the same thing
  every time scores perfectly. On a grid big enough for the question to be real, an
  8,961-parameter neural network **never beat a zero-parameter constant** across 10 trials.
  We withdrew the claim.
- **The 25% sparsity bonus** was a number typed into the code, not a measurement. Built
  properly, it made things slightly *worse*.
- **Switching strategies was assumed to cost 100–250 cycles.** Measured on real hardware: **0
  to 9**. Which means the simple scheduler is already optimal and the clever one was solving a
  problem that doesn't exist.
- **Two of the published formulas were physically impossible** — they promised results 31× and
  16× faster than the hardware can go, because one ignored a dimension and the other divided
  by the same thing twice. Those two strategies only looked good because of the mistake.

## What we found instead

Three new results, all measured:

1. **There's a window of useful grid sizes.** Skipping zeros pays less as the grid grows
   (37% → 19% → 9% as tiles go from 4×4 to 64×64), while choosing strategies per layer only
   starts mattering at 16×16. The two only overlap between **16×16 and 32×32** — which tells
   a chip designer what size to build.

2. **Reordering costs nothing and helps.** Which output channels share a tile is a free
   choice. Group channels whose zeros sit in the same places and more steps become fully
   skippable: **+7.4 points** on a pruned image network, **+5.6** on a pruned language model,
   with **zero extra hardware**. We proved it changes no answers by re-running the real
   networks.

3. **Tile shape should follow the zeros.** Making the narrow edge face the sparse side helps:
   up to **1.40×**. But the hardware to do it is expensive, so after synthesis we narrowed the
   claim honestly — it's worth building only for weight-pruned language models.

## The hardware is real and measured

Verilog that passes **13,215 checks**, synthesised with Cadence Genus at a realistic
worst-case corner, against two baselines:

| | Plain systolic | **VersaAccel** | SIGMA |
|---|---:|---:|---:|
| Max clock | ~475 MHz | **~430 MHz** | ~395 MHz |
| Area | 0.945 mm² | **1.867 mm²** | 1.551 mm² |
| Energy per operation (dense) | 1.89 pJ | **4.20 pJ** | 12.78 pJ |

The flexibility itself is cheap: the two switching networks are only **0.6%** of the chip.
The area goes to the control and buffer logic around the grid, not the flexible parts.

Synthesis also caught a design flaw — the first version ran at only ~180 MHz because one
clock tick was doing far too much. Splitting that path into three stages fixed it for **4
cycles per multiplication and nothing per tile**.

## Where it stands

The paper we can write now is **narrower than the one we started with, and every sentence has
a measurement behind it.** Each negative result turned into a design rule somebody can use:
when not to bother building a predictor, when planning ahead is pointless, what grid size to
pick, when reshaping pays for itself.

The code is public at `github.com/Pratham007000/versaaccel-sparsity` under MIT. One script
regenerates every number.

**Still to do:** meet the professor with the corrected headline, pick a venue, and write it —
leading with *structure, not count*.

## In one sentence

We audited a hardware project until most of its claims collapsed, and in the wreckage found a
better one: it isn't how many zeros a neural network has that makes it cheap to run, it's
where they sit — a distinction worth up to 170× that every existing cost model misses.
