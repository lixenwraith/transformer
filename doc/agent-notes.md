# Agent Notes

What agents working on this repository learned that no rule in
[AGENTS.md](../AGENTS.md) and nothing in the [README](../README.md) or
[format.md](format.md) states: facts that cost a session an hour to rediscover,
and how to check them. Read it before starting. When a task teaches you one, add
it in the same PR, one bullet under its topic; delete a note that proves wrong or
that a document now states, and link the document instead.

## Toolchain

- The `gofmt` on a container's `PATH` can be older than the module's Go; run
  `"$(go env GOROOT)/bin/gofmt" -l`.
- `qemu-user-static` from apt runs a test binary built for another architecture:
  `GOARCH=arm64 go test -c`, then `qemu-aarch64-static ./transformer.test`.
- The compiler fuses `s += w * v` into one multiply-add on arm64 and on amd64 at
  `GOAMD64=v3`, so `Forward`'s bits differ there from amd64 v1's and 386's (which
  agree), by float32 rounding. Compare bits within one platform, and across
  platforms with a tolerance.
- Under `-cpu 1,4` the first row a process prints for a `b.Loop` benchmark ran
  at the list's last value, which the tests' loop over `-cpu` left set: run one
  `-cpu` value a process.
- A cloud container's 4-vCPU Xeon ran near 2.2 GHz (a chain of dependent FMAs,
  four cycles each) with 2 MB of L2 a core, where the lab's laptop has 256 KB:
  cell128's near, long and cells weights, 344 KB to 1.4 MB, fit the one and not
  the other. Runs of one build spread up to 10% there: alternate two builds.
- A 4-vCPU cloud Xeon's figures on four cores spread 15% over five runs and
  drift 10% between sessions, those on one core 5%: shapes compared are run
  interleaved, five processes each running every shape once, `-count 1`.
- On a processor of fast and small cores (a Core Ultra 9 290HX: 8 and 16) a
  small core runs the kernels at 0.55 to 0.75 of a fast one, and on a shared
  machine a process lands where it may: one or two threads read bimodally, and
  two read slower than one. Compare one or four threads pinned by `taskset` to
  one kind of core, the builds' order turned each round.

## Kernels

- `dotGeneric` and `axpyGeneric` sum in `Forward`'s old order, a dot from its
  bias, so 386, wasm and amd64 without AVX2 keep their bits. To check the plain
  path on an AVX2 machine, set `avx2FMA` false in a scratch edit and compare a
  saved file's outputs with main's.
- `dots` keeps `dot`'s bits by summing each output as `dot` does: four
  accumulators of eight floats (NEON's of four), 32-float blocks (16) then
  8-float ones (4) into the first, the same fold, the tail fused into lane 0.
  The four are summed apart until the fold, so AVX2's 16 registers take two of
  each output's over a row and then the other two: six outputs' at once, two
  weight rows against three patches, where all four allow three. One row against
  three ran cell128 at 276 frames a second, three rows against one at 196. Both
  passes over a stretch of the row at a time, 128 to 1,024 floats, the sums in
  memory between, ran near's shape slower on a small core, 25 to 30 billion
  multiply-adds a second against 32: its L1 is not what holds the kernel.
- `TestKernelsMatchThePlainLoops` runs the NEON kernels under qemu (above); a
  kernel writing past its slice crashes that run in the runtime rather than
  failing the test. Speed needs a real arm64 device: a `GOOS=linux GOARCH=arm64
  CGO_ENABLED=0 go test -c` binary runs on Android from `/data/local/tmp` under
  `adb shell`. A phone heats up over a run; give each `-test.cpu` a fresh start.

- The GELU gives one value's bits on every kernel because no multiply is fused
  with its add: the plain `gelu` rounds each product through `float32(...)`,
  which the Go spec makes a barrier to fusion on arm64 and at `GOAMD64=v3`,
  and the kernels multiply and add apart. Its minima and maxima keep a NaN:
  x86's return their second source when either is one, which Go's assembler
  writes first.
- To show it after a change to `gelu`, a kernel or `geluK`, a scratch test
  runs all 2^32 float32 through `gelu` and `geluRow` in rows of 2^16 across the
  cores, compares their bits and sums value and bits into a checksum to carry
  between platforms: 33 s on amd64, 11 minutes for arm64 under qemu, one sum
  on amd64 with AVX2, at `GOAMD64=v3`, on 386 and on arm64. The same scan
  against `math.Erf` in float64 gives the worst error the README and
  [format.md](format.md) state.
- The sigmoid the block's convolution gates and swishes by is a plain function
  of the same kind, each product rounded through `float32(...)`, and no kernel
  runs it yet. The same scan against float64's 1/(1 + exp(−x)), 30 s on four
  cores, reads its worst, 1.9e-7 relatively below 87 in size (3.2 ulp, at
  −6.58), and one sum on amd64, at `GOAMD64=v3`, on 386 and on arm64. Go's
  `min` of a signaling NaN gives other bits on arm64 than on amd64: return a
  NaN as it came.
- `geluK`'s polynomials are minimax fits (Lawson's reweighting, 2000 Chebyshev
  nodes) of (Φ(−u) − Φ(−s))/(s − u) over a piece ending at s, weighted by
  u·(s − u), what an error there leaves in the GELU; each coefficient is
  rounded to float32 from the highest down, the lower ones fitted again after
  each. Degree 10 either side of 2.5 is where float32's own rounding, 3.7e-8
  below zero, takes over from the fit's 2e-8; degree 9 reads 6e-8.

## The pass

- `Forward` and a `Stream` share each kind's arithmetic (`layer.project`,
  `attend`, `layer.feed`, `conv.apply`, `blockConv`'s `gated`, `depthwise` and
  `add`; the cell net's `Forward` is blocks of its stream's pass), so a change
  to one moves both, and `TestAStreamGivesForwardsOutputs` holds them equal.
  Its models' biases are set: `NewRandom`'s are zero, and a frame read past the
  sequence's end as a layer's output over zeros, where the layer's own zero
  belongs, shows only under a bias.
- `axpy` gives an element the same bits wherever it lies in its slice: every
  lane and the tail fuse y + w·x on AVX2 and NEON, and the plain loop treats
  every element alike. `dot` does not, its lanes summing apart, so the block's depthwise
  convolution runs along a channel's frames through `axpy`, and a stream that
  cuts a channel's run elsewhere than `Forward` keeps its bits.
- To hold `Forward`'s bits through a refactor, a scratch module with `replace`
  to the checkout prints a hash of the outputs of several shapes and lengths
  (both kinds, convolutions and towers, lengths under and over a block); build
  it on main and on the branch, at `GOMAXPROCS` 1 and 4.
- A stream's pass runs each layer across the cores (`cellPass.conv`), a frame's
  three cells a unit; units over all of a step's frames left three cores idle
  on a layer's last at cell128, 11% slower. `Forward`'s passes run on one
  goroutine each: one split pass over the sequence ran slower than its blocks.
  `TestAStreamGivesForwardsOutputs` sets `splitWork` to 0, so tiny shapes split.
- A transformer's block runs in three phases over blocks of frames, in
  `Forward` and a stream alike: the norm and the projections; the attention, its
  output and the gate or the feed-forward; the depthwise convolution, kept to the
  bit by `axpy` whatever block a frame lies in, and the feed-forward. Each layer
  split apart, some 54 splits a write, left a stream of 43-frame writes no faster
  on twenty threads than on one.
- A linear layer runs `dots`, the frames its patches, so a phase's blocks are six
  frames, two threes, or three where six would leave a goroutine none: blocks of
  eight left two frames to `dot`, each reading every weight row again, and blocks
  of three cost one thread 6% where they gave a 43-frame write 9% on eight
  threads and 20% on twenty.
- Streams run side by side need no bound on their goroutines: eight recordings
  heard at once on eight threads, each stream split over every core, ran as fast
  as with each bounded to one goroutine (9.3 against 9.8 s), and 32 by eight
  workers too (35.6 against 36.0 s); the scheduler interleaves the splits.
- A cell net's layer starts a block only as far before it as the layers after
  it read (`rows.reach`); starting each a block's whole reach before it cost
  `BenchmarkCellNet` 2 to 5% on one core. Chunks of 8 frames (`cellChunk`) ran
  slower than 16; 16, 32 and 64 ran alike, but on four cores 64 ran cell32's
  `Forward`, four passes at once, 14% slower.
- A planted fault shows a test can fail. Copy the file aside first: `git
  checkout` on it throws away the uncommitted work beside the fault.

## The float32 check

- `Forward` and a trainer's model agree to float32 rounding, and only a check
  shows it: redo it after any change to the forward pass or the file, and before
  trusting a file a changed trainer wrote. The reference trainer is rip-train,
  `tool/rip-train` in `github.com/lixenwraith/stapes`: `ripmodels.py` builds the
  same model in PyTorch (`Config`, `FrameModel`) and its `export` writes the
  file.
- A CPU PyTorch installs in a container in about three minutes (`pip install
  torch --index-url https://download.pytorch.org/whl/cpu`, then `numpy`).
- From the trainer's folder, in Python: seed torch, build a model, add
  `0.1 * torch.randn_like(p)` to every parameter so the norms' gains and shifts
  are not 1 and 0, run frames through it in `eval()` under `torch.no_grad()`,
  `export` it, and write the frames and the outputs as raw little-endian
  float32. The trainer's own frames are the realistic input
  (`ripmodels.features(train.MelFile(path)[:])` on a corpus loop); any frames
  exercise the path.
- In Go, a scratch module with `replace github.com/lixenwraith/transformer =>`
  the checkout: `Load` the file, `Forward` the frames, and take the largest
  difference from PyTorch's outputs.
- Check two shapes: the trainer's default and one with convolutions and towers
  (`convs=[(4, 3, 3, 1), (6, 1, 5, 2)], towers=[(2, 2), (3, 12)]` at width 32),
  which together cover every tensor and both namings, each plain, with a
  block's convolution (`kernel=15`), with the gate (`gate="gelu"`, `ffn=682`
  at the default) and with both. Rounding leaves the largest difference near a
  millionth of the largest output, the gate's up to twice the plain's; one
  orders of magnitude past that is a mismatch.
- A change to the input checks both shapes again at `channels=2` too, on
  `ripmodels.features(frames, 2)`, the band frames' two planes in dB, over
  three seeds.

- The cell net's check is the rip trainer's `PitchNet` (`ripmodels.py` in
  stapes), whose `export` writes version 6: build it at the trainer's shape,
  perturb every parameter as above, run the output of `features(frames, 4)`,
  the four planes a notes model hears, through it, and dump `model.stack(x)`,
  the 32 channels of 271 Go reads, with the outputs. Its heads lie in the
  trainer's order, so compare them by name (`Slice`); the bits are the same
  on one to four cores.
  `TestCellNetMatchesItsDefinition` covers what PitchNet has none of yet: two
  `near` convolutions, a cell head of two channels. At version 6 the check runs
  PitchNet over the piano's 88 pitches too (270 bins, its regions over bins 21
  to 233) with a file's constant read back, at 213 bins with every bin pooled,
  and the frame model.

## Model

- `Conv` and `Tower` are in the format, and `Load` reads them, for a trainer to
  try: they are not dead code. Keep them, their loader and their round-trip
  test.
- **A key's bias moves no output**: it adds one number to all of a query's
  scores, which the softmax takes out. A test that a weight moves a head's
  outputs reads it apart, though a digest holds it, as a weight of its tower.
- **The tests' `frames` gives every frame alike**: frame t is the first n
  weights of a row of n, each frame the same. Attention over them weighs every
  frame alike and no query or key weight moves an output, so a test of what
  attention reads lays frames unlike each other.
