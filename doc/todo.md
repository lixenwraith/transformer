# TODO

Where the module may grow, and the seam each change would use. Each item states
what remains and the smallest thing that would close it. Delete an item when it
lands; this file is not a changelog. Source files do not carry TODO comments.

Priorities: P1 is wanted next, P2 is convenient follow-up, and P3 is an idea.

A change to the file's bytes takes the next version: `fileVersion` in
`weights.go`, the layout and the tensor list in [format.md](format.md), and a
`Load` that still reads versions 2 to 7. A field a `Config` gains reads zero for
today's behaviour, so every `Config` literal and every file keeps its meaning.

## Hardening

### Bound the shape before Load allocates it

- Priority: P2
- Affected files: `weights.go` (`Load`), `config.go`, `transformer.go`
  (`newModel`, `Forward`), `cells.go`

`Load` hands the header's `Config` to `newModel`, which allocates every tensor
before the tensors' own checks run: a 59-byte file naming a width of 2^24 panics
in `make` ("len out of range"), and one of 2^20 asks for 4 TiB. The fix sums the
floats the shape needs from the `Config`, in overflow-checked products, and
refuses past a cap, such as `maxTensor`'s 2^28 floats over the whole model,
before `newModel` runs. `Forward` copies frames without checking their length: one
longer than `Inputs` × `Channels` spills into the next frame's place, which a shorter next
frame does not wholly overwrite. It should refuse both.

## Blocks

### Give a block's convolution a kernel of its own

- Priority: P2
- Affected files: `transformer.go` (`blockConv`, `sigmoid`), `kernel_*`

`Config.Kernel` puts a Conformer's convolution after each block's attention
([format.md](format.md)), its norms over the width, the model's own: a batch's
running figures would move with the kinds of sound a pass's batches hold, and
a pass that trains heads alone must leave every other output to the bit. It
hears what lies beside a frame through weights of its own, where attention
weighs a frame by its distance alone (`slopes`). The rip trainer's reading of
frame models from no weights, by kind of sound, kept it and GeGLU with it: the
rip's frame models train with a kernel of 15 and a GeGLU of 682 together
([stapes' rip training](https://github.com/lixenwraith/stapes/blob/main/doc/rip-training.md#7-the-models)).
What is left is its cost: the swish and the gate want a kernel beside
`geluWide`, `sigmoid` its reference bit for bit. At the frame
model's shape, frames a second on a 4-vCPU Xeon with AVX2, medians of five
processes each running the three shapes, one `-cpu` a process:

```
                            plain    a kernel of 15    GeGLU of 682
weights                 3,426,199         4,236,183       3,425,511
reach, frames                 256               284             256
least wait, frames              0                28               0
Forward, 1 core              3499              2833            3418
Forward, 4 cores            10631              8310           10556
stream at its reach, 1       3363              2679            3208
stream at its reach, 4       6397              4844            6561
stream waiting 46, 1         3862              2908            3643
stream waiting 46, 4         7411              5398            7003
```

The sigmoid takes 6 ns a value through the plain function, a GELU row 1 in
the AVX2 kernel: 2,048 a frame, 3.5% of one on one core, a sixth of what the
convolution adds. A minute of mixed music heard through the rip's two models on
one fast core of a Core Ultra 9 290HX spends 0.6% of its time in it, 5% of the
frame model's.

## Position biases

### Offer other position biases than ALiBi

- Priority: P3
- Affected files: `config.go` (`Config`), `transformer.go` (`newModel`,
  `attend`), `weights.go`, [format.md](format.md)

A `Position` field on `Config`, its zero ALiBi, names the bias; the header writes
it after the towers. Rotary embeddings need no tensor, and rotate q and k in
`attend`; a learned relative bias adds one tensor a block, `layers.{j}.pos` of
heads × (2·window + 1), after `o` in the list; a one-sided window, for a
sequence read as it arrives, is a kind of the same field. The seam is
`Model.slopes`, built in `newModel`, and the `slopes[h]·d` term `attend`
subtracts.

## Speed

The benchmarks run the rip's shapes of today. A frame is 256 samples at 22050
Hz to the rip, 86 a second of audio.

- `BenchmarkForward`: the frame model, 3,426,199 weights, width 256 in eight
  heads, four layers, a feed-forward of 1024 and a window of 64, over 512
  frames of 316 inputs in two channels into 407 outputs (`plain`), and its
  blocks grown (`frameShapes`): `conv15` a convolution of 15 frames in each,
  4,236,183 weights, `geglu682` GeGLU of a hidden width of 682, 3,425,511, and
  the two together, the rip's, 4,235,495 (`conv15-geglu682`).
- `BenchmarkCellNet`: the notes models, 32 channels of 271 inputs, 88 cells,
  `Long` 3, 9 and 27, 4,532 outputs, over 2584 frames, 30 s: `cell32`, 200,055
  weights, and `cell128`, the rip's, `Reduce` 16, `Wide` 32 and `Cell` 128,
  1,145,103.
- `BenchmarkStream`: their frames through a stream, 43 a write as the rip's
  half second.

On a Core Ultra 9 290HX, 8 fast cores and 16 small, the rip's shapes, frames a
second, medians of three processes, one `-cpu` a process, another job of eight
threads beside them, the builds alternated: before a block's phases and the
linear layers' `dots`, and after. Pinned by `taskset` to a fast core, a small
one, and four of each; a small core runs the kernels at 0.55 to 0.75 of a fast.

```
                                       1       2       4       8      16      20
Forward, conv15-geglu682 before     4355    4651    5863    7138    6766    6510
                         after      5894    6222   12363   14389   15350   15304
Forward, plain           before     5516    4076    6743    9405   11081   10517
                         after      6692    7623   12017   16959   21277   22118
stream at its reach      before     3935    2904    3850    3887    4144    4036
                         after      5569    5103    5824    7954    7536    7450
stream waiting 46        before     4187    3164    4280    4033    3743    4150
                         after      6446    4291    7011    8326    8474    8284
Forward, cell128         before      528     827    1440    2368    2851    3017
stream, cell128          before      532     592     715     985    1107    1102

                                   a fast  a small   4 fast  4 small
Forward, conv15-geglu682 before      4403     2617    10980     8213
                         after       5960     3941    19975    12956
stream at its reach      before      4206     2509     5001     3255
                         after       5394     3675     7861     6293
Forward, cell128         before       543      305     1663      888
                         after        533      300     1520      883
stream, cell128          before       557      307     1948      982
                         after        543      308     1712      971
```

A call allocates less after: at one thread the frame model's `Forward` 12.4 MB
where it took 12.7, the plain 9.3 where 9.4, the frame model's stream 5.8 where
6.2. The cell net's arithmetic is as before.

Before `dots` took two weight rows at a time on AVX2, and after: one core of the
same machine, pinned to a fast one and to a small one, nothing beside it, the
builds in turn, medians of three processes, frames a second.

```
                                    a fast   a small
Forward, cell128            before     531       298
                            after      639       407
stream, cell128             before     557       310
                            after      635       401
Forward, conv15-geglu682    before    4414      2829
                            after     6333      4048
```

The next table is the shapes
before, a frame model of 230 inputs into 318 outputs and a notes model of 16
channels of 214, 71 cells and 318 outputs, near and with `Long`, frames a second
on a 4-vCPU Xeon with AVX2, medians of five, one `-cpu` a process, with the GELU
a `math.Erf` a value and with it over a row in the kernels:

```
                                    math.Erf a value     a row in the kernels
                                    1 core    4 cores    1 core    4 cores
Forward, transformer                  2900       8910      3880      12490
Forward, cell net near                1950       7280      2810       9800
Forward, cell net long                1230       4530      1910       7050
stream, transformer at its reach      2730       5960      3780       7760
stream, transformer waiting 46        2980       6570      4420       8420
stream, cell net long                 1450       1460      2300       2230
```

Over values of rms 1 a row's GELU takes 1 ns a value in the AVX2 kernel and
15 through the plain function, where `math.Erf` took 23. A caller that ran
`Forward` over a window around each write's frames, as the rip's ear did over
150 for 43, ran each frame three and a half times. The cell net's `Forward`
runs blocks of the stream's pass, and allocates 6.5 MB a call on one core
where it took 27.5, 13.4 MB on four where it took 97. On one core it is one
block, no frame around a block computed again: 3150 frames a second near and
2310 long, where the blocks gave the table's 2810 and 1910.

The notes models, frames a second on a 4-vCPU Xeon with AVX2 at 2.2 GHz,
medians of five, one `-cpu` a process: `dot` an output against a cell's patch,
then `dots`, a weight row against three, then a stream's layers across the
cores. A call allocates the same in all three but a stream's on four cores,
0.8 MB more with the split.

```
                      dot an output     dots              the split
                      1 core  4 cores   1 core  4 cores   1 core  4 cores
Forward, cell32         1208     4016     2058     6580     2050     6505
Forward, cell128         158      517      276      871      271      902
stream, cell32          1197     1194     2161     2009     2018     4740
stream, cell128          157      150      274      265      277      966
```

The split costs one core nothing: its stream at cell32 read 1993 and 2043, the
builds before and after it alternated six times, where runs of one build spread
up to 10%.

The plain loops ran `BenchmarkForward` a fifth as fast as the kernels, both
with `math.Erf`: 390 frames a second against 1977 on an earlier Xeon, 421
against 2071 on one core of a Pixel 8 Pro (Tensor G3), whose nine cores ran
1376. The NEON GELU has run only under qemu: a phone's figures with it are
unmeasured. `GOEXPERIMENT=simd`'s package would make every importer set the
experiment, so the kernels are assembly.

### Bring a short stream nearer Forward

- Priority: P2
- Affected files: `stream.go` (`transformerNet.pass`)

A transformer's stream under its reach shares its look-ahead evenly over a
stack's blocks. On random weights, whose attention is near flat
(`BenchmarkForward`'s model, three seeds, 1024 frames, outputs of rms 1),
its outputs lie from `Forward`'s by, rms and worst:

```
waiting 46 frames    15%   1.2 to 1.5
waiting 86           11%   0.9 to 1.0
waiting 128           8%   0.6 to 0.7
waiting 192         4.5%   0.4
`Forward` over 64 before and 46 after each 43, the rip's ear before streams
                      3%   0.2 to 0.3
```

Other shares of 46 did no better: all to the first block 26%, all to the last
32%, 20, 13, 8 and 5 from the first 15.1%. What is left: the measure on trained
weights, which the rip takes on its recordings; a pass that runs the frames
within the look-ahead twice, every block attending as far as the frames in and
again once the next write brings more, about the window's outputs at twice a
frame's cost; and a trainer that masks each block's attention as the short
stream does, so the weights expect it.

### Spread a stream's write over the cores

- Priority: P3
- Affected files: `cells.go` (`cellPass`), `stream.go`

A transformer's write runs each block in its three phases, each split over the
frames, and a cell net's splits each layer, a frame's three cells a unit and a
goroutine at least `splitWork`. On the Core Ultra 9 (above) the frame model's
43-frame writes gain 1.4-fold from one thread to eight and nothing past, where
its `Forward` over 512 gains 2.4-fold: each of a write's 14 phases waits for
its last block and wakes its goroutines again. The cell net's stream gains
1.9-fold from one thread to eight, its `Forward` 4.5-fold. What is left: at cell32 the
inputs' and the heads' copies and the regions' averages stay on one goroutine,
55 µs a frame, a third of four cores' time; chunks of 64 frames, a write a
step, ran four cores 11% faster at cell32 and 6% at cell128 for 6 and 16 MB
more a stream, a step of near at cell128 touching 5.6 MB where 16 frames touch
3.1.

### Make the cell net's pass cheaper

- Priority: P2
- Affected files: `cells.go` (`conv.run`), `kernel_*`

`dots` runs two weight rows against three cells' patches on AVX2, in two passes
over the row, each half of `dot`'s accumulators, each sum `dot`'s to the bit: 10
loads a 12 multiply-adds of eight where one row against three took 16. At
cell128 on one Xeon core the profile gave `dot` 90%, near 32%, the long three
42%, wide 15% and the cells 8%, and gives the kernel 88%, the patches' copies 4%
and a row's GELU 2%. By one row the rip's models spent 78% of a hearing in the
notes model on one core of a Core Ultra 9 290HX, 75% in the kernel. What is
left: a small core's L1 of 32 KB does not hold near's three patches, 32 KB,
where a fast core's 48 KB does: reading a frame's rows in place would hold them
in 18 KB where a span is a multiple of 32 floats (near and long).

### Make a phone's cores beat one at 512 frames

- Priority: P3
- Affected files: `transformer.go` (`across`, `linear.apply`), `kernel_arm64.s`

On the Pixel the nine cores trail one over `BenchmarkForward`'s 512 frames, and
four only draw level. Unmeasured: the A510s' share of a layer's blocks, the
shared caches the cores' weight reads contend for, and the clock a phone holds
with every core busy. A kernel keeping a weight row in registers across a
block's frames cuts the reads again.

### Run a batch of sequences in one call

- Priority: P3
- Affected files: `transformer.go` (`Forward`, `linear.apply`)

A `Model` holds no scratch and `Forward` allocates its buffers each call, so
goroutines over sequences work today, each reading every weight on its own:
eight 20-second recordings heard at once through the rip's two models on eight
threads of the Core Ultra 9 took 9.3 s where one after another took 18.7. A
batch call over several sequences reads each weight row once for all of them:
`linear.apply`'s loop over frames becomes one over the batch's frames, and
`attend` keeps each sequence to itself. A workspace kept across calls would cut
the allocations. Neither touches the `Config` or the file.

## Weights

### Store weights in reduced precision

- Priority: P3
- Affected files: `weights.go` (`tensor`, `Load`, `Save`), `transformer.go`
  (`linear`), [format.md](format.md)

float16 or bfloat16 weights halve the file and the memory a frame reads, int8
with a scale per row quarters them. The file's next version writes a type byte
after each tensor's dims, float32 the one every tensor has today, and an int8
weight's scales as its own tensor, `<name>.scale` of out floats, after it in the
list. Norms and biases stay float32. `linear` gains the narrower weights and an
`apply` over them; the float32 check gains a tolerance per type.

### Write the format from Python without a trainer

- Priority: P3
- Affected files: a new `python/` folder, `transformer_test.go`

A trainer copies its exporter today. A numpy-only module that writes a file from
a `Config` and a dictionary of named arrays, in the order of the tensor list
([format.md](format.md), `tensors` in `weights.go`), lets any trainer write it,
and a small file it wrote, kept in `testdata/` with its outputs, is a test Go
runs without Python.

### Give the file a magic of its own

- Priority: P3
- Affected files: `weights.go`, [format.md](format.md)

Every version's magic is `VIFT`. A new magic starts a version, and `Load` keeps
reading `VIFT` with the versions before it.
