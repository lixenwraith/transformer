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

### Read a block's convolution (a Conformer's) on a trained model

- Priority: P2
- Affected files: `transformer.go` (`blockConv`, `sigmoid`), `stream.go`,
  `kernel_*`, `weights.go`, [format.md](format.md)

`Config.Kernel` puts a Conformer's convolution after each block's attention
([format.md](format.md)), its norms over the width, the model's own: a batch's
running figures would move with the kinds of sound a pass's batches hold, and
a pass that trains heads alone must leave every other output to the bit. It
hears what lies beside a frame through weights of its own, where attention
weighs a frame by its distance alone (`slopes`). What decides it is the rip
trainer's reading of frame models from no weights, alike in steps and in
weights, by kind of sound
([stapes' todo](https://github.com/lixenwraith/stapes/blob/main/doc/todo.md#give-the-frame-models-blocks-a-convolution-and-a-gated-feed-forward)).
Kept, the swish and the gate want a kernel beside `geluWide`, `sigmoid` its
reference bit for bit; deleted, its commit goes and the reading takes this
item's place. Its cost at the frame model's shape (`frameShapes`), frames a
second on a 4-vCPU Xeon with AVX2, medians of five processes each running the
three shapes, one `-cpu` a process:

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
convolution adds.

### Read a gated feed-forward (GeGLU) on a trained model

- Priority: P3
- Affected files: `transformer.go` (`gates`), `weights.go`,
  [format.md](format.md)

`Config.Gate` names how a block's feed-forward makes its hidden width, a row
of `gates`: GeGLU's first layer gives twice it, and one half times the GELU of
the other is the hidden, no tensor added. SwiGLU would be a row with the swish.
A hidden width of 682, two thirds of 1024, leaves the frame model 688 weights
under today's, its cost beside the convolution's above. What decides it is the
same reading, a frame model trained with it beside one without, each by
itself; kept, it wants nothing more, and deleted, its commit goes and the
reading takes this item's place.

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
  frames of 316 inputs in two channels into 407 outputs, 9.4 MB a call
  (`plain`), and its blocks as they may grow (`frameShapes`): `conv15` a
  convolution of 15 frames in each, 4,236,183 weights, and `geglu682` GeGLU
  of a hidden width of 682, 3,425,511.
- `BenchmarkCellNet`: the notes models, 32 channels of 271 inputs, 88 cells,
  `Long` 3, 9 and 27, 4,532 outputs, over 2584 frames, 30 s: `cell32`, the one
  in use, 200,055 weights, and `cell128`, the size ruled for it, `Reduce` 16,
  `Wide` 32 and `Cell` 128, 1,145,103.
- `BenchmarkStream`: their frames through a stream, 43 a write as the rip's
  half second.

Their figures on a 4-core i7-7700HQ laptop wait for it to be quiet: beside a
GPU training a run spread up to fourfold, one core's `Forward` alone holding,
1,683 frames a second (five runs, 1,626 to 1,764). The table is the shapes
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

A cell net's stream splits each layer over the cores, a frame's three cells a
unit and a goroutine at least `splitWork`: four cores run cell128 at 966 frames
a second (above). What is left: at cell32 the inputs' and the heads' copies and
the regions' averages stay on one goroutine, 55 µs a frame, a third of four
cores' time; chunks of 64 frames, a write a step, ran four cores 11% faster at
cell32 and 6% at cell128 for 6 and 16 MB more a stream, a step of near at
cell128 touching 5.6 MB where 16 frames touch 3.1, against the laptop's 6 MB
L3; and a transformer's write, which hands four cores eleven frames of 43 each,
7760 frames a second against `Forward`'s 12490 over 512, loses its third
unmeasured.

### Make the cell net's pass cheaper

- Priority: P2
- Affected files: `cells.go` (`conv.run`), `kernel_*`

`dots` loads a weight row once for three cells' patches, each sum `dot`'s to
the bit. At cell128 on one Xeon core the profile gave `dot` 90%, near 32%, the
long three 42%, wide 15% and the cells 8%, and gives the kernel 88%, the
patches' copies 4% and a row's GELU 2%; three weight rows against one patch
ran 196 frames a second. What is left: the laptop's reading. Its L1 of 32 KB
does not hold near's three patches, 32 KB: reading a frame's rows in place
would hold them in 18 KB where a span is a multiple of 32 floats (near and
long). Its two load ports run the kernel's 16 loads a 12 multiply-adds of
eight at 1.5 a cycle: two weight rows against three patches in two passes over
the row, each half of `dot`'s accumulators, load 10.

### Make a phone's cores beat one at 512 frames

- Priority: P3
- Affected files: `transformer.go` (`across`, `linear.apply`), `kernel_arm64.s`

On the Pixel the nine cores trail one over `BenchmarkForward`'s 512 frames, and
four only draw level. Unmeasured: the A510s' share of a layer's blocks, the
shared caches the cores' weight reads contend for, and the clock a phone holds
with every core busy. A kernel keeping a weight row in registers across a
block's frames cuts the reads again.

### Spread a layer norm over the cores

- Priority: P3
- Affected files: `transformer.go` (`layerNorm.apply`)

A layer norm runs a call's frames on one core, in `Forward` and in a stream's
write, while the layers beside it run across them: on four cores the norms
held 0.41 s of a 4.3 s profile of the frame model plain and with a
convolution of 15 frames, which adds two a block and costs 22% of the frames
a second on four cores against 19% on one. A frame's norm is its own, so
`across` over the frames moves no bit.

### Run a batch of sequences in one call

- Priority: P3
- Affected files: `transformer.go` (`Forward`, `linear.apply`)

A `Model` holds no scratch and `Forward` allocates its buffers each call, so
goroutines over sequences work today, each reading every weight on its own. A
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
