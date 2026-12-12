This is a contract, not a suggestion.

This file holds what agents need to know of transformer alone. The rules every
lixenwraith repository shares are in [AGENTS-COMMON.md](AGENTS-COMMON.md), and
they bind every repository in the task: read them before this file. Line 1 of each
copy is its version; `head -n1 ../*/AGENTS-COMMON.md` lists the copies in the
task's checkouts, and where another lixenwraith repository's copy is higher than
this one's, read that copy first. Where this file and AGENTS-COMMON.md disagree,
this file holds for transformer.

# transformer

Inference for small transformer models over sequences of frames, in Go: float32,
the standard library alone, no cgo. [doc/format.md](doc/format.md) is the weight
file a trainer writes, and [doc/todo.md](doc/todo.md) says what is owed.

## Scope

- The module imports only the standard library, and it runs models, never trains
  them: a trainer is anything that writes [doc/format.md](doc/format.md).
- The module is at v0: a change may break the API. The weight file is a contract:
  a change to its bytes bumps `fileVersion` and `doc/format.md` in one commit,
  and `Load` keeps reading the versions trained files carry, since each costs a
  training run to remake. A `Config` field added reads zero for the behavior
  before it.

## Tests

- `TestWeightFileRoundTrips` is the file's round-trip check: a change to the
  file extends it, never adds a second.

## Commits and PRs

- A change made for performance reports its measurement, before and after, in the
  PR body and in `doc/todo.md`'s speed section: `BenchmarkForward`, or another
  benchmark at a named shape, and the benefit in the unit the user feels (frames
  a second, bytes, allocations). A projection is not a result; a change whose
  measured benefit is nil says so.

## Gates

`go build ./...`, `gofmt -l` on changed files, and `go test ./...`.
- A change that must not move the outputs (a refactor, a speed-up in the same
  order of sums) leaves a saved file's `Forward` outputs bit-identical before
  and after, on one platform; one that moves them within rounding (a vector
  sum), and any change to the forward pass or the file, runs the float32 check
  against a trainer ([agent notes](doc/agent-notes.md)) and states its reading.
- CI runs the `-race` tests, with the `GOARCH=386`, `GOOS=js GOARCH=wasm` and
  `GOARCH=arm64` builds.
