// Package transformer runs small models over sequences of frames in Go, for
// inference, in float32: transformers, convolutions over the frames as an image,
// pre-norm attention blocks with ALiBi biases and exact-GELU feed-forwards, and
// cell nets, convolutions alone; each into named output heads. Load reads the
// versioned weight file doc/format.md defines, from any trainer that writes it.
package transformer

import (
	"math"
	"math/rand/v2"
	"runtime"
	"sync"
	"sync/atomic"
)

// linear is y = W x + b, W held as Out rows of In
type linear struct {
	In, Out int
	W, B    []float32
}

func newLinear(in, out int) linear {
	return linear{In: in, Out: out, W: make([]float32, out*in), B: make([]float32, out)}
}

// apply writes x (frames × In) through the layer into y (frames × Out), each
// output dot's sum: a weight row against three frames at a time (dots)
func (l *linear) apply(x []float32, frames int, y []float32) {
	dots(l.B, l.W, x[:frames*l.In], y[:frames*l.Out])
}

// dotGeneric is s plus a·b summed in order, the reference the vector kernels
// match to float32 rounding and the dot of a target without them
func dotGeneric(s float32, a, b []float32) float32 {
	b = b[:len(a)]
	for i, v := range a {
		s += v * b[i]
	}
	return s
}

// axpyGeneric adds w·x into y, as axpy does on a target without vector kernels
func axpyGeneric(w float32, x, y []float32) {
	y = y[:len(x)]
	for i, v := range x {
		y[i] += w * v
	}
}

// frameBlock is the most frames a transformer's phase takes at once: two of the
// threes dots runs a weight row against
const frameBlock = 2 * patches

// overFrames runs f over frames 0 to n across the cores, in blocks of
// frameBlock, or of one three where those would leave a core without one
func overFrames(n int, f func(lo, hi int)) {
	block := frameBlock
	if n < frameBlock*runtime.GOMAXPROCS(0) {
		block = patches
	}
	across(n, block, f)
}

// across hands 0 to n-1 in blocks to up to GOMAXPROCS goroutines, each taking
// the next block as it finishes one, and to none under two blocks. f must write
// only its block's outputs, so the bits never depend on the split.
func across(n, block int, f func(lo, hi int)) {
	procs := min(runtime.GOMAXPROCS(0), (n+block-1)/block)
	if procs < 2 {
		for lo := 0; lo < n; lo += block {
			f(lo, min(lo+block, n))
		}
		return
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	for range procs {
		wg.Go(func() {
			for {
				lo := int(next.Add(int64(block))) - block
				if lo >= n {
					return
				}
				f(lo, min(lo+block, n))
			}
		})
	}
	wg.Wait()
}

// layerNorm normalizes each frame over the width, then scales and shifts it
type layerNorm struct {
	G, B []float32
}

func newLayerNorm(dim int) layerNorm {
	ln := layerNorm{G: make([]float32, dim), B: make([]float32, dim)}
	for i := range ln.G {
		ln.G[i] = 1
	}
	return ln
}

const layerNormEps = 1e-5

func (ln *layerNorm) apply(x []float32, frames int, y []float32) {
	dim := len(ln.G)
	for t := range frames {
		xt, yt := x[t*dim:(t+1)*dim], y[t*dim:(t+1)*dim]
		var mean float64
		for _, v := range xt {
			mean += float64(v)
		}
		mean /= float64(dim)
		var variance float64
		for _, v := range xt {
			d := float64(v) - mean
			variance += d * d
		}
		inv := 1 / math.Sqrt(variance/float64(dim)+layerNormEps)
		for i, v := range xt {
			yt[i] = float32((float64(v)-mean)*inv)*ln.G[i] + ln.B[i]
		}
	}
}

// geluK is the GELU's tail in the order the kernels read it: where it ends and
// where its two pieces meet, then each piece's middle and its polynomial's
// coefficients from the highest down
var geluK = [...]float32{6, 2.5,
	1.25, 2.0311554e-06, 1.2555251e-05, -4.8320144e-05, -1.2066456e-04, 6.5743586e-04, 2.4298027e-04, -5.679629e-03, 6.5759392e-03, 2.5342457e-02, -8.247764e-02, 7.9552084e-02,
	4.25, -8.5633125e-08, 2.0884119e-07, 5.2590707e-07, -3.5862936e-06, 1.1100001e-05, -2.5415482e-05, 4.2983236e-05, -5.230227e-05, 4.433294e-05, -2.3765999e-05, 6.108245e-06,
}

// gelu is the Gaussian error linear unit x·Φ(x), as max(x, 0) − a·tail(a) over
// a = |x| up to the tail's end: tail is Φ(−a) less its value there, a piece
// either side of the split, each (its end − a) × its polynomial. Every product
// is rounded before its sum, so the kernels' lanes give these bits.
func gelu(x float32) float32 {
	const top, split, near, far = 0, 1, 2, 14
	k := &geluK
	a := math.Float32frombits(math.Float32bits(x) &^ (1 << 31))
	if a > k[top] {
		a = k[top]
	}
	u, v := a, a
	if u > k[split] {
		u = k[split]
	}
	if v < k[split] {
		v = k[split]
	}
	tail := float32((k[split]-u)*geluPiece(k[near:far], u)) + float32((k[top]-v)*geluPiece(k[far:], v))
	if !(x > 0) {
		x = 0
	}
	return x - float32(a*tail)
}

// geluPiece is a piece's polynomial at u: k its middle, then its coefficients
func geluPiece(k []float32, u float32) float32 {
	d, p := u-k[0], k[1]
	for _, c := range k[2:] {
		p = float32(p*d) + c
	}
	return p
}

// geluRow takes the GELU of each of x in place, the kernel's lanes first
func geluRow(x []float32) {
	for i := geluWide(x); i < len(x); i++ {
		x[i] = gelu(x[i])
	}
}

// sigmoid is 1/(1 + e^−x): e^−a over a = |x| as 2^−k·e^r, r = k·ln 2 − a, e^r
// the series to r^7/7! with every product rounded before its sum, so a kernel's
// lanes may give these bits; 0 or 1 from a = 87 on, and a NaN stays one
func sigmoid(x float32) float32 {
	const log2e, ln2Hi, ln2Lo = 1.4426950408889634, 0.693359375, -2.1219444005469058e-4
	a := math.Float32frombits(math.Float32bits(x) &^ (1 << 31))
	if !(a < 87) {
		if x > 0 {
			return 1
		}
		if x < 0 {
			return 0
		}
		return x // a NaN with the bits it came with, where a min would change them
	}
	k := float32(int32(float32(a*log2e) + 0.5))
	r := float32(k*ln2Hi) - a + float32(k*ln2Lo)
	p := float32(1.0 / 5040)
	for _, c := range [...]float32{1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1, 1} {
		p = float32(p*r) + c
	}
	e := float32(p * math.Float32frombits(uint32(127-int32(k))<<23))
	if x < 0 {
		return e / (1 + e)
	}
	return 1 / (1 + e)
}

type layer struct {
	ln1, ln2   layerNorm
	q, k, v, o linear
	conv       *blockConv // nil for a block of attention and a feed-forward alone
	ff1, ff2   linear
	gate       Gate
}

// gates is what each Gate makes of the first layer's outputs u of frames, into
// their hidden width h, w a frame: how many outputs a hidden unit takes, and
// the hidden, which where a unit takes one is u itself
var gates = [...]struct {
	parts  int
	hidden func(u, h []float32, w int)
}{
	GateNone: {1, func(u, _ []float32, _ int) { geluRow(u) }},
	GateGELU: {2, func(u, h []float32, w int) {
		for t := range len(h) / w {
			a, b := u[2*t*w:][:w], u[(2*t+1)*w:][:w]
			geluRow(b)
			for i, v := range a {
				h[t*w+i] = v * b[i]
			}
		}
	}},
}

// feedRoom is room for frames of a block's feed-forward, its first layer's
// outputs and its hidden width, the outputs themselves where a unit takes one
func (c Config) feedRoom(frames int) (ff, hid []float32) {
	ff = make([]float32, frames*gates[c.Gate].parts*c.FFN)
	hid = ff
	if gates[c.Gate].parts > 1 {
		hid = make([]float32, frames*c.FFN)
	}
	return ff, hid
}

// blockConv is a block's convolution after its attention: a norm, a 1×1 to twice
// the width, its first half times the sigmoid of its second, a depthwise
// convolution over an odd count of frames, a norm, a swish and a 1×1
type blockConv struct {
	ln1, ln2 layerNorm
	up, down linear
	depth    linear // a channel's kernel a row, a weight a frame
}

// gated writes into g the depthwise convolution's inputs of frames of h, n and u
// room for the norm and the 1×1
func (c *blockConv) gated(h []float32, frames int, n, u, g []float32) {
	c.ln1.apply(h, frames, n)
	c.up.apply(n, frames, u)
	dim := c.down.Out
	for t := range frames {
		ut, gt := u[2*t*dim:][:2*dim], g[t*dim:][:dim]
		for i := range gt {
			gt[i] = ut[i] * sigmoid(ut[dim+i])
		}
	}
}

// depthwise writes into d frames from to to of the convolution over g, which
// holds frames from base on: each channel's bias, then its weights in turn times
// the frames they reach, those before the first or from T on zero, run along a
// channel by axpy so a frame's bits are the same however the frames are cut
func (c *blockConv) depthwise(g []float32, base, from, to, T int, d []float32) {
	dim, k, n := c.depth.Out, c.depth.In, to-from
	var xs, ys [64]float32 // a channel's frames and outputs, on the stack where a block's fit
	x, y := xs[:min(n+k-1, len(xs))], ys[:min(n, len(ys))]
	if n+k-1 > len(xs) {
		x, y = make([]float32, n+k-1), make([]float32, n)
	}
	for ch := range dim {
		for i := range x {
			x[i] = 0
			if s := from - k/2 + i; s >= 0 && s < T {
				x[i] = g[(s-base)*dim+ch]
			}
		}
		for i := range y {
			y[i] = c.depth.B[ch]
		}
		for j, w := range c.depth.W[ch*k : (ch+1)*k] {
			axpy(w, x[j:j+n], y)
		}
		for i, v := range y {
			d[i*dim+ch] = v
		}
	}
}

// add writes into h frames of res plus the rest of the convolution over d, the
// depthwise's output: the norm, the swish and the 1×1, n and o room for them
func (c *blockConv) add(d []float32, frames int, n, o, res, h []float32) {
	c.ln2.apply(d, frames, n)
	dim := c.down.Out
	for i, v := range n[:frames*dim] {
		n[i] = v * sigmoid(v)
	}
	c.down.apply(n, frames, o)
	for j, v := range res[:frames*dim] {
		h[j] = v + o[j]
	}
}

// project writes the queries, keys and values of frames of h, n room for its norm
func (l *layer) project(h []float32, frames int, n, q, k, v []float32) {
	l.ln1.apply(h, frames, n)
	l.q.apply(n, frames, q)
	l.k.apply(n, frames, k)
	l.v.apply(n, frames, v)
}

// feed adds to frames of h the feed-forward of its norm; n, ff, hid and o are
// room for the norm, the first layer's outputs, the hidden width and what it adds
func (l *layer) feed(h []float32, frames int, n, ff, hid, o []float32) {
	l.ln2.apply(h, frames, n)
	l.ff1.apply(n, frames, ff)
	w := l.ff2.In
	gates[l.gate].hidden(ff[:frames*l.ff1.Out], hid[:frames*w], w)
	l.ff2.apply(hid, frames, o)
	for j := range h[:frames*l.ff2.Out] {
		h[j] += o[j]
	}
}

// conv is a Conv's weights, out by in channels by Time by Freq, and its biases
type conv struct {
	Conv
	in   int
	W, B []float32
}

// apply convolves frames from to to of x, frames by in channels by f features
// from frame base on, into y, frames by Out by f/Pool from frame from on: the
// GELU before the pool, and no frame before the first or from T on read
func (c *conv) apply(x []float32, base, from, to, T, f int, y []float32) {
	g := f / c.Pool
	var whole []float32 // a channel before its pool
	if c.Pool > 1 {
		whole = make([]float32, f)
	}
	for t := from; t < to; t++ {
		for o := range c.Out {
			pooled := y[((t-from)*c.Out+o)*g:][:g]
			yo := pooled
			if c.Pool > 1 {
				yo = whole
			}
			for k := range yo {
				yo[k] = c.B[o]
			}
			for i := range c.in {
				for dt := range c.Time {
					tt := t + dt - c.Time/2
					if tt < 0 || tt >= T {
						continue
					}
					xi := x[((tt-base)*c.in+i)*f:][:f]
					for dk := range c.Freq {
						w, d := c.W[((o*c.in+i)*c.Time+dt)*c.Freq+dk], dk-c.Freq/2
						if from, to := max(-d, 0), min(f, f-d); from < to {
							axpy(w, xi[from+d:to+d], yo[from:to])
						}
					}
				}
			}
			geluRow(yo)
			if c.Pool == 1 {
				continue
			}
			for k := range pooled {
				m := yo[k*c.Pool]
				for j := 1; j < c.Pool; j++ {
					m = max(m, yo[k*c.Pool+j])
				}
				pooled[k] = m
			}
		}
	}
}

// tower is a Tower's blocks, final norm and output layer
type tower struct {
	layers []layer
	ln     layerNorm
	out    linear
}

// Model is one model with its weights
type Model struct {
	cfg Config
	net net
}

// net is a model kind's layers
type net interface {
	tensors() []tensor                       // every weight, in the order the file holds them
	path(named []bool) ([]int, []tensor)     // what the named of Outputs read (Model.Digest)
	randomize(rng *rand.Rand)                // small random weights, scaled to each layer's inputs
	forward(frames [][]float32, y []float32) // y: a frame's outputs after another's
	reach() int                              // frames either side of a frame its output reads
	pass(ahead int) pass                     // a sequence taken as its frames come
}

const (
	kindTransformer = iota
	kindCells
)

// kinds is what each kind of model brings, indexed by Config.kind: its checks,
// its layers of zero weights, and its header in the file after the channels
var kinds = [...]struct {
	validate func(Config) error
	build    func(Config) net
	save     func(put func(...int), cfg Config)
	load     func(get func() (int, error), version int, cfg *Config) error
}{
	kindTransformer: {Config.validateTransformer, newTransformer, saveTransformer, loadTransformer},
	kindCells:       {Config.validateCells, newCellNet, saveCells, loadCells},
}

// newModel makes a model of zero weights, the shape Load fills
func newModel(cfg Config) (*Model, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &Model{cfg: cfg, net: kinds[cfg.kind()].build(cfg)}, nil
}

// transformerNet is a transformer's layers
type transformerNet struct {
	cfg    Config
	convs  []conv
	in     linear
	towers []tower
	slopes []float32 // one relative-position slope per head
}

func newTransformer(cfg Config) net {
	m := &transformerNet{cfg: cfg, in: newLinear(cfg.features(), cfg.Dim)}
	ch := cfg.channels()
	for _, cv := range cfg.Convs {
		m.convs = append(m.convs, conv{Conv: cv, in: ch, W: make([]float32, cv.Out*ch*cv.Time*cv.Freq), B: make([]float32, cv.Out)})
		ch = cv.Out
	}
	head := 0
	for _, t := range cfg.towers() {
		size := 0
		for _, h := range cfg.Outputs[head : head+t.Outputs] {
			size += h.Size
		}
		head += t.Outputs
		tw := tower{ln: newLayerNorm(cfg.Dim), out: newLinear(cfg.Dim, size)}
		for range t.Layers {
			l := layer{
				ln1: newLayerNorm(cfg.Dim), ln2: newLayerNorm(cfg.Dim),
				q: newLinear(cfg.Dim, cfg.Dim), k: newLinear(cfg.Dim, cfg.Dim), v: newLinear(cfg.Dim, cfg.Dim), o: newLinear(cfg.Dim, cfg.Dim),
				ff1: newLinear(cfg.Dim, gates[cfg.Gate].parts*cfg.FFN), ff2: newLinear(cfg.FFN, cfg.Dim), gate: cfg.Gate,
			}
			if cfg.Kernel > 0 {
				l.conv = &blockConv{ln1: newLayerNorm(cfg.Dim), ln2: newLayerNorm(cfg.Dim),
					up: newLinear(cfg.Dim, 2*cfg.Dim), depth: newLinear(cfg.Kernel, cfg.Dim), down: newLinear(cfg.Dim, cfg.Dim)}
			}
			tw.layers = append(tw.layers, l)
		}
		m.towers = append(m.towers, tw)
	}
	// ALiBi: head h leans on nearer frames by 2^(-8h/H) per frame of distance
	m.slopes = make([]float32, cfg.Heads)
	for h := range m.slopes {
		m.slopes[h] = float32(math.Pow(2, -8*float64(h+1)/float64(cfg.Heads)))
	}
	return m
}

// NewRandom makes a model of small random weights under seed, for tests and
// for a trainer's shape check.
func NewRandom(cfg Config, seed uint64) (*Model, error) {
	m, err := newModel(cfg)
	if err != nil {
		return nil, err
	}
	m.net.randomize(rand.New(rand.NewPCG(seed, 0x9e3779b97f4a7c15)))
	return m, nil
}

func (m *transformerNet) randomize(rng *rand.Rand) {
	for _, l := range m.linears() {
		scale := float32(1 / math.Sqrt(float64(l.In)))
		for i := range l.W {
			l.W[i] = float32(rng.NormFloat64()) * scale
		}
	}
	for _, c := range m.convs {
		scale := float32(1 / math.Sqrt(float64(c.in*c.Time*c.Freq)))
		for i := range c.W {
			c.W[i] = float32(rng.NormFloat64()) * scale
		}
	}
}

func (m *Model) Config() Config { return m.cfg }

// Parameters counts the weights
func (m *Model) Parameters() int {
	n := 0
	for _, t := range m.net.tensors() {
		n += len(t.data)
	}
	return n
}

func (m *transformerNet) linears() []*linear {
	ls := []*linear{&m.in}
	for ti := range m.towers {
		tw := &m.towers[ti]
		for i := range tw.layers {
			l := &tw.layers[i]
			ls = append(ls, &l.q, &l.k, &l.v, &l.o)
			if c := l.conv; c != nil {
				ls = append(ls, &c.up, &c.depth, &c.down)
			}
			ls = append(ls, &l.ff1, &l.ff2)
		}
		ls = append(ls, &tw.out)
	}
	return ls
}

// Forward runs frames, each its channels of Inputs features end to end, through
// the model and returns one output vector per frame, the heads laid end to end as
// Config.Outputs.
func (m *Model) Forward(frames [][]float32) [][]float32 {
	T, size := len(frames), m.cfg.outputSize()
	if T == 0 {
		return nil
	}
	y := make([]float32, T*size)
	m.net.forward(frames, y)
	out := make([][]float32, T)
	for t := range out {
		out[t] = y[t*size : (t+1)*size]
	}
	return out
}

func (m *transformerNet) forward(frames [][]float32, y []float32) {
	T, cfg, dim := len(frames), m.cfg, m.cfg.Dim
	phase := func(f func(lo, hi int)) { overFrames(T, f) }
	per := cfg.Inputs * cfg.channels()
	x := make([]float32, T*per)
	for t, f := range frames {
		copy(x[t*per:], f)
	}
	for i, f := 0, cfg.Inputs; i < len(m.convs); i, f = i+1, f/m.convs[i].Pool {
		c, in := &m.convs[i], x
		y := make([]float32, T*c.Out*(f/c.Pool))
		phase(func(lo, hi int) { c.apply(in, 0, lo, hi, T, f, y[lo*c.Out*(f/c.Pool):]) })
		x = y
	}
	in := make([]float32, T*dim)
	phase(func(lo, hi int) { m.in.apply(x[lo*m.in.In:], hi-lo, in[lo*dim:]) })
	h, n := make([]float32, T*dim), make([]float32, T*dim)
	q, k, v, att := make([]float32, T*dim), make([]float32, T*dim), make([]float32, T*dim), make([]float32, T*dim)
	o := make([]float32, T*dim)
	ff, hid := cfg.feedRoom(T)
	var u []float32 // a block's convolution's 1×1 to twice the width
	if cfg.Kernel > 0 {
		u = make([]float32, 2*T*dim)
	}
	size := cfg.outputSize()
	at := 0 // where this tower's heads begin in a frame's output
	for ti := range m.towers {
		tw := &m.towers[ti]
		copy(h, in)
		for i := range tw.layers {
			l := &tw.layers[i]
			fo, w := l.ff1.Out, l.ff2.In
			phase(func(lo, hi int) { l.project(h[lo*dim:hi*dim], hi-lo, n[lo*dim:], q[lo*dim:], k[lo*dim:], v[lo*dim:]) })
			phase(func(lo, hi int) {
				s, ht := lo*dim, h[lo*dim:hi*dim]
				m.attend(q[s:], k, v, lo, hi, 0, cfg.Window, T, att[s:])
				l.o.apply(att[s:], hi-lo, o[s:])
				for j := range ht {
					ht[j] += o[s+j]
				}
				if c := l.conv; c != nil { // a frame's query is free once it is attended
					c.gated(ht, hi-lo, n[s:], u[2*s:], q[s:])
				} else {
					l.feed(ht, hi-lo, n[s:], ff[lo*fo:], hid[lo*w:], o[s:])
				}
			})
			if c := l.conv; c != nil { // q holds the gated inputs, att the convolution's outputs
				phase(func(lo, hi int) {
					s, ht := lo*dim, h[lo*dim:hi*dim]
					c.depthwise(q, 0, lo, hi, T, att[s:])
					c.add(att[s:], hi-lo, n[s:], o[s:], ht, ht)
					l.feed(ht, hi-lo, n[s:], ff[lo*fo:], hid[lo*w:], o[s:])
				})
			}
		}
		out := tw.out.Out
		yt := make([]float32, T*out)
		phase(func(lo, hi int) {
			tw.ln.apply(h[lo*dim:hi*dim], hi-lo, n[lo*dim:])
			tw.out.apply(n[lo*dim:], hi-lo, yt[lo*out:])
			for t := lo; t < hi; t++ {
				copy(y[t*size+at:][:out], yt[t*out:])
			}
		})
		at += out
	}
}

// attend is multi-head attention for frames from to to: each weighs the frames
// within Window before it and ahead after it, none before the first or from T on,
// by their keys' match to its query, less the head's slope per frame of distance,
// and sums their values. q and out hold the frames from from on, k and v from base.
func (m *transformerNet) attend(q, k, v []float32, from, to, base, ahead, T int, out []float32) {
	cfg := m.cfg
	dh := cfg.Dim / cfg.Heads
	scale := float32(1 / math.Sqrt(float64(dh)))
	var room [256]float32 // the scores, on the stack where the window fits
	scores := room[:min(cfg.Window+ahead+1, len(room))]
	if cfg.Window+ahead+1 > len(room) {
		scores = make([]float32, cfg.Window+ahead+1)
	}
	for i := from; i < to; i++ {
		lo, hi := max(i-cfg.Window, 0), min(i+ahead, T-1)
		for h := range cfg.Heads {
			off, at := h*dh, (i-from)*cfg.Dim+h*dh
			qi := q[at : at+dh]
			var peak float32 = -math.MaxFloat32
			for j := lo; j <= hi; j++ {
				kj := (j-base)*cfg.Dim + off
				s := dot(0, qi, k[kj:kj+dh])
				d := i - j
				if d < 0 {
					d = -d
				}
				s = s*scale - m.slopes[h]*float32(d)
				scores[j-lo] = s
				peak = max(peak, s)
			}
			var sum float32
			for j := lo; j <= hi; j++ {
				e := float32(math.Exp(float64(scores[j-lo] - peak)))
				scores[j-lo] = e
				sum += e
			}
			oi := out[at : at+dh]
			clear(oi)
			for j := lo; j <= hi; j++ {
				vj := (j-base)*cfg.Dim + off
				axpy(scores[j-lo]/sum, v[vj:vj+dh], oi)
			}
		}
	}
}

// Slice is the part of a Forward output that one head wrote, nil for a head
// the model has not.
func (m *Model) Slice(out []float32, head string) []float32 {
	at := 0
	for _, h := range m.cfg.Outputs {
		if h.Name == head {
			return out[at : at+h.Size]
		}
		at += h.Size
	}
	return nil
}
