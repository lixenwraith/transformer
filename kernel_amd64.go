package transformer

// avx2FMA is whether the CPU has AVX2 and FMA and the OS saves the YMM registers;
// without them the plain loops run
var avx2FMA = hasAVX2FMA()

// dot is s plus a·b, a and b of one length
func dot(s float32, a, b []float32) float32 {
	if !avx2FMA || len(a) == 0 {
		return dotGeneric(s, a, b)
	}
	_ = b[len(a)-1]
	return dotAVX2(s, &a[0], &b[0], len(a))
}

// axpy adds w·x into y, x and y of one length
func axpy(w float32, x, y []float32) {
	if !avx2FMA || len(x) == 0 {
		axpyGeneric(w, x, y)
		return
	}
	_ = y[len(x)-1]
	axpyAVX2(w, &x[0], &y[0], len(x))
}

// geluWide takes the GELU of x's leading eights in place and returns how many
func geluWide(x []float32) int {
	n := len(x) &^ 7
	if !avx2FMA || n == 0 {
		return 0
	}
	geluAVX2(&x[0], n, &geluK[0])
	return n
}

// dotsWide runs dots over x's leading threes of rows in the kernel and returns how many
func dotsWide(b, w, x, y []float32) int {
	k, pairs := len(w)/len(b), len(b)/2
	n := len(x) / k / 3 * 3
	if !avx2FMA || n == 0 {
		return 0
	}
	_, _ = w[len(b)*k-1], y[n*len(b)-1]
	for q := 0; q < n; q += 3 {
		if pairs > 0 {
			dots3AVX2(&b[0], &w[0], &x[q*k], k, pairs, len(b), &y[q*len(b)])
		}
		for o := 2 * pairs; o < len(b); o++ { // an odd count's last
			for p := q; p < q+3; p++ {
				y[p*len(b)+o] = dotAVX2(b[o], &w[o*k], &x[p*k], k)
			}
		}
	}
	return n
}

func hasAVX2FMA() bool {
	const fma, osxsave, avx, avx2, xmmYmm = 1 << 12, 1 << 27, 1 << 28, 1 << 5, 6
	if top, _, _, _ := cpuid(0, 0); top < 7 {
		return false
	}
	_, _, c, _ := cpuid(1, 0)
	if c&(fma|osxsave|avx) != fma|osxsave|avx || xgetbv()&xmmYmm != xmmYmm {
		return false
	}
	_, b, _, _ := cpuid(7, 0)
	return b&avx2 != 0
}

func cpuid(leaf, sub uint32) (a, b, c, d uint32)

func xgetbv() uint32

//go:noescape
func dotAVX2(s float32, a, b *float32, n int) float32

//go:noescape
func axpyAVX2(w float32, x, y *float32, n int)

//go:noescape
func geluAVX2(x *float32, n int, k *float32)

//go:noescape
func dots3AVX2(b, w, x *float32, k, pairs, rows int, y *float32)
