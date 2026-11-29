#include "textflag.h"

// func dotNEON(s float32, a, b *float32, n int) float32
TEXT ·dotNEON(SB), NOSPLIT, $0-36
	FMOVS s+0(FP), F0 // s in lane 0, the rest zero
	MOVD  a+8(FP), R0
	MOVD  b+16(FP), R1
	MOVD  n+24(FP), R2
	VEOR  V1.B16, V1.B16, V1.B16
	VEOR  V2.B16, V2.B16, V2.B16
	VEOR  V3.B16, V3.B16, V3.B16

wide:
	CMP    $16, R2
	BLT    one
	VLD1.P 64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R1), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V4.S4, V8.S4, V0.S4
	VFMLA  V5.S4, V9.S4, V1.S4
	VFMLA  V6.S4, V10.S4, V2.S4
	VFMLA  V7.S4, V11.S4, V3.S4
	SUB    $16, R2
	B      wide

one:
	CMP    $4, R2
	BLT    fold
	VLD1.P 16(R0), [V4.S4]
	VLD1.P 16(R1), [V8.S4]
	VFMLA  V4.S4, V8.S4, V0.S4
	SUB    $4, R2
	B      one

fold:
	VFADD  V1.S4, V0.S4, V0.S4
	VFADD  V3.S4, V2.S4, V2.S4
	VFADD  V2.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4

tail:
	CBZ     R2, done
	FMOVS.P 4(R0), F4
	FMOVS.P 4(R1), F8
	FMADDS  F8, F0, F4, F0
	SUB     $1, R2
	B       tail

done:
	FMOVS F0, ret+32(FP)
	RET

// func axpyNEON(w float32, x, y *float32, n int)
TEXT ·axpyNEON(SB), NOSPLIT, $0-32
	FMOVS w+0(FP), F0
	VDUP  V0.S[0], V1.S4
	MOVD  x+8(FP), R0
	MOVD  y+16(FP), R1
	MOVD  n+24(FP), R2

wide:
	CMP    $16, R2
	BLT    one
	VLD1.P 64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1   (R1), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V1.S4, V4.S4, V8.S4
	VFMLA  V1.S4, V5.S4, V9.S4
	VFMLA  V1.S4, V6.S4, V10.S4
	VFMLA  V1.S4, V7.S4, V11.S4
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R1)
	SUB    $16, R2
	B      wide

one:
	CMP    $4, R2
	BLT    tail
	VLD1.P 16(R0), [V4.S4]
	VLD1   (R1), [V8.S4]
	VFMLA  V1.S4, V4.S4, V8.S4
	VST1.P [V8.S4], 16(R1)
	SUB    $4, R2
	B      one

tail:
	CBZ     R2, done
	FMOVS.P 4(R0), F4
	FMOVS   (R1), F8
	FMADDS  F4, F8, F0, F8
	FMOVS.P F8, 4(R1)
	SUB     $1, R2
	B       tail

done:
	RET

// FOLD sums a dot's four accumulators into the low lane of the first, as dotNEON's fold
#define FOLD(v0, v1, v2, v3) \
	VFADD  v1, v0, v0 \
	VFADD  v3, v2, v2 \
	VFADD  v2, v0, v0 \
	VFADDP v0, v0, v0 \
	VFADDP v0, v0, v0

// func dots3NEON(b, w, x *float32, k, rows int, y *float32)
// y[o], y[rows+o] and y[2·rows+o] are dot(b[o], w's row o, x's rows 0, 1 and 2),
// rows of k, each summed as dotNEON sums it: a load of w serves the three
TEXT ·dots3NEON(SB), NOSPLIT, $0-48
	MOVD b+0(FP), R0
	MOVD w+8(FP), R1
	MOVD x+16(FP), R2
	MOVD k+24(FP), R3
	MOVD rows+32(FP), R4
	MOVD y+40(FP), R5
	LSL  $2, R3, R6 // a row of x
	LSL  $2, R4, R7 // a row of y

row:
	MOVD  R2, R8
	ADD   R6, R8, R9
	ADD   R6, R9, R10
	MOVD  R3, R11
	FMOVS (R0), F0 // b[o] in lane 0 of each first sum, the rest zero
	FMOVS (R0), F4
	FMOVS (R0), F8
	VEOR  V1.B16, V1.B16, V1.B16
	VEOR  V2.B16, V2.B16, V2.B16
	VEOR  V3.B16, V3.B16, V3.B16
	VEOR  V5.B16, V5.B16, V5.B16
	VEOR  V6.B16, V6.B16, V6.B16
	VEOR  V7.B16, V7.B16, V7.B16
	VEOR  V9.B16, V9.B16, V9.B16
	VEOR  V10.B16, V10.B16, V10.B16
	VEOR  V11.B16, V11.B16, V11.B16

wide:
	CMP    $16, R11
	BLT    one
	VLD1.P 64(R1), [V16.S4, V17.S4, V18.S4, V19.S4]
	VLD1.P 64(R8), [V20.S4, V21.S4, V22.S4, V23.S4]
	VLD1.P 64(R9), [V24.S4, V25.S4, V26.S4, V27.S4]
	VFMLA  V16.S4, V20.S4, V0.S4
	VFMLA  V17.S4, V21.S4, V1.S4
	VFMLA  V18.S4, V22.S4, V2.S4
	VFMLA  V19.S4, V23.S4, V3.S4
	VLD1.P 64(R10), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA  V16.S4, V24.S4, V4.S4
	VFMLA  V17.S4, V25.S4, V5.S4
	VFMLA  V18.S4, V26.S4, V6.S4
	VFMLA  V19.S4, V27.S4, V7.S4
	VFMLA  V16.S4, V20.S4, V8.S4
	VFMLA  V17.S4, V21.S4, V9.S4
	VFMLA  V18.S4, V22.S4, V10.S4
	VFMLA  V19.S4, V23.S4, V11.S4
	SUB    $16, R11
	B      wide

one:
	CMP    $4, R11
	BLT    fold
	VLD1.P 16(R1), [V16.S4]
	VLD1.P 16(R8), [V20.S4]
	VLD1.P 16(R9), [V21.S4]
	VLD1.P 16(R10), [V22.S4]
	VFMLA  V16.S4, V20.S4, V0.S4
	VFMLA  V16.S4, V21.S4, V4.S4
	VFMLA  V16.S4, V22.S4, V8.S4
	SUB    $4, R11
	B      one

fold:
	FOLD(V0.S4, V1.S4, V2.S4, V3.S4)
	FOLD(V4.S4, V5.S4, V6.S4, V7.S4)
	FOLD(V8.S4, V9.S4, V10.S4, V11.S4)

tail:
	CBZ     R11, store
	FMOVS.P 4(R1), F16
	FMOVS.P 4(R8), F20
	FMOVS.P 4(R9), F21
	FMOVS.P 4(R10), F22
	FMADDS  F20, F0, F16, F0
	FMADDS  F21, F4, F16, F4
	FMADDS  F22, F8, F16, F8
	SUB     $1, R11
	B       tail

store:
	FMOVS F0, (R5)
	ADD   R7, R5, R12
	FMOVS F4, (R12)
	ADD   R7, R12, R12
	FMOVS F8, (R12)
	ADD   $4, R0
	ADD   $4, R5
	SUB   $1, R4
	CBNZ  R4, row
	RET

// STEP is one of a polynomial's: p·d, rounded, plus the next coefficient
#define STEP(d, p) \
	VFMUL   d, p, p          \
	VLD1R.P 4(R4), [V8.S4]   \
	VFADD   V8.S4, p, p

// func geluNEON(x *float32, n int, k *float32)
// gelu over n floats, a multiple of 4: no multiply fused with its add
TEXT ·geluNEON(SB), NOSPLIT, $0-24
	MOVD    x+0(FP), R0
	MOVD    n+8(FP), R2
	MOVD    k+16(FP), R3
	VEOR    V31.B16, V31.B16, V31.B16
	VLD1R.P 4(R3), [V30.S4]          // the tail's end
	VLD1R.P 4(R3), [V29.S4]          // the split

loop:
	CMP     $4, R2
	BLT     done
	MOVD    R3, R4                    // the pieces, read in order
	VLD1    (R0), [V0.S4]
	VFABS   V0.S4, V1.S4
	VFMIN   V30.S4, V1.S4, V1.S4      // a
	VFMIN   V29.S4, V1.S4, V2.S4      // a up to the split
	VFMAX   V29.S4, V1.S4, V3.S4      // a from the split
	VLD1R.P 4(R4), [V8.S4]
	VFSUB   V8.S4, V2.S4, V4.S4
	VLD1R.P 4(R4), [V6.S4]
	STEP(V4.S4, V6.S4)
	STEP(V4.S4, V6.S4)
	STEP(V4.S4, V6.S4)
	STEP(V4.S4, V6.S4)
	STEP(V4.S4, V6.S4)
	STEP(V4.S4, V6.S4)
	STEP(V4.S4, V6.S4)
	STEP(V4.S4, V6.S4)
	STEP(V4.S4, V6.S4)
	STEP(V4.S4, V6.S4)
	VFSUB   V2.S4, V29.S4, V2.S4
	VFMUL   V2.S4, V6.S4, V6.S4
	VLD1R.P 4(R4), [V8.S4]
	VFSUB   V8.S4, V3.S4, V4.S4
	VLD1R.P 4(R4), [V7.S4]
	STEP(V4.S4, V7.S4)
	STEP(V4.S4, V7.S4)
	STEP(V4.S4, V7.S4)
	STEP(V4.S4, V7.S4)
	STEP(V4.S4, V7.S4)
	STEP(V4.S4, V7.S4)
	STEP(V4.S4, V7.S4)
	STEP(V4.S4, V7.S4)
	STEP(V4.S4, V7.S4)
	STEP(V4.S4, V7.S4)
	VFSUB   V3.S4, V30.S4, V3.S4
	VFMUL   V3.S4, V7.S4, V7.S4
	VFADD   V6.S4, V7.S4, V6.S4       // the tail
	VFMUL   V1.S4, V6.S4, V6.S4
	VFMAX   V31.S4, V0.S4, V0.S4
	VFSUB   V6.S4, V0.S4, V0.S4
	VST1.P  [V0.S4], 16(R0)
	SUB     $4, R2
	B       loop

done:
	RET
