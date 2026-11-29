#include "textflag.h"

// func dotAVX2(s float32, a, b *float32, n int) float32
TEXT ·dotAVX2(SB), NOSPLIT, $0-36
	VMOVSS s+0(FP), X0 // s in lane 0, the rest zero
	MOVQ   a+8(FP), AX
	MOVQ   b+16(FP), BX
	MOVQ   n+24(FP), CX
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3

wide:
	CMPQ        CX, $32
	JLT         one
	VMOVUPS     (AX), Y4
	VMOVUPS     32(AX), Y5
	VMOVUPS     64(AX), Y6
	VMOVUPS     96(AX), Y7
	VFMADD231PS (BX), Y4, Y0
	VFMADD231PS 32(BX), Y5, Y1
	VFMADD231PS 64(BX), Y6, Y2
	VFMADD231PS 96(BX), Y7, Y3
	ADDQ        $128, AX
	ADDQ        $128, BX
	SUBQ        $32, CX
	JMP         wide

one:
	CMPQ        CX, $8
	JLT         fold
	VMOVUPS     (AX), Y4
	VFMADD231PS (BX), Y4, Y0
	ADDQ        $32, AX
	ADDQ        $32, BX
	SUBQ        $8, CX
	JMP         one

fold:
	VADDPS       Y1, Y0, Y0
	VADDPS       Y3, Y2, Y2
	VADDPS       Y2, Y0, Y0
	VEXTRACTF128 $1, Y0, X1
	VADDPS       X1, X0, X0
	VHADDPS      X0, X0, X0
	VHADDPS      X0, X0, X0

tail:
	TESTQ       CX, CX
	JZ          done
	VMOVSS      (AX), X4
	VFMADD231SS (BX), X4, X0
	ADDQ        $4, AX
	ADDQ        $4, BX
	DECQ        CX
	JMP         tail

done:
	VMOVSS     X0, ret+32(FP)
	VZEROUPPER
	RET

// func axpyAVX2(w float32, x, y *float32, n int)
TEXT ·axpyAVX2(SB), NOSPLIT, $0-32
	VBROADCASTSS w+0(FP), Y0
	MOVQ         x+8(FP), AX
	MOVQ         y+16(FP), BX
	MOVQ         n+24(FP), CX

wide:
	CMPQ        CX, $32
	JLT         one
	VMOVUPS     (BX), Y1
	VMOVUPS     32(BX), Y2
	VMOVUPS     64(BX), Y3
	VMOVUPS     96(BX), Y4
	VFMADD231PS (AX), Y0, Y1
	VFMADD231PS 32(AX), Y0, Y2
	VFMADD231PS 64(AX), Y0, Y3
	VFMADD231PS 96(AX), Y0, Y4
	VMOVUPS     Y1, (BX)
	VMOVUPS     Y2, 32(BX)
	VMOVUPS     Y3, 64(BX)
	VMOVUPS     Y4, 96(BX)
	ADDQ        $128, AX
	ADDQ        $128, BX
	SUBQ        $32, CX
	JMP         wide

one:
	CMPQ        CX, $8
	JLT         tail
	VMOVUPS     (BX), Y1
	VFMADD231PS (AX), Y0, Y1
	VMOVUPS     Y1, (BX)
	ADDQ        $32, AX
	ADDQ        $32, BX
	SUBQ        $8, CX
	JMP         one

tail:
	TESTQ       CX, CX
	JZ          done
	VMOVSS      (BX), X1
	VFMADD231SS (AX), X0, X1
	VMOVSS      X1, (BX)
	ADDQ        $4, AX
	ADDQ        $4, BX
	DECQ        CX
	JMP         tail

done:
	VZEROUPPER
	RET

// FOLD sums a dot's four accumulators into the low lane of the first, as dotAVX2's fold
#define FOLD(y0, y1, y2, y3, x0, x1) \
	VADDPS       y1, y0, y0 \
	VADDPS       y3, y2, y2 \
	VADDPS       y2, y0, y0 \
	VEXTRACTF128 $1, y0, x1 \
	VADDPS       x1, x0, x0 \
	VHADDPS      x0, x0, x0 \
	VHADDPS      x0, x0, x0

// func dots3AVX2(b, w, x *float32, k, rows int, y *float32)
// y[o], y[rows+o] and y[2·rows+o] are dot(b[o], w's row o, x's rows 0, 1 and 2),
// rows of k, each summed as dotAVX2 sums it: a load of w serves the three
TEXT ·dots3AVX2(SB), NOSPLIT, $0-48
	MOVQ b+0(FP), SI
	MOVQ w+8(FP), AX
	MOVQ x+16(FP), R11
	MOVQ k+24(FP), R10
	MOVQ rows+32(FP), DX
	MOVQ y+40(FP), DI
	LEAQ (DX*4), R12  // a row of y
	LEAQ (R10*4), R13 // a row of x

row:
	MOVQ    R11, BX
	LEAQ    (BX)(R13*1), R8
	LEAQ    (R8)(R13*1), R9
	MOVQ    R10, CX
	VMOVSS  (SI), X0 // b[o] in lane 0 of each first sum, the rest zero
	VMOVAPS X0, X4
	VMOVAPS X0, X8
	VXORPS  Y1, Y1, Y1
	VXORPS  Y2, Y2, Y2
	VXORPS  Y3, Y3, Y3
	VXORPS  Y5, Y5, Y5
	VXORPS  Y6, Y6, Y6
	VXORPS  Y7, Y7, Y7
	VXORPS  Y9, Y9, Y9
	VXORPS  Y10, Y10, Y10
	VXORPS  Y11, Y11, Y11

wide:
	CMPQ        CX, $32
	JLT         one
	VMOVUPS     (AX), Y12
	VMOVUPS     32(AX), Y13
	VMOVUPS     64(AX), Y14
	VMOVUPS     96(AX), Y15
	VFMADD231PS (BX), Y12, Y0
	VFMADD231PS 32(BX), Y13, Y1
	VFMADD231PS 64(BX), Y14, Y2
	VFMADD231PS 96(BX), Y15, Y3
	VFMADD231PS (R8), Y12, Y4
	VFMADD231PS 32(R8), Y13, Y5
	VFMADD231PS 64(R8), Y14, Y6
	VFMADD231PS 96(R8), Y15, Y7
	VFMADD231PS (R9), Y12, Y8
	VFMADD231PS 32(R9), Y13, Y9
	VFMADD231PS 64(R9), Y14, Y10
	VFMADD231PS 96(R9), Y15, Y11
	ADDQ        $128, AX
	ADDQ        $128, BX
	ADDQ        $128, R8
	ADDQ        $128, R9
	SUBQ        $32, CX
	JMP         wide

one:
	CMPQ        CX, $8
	JLT         fold
	VMOVUPS     (AX), Y12
	VFMADD231PS (BX), Y12, Y0
	VFMADD231PS (R8), Y12, Y4
	VFMADD231PS (R9), Y12, Y8
	ADDQ        $32, AX
	ADDQ        $32, BX
	ADDQ        $32, R8
	ADDQ        $32, R9
	SUBQ        $8, CX
	JMP         one

fold:
	FOLD(Y0, Y1, Y2, Y3, X0, X1)
	FOLD(Y4, Y5, Y6, Y7, X4, X5)
	FOLD(Y8, Y9, Y10, Y11, X8, X9)

tail:
	TESTQ       CX, CX
	JZ          store
	VMOVSS      (AX), X12
	VFMADD231SS (BX), X12, X0
	VFMADD231SS (R8), X12, X4
	VFMADD231SS (R9), X12, X8
	ADDQ        $4, AX
	ADDQ        $4, BX
	ADDQ        $4, R8
	ADDQ        $4, R9
	DECQ        CX
	JMP         tail

store:
	VMOVSS X0, (DI)
	VMOVSS X4, (DI)(R12*1)
	VMOVSS X8, (DI)(R12*2)
	ADDQ   $4, SI
	ADDQ   $4, DI
	DECQ   DX
	JNZ    row
	VZEROUPPER
	RET

// func cpuid(leaf, sub uint32) (a, b, c, d uint32)
TEXT ·cpuid(SB), NOSPLIT, $0-24
	MOVL leaf+0(FP), AX
	MOVL sub+4(FP), CX
	CPUID
	MOVL AX, a+8(FP)
	MOVL BX, b+12(FP)
	MOVL CX, c+16(FP)
	MOVL DX, d+20(FP)
	RET

// func xgetbv() uint32
TEXT ·xgetbv(SB), NOSPLIT, $0-4
	MOVL   $0, CX
	XGETBV
	MOVL   AX, ret+0(FP)
	RET

// STEP is one of a polynomial's: p·d, rounded, plus the coefficient at off
#define STEP(off, d, p) \
	VMULPS       d, p, p    \
	VBROADCASTSS off(DX), Y8 \
	VADDPS       Y8, p, p

// func geluAVX2(x *float32, n int, k *float32)
// gelu over n floats, a multiple of 8: no multiply fused with its add, and the
// minima and maxima's operands in the order that keeps a NaN
TEXT ·geluAVX2(SB), NOSPLIT, $0-24
	MOVQ         x+0(FP), AX
	MOVQ         n+8(FP), CX
	MOVQ         k+16(FP), DX
	VPCMPEQD     Y15, Y15, Y15
	VPSRLD       $1, Y15, Y15 // every bit but the sign
	VXORPS       Y14, Y14, Y14
	VBROADCASTSS (DX), Y13    // the tail's end
	VBROADCASTSS 4(DX), Y12   // the split
	VBROADCASTSS 8(DX), Y11   // the near piece's middle
	VBROADCASTSS 56(DX), Y10  // the far piece's

loop:
	CMPQ         CX, $8
	JLT          done
	VMOVUPS      (AX), Y0
	VANDPS       Y15, Y0, Y1
	VMINPS       Y1, Y13, Y1  // a
	VMINPS       Y1, Y12, Y2  // a up to the split
	VMAXPS       Y1, Y12, Y3  // a from the split
	VSUBPS       Y11, Y2, Y4
	VBROADCASTSS 12(DX), Y6
	STEP(16, Y4, Y6)
	STEP(20, Y4, Y6)
	STEP(24, Y4, Y6)
	STEP(28, Y4, Y6)
	STEP(32, Y4, Y6)
	STEP(36, Y4, Y6)
	STEP(40, Y4, Y6)
	STEP(44, Y4, Y6)
	STEP(48, Y4, Y6)
	STEP(52, Y4, Y6)
	VSUBPS       Y2, Y12, Y2
	VMULPS       Y2, Y6, Y6
	VSUBPS       Y10, Y3, Y4
	VBROADCASTSS 60(DX), Y7
	STEP(64, Y4, Y7)
	STEP(68, Y4, Y7)
	STEP(72, Y4, Y7)
	STEP(76, Y4, Y7)
	STEP(80, Y4, Y7)
	STEP(84, Y4, Y7)
	STEP(88, Y4, Y7)
	STEP(92, Y4, Y7)
	STEP(96, Y4, Y7)
	STEP(100, Y4, Y7)
	VSUBPS       Y3, Y13, Y3
	VMULPS       Y3, Y7, Y7
	VADDPS       Y6, Y7, Y6   // the tail
	VMULPS       Y1, Y6, Y6
	VMAXPS       Y14, Y0, Y0  // max(x, 0), zero for a NaN
	VSUBPS       Y6, Y0, Y0
	VMOVUPS      Y0, (AX)
	ADDQ         $32, AX
	SUBQ         $8, CX
	JMP          loop

done:
	VZEROUPPER
	RET
