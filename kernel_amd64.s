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

// PAIR takes the eight floats at off of three patches into a sum each of two weight
// rows' outputs, a0 to a2 the first row's: a load of a patch serves both rows
#define PAIR(off, a0, a1, a2, a3, a4, a5) \
	VMOVUPS     off(AX)(DX*1), Y12  \
	VMOVUPS     off(BX)(DX*1), Y13  \
	VMOVUPS     off(R8)(DX*1), Y14  \
	VFMADD231PS Y14, Y12, a0        \
	VFMADD231PS Y14, Y13, a3        \
	VMOVUPS     off(R9)(DX*1), Y14  \
	VFMADD231PS Y14, Y12, a1        \
	VFMADD231PS Y14, Y13, a4        \
	VMOVUPS     off(R11)(DX*1), Y14 \
	VFMADD231PS Y14, Y12, a2        \
	VFMADD231PS Y14, Y13, a5

// SUM folds an output's four sums into x, a's low lane, in dotAVX2's order: the
// first two lie on the stack, a and b are the last
#define SUM(a, b, first, second, x, t) \
	VADDPS       b, a, a          \
	VMOVUPS      first(SP), Y12   \
	VADDPS       second(SP), Y12, Y12 \
	VADDPS       a, Y12, a        \
	VEXTRACTF128 $1, a, t         \
	VADDPS       t, x, x          \
	VHADDPS      x, x, x          \
	VHADDPS      x, x, x

// func dots3AVX2(b, w, x *float32, k, pairs, rows int, y *float32)
// y[o], y[rows+o] and y[2·rows+o] are dot(b[o], w's row o, x's rows 0, 1 and 2),
// rows of k, for the first 2·pairs rows of w, two at a time. The registers hold
// two of each output's four sums, so the row is run twice, half its floats each.
TEXT ·dots3AVX2(SB), NOSPLIT, $384-56
	MOVQ b+0(FP), SI
	MOVQ w+8(FP), AX
	MOVQ x+16(FP), R8
	MOVQ k+24(FP), R10
	MOVQ pairs+32(FP), R12
	MOVQ y+48(FP), DI
	LEAQ (R8)(R10*4), R9
	LEAQ (R9)(R10*4), R11

pair:
	LEAQ    (AX)(R10*4), BX
	VMOVSS  (SI), X0
	VMOVAPS X0, X1
	VMOVAPS X0, X2
	VMOVSS  4(SI), X3
	VMOVAPS X3, X4
	VMOVAPS X3, X5
	VXORPS  Y6, Y6, Y6
	VXORPS  Y7, Y7, Y7
	VXORPS  Y8, Y8, Y8
	VXORPS  Y9, Y9, Y9
	VXORPS  Y10, Y10, Y10
	VXORPS  Y11, Y11, Y11
	XORQ    DX, DX
	MOVQ    R10, CX

first:
	CMPQ CX, $32
	JLT  eights
	PAIR(0, Y0, Y1, Y2, Y3, Y4, Y5)
	PAIR(32, Y6, Y7, Y8, Y9, Y10, Y11)
	ADDQ $128, DX
	SUBQ $32, CX
	JMP  first

eights:
	CMPQ CX, $8
	JLT  keep
	PAIR(0, Y0, Y1, Y2, Y3, Y4, Y5)
	ADDQ $32, DX
	SUBQ $8, CX
	JMP  eights

keep:
	VMOVUPS Y0, 0(SP)
	VMOVUPS Y1, 32(SP)
	VMOVUPS Y2, 64(SP)
	VMOVUPS Y3, 96(SP)
	VMOVUPS Y4, 128(SP)
	VMOVUPS Y5, 160(SP)
	VMOVUPS Y6, 192(SP)
	VMOVUPS Y7, 224(SP)
	VMOVUPS Y8, 256(SP)
	VMOVUPS Y9, 288(SP)
	VMOVUPS Y10, 320(SP)
	VMOVUPS Y11, 352(SP)
	VXORPS  Y0, Y0, Y0
	VXORPS  Y1, Y1, Y1
	VXORPS  Y2, Y2, Y2
	VXORPS  Y3, Y3, Y3
	VXORPS  Y4, Y4, Y4
	VXORPS  Y5, Y5, Y5
	VXORPS  Y6, Y6, Y6
	VXORPS  Y7, Y7, Y7
	VXORPS  Y8, Y8, Y8
	VXORPS  Y9, Y9, Y9
	VXORPS  Y10, Y10, Y10
	VXORPS  Y11, Y11, Y11
	MOVQ    DX, R13
	XORQ    DX, DX
	MOVQ    R10, R15
	SHRQ    $5, R15
	JZ      fold

second:
	PAIR(64, Y0, Y1, Y2, Y3, Y4, Y5)
	PAIR(96, Y6, Y7, Y8, Y9, Y10, Y11)
	ADDQ $128, DX
	DECQ R15
	JNZ  second

fold:
	SUM(Y0, Y6, 0, 192, X0, X12)
	SUM(Y1, Y7, 32, 224, X1, X12)
	SUM(Y2, Y8, 64, 256, X2, X12)
	SUM(Y3, Y9, 96, 288, X3, X12)
	SUM(Y4, Y10, 128, 320, X4, X12)
	SUM(Y5, Y11, 160, 352, X5, X12)
	MOVQ R13, DX

tail:
	TESTQ       CX, CX
	JZ          store
	VMOVSS      (AX)(DX*1), X12
	VMOVSS      (BX)(DX*1), X13
	VFMADD231SS (R8)(DX*1), X12, X0
	VFMADD231SS (R9)(DX*1), X12, X1
	VFMADD231SS (R11)(DX*1), X12, X2
	VFMADD231SS (R8)(DX*1), X13, X3
	VFMADD231SS (R9)(DX*1), X13, X4
	VFMADD231SS (R11)(DX*1), X13, X5
	ADDQ        $4, DX
	DECQ        CX
	JMP         tail

store:
	MOVQ   rows+40(FP), DX
	SHLQ   $2, DX
	VMOVSS X0, (DI)
	VMOVSS X3, 4(DI)
	VMOVSS X1, (DI)(DX*1)
	VMOVSS X4, 4(DI)(DX*1)
	VMOVSS X2, (DI)(DX*2)
	VMOVSS X5, 4(DI)(DX*2)
	LEAQ   (BX)(R10*4), AX
	ADDQ   $8, SI
	ADDQ   $8, DI
	DECQ   R12
	JNZ    pair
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
