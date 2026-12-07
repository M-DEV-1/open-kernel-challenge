# open kernel challenge, oct 2026

my entry. five kernels for the muse spark open model, each timed on one h200 against sglang's own kernel. i came in with zero cuda. i ran a small team of claude agents on it and spent my time reading profiles, picking designs and killing the losing ones.

in collab w/ claude opus 5.5.

## final board

| problem | time | speedup | rank |
|---|---|---|---|
| prefill layer | 232.91 ms | 1.66x | 405 / 896 |
| bf16 proj | 3,627.6 µs | 1.33x | 624 / 1,741 |
| attention decode | 1,970.5 µs | 1.91x | 686 / 1,380 |
| moe w4a16 | 7,003.7 µs | 1.92x | 707 / 1,423 |
| decode layer | 13.23 ms | 1.71x | 715 / 1,297 |

mid-pack. the top entries were 2.1x to 3.3x.

## notes

**23 oct.** first wins weren't kernels. sglang's moe divides tokens by 32 where it should divide by 256 experts, so at 128 tokens it padded 147 rows to 1,152. fixing that one number gave 1.13x. read the baseline before writing anything.

**25 oct.** a day of triton. 1.25x to 1.75x on everything, then a wall. wrote "moe needs cuda, no nvcc locally" and stopped. the judge had nvcc the whole time. that cost me four days.

**26 to 29 oct.** didn't touch it. rank went 217 to 601 while my scores sat still.

**30 oct.** roofline audit: every problem was at about half the memory floor, each for a different reason. moe bounced every unpacked weight tile through shared memory because `tl.dot` wants bf16 tiles. attention only had ~10 mb in flight. switched to hand-written cuda, compiled on the judge with `load_inline`.

first cuda prefill kernel: nvfp4 weights unpacked in registers and fed straight into `wgmma`, 5-slot bulk-copy ring, swiglu in the epilogue. 273.9 to 248.9 ms. at 16k tokens the expert gemms later hit ~780 tflop/s, 84% of peak.

a first cuda version is not faster by default. attention, moe and bf16 all lost to my own triton on the first try. it raises the ceiling, then needs the same tuning.

**30 oct night.** compare per shape, not totals. the cuda attention kernel lost 4.7% overall but was 268 to 176 µs on the biggest shape. kept both and switched per shape: 1.75x to 1.91x.

on a 10 µs kernel the empty skeleton matters more than bytes. bf16 at m=1 spent 6.8 of 18.9 µs on loop, sync and reduction with no data moving.

**31 oct.**
- setmaxnreg: 32 + 4 × 120 = 65,536 registers, the whole file. one warpgroup waited forever and the run hung. leave 1,024 spare like fa3 does.
- tma is great for big tiles and slow per small copy (~17 cycles each, caps at 1.76 tb/s). for scattered 128-byte kv rows, lots of warps doing cp.async won.
- favourite bug: a shared-memory ring where consumers read with normal loads and the producer refills with cp.async.bulk. on the h200, 11 to 75% of runs were wrong on some configs. never on my local 3050. one `fence.proxy.async.shared::cta` after the reads: 0 bad runs in 6,500.

stopped there. challenge closed 5 nov.

## layout

one folder per problem, each with the `submission.py` i last submitted. `prepare()` builds the cuda bits on the judge and races variants per shape, so it needs an h200 to run.
