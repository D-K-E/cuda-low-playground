# Plan to 17 December (one page)

Each day has the same three parts, about 2 hours:

1. **Fix one slow program (45-60 min).** Open the `6x_fix_*` file. Don't look for the
   answer. Instead:
   - write the NOTES line first: the floor (bytes / peak), your guess why it's slow, your plan;
   - change one thing, run `make 6x`, compare with your guess, repeat until the target passes;
   - after 15 minutes stuck, read one hint at the bottom of the file (one, not all).
2. **Write one drill from a blank file (30-45 min).** Look at the solution (`make sNN`, read
   it, trace thread 0 and thread 31 on paper), close it, then write it from nothing in the
   drill file and run `make NN`. Peeking is fine; start writing again after each peek.
3. **Say it (10 min).** Explain both out loud as if on the call, using your measured numbers.

| day | fix it | from blank / explain | talk |
|---|---|---|---|
| Mon 8 | 62 row stats | from blank: 01 coalescing | |
| Tue 9 | 63 total sum | from blank: 03 warp reduce | |
| Wed 10 | 64 sync in loop | explain: 06 CUDA graphs, 08 streams | your load-balancing story (where, what, why) |
| Thu 11 | 65 transpose | from blank: 13 GEMV | |
| Fri 12 | 66 fuse elementwise | from blank: 15 online softmax | |
| Sat 13 | 67 rolling z-score (Python) | explain: 19/20 trees, 56 batching | |
| Sun 14 | redo the hardest fix-it from scratch (`make stubs N="6x"` resets it) | explain: 21/22 Mamba scan, 16/17 fp16/int8 | the Nsight workflow, out loud |
| Mon 15 | | | mock call (45 min, recorded): opening, CV lines, "how would you make this faster" |
| Tue 16 | | one easy rewrite | light day: questions for them, rest |

"Explain" = read the solution, run it, say the idea and the number in two minutes. No writing.

**Missed a day?** Next day: do only the missed day's fix-it, skip its other part. Missed two?
Drop Saturday's row. The fix-its and the mock call matter most.

**Run on Colab:** `!make 62` (yours), `!make s62` (the solution, only after you've passed or
given up). Run `!make verify` once first: drills 62-66 have not been compiled on a real GPU yet,
so tell me if any of them fails to build or misses its target with the solution.
