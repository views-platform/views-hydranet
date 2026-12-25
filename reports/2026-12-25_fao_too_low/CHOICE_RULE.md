# How one way of combining gate and body is chosen (written 2026-12-25 12:50, before the full comparison is read)

`compose.py` compares ten ways on the two saved runs of one model (the violet_visitor configuration on views-hydranet 0.3.1; run A
outcomes from 457, run B from 505). When this was written I had seen: the `delivered`, `hurdle_raw` and `hurdle_fit` arms on both runs
(`README.md`), and the first start month of run B for all arms (cell counts only). So this choice is exploratory. The test that counts is
the later one on other FAO models, with the choice frozen.

**Rule.**
1. Only the Brier score from stated chances decides, and only where the exam of the measures found a level judgeable: sb and ns at any
   deaths, the 50th and the 80th percentile; os at any deaths and the 50th percentile. 8 type-levels x 6 forecast months x 2 runs = 96
   comparisons. A way "wins" a comparison when its mean Brier score over the 13 start months is lower.
2. A way is **eligible** only if, in both runs and for all three types, at months 1, 18 and 36:
   expected cells with any deaths are between 67% and 150% of the recorded number, and expected deaths between 50% and 200%.
   (FAO's complaint is about the level. A way that trades too low for too high is not a repair.)
3. Among the eligible ways, the one that beats `delivered` in the most comparisons is chosen. Ways within 5 comparisons of the best count
   as equal; among equals the one with the fewest fitted numbers is chosen (raw, then pw, then fit), then hurdle before anchored
   (hurdle needs nothing solved).
4. If no way is eligible, that is the result. I then report which limit each way breaks, and do not relax the limits.
5. `soft` is reported beside `delivered`, because five of the eight FAO models deliver that way.

Grounds for the limits: 67 to 150% is the range in which the last 36 months' own share stays in these runs (74 to 118% in run B);
a factor 2 on deaths is the weak error the exam used for sizes.
