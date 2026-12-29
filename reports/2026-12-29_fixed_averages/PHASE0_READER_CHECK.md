# Phase 0: does the reader give the forecast month 1 of a full forecast?

29 December 2026. Pre-registration section 7, point 1. **Checked** on the laptop with
`reader/check_reader.py`, on the output of the first pod (views-models#848) and the records of the
December runs.

| model | start months | comparisons | failed | cells beyond the record's rounding |
|---|---|---|---|---|
| today's body, run A (24 December) | 13 | 1,752 | 0 | 0 |
| today's body, run B (24 December) | 13 | 1,908 | 0 | 0 |
| exp mean, run A (26 December) | 13 | 1,752 | 0 | 0 |

Each comparison is one dropout pass, violence type, size class and number (mean, shape, gate). The
sums differ from the record's by at most 0.19%, and no cell by more than the record's own
half-precision rounding. So the reader is the package's forecast month 1, pass by pass, on another
pod than the records' pods. **The reader may be used.**

The records of 24 December were written before the recorder saved a `model.json`; one was added in
a scratch copy for this check (body nb, 4 trajectories per pass). The records are unchanged.

Time on the pod: about 53 seconds per start month, because the package reads the whole history
again for every start month and pass. After this check the reader was changed to read it once
(`HistoryOnce`). Section 7 of the pre-registration says "the memory is built once per model"; the
first version did not do that. **Checked** in the network's code: the memory is made by the LSTM
layers, which come first and hold no dropout and no normalisation. The tests demand bit-for-bit
equality with a full forecast. The changed reader is used on the pods only after it gives phase
0's numbers again, bit for bit.

Still to do: section 7, point 3 (one new model each of arms B, F and X against the package's own
forecast).
