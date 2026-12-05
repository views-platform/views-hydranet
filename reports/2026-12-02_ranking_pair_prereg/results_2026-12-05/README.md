# #729 real run, step-1 Harrell's C (scored 2026-12-05)

Scored with the frozen scripts (prereg commit 8f883813): `harrell_c_step1.py` per model, then
`compare_arms.py` on this folder. Input: views-models' deliveries under
`pod_deliverables/ranking_realrun_729/<name>/<name>_<arm>/step1/`.

Checked before scoring: sha256 of every step-1 file; body, torch_seed and np_seed in each artifact
sidecar (calm 42, keen 43, mellow 44, nimble 45, quiet 46); views-hydranet 0.1.16; loss normalisation
'initial' in every run log; 300/300 lessons; 0 non-finite values; the truth identical in all nine.

Failed: ranker seed 43 (keen_ranker). Its pod stopped at lesson 119/300 because the RunPod balance ran
out (Simon). Not rerun; reported with the seeds that finished, per the prereg (Simon: "Let's go ahead.
If it's inconclusive we'll talk.").

`TABLE.txt` is the result table. `<arm>_seed<NN>.csv` holds C per target, column and month.
