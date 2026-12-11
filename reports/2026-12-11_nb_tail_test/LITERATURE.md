# Zeros, onset and termination: what the literature does (2026-12-11)

Read by two subagents from the library (`~/dev/library/papers`, claims and extracted text) and its `incoming/` folder (not yet ingested). "Read" = taken from the paper; "inferred" = reasoning.

## The standard answer
- **Hurdle** (Cragg 1971; Mullahy 1986): a gate for zero vs non-zero, trained on ALL observations; a zero-truncated size model trained on positives only. With separate parameters the likelihood splits into two independent terms, so this IS the joint maximum-likelihood fit, not a hack (Cragg C-791, read).
- Deep versions do exactly this: Musat 2026 (autoregressive decoder, BCE + truncated NB: our exact parts), Zhang 2025 (one U-Net, size terms only where rain > 0; one joint model beats two separate ones, ETS 0.33 vs 0.10), Damato 2025 (hurdle-shifted NB head), Kong 2020 (deep hurdle, joint NLL).
- Alternative: one Tweedie distribution (Jiang 2023, Damato 2025), which cannot apply zeros twice.

## Onset and termination
- In a hurdle they are the gate's job, never the size part's (Xu 2023 eq 5; Mullahy C-809).
- The sharpest version is Markov switching: the gate is conditioned on last month's state, with **separate** logits for starting (absent → present) and continuing (present → present) (Xu 2023 eqs 7–8; Malyshkina 2009). Conflict: Randahl & Vegelius 2022/2024, four states (peace, escalation, war, de-escalation), transitions learned on all data, size learned only in escalation and war, split into "new" and "continuing"; beats the VIEWS benchmark at steps 1–7 (TADDA 0.362 vs 0.535 at step 2).
- Fritz 2024 (grid-month, >99% zeros): three-stage hurdle, onset via "time since last fatality"; direct per lead time, not autoregressive. Honest caveat: loses to the all-zero forecast on CRPS, wins on log score and interval score.
- Croston 1972 already shows our old failure: estimates updated only at events respond slowly to termination.

## Our case (inferred)
- Our model is neither: gate and NB fitted separately, both produce zeros, so the forecast applies zeros twice (measured: about 2.5× too few non-zero cells at step 1).
- The earlier hurdle failure ("never learns that conflict can end or start") is the symptom expected if the gate, or a trunk shared with it, saw only violent series. Only the size part should be restricted to positives.
- No paper names our double-counting directly.

## Evidence that hurdles win is weak
Bodentien 2024: hurdle never beats plain NB on CRPS (country-month). Fritz 2024: loses to all-zero on CRPS. Muchlinski 2024: wins 4 of 6 years, no NB control. Kong 2020: not time series.

## Not in the library
Cannon 2008 (Bernoulli–gamma rainfall; only cited inside Cannon 2015); single-cell RNA count models (scVI, DCA, Svensson 2020).

## Added 2026-12-11: four papers from incoming/deephud (not ingested)
- Cannon 2008 (Bernoulli–gamma network): hurdle, one joint likelihood; the gate is forced because a gamma cannot be zero.
- Svensson 2020, Lopez 2018 (scVI), Eraslan 2019 (DCA): when the NB's mean is right, a plain NB explains the zeros (Svensson: predicted vs observed zeros Spearman 0.98–1 on control data; Eraslan: NB and ZINB fit comparably on 92%-zero data, NB advised). Extra zeros signal unmodelled variation in the mean. Diagnostic: bin by predicted mean, compare NB-predicted with observed zero rate.
- All four train the zero and size parts in ONE likelihood; none multiplies separately trained parts as we do.

## Our earlier hurdle attempts (review of reports/, 2026-12-11)
- No record shows a failure caused by "never learns that conflict can start or end". A hurdle gate separated re-firing from going quiet with AUC 0.72–0.77 (`reports/2026-06-28_gate_resolution_dossier/04_*`). The "never comes down" finding (2026-06-24) measured an exploding body times a hedging gate.
- Only two attempts were real hurdles (gate on all cells, soft composition, truncated body on positives): `truncated_nb` (2026-08-24) and `gated_truncNB` (2026-10-13). Both failed because the gate over-fires, worst over the horizon (8–22× too many active cells at step 18), and because the truncated body's loss is about 35× the gate's on the shared trunk under the frozen 0.5/1.0 balance. The 2026-08 log calls the double-counted zero "an accidental brake" on that over-firing gate.
- Most earlier attempts (June–July) emitted one point value P·E[y|y>0], were scored at horizon 1 only, and carried bugs (dead ReLU, expm1 runaway).
- The per-regime split (stable zero / escalation / de-escalation) pre-registered for the 2026-07-28 window sweep was never reported.

## Added 2026-12-11 (evening): how to make the body produce no zeros
Simon asked for the most principled, most state-of-the-art and most robust ways, judged separately. Two subagent readings, full text with Read/Inferred labels:
- `LIT_positive_part.md`: which distribution for Y | Y > 0 (check script `ztnb_check.py`).
- `LIT_training_hurdle.md`: how to train and use the hurdle (joint loss, loss balance, extrapolation, gate calibration, feedback, scoring).
Summary given to Simon in the session, 2026-12-11.
