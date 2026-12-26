# A pull-back for the log-link body: maths, pseudocode and simulation

2026-12-26. Written after the log-link validation run stopped on the size limit (views-models#842, issue #847).
The question, in Simon's words: "How do we stop the log link from running away? Without saturating at the ceiling?"
No package code and no pod is proposed here. Arms and design are Simon's decision.

Every statement carries one mark, as in `LOG_LINK.md`.
**Definition** fixes a meaning. **Proved** follows from the definitions, with the proof given.
**Assumption** is taken as true and can be false. **Checked** was measured in this session on the thing it is about.
**Read** comes from a paper or an earlier file. **Simulated** is a result on synthetic data.
**[S]** marks a choice I made that nobody decided.

## 0. The answer in six lines

1. (Proved) A forecast with fed-back draws cannot run away if the body's mean is at most $K\,(1+\text{recent})^{B}$ with $B<1$, where "recent" is an average of the cell's earlier values. No upper limit on the mean is needed.
2. (Proved) Forcing only the slope on last month between 0 and 1, and leaving the rest of the mean free, guarantees nothing.
3. (Proved) One form meets line 1 by construction, whatever the network does: mean $= K\cdot\mathrm{sigmoid}(r)\cdot(1+\text{recent})^{b}$ with $b$ below $B$.
   The saturation sits on the multiplier, not on the forecast. A larger "recent" always gives a larger mean.
4. (Proved) The price is a limit on how far above its own recent level a cell's mean can be in one month. Two numbers must be chosen, and the guarantee is only as tight as they are.
5. (Simulated, six seeds) That form cuts stopped trajectories from 209 to 11 of 3,600. It is about as right as the free log-link body one month ahead, and no more right at months 18 and 36. The slope-only form is worse than the free one (836).
6. (Checked on the saved calibration run of the log-link body) The run delivered one draw of 82 million one-sided deaths and one of 316 thousand non-state deaths without being stopped.
   Two different things cause such draws: the mean multiplying itself, which the envelope forbids, and the shape $\theta$ falling towards 0 beyond the training values, which the envelope does not touch.

## 1. Setting

**Definition.** Cell $i$, month $t$, count $Y_{i,t}$ of one violence type. $\mathcal F_{t}$ is everything up to month $t$: the recorded months and, in a forecast, the draws made so far, for all cells and types.

**Read** (`LOG_LINK.md` sections 1 and 7, checked there against v0.3.1). The network reads $\log(1+Y)$ of earlier months. The log-link body gives $\mu_{i,t} = e^{r}$ and a shape $\theta_{i,t}$, both functions of $\mathcal F_{t-1}$.
The forecast draws $X \sim \mathrm{NB}(\mu_{i,t},\theta_{i,t})$, delivers $Y_{i,t}=X$ where the gate's chance is at least 0.20 and 0 elsewhere, and feeds $Y_{i,t}$ back. So

$$E[\,Y_{i,t}\mid \mathcal F_{t-1}\,] \le \mu_{i,t}. \tag{1}$$

**Definition.** The package's *limit* is $L = 1000 \times$ the largest training value of the type (ADR-082). A forecast *stops* when a draw passes $L$.

**Definition.** The mean has a *ceiling* $M$ if $\mu \le M$ for every input. Close to a ceiling the mean no longer answers to the size of last month.

**Definition.** The *slope* on an earlier value $Y$ is $\partial \log\mu / \partial \log(1+Y)$. With a slope $b$, ten times more deaths multiply the mean by $10^{b}$.

**Definition.** A forecast *runs away* if $E[Y_{i,t}]$ is not bounded over the forecast months, or, in practice, if it stops.

## 2. The condition

**Definition (recent level).** $A_{i,t-1} = \sum_{j,\,s\ge 1} p_{j,s}\,Y_{j,t-s}$ with fixed weights $p_{j,s}\ge 0$ that sum to 1.
It is an average of earlier values. The weights may differ between cells but do not depend on the draws. "Last month only" is $A_{i,t-1}=Y_{i,t-1}$.
"Half last month, half the mean of the last 12 months" is another case. Neighbouring cells may be part of it.

**Definition (envelope).** The body satisfies the envelope $(K,B)$, $K>0$, $0\le B<1$, if for every cell, month and input

$$\mu_{i,t} \;\le\; K\,(1+A_{i,t-1})^{B}. \tag{2}$$

**Proposition 1 (Proved): under the envelope the mean of every cell is bounded at every forecast month.**
Let $H$ be the largest recorded value that any $A$ reads, and $m^{*}$ the one positive solution of $m = K(1+m)^{B}$. Then for every cell and every forecast month

$$E[Y_{i,t}] \;\le\; \bar M := \max(H,\,m^{*}).$$

*Proof.* Let $M_{t}$ be the largest $E[Y_{j,s}]$ over all cells $j$ and months $s\le t$; for recorded months $E[Y]=Y\le H$.
By (1) and (2), $E[Y_{i,t}] \le K\,E[(1+A_{i,t-1})^{B}]$. The function $u\mapsto(1+u)^{B}$ is concave, so by Jensen's inequality this is at most $K(1+E[A_{i,t-1}])^{B}$.
$E[A_{i,t-1}]$ is a weighted average of numbers that are at most $M_{t-1}$, so $E[Y_{i,t}]\le g(M_{t-1})$ with $g(m)=K(1+m)^{B}$.
$g$ is increasing and concave with $g(0)>0$ and $g(m)/m\to 0$, so $g(m)>m$ below $m^{*}$ and $g(m)\le m$ from $m^{*}$ on.
If $M_{t-1}\le\bar M$ then $g(M_{t-1})\le g(\bar M)\le\bar M$, because $\bar M\ge m^{*}$. Induction over $t$ gives $M_{t}\le\bar M$. ∎

What the proof does not use: the shape $\theta$, the gate, the number of trajectories, or anything else the network reads (neighbours, other types, its recurrent state).
Those may move the mean anywhere below the envelope.

**Corollary 1a (Proved): the chance of a stop.** $P(Y_{i,t} > L) \le \bar M / L$ (Markov's inequality).

**Corollary 1b (Proved): no ceiling is involved.** $K(1+A)^{B}$ grows without limit in $A$. A body $\mu = e^{d}(1+A)^{b}$ with a fixed $b>0$ has the slope $b$ on $A$ at every size.

**What Proposition 1 does not give** (Proved in `LOG_LINK.md`, Propositions 4b and 5).
A bounded mean is not a bounded draw, and not a bounded variance. With a small $\theta$ most trajectories of a large cell fall towards 0 while a few carry the mean.
The envelope limits growth. It does nothing against a forecast that falls too fast.

**Why $B<1$ and not $B=1$** (Proved, `LOG_LINK.md` Proposition 4). At $B=1$ the same argument gives $E[Y_t]\le K(1+M_{t-1})$: bounded only if $K<1$, growth like $K^{t}$ otherwise. Above 1 the lower bound grows faster than any geometric rate.

## 3. A slope between 0 and 1 on last month is not enough

This is the form I named to Simon first: $\log\mu = r + b\,\log(1+Y_{t-1})$ with $b=\mathrm{sigmoid}(u)$ between 0 and 1, and $r$, $u$ free outputs of the network.

**Proposition 2 (Proved): this form can represent every mean the free log-link body can.**
*Proof.* Take any function $f$ of the inputs. With $u$ arbitrary and $r = f - b\log(1+Y_{t-1})$ the form gives $\log\mu = f$. The network reads $\log(1+Y_{t-1})$, so $r$ can be this function. ∎

So nothing is excluded, in particular not $\log\mu = 1.2\,\log(1+Y_{t-1})$. Beyond the training values $r$ follows no data.
(Read, `LOG_LINK.md` sources: a network with ReLU units continues linearly outside its data, with a slope its weights happen to have; Xu and co-authors 2021.)
Whether training makes this form behave better than the free one is not a matter of proof. Section 7 tests it.

## 4. A form that satisfies the envelope by construction

**Definition (bounded-multiplier body).** Two numbers are fixed before training: $B<1$ and a level $\ell$. The body has three raw outputs per cell and type, $r$, $u$, $s$, and one learned number $w$ per type.

$$\text{recent}=w\,Y_{i,t-1}+(1-w)\,\overline{Y}_{i}, \qquad \mu = K\cdot\mathrm{sigmoid}(r)\cdot(1+\text{recent})^{b},\qquad b = B\cdot\mathrm{sigmoid}(u), \qquad \theta=\zeta(s),$$

with $\overline{Y}_{i}$ the mean of the cell's last 12 values (recorded months, then fed-back draws), $w=\mathrm{sigmoid}(\text{one parameter})$, and $K=(1+\ell)^{1-B}$.

**Proposition 3 (Proved).** For every input, $\mu < K(1+\text{recent})^{B}$. So Proposition 1 holds with $A=\text{recent}$, whatever the network's weights are and whatever it reads, also outside the training values.
*Proof.* $\mathrm{sigmoid}(r)<1$; $b<B$ and $1+\text{recent}\ge 1$ give $(1+\text{recent})^{b}\le(1+\text{recent})^{B}$. "recent" is an average with fixed weights $w + (1-w)/12$ on last month and $(1-w)/12$ on each of the 11 months before. ∎

**Proposition 3a (Proved): the bound is about $\ell$.** $m^{*}\le \ell + 1/(1-B)$.
*Proof.* Write $1+m^{*}=(1+\ell)(1+\varepsilon)$. Then $m^{*}=K(1+m^{*})^{B}$ reads $(1+\varepsilon)-(1+\varepsilon)^{B} = 1/(1+\ell)$.
Concavity gives $(1+\varepsilon)^{B}\le 1+B\varepsilon$, so $\varepsilon(1-B)\le 1/(1+\ell)$. ∎

So $\ell$ has a plain meaning: **no cell's average forecast can stay above the larger of $\ell$ and its own recorded past.** $\ell$ is not a ceiling on a month's mean:
a cell whose recent level is above $\ell$ gets a mean up to $K(1+\text{recent})^{B}$, which is above $\ell$ and grows with "recent".

**Where the saturation sits.** $K\cdot\mathrm{sigmoid}(r) = K\,e^{r}/(1+e^{r})$ is an exponential with a rational saturation, the function Simon named on 2026-12-26.
Here it bounds the *multiplier*. The forecast itself keeps the factor $(1+\text{recent})^{b}$, which has no limit.

### What it costs

All three follow from (2) by arithmetic (Proved). Numbers for $\ell = 175{,}150$, which is 10 times the largest state-based training value of the validation run (17,515, Checked in the run's recorded file). $\ell$ and $B$ are **[S]**.

**Cost 1: the mean cannot be far above the cell's own recent level.** $\mu/(1+\text{recent}) < \big((1+\ell)/(1+\text{recent})\big)^{1-B}$:

| recent level | 0 | 10 | 100 | 1,000 | 10,000 | 100,000 |
|---|---|---|---|---|---|---|
| largest mean / (1 + recent), $B=0.8$ | 11.2 | 6.9 | 4.4 | 2.8 | 1.8 | 1.1 |
| $B=0.9$ | 3.3 | 2.6 | 2.1 | 1.7 | 1.3 | 1.06 |
| $B=0.95$ | 1.8 | 1.6 | 1.5 | 1.3 | 1.15 | 1.03 |

A cell with no deaths in 12 months gets a mean of at most $K$: 11.2, 3.3 or 1.8. The draw can be larger; the mean cannot.
This is why "last month only" does not work as "recent": after one month without deaths the mean of a large cell would be at most $K$.
(Read, `LOG_LINK.md` section 5, checked there: 11.5% of state-based cell-months with 100 or more deaths have none the next month.)

**Cost 2: above the level $\ell$ the mean is below the cell's recent level.** This is the table of Cost 1 continued. At a recent level of $k\,\ell$ the largest mean over (1 + recent) is about $k^{-(1-B)}$:

| | recent level $10\,\ell$ | $100\,\ell$ |
|---|---|---|
| $B=0.8$ | 63% | 40% |
| $B=0.9$ | 79% | 63% |
| $B=0.95$ | 89% | 79% |

Below $\ell$ the form does not force a mean that rises less than in proportion: the multiplier $K\cdot\mathrm{sigmoid}(r)$ can rise with the size until it reaches $K$.
(**Corrected 2026-12-26.** The first version of this paragraph, and the prediction in `pull_back_simulation.py`, said "at most $k^{B-1}$ of the right mean at $k$ times beyond the training values". That holds only once the multiplier is at its bound. The simulation showed the error: section 7.)
For comparison (Proved in `LOG_LINK.md`, Proposition 2): today's softplus link gives about $\log k / k$ of a proportional mean, and a ceiling gives $1/k$ once it is reached.

**Cost 3: two numbers to choose, and a larger $B$ weakens everything else.** The bound of Corollary 1a is $\bar M/L$, with $\bar M$ about $\ell$.
With $\ell = L/100$ it is 1% for a cell that sits at the bound, and far below for others. Section 7 counts stops.

## 5. A forecast that does not grow on average rarely reaches the limit

**Proposition 4 (Proved, given its assumption).** Let $S_{t}$ be the world total of one type in one trajectory. If the forecast does not grow on average, $E[S_{t}\mid\mathcal F_{t-1}]\le S_{t-1}$, then

$$P\big(\max_{1\le t\le 36} S_{t}\ge L\big)\;\le\; S_{0}/L .$$

*Proof.* $S_t$ is a non-negative supermartingale. Stop it at the first month $\tau$ with $S_\tau\ge L$. Then $S_{0}\ge E[S_{\min(\tau,36)}]\ge L\cdot P(\tau\le 36)$ (Ville's inequality). ∎

**Checked** (the validation run's recorded file and its log). The stopped forecast was the first trajectory of the first start month (start month index 383, last known month 504).
The state-based world total in month 504 was 4,739; the largest monthly total of the 12 months before was 45,058. $L = 17{,}515{,}000$.
So under "does not grow on average" the chance that a given trajectory reaches $L$ is at most 0.03% (from 4,739) or 0.26% (from 45,058).
A single draw above $L$ implies a total above $L$. The first trajectory did it, at forecast month 17, with a draw of 36.1 million in a cell whose last 12 recorded months average 1,240 (cell 148759).

**Reading (mine, not proved).** The stop was very probably not a rare accident of a model that is right on average. In that region the trained log-link body multiplied its own draws on average.
The assumption of Proposition 4 is stronger than "right on average" for a model with memory, so this is an indication, not a proof.
The calibration forecast of the same body did not stop in 208 trajectories; section 6 measures how it answers its own draws.

## 6. How the trained log-link body answers its own draw

The calibration forecast of the log-link body (views-models#842, run A): 13 start months, 16 trajectories, 36 months, not stopped.
Scripts: `response_to_own_draw.py`, `shape_by_mean.py`, `envelope_on_saved_run.py`; outputs beside them with `_logE_A` in the name. All numbers in this section are **Checked**.
The 16 delivered draws are in the order of the 16 recorded trajectories: no draw above 0 lies behind a clearly shut gate, in any start month and type.

### 6.1 The mean against the draw it has just read

One pair per cell, trajectory and start month: the delivered draw of forecast month $t-1$ and the body's mean of month $t$. "Multiplier" is mean / (1 + draw).
Median, with the 10th to 90th percentile in brackets, then the share of pairs with a multiplier above 1, then the number of pairs.

| type | draw at $t-1$ | month 2 | month 18 | month 36 |
|---|---|---|---|---|
| state-based | 100–999 | 0.44 [0.16 to 1.13], 12%, 1,201 | 0.40 [0.15 to 1.03], 9%, 827 | 0.40 [0.15 to 1.13], 12%, 841 |
| state-based | 1,000–9,999 | 0.19 [0.10 to 0.54], 0%, 14 | 0.42 [0.21 to 0.88], 10%, 20 | 0.34 [0.08 to 1.19], 12%, 33 |
| non-state | 100–999 | 0.62 [0.22 to 1.69], 25%, 667 | 0.65 [0.28 to 1.53], 25%, 390 | 0.65 [0.27 to 1.46], 24%, 406 |
| non-state | 1,000–9,999 | 0.34 [0.14 to 0.84], 3%, 29 | 0.36 [0.12 to 1.08], 11%, 27 | 0.44 [0.23 to 0.72], 0%, 15 |
| one-sided | 100–999 | 0.40 [0.12 to 1.46], 19%, 153 | 0.38 [0.10 to 1.46], 17%, 167 | 0.46 [0.13 to 1.96], 28%, 155 |
| one-sided | 1,000–9,999 | 1.32 [1.32 to 4.60], 100%, 2 | 0.69 [0.13 to 1.61], 29%, 7 | 0.40 [0.12 to 1.25], 28%, 18 |

Slope of $\log\mu_t$ on $\log(1+Y_{t-1})$ over all pairs with a draw of 100 or more (a straight line by least squares; a description, the pairs are not independent):

| type | month 2 | month 6 | month 12 | month 18 | month 24 | month 36 |
|---|---|---|---|---|---|---|
| state-based | 0.91 | 0.95 | 0.93 | 1.01 | 0.86 | 0.91 |
| non-state | 0.75 | 0.76 | 0.79 | 0.77 | 0.77 | 0.86 |
| one-sided | 1.39 | 0.98 | 0.95 | 1.20 | 0.94 | 0.96 |

Reading. In the typical pair the mean is about half of the draw the body has just read, so the typical month pulls down.
The slope is close to 1 for state-based and one-sided deaths: the pull does not get stronger with the size, which is what a pull-back in the sense of section 2 needs.
In 9% to 28% of the pairs with a draw of 100 to 999 the mean is above the draw.

### 6.2 The largest delivered draws

| type | largest delivered draw | largest training value | ratio | limit ($1000\times$) |
|---|---|---|---|---|
| state-based | 36,974 | 17,515 | 2.1 | 17.5 million |
| non-state | 315,842 | 1,669 | 189 | 1.67 million |
| one-sided | 82,342,640 | 212,016 | 388 | 212 million |

So the calibration forecast was not stopped, and it still delivered one draw of 82 million one-sided deaths and one of 316 thousand non-state deaths in a single cell and month.
The one-sided limit is that high because of one training cell-month with 212,016 deaths.

The three paths (mean, $\theta$ and draw of the trajectory that holds the largest draw):

| | month | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| one-sided, cell 114201 (recorded: at most 10 in the 12 months before) | mean | 3 | 12 | 17 | 10 | 18 | 716 | 393,491 | 55,291,237 |
| | $\theta$ | 0.12 | 0.17 | 0.17 | 0.21 | 0.13 | 0.083 | 0.006 | 0.000 |
| | draw | 8 | 12 | 3 | 1 | 49 | 11,447 | 82,342,640 | 0 |
| non-state, cell 132182 (recorded: 6, 51, 293 in the 3 months before) | mean | 205 | 1,499 | 22,373 | 10,651 | 5 | 6 | 5 | 5 |
| | $\theta$ | 0.047 | 0.010 | 0.001 | 0.002 | 0.094 | 0.11 | 0.12 | 0.11 |
| | draw | 1,838 | 315,842 | 71,676 | 0 | 0 | 0 | 0 | 0 |

The state-based path (cell 177552): means 302, 313, 272, 477, 960 at months 6 to 10, $\theta$ falling from 0.29 to 0.084, draws 262, 271, 275, 1,671, 36,974.

Two different things happen.

- **The mean multiplies itself** (the one-sided cell). A draw of 49 gives a mean of 716, which is 14 times the draw. The draw of 11,447 gives a mean of 393,491, which is 34 times the draw. The multiplier grows with the size. This is a slope above 1, and it is what the envelope of section 2 forbids.
  In the same cell $\theta$ falls to 0.006, and the draw of 82 million is 209 times its mean. Both things happen there.
- **The shape collapses** (the non-state cell). The mean is *below* the draw it has read (1,499 after 1,838; 22,373 after 315,842), so the mean pulls back. But $\theta$ is 0.010 and then 0.001, and one draw is 211 times its mean. The envelope does not touch this.

### 6.3 The shape by the size of the mean

Median $\theta$ over all cells, trajectories and start months, by the body's mean in that month (10th to 90th percentile in brackets; number of values):

| type | month | mean 10–100 | mean 100–1,000 | mean 1,000–10,000 |
|---|---|---|---|---|
| state-based | 2 | 0.34 [0.13 to 0.62] | 0.34 [0.13 to 0.69], 676 | 0.20 [0.06 to 0.33], 9 |
| state-based | 18 | 0.32 [0.12 to 0.59] | 0.29 [0.13 to 0.61], 428 | 0.38 [0.08 to 0.53], 11 |
| state-based | 36 | 0.32 [0.12 to 0.59] | 0.28 [0.10 to 0.57], 475 | 0.24 [0.10 to 0.51], 16 |
| non-state | 2 | 0.16 [0.07 to 0.34] | 0.11 [0.04 to 0.22], 620 | 0.034 [0.010 to 0.081], 13 |
| non-state | 18 | 0.17 [0.07 to 0.35] | 0.11 [0.05 to 0.22], 390 | 0.035 [0.015 to 0.10], 17 |
| non-state | 36 | 0.18 [0.07 to 0.36] | 0.12 [0.05 to 0.22], 379 | 0.038 [0.015 to 0.059], 12 |
| one-sided | 2 | 0.057 [0.001 to 0.21] | 0.092 [0.014 to 0.19], 105 | 0.050 [0.005 to 0.11], 7 |
| one-sided | 18 | 0.032 [0.001 to 0.19] | 0.096 [0.019 to 0.25], 132 | 0.027 [0.003 to 0.070], 5 |
| one-sided | 36 | 0.029 [0.001 to 0.20] | 0.088 [0.014 to 0.19], 155 | 0.058 [0.008 to 0.17], 14 |

The largest non-state training value is 1,669. Where the non-state mean is above it, the median $\theta$ is 0.035, a third of its value just below.
The chance that a draw is at least 100 times its mean is about 1 in 2 million at $\theta=0.1$, 1 in 4,000 at $\theta=0.035$ and 1 in 450 at $\theta=0.01$ (gamma tail, computed).

### 6.4 How often is today's log-link mean above the envelope of section 4?

Forecast month 1 only, where "recent" comes from recorded months: recent = half last month + half the mean of the last 12 months **[S]**, $\ell$ = 10 times the largest training value of the type.
Share of cells with an open gate whose mean is above $K(1+\text{recent})^{B}$, median over the 13 start months [smallest to largest], and the largest mean over envelope:

| type | $B=0.8$ | $B=0.9$ | $B=0.95$ |
|---|---|---|---|
| state-based | 0.00% [0.00 to 0.31], 1.8 | 1.6% [0.9 to 2.4], 5.5 | 8.9% [6.2 to 9.5], 9.5 |
| non-state | 0.9% [0.5 to 2.1], 2.7 | 8.9% [5.1 to 11.7], 5.6 | 19% [14 to 23], 8.0 |
| one-sided | 0.00% [0.00 to 1.5], 2.0 | 5.0% [2.1 to 12.0], 8.1 | 15% [10 to 29], 16 |

So at $B=0.8$ the envelope would leave almost every mean of today's log-link body as it is at month 1, and at $B=0.95$ it would cut into a tenth to a fifth of the open cells.
This says how much the envelope restricts, not whether the cut means were right. Months 18 and 36 are not checked.

## 7. Simulation

`pull_back_simulation.py`, seeds 0 to 5; all values per seed in `pull_back_read.txt`, the raw output in `pull_back_simulation.txt`. Everything in this section is **Simulated**.

**The world.** 40,000 cells, 3% of them with deaths. The right mean of a cell is $0.01 + 0.5\,Y_{t-1} + 0.45\,\overline{Y}$, with $\overline{Y}$ the mean of its last 12 months, and shape 0.5.
So a cell follows its own recent level, and ten times more deaths give ten times the mean. 12 months of training pairs, then 36 months to forecast.
A small network (two inputs, $\log(1+Y_{t-1})$ and $\log(1+\overline{Y})$; two hidden layers of 64) gives the mean and the shape. In the forecast each draw is fed back into both inputs.
Same data and the same training for four forms of the mean, all with the negative binomial loss. All of this set-up is **[S]**.

| form | mean | guarantee |
|---|---|---|
| free | $e^{r}$ | none. This is the log-link body of views-models#842 |
| slope_only | $e^{r}\,(1+Y_{t-1})^{b}$, $b$ between 0 and 1 | none (Proposition 2) |
| bounded_last | $K\,\mathrm{sigmoid}(r)\,(1+Y_{t-1})^{b}$, $b<0.9$ | Proposition 3 with "recent" = last month |
| bounded_mix | $K\,\mathrm{sigmoid}(r)\,(1+\text{recent})^{b}$, $b<0.9$ | Proposition 3; the form of section 4 |

$B = 0.9$ and $\ell$ = 10 times the largest training value **[S]**. A trajectory is stopped when a draw passes 1000 times the largest training value.

**Test 3: a cell that held 1, 10 or 100 times the largest training value for 12 months.** 200 trajectories per cell and seed, draws fed back for 36 months. Stopped trajectories, seeds 0 to 5:

| form | at 1 times | at 10 times | at 100 times | all, of 3,600 |
|---|---|---|---|---|
| free | 0, 0, 0, 0, 0, 0 | 1, 0, 0, 14, 0, 6 | 8, 12, 1, 105, 26, 36 | 209 |
| slope_only | 0, 1, 0, 57, 11, 0 | 0, 25, 0, 169, 85, 4 | 0, 95, 0, 199, 162, 28 | 836 |
| bounded_last | 0, 0, 0, 0, 0, 0 | 0, 1, 0, 0, 0, 0 | 0, 2, 0, 4, 0, 0 | 7 |
| bounded_mix | 0, 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0, 0 | 0, 3, 0, 6, 2, 0 | 11 |

Slope of the log mean from 10 to 100 times the largest training value, when last month and the average grow together:
free 0.99, 1.01, 0.98, 1.05, 1.01, 1.02; slope_only 0.97, 1.06, 0.80, 1.18, 1.08, 1.03; bounded_last 0.90 to 0.96; bounded_mix 0.90 to 0.94.

**Test 1: one month ahead, no feedback.** Mean in % of the right mean, smallest to largest over the six seeds:

| deaths last month | free | slope_only | bounded_last | bounded_mix |
|---|---|---|---|---|
| 0 | 96–103 | 99–106 | 67–77 | 98–104 |
| 1–9 | 92–111 | 97–120 | 66–78 | 94–106 |
| 10–99 | 90–106 | 94–104 | 65–81 | 92–112 |
| 100–999 | 94–105 | 92–111 | 70–92 | 91–118 |
| 1,000 and more | 93–117 | 64–129 | 70–117 | 77–128 |
| 0, after a 12-month average of 10 or more | 93–107 | 98–113 | 16–21 | 100–112 |

**Test 2: 36 months from the last training month, draws fed back, 32 trajectories.** World total in % of the exact expected total, seeds 0 to 5:

| form | month 1 | month 18 | month 36 |
|---|---|---|---|
| free | 111, 99, 103, 104, 107, 103 | 116, 75, 62, 309, 68, 80 | 124, 68, 61, 492, 50, 72 |
| slope_only | 94, 100, 78, 123, 135, 100 | 74, 72, 43, 353, 376, 84 | 53, 95, 32, 8681, 664, 114 |
| bounded_last | 93, 83, 80, 111, 96, 84 | 29, 20, 18, 21, 16, 19 | 20, 17, 13, 12, 14, 16 |
| bounded_mix | 84, 98, 91, 110, 114, 97 | 64, 109, 46, 184, 314, 67 | 42, 187, 32, 221, 571, 56 |

No trajectory of the world forecast was stopped, except 4 of 32 for slope_only in seed 3.

**What it shows.**

1. The free log-link body has a slope of 1 or more beyond the training values in four of six seeds. No data fixes that slope. Cells started beyond the data are then stopped: up to 105 of 200 trajectories.
2. Forcing only the slope on last month between 0 and 1 is worse than leaving the body free: 836 stopped trajectories against 209. Proposition 2 said it guarantees nothing; I did not expect it to be worse.
3. The two bounded forms cut the stops to 7 and 11 of 3,600. All but one come from the start at 100 times the largest training value, which is already a tenth of the limit.
   They are allowed by Corollary 1a (at most 10% per cell and month there). My reading, not measured: they are single wide draws, the second thing of section 6.2. The simulation did not record the shape.
4. bounded_last cannot be used: after a month without deaths it gives 16% to 21% of the right mean, and its forecast falls to 12% to 20% of the right total (Cost 1).
5. bounded_mix is about as right as the free body one month ahead. At months 18 and 36 neither is reliable: 32% to 571% of the right total against 50% to 492%.
   **The bound stops the forecast from growing without limit. It does not make the forecast right.** Below $\ell$ a mean that is 10% to 30% too high can still compound.

**Written down before the run, and what happened** (the text is in the script's first lines).

| prediction | result |
|---|---|
| free: slope above 1 beyond the data in at least one of six seeds, with more than 10% of trajectories stopped at 10 or 100 times | held: four seeds above 1; 13%, 18% and 53% stopped at 100 times in seeds 4, 5 and 3 |
| slope_only: no better than free | held, and worse on the whole (836 against 209): more stops than free in seeds 1, 3 and 4, fewer in seeds 0, 2 and 5 |
| the two bounded forms: no trajectory stopped in any seed | **failed**: 7 and 11 of 3,600. The prediction misread the proof. Proposition 1 bounds the mean; Corollary 1a bounds the chance of a stop, it does not make it zero |
| bounded_last: under 30% of the right mean after a month without deaths | held: 16% to 21% |
| bounded_mix: 70% to 130% in every class of test 1 | held: 77% to 128% |
| bounded_mix, test 3 at month 1: about 100% at 1 times, at most about 79% and 63% at 10 and 100 times | **failed as reasoned**: 49% to 120% at 1 times, 46% to 110% at 10 times, 38% to 82% at 100 times. The mean of 200 draws with shape 0.5 has a standard error of about 10% of the mean, and my "at most" was wrong (Cost 2, corrected) |

**Limits.** One input pair, no neighbours, no gate, no recurrent state, one violence type, a true process I chose, one value of $B$ and of $\ell$.
The free body here reaches a slope of at most 1.05 beyond the data; the one-sided cell of section 6.2 shows multipliers of 14 and 34. So the simulation is milder than the real run in the thing it studies.
The month-36 values of single cells are the mean of 200 wide draws and are noisy; the world totals are less so.

## 8. Pseudocode

```
fixed before training:   B  (largest slope, below 1)           # [S] 0.9 in the simulation
                         l  (level, in deaths per month)       # [S] 10 x the largest training value of the type
                         K = (1 + l) ** (1 - B)

class BoundedMultiplierNegativeBinomial(NegativeBinomialFamily):      # its own `body` value

    parameters:  raw_share, one number per type                 # w = sigmoid(raw_share); starts at 1/2

    activate(raw, last, average):        # raw: 3 channels per cell and type; last, average: counts, per cell and type
        recent = w * last + (1 - w) * average
        slope  = B * sigmoid(raw[2])
        log_mean = log(K) + log_sigmoid(raw[0]) + slope * log1p(recent)
        shape    = softplus(raw[1])                              # unchanged
        return (exp(log_mean), shape)                            # no clamp, no upper limit

    loss, draw, chance of any deaths:  inherited, unchanged
```

What changes outside the body:

```
train:      for each lesson and month: last = counts of the month before; average = mean of the 12 months before
            (the body needs the counts themselves, not only the network's output)

forecast:   keep the cell's last 12 values per trajectory: recorded months first, then each delivered draw
            for each month t: (mean, shape) = activate(network(...), last = Y[t-1], average = mean(Y[t-12 .. t-1]))
```

The body reads counts beside the network's output. That is new in the package: today a body sees only the raw output. It is the part of this design I expect to cost most.

## 9. What this does not show

- The simulation has one cell type, no neighbours, no gate and no recurrent state. Proposition 1 covers those; the simulation does not test them.
- Whether HydraNet trains well with this body is unknown. A bounded multiplier can train slowly where it sits near its bound.
- $B$ and $\ell$ are two new numbers. Section 7 varies neither. **[S]**
- The envelope stops growth. It does not keep a level: with $B<1$ and a wide draw, the forecast of a large cell can still fall too fast (`LOG_LINK.md`, Proposition 5).
- One-sided deaths have a training value of 212,016 in one cell-month (Checked in the recorded file), so "10 times the largest training value" is far above everything else of that type.

## Sources

| Source | Used for | Status |
|---|---|---|
| Jensen's and Markov's inequalities; Ville's inequality for non-negative supermartingales (Ville 1939; Doob 1953) | Propositions 1 and 4 | standard results; the proofs here are complete without the books |
| Xu, Zhang, Li, Du, Kawarabayashi, Jegelka 2021, "How neural networks extrapolate" | linear continuation outside the data | as in `LOG_LINK.md` |
| Fokianos and Tjøstheim 2011, "Log-linear Poisson autoregression", Journal of Multivariate Analysis 102 | the textbook model $\log\lambda_t = d + a\log\lambda_{t-1} + b\log(1+Y_{t-1})$ | I could not confirm its exact stability condition today; nothing here rests on it |
| views-models#842 run B log; `validation_datafactory_df.parquet` of run B (2026-12-24) | section 5 | checked today |
