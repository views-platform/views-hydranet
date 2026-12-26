# The gate as the negative binomial's chance of deaths, the body as its shape

2026-12-25. Written while the two pod runs of the body with the exponential mean are training. It answers one question:
why does the body estimate both parameters of the negative binomial, when the gate already estimates a probability?
No package code and no pod are involved. The simulation ran on the laptop.

Every statement carries one mark.
**Definition** fixes a meaning. **Proved** follows from the definitions, with the proof given.
**Computed** is an exact calculation by `gate_shape_tables.py` or a test in `test_gate_shape_simulation.py`.
**Checked** was measured in this session on the thing it is about. **Read** comes from a paper or an earlier note.
**Simulated** is a result on synthetic data. **Argued** is reasoning that nothing here measures.

Notation follows the question, not my earlier note: $r$ is the negative binomial's shape (called $\theta$ in `LOG_LINK.md`),
$p$ its probability parameter, $m$ its mean, $g$ the gate's value and $z$ the gate's logit.

## 0. The claim in eight lines

1. (Proved) The gate is not $p$. The gate is $1 - p^{r}$. With the gate and $r$ the negative binomial is complete: $p = (1-g)^{1/r}$.
2. (Proved) This is the same family of distributions as today's body. Only the way two network outputs are turned into it changes, and the way they are trained.
3. (Proved, Computed) Written in the gate's logit, the mean is $m = r\,((1+e^{z})^{1/r} - 1)$. With $r \to \infty$ this is today's softplus mean. With $r = 1$ it is the exponential mean now on the pods. With $r < 1$ it is steeper still.
4. (Proved, Computed) Trained through the negative binomial's likelihood, the gate's logit gets the signal $g\,(y - m)/m$ from a cell: the relative error in size. It does not fade in large cells. So this form would also remove the cause found in `LOG_LINK.md`.
5. (Computed) The cost: the mean reacts strongly to both outputs at once. In a cell with mean 1,000 and $r = 0.5$, an $r$ that is 10% too large with the gate unchanged gives a mean 1.9 times too small. The errors of the two outputs must cancel almost exactly (correlation 0.98 to 0.995). In today's form an error in $r$ does not move the mean at all.
6. (Computed) Trained as the gate is trained today, on "deaths or none" only, the gate cannot carry the size: in a cell with mean 1,000 the count says 87 times ($r = 0.5$) to 125,000 times ($r = 2$) more about the gate's logit than "deaths or none" does.
7. (Simulated) In a small synthetic world both ways of training this form give the right size one month ahead in large cells (93 to 143% of the true mean in cells with 100 to 999 deaths last month; today's body 20 to 39%). With each month's draw fed back, in the world with $r = 0.5$ they stopped on the size limit in 4 of 6 runs; the body with the exponential mean in 0 of 3. Above the training range their mean bends up or down as $r$ drifts; the exponential body's stays proportional.
8. (Checked, descriptive) On today's two saved runs, the $r$ that would make today's gate carry the recorded state-based size is steady by size class (0.19 to 0.40). Cell by cell with one fixed $r$ the implied size is between 14% and 449,322% of the recorded one. Today's gate cannot be given this role as it is.

## 1. Setting

**Definition.** $Y \sim \mathrm{NB}(r, p)$ with $r > 0$, $0 < p < 1$:

$$P(Y = k) = \frac{\Gamma(k+r)}{k!\,\Gamma(r)}\; p^{r}\,(1-p)^{k}, \qquad m = E[Y] = \frac{r\,(1-p)}{p}, \qquad \mathrm{Var}[Y] = m + \frac{m^{2}}{r}, \qquad P(Y = 0) = p^{r}.$$

**Checked** (v0.3.1, `distributions/negative_binomial.py` line 40, as in `LOG_LINK.md` section 1). Today's body gives two raw outputs per cell and type and sets $m = \zeta(\text{raw}_0)$, $r = \zeta(\text{raw}_1)$, with $\zeta(u) = \log(1+e^{u})$ (softplus).

**Definition.** The gate is a third output per cell and type, $g = \sigma(z) = 1/(1+e^{-z})$. It is trained on the outcome "deaths or none" with a cross-entropy loss, so it estimates $P(Y > 0)$.

**Definition.** $x = -\log p$. All formulas are shortest in $x$: $\;P(Y=0) = e^{-rx}$, $\;m = r\,(e^{x} - 1)$.

## 2. The idea, made exact

**Proved (Proposition 1, the conversion).** For every $g \in (0,1)$ and $r > 0$ there is exactly one negative binomial with shape $r$ and $P(Y>0) = g$:

$$p = (1-g)^{1/r}, \qquad m(g, r) = r\left((1-g)^{-1/r} - 1\right).$$

In the other direction $g = 1 - \left(\dfrac{r}{r+m}\right)^{r}$. For fixed $r$ the map between $m > 0$ and $g \in (0,1)$ is one-to-one.

*Proof.* $P(Y=0) = p^{r} = 1 - g$ has the single solution $p = (1-g)^{1/r}$ in $(0,1)$; put it into $m = r(1-p)/p$. With $p = r/(r+m)$ the chance of none is $(r/(r+m))^{r}$, which falls strictly from 1 to 0 as $m$ grows. ∎

So the gate is not $p$, but the gate and $r$ together fix $p$. The body would give only $r$ and no mean.

**Consequence.** This is not a new distribution. Every forecast today's body can express, this form can express, and the reverse. Three things differ, and sections 3 to 5 take them in turn:
the function from the network's output to the mean (the link), the training signal, and what an error in one output does to the forecast.

In the gate's logit, $1 - g = 1/(1+e^{z})$ and $x = \zeta(z)/r$, so

$$m(z, r) = r\left((1+e^{z})^{1/r} - 1\right).$$

## 3. The link this implies

**Proved (Proposition 2).**

1. $r \to \infty$: $\;m \to \log(1+e^{z}) = \zeta(z)$, the softplus.
2. $r = 1$: $\;m = e^{z}$ exactly.
3. Small means ($e^{z} \ll 1$): $\;m \approx e^{z}$ for every $r$.
4. Large $z$: $\;\log m \approx z/r + \log r$.

*Proof.* (1) $r(e^{\zeta/r} - 1) \to \zeta$ as $r \to \infty$. (2) $(1+e^{z}) - 1 = e^{z}$. (3) $(1+e^{z})^{1/r} - 1 \approx e^{z}/r$. (4) $(1+e^{z})^{1/r} \approx e^{z/r}$ and the $-1$ is negligible. ∎
(1) and (2) are also **Computed**: `test_shape_one_is_the_exponential_mean_and_a_very_large_shape_is_today_s_softplus_mean`.

**What this says about today's body.** For a Poisson count, $P(Y>0) = 1 - e^{-m}$, and the logit of that is $\log(e^{m}-1)$, the inverse of the softplus.
So "mean = softplus(raw)" is the same statement as "raw is the logit of the chance of any deaths, if the count were Poisson".
Today's body uses the link that belongs to $r = \infty$ and a likelihood with a small $r$ (median 0.04 to 0.17 in cells with 100 or more deaths last month, Checked today, `predictions_today_A.txt` and `_B.txt`; the record's own is 0.43 to 0.52 for state-based deaths, Read from the baseline session's review).
The link that belongs to $r = 0.5$ rises twice as fast in $\log m$ as the exponential. The softplus does not rise in $\log m$ at all for large means; it rises in $m$.
The body now on the pods uses the link of $r = 1$.

**Computed.** The mean for a chance of deaths $g$ and a shape $r$ (`gate_shape_tables.txt`):

| $r$ | $g = 0.5$ | $g = 0.9$ | $g = 0.99$ | $g = 0.999$ |
|---|---|---|---|---|
| 0.25 | 3.75 | 2,500 | 25,000,000 | 250,000,000,000 |
| 0.5 | 1.5 | 49.5 | 4,999 | 500,000 |
| 1 | 1 | 9 | 99 | 999 |
| 2 | 0.83 | 4.3 | 18 | 61 |
| 5 | 0.74 | 2.9 | 7.6 | 15 |

## 4. The training signal

There are two ways to train the pair. **Joint:** both outputs through the negative binomial's likelihood. **Split:** the gate on "deaths or none" as today, and $r$ through the likelihood with the gate held fixed.

**Proved (Proposition 3, the gradient under joint training).** With $\ell(z, r; y)$ the log-likelihood of one cell,

$$\frac{\partial \ell}{\partial z} = g\;\frac{y - m}{m}.$$

*Proof.* $\ell = \text{const}(y, r) - r x + y \log(1 - e^{-x})$, so $\partial\ell/\partial x = -r + y\,\dfrac{e^{-x}}{1-e^{-x}} = -r + \dfrac{y\,r}{m} = \dfrac{r\,(y - m)}{m}$, using $e^{-x}/(1-e^{-x}) = p/(1-p) = r/m$. And $\partial x/\partial z = \sigma(z)/r = g/r$. ∎ **Computed:** `test_the_gradient_in_the_gate_s_logit_is_g_times_the_relative_error`.

- For a cell with no deaths the signal is $-g$. That is exactly the gate's signal today for such a cell.
- For a cell with deaths, today's gate gets $1 - g$, which says "raise the chance" and nothing about size. Here it gets $g\,(y/m - 1)$: the relative error in size.
- Compare the three bodies in a large cell ($m \gg r$), per unit of the raw output that carries the mean:

| body | signal | in a cell with $m = 1{,}000$, $r = 0.5$, $y = 2m$ |
|---|---|---|
| today (softplus mean) | $\dfrac{r\,(y-m)}{r+m}\cdot\dfrac{1 - e^{-m}}{m}$ | 0.0005 |
| on the pods (exponential mean) | $\dfrac{r\,(y-m)}{r+m}$ | 0.5 |
| gate and shape, joint | $g\,\dfrac{y-m}{m}$ | 0.98 |

So under joint training this form removes the fading signal that `LOG_LINK.md` section 3.3 names as the cause, as the exponential mean does.

**Computed (Proposition 4, how much one observation says about the gate's logit).** For fixed $r$, the Fisher information about $z$ is

$$I_z(\text{count}) = \frac{g^{2}}{r\,(1-p)}, \qquad I_z(\text{deaths or none}) = g\,(1-g), \qquad \frac{I_z(\text{count})}{I_z(\text{deaths or none})} = \frac{g}{r\,(1-p)\,(1-g)}.$$

*Proof.* The information about $\log m$ is $m\,r/(r+m) = r(1-p)$ (`LOG_LINK.md` section 3.3); multiply by $(\partial \log m/\partial z)^{2}$ from Proposition 5. A yes/no outcome with chance $\sigma(z)$ has information $g(1-g)$. ∎ The first formula agrees with the exact sum over all counts to six digits in ten cases (`gate_shape_tables.txt`, last column).

| mean, $r$ | $g$ | $z$ | count / "deaths or none" |
|---|---|---|---|
| 1, 0.5 | 0.42 | −0.3 | 2.2 |
| 10, 0.5 | 0.78 | 1.3 | 7.5 |
| 100, 0.5 | 0.929 | 2.6 | 26 |
| 1,000, 0.5 | 0.978 | 3.8 | 87 |
| 1, 2 | 0.56 | 0.2 | 1.9 |
| 10, 2 | 0.972 | 3.6 | 21 |
| 100, 2 | 0.9996 | 7.9 | 1,326 |
| 1,000, 2 | 0.999996 | 12.4 | 125,751 |

Reading. Under split training the gate learns its logit from "deaths or none" only. In large cells that outcome is nearly always "deaths", so it says almost nothing about whether the logit is 3.8 or 4.6. With $r = 0.5$ that difference is a mean of 1,000 against 5,000.
"Use today's gate as it is" therefore leaves the size to $r$, and $r$ then has to do two jobs: repair the mean and set the spread.

## 5. The cost: the two outputs must be right together

**Proved (Proposition 5, how the mean reacts).**

$$\frac{\partial \log m}{\partial z} = \frac{g}{r\,(1-p)} \;\to\; \frac{1}{r}, \qquad \left.\frac{\partial \log m}{\partial \log r}\right|_{z} = 1 - \frac{x}{1-p} \;\approx\; 1 - \log\frac{m}{r} \quad (m \gg r).$$

*Proof.* $\log m = \log r + \log(e^{x} - 1)$ with $x = \zeta(z)/r$. $\partial x/\partial z = g/r$ and $\partial x/\partial \log r = -x$; $\;\partial \log(e^{x}-1)/\partial x = 1/(1-e^{-x}) = 1/(1-p)$. ∎

**Computed** (`gate_shape_tables.txt`). The last two columns are the correlation between the errors of the two outputs that one observation leaves open, from the exact information matrix: in this form, and in today's form (mean and shape).

| mean, $r$ | $\partial\log m/\partial z$ | $\partial\log m/\partial\log r$ | correlation, gate and shape | correlation, mean and shape |
|---|---|---|---|---|
| 0.1, 0.5 | 1.05 | −0.09 | 0.36 | 0.000 |
| 1, 0.5 | 1.27 | −0.65 | 0.73 | 0.000 |
| 10, 0.5 | 1.64 | −2.2 | 0.92 | 0.000 |
| 100, 0.5 | 1.87 | −4.3 | 0.97 | 0.000 |
| 1,000, 0.5 | 1.96 | −6.6 | 0.98 | 0.000 |
| 0.1, 2 | 0.98 | −0.02 | 0.26 | 0.000 |
| 1, 2 | 0.83 | −0.22 | 0.65 | 0.000 |
| 10, 2 | 0.58 | −1.2 | 0.93 | 0.000 |
| 100, 2 | 0.51 | −3.0 | 0.985 | 0.000 |
| 1,000, 2 | 0.50 | −5.2 | 0.995 | 0.000 |

Reading.

- In a cell with mean 1,000 and $r = 0.5$: an $r$ that is 10% too large, with the gate unchanged, multiplies the mean by $1.1^{-6.6} = 0.53$. The same error in today's form leaves the mean where it is.
- The sensitivity to $r$ grows with $\log m$. It is largest in the cells where the body is worst today.
- The zeros in the last column are the known property that the mean and the shape of a negative binomial are estimated independently of each other (Lawless 1987; from memory, not verified against the paper; the zeros themselves are computed here).
- The correlations near 1 mean: the data fix one combination of the two outputs well (the mean) and each output alone badly. On the training data a likelihood fit makes the two errors cancel.

**Argued.** For cells and months the network has not seen, nothing makes the errors of two separate output heads cancel. Each head extrapolates on its own (`LOG_LINK.md` section 3.2).
In this form an uncancelled error is multiplied by $1/r$ and by $\log(m/r)$ on its way to the mean. In today's form and in the exponential-mean form the mean has one output of its own.
This is the structural risk of the idea. Nothing here measures it on HydraNet.

**Argued (stops).** There is no clamp, and there should be none. With $r = 0.1$ and a gate of 0.999 the mean is $0.1 \cdot 1000^{10} = 10^{29}$, and the forecast stops on the size limit.
Today's body gives a median $r$ between 0.04 and 0.17 in cells with 100 or more deaths last month (Checked on runs A and B). That $r$ was trained for another role, so it says nothing about what this form would learn; it shows only that such values occur.

## 6. When draws are fed back

The family of distributions is the same, so `LOG_LINK.md` section 5 applies unchanged to whatever mean the network learns as a function of last month's draw.
What is new is section 5 above: a month-to-month wobble in either output reaches the mean amplified. I have no proof in either direction. The simulation gives one small case.

## 7. Relation to what has been run

| | chance of none | size | numbers per cell | status |
|---|---|---|---|---|
| today (threshold gate, NB body) | the body's NB; the gate removes cells below 0.20 | body: mean and $r$ | 3 | delivered model |
| hurdle (zero-truncated NB body) | gate | body: mean and $r$ of the sizes above zero; not tied to the gate | 3 | tested earlier (Read from my notes of 2026-12-22, not re-checked today) |
| gate and body combined after training (this week's re-scoring) | gate, shifted or fitted | body, rescaled | 3 | no way eligible (`RESULT_COMPOSE.md`) |
| exponential mean (on the pods now) | as today | body: mean $= e^{\text{raw}}$ and $r$ | 3 | training |
| **this note** | gate | follows from the gate and $r$ | 2 | maths and simulation only |

The hurdle is the nearest relative. It also lets the gate set the chance of none, but its sizes have a mean of their own. This idea removes that freedom: one negative binomial, two numbers.

One variant uses the same information the other way round (mine, not asked for; not simulated): the network gives the gate and the mean, and $r$ is solved from $g = 1 - (r/(r+m))^{r}$.
A solution exists exactly when $g < 1 - e^{-m}$, that is when the gate gives fewer cells with deaths than a Poisson with that mean would. Then the mean has its own output and the gate sets the spread.

## 8. Simulation

### 8.1 Design

`gate_shape_simulation.py`, output in `gate_shape_simulation.txt`. The world is the one of `link_simulation.py`: 40,000 cells, 3% of them start with a lognormal size,
and each month's count is negative binomial with mean $0.01 + 0.95 \times$ last month's count. Two worlds: shape 2 (as before) and shape 0.5 (close to the recorded state-based deaths).
A small network reads $\log(1 + \text{last month's count})$ and gives two numbers. It trains on 12 months and forecasts 36. Three seeds per world.

Four arms, same data and training: **today** (softplus mean and $r$), **exponential** (the body on the pods), **joint** (gate and $r$, both through the likelihood), **split** (gate on "deaths or none" only, $r$ through the likelihood with the gate held fixed).
A forecast stops, as in the package, when a mean is not finite or a draw is above 1,000 times the largest training count.

Limits: one input, no recurrent state, no neighbours, no batch normalisation, one fixed shape in the whole world, and a chance of no deaths that is an exact power of last month's count. The record has none of these properties for certain.

### 8.2 What I wrote down before running, and what happened

| | written before | outcome |
|---|---|---|
| 1 | joint gives 80–120% of recorded deaths one month ahead in every class, both worlds, and an $r$ within a factor 1.5 of the truth | **Partly failed.** $r$: held in every class with deaths last month. Size: in the world with shape 2 it held in 14 of 15 classes and seeds (the exception: 130% of recorded, 120% of the true mean, in 1,000+); in the world with shape 0.5 it gave up to 143% (cells with 100–999) and 273% (1,000+) of the true mean |
| 2 | split gives the right chance of no deaths; in the world with shape 2 its $r$ is not within a factor 1.5 of the truth from 100 upwards | **Failed, in favour of the idea.** The chance of no deaths was right, and $r$ was 1.63 to 1.90 against a truth of 2 |
| 3 | split is closer in the world with shape 0.5 than with shape 2 | **Failed.** It was already close with shape 2 |
| 4 | no gate arm is better than the exponential body over 36 months, and a gate arm can stop | **Held.** With shape 0.5 the gate arms stopped in 4 of 6 runs; the exponential body in 0 of 3. With shape 2 nothing stopped and no arm was clearly better |

### 8.3 Results

**Simulated.** One month ahead: the mean given, in % of the true mean, in the two largest classes. Three seeds. (The file gives it in % of recorded deaths, and the true mean in % of recorded deaths; this table divides the two, because the class of 1,000+ is small and noisy: the true mean itself is 106% to 186% of the recorded deaths there.)

| world | arm | last month 100–999 | last month 1,000+ |
|---|---|---|---|
| shape 2 | today | 30, 30, 36 | 6, 6, 6 |
| | exponential | 95, 102, 107 | 87, 93, 99 |
| | joint | 110, 96, 110 | 120, 81, 102 |
| | split | 97, 93, 97 | 97, 83, 84 |
| shape 0.5 | today | 26, 20, 39 | 2, 1, 5 |
| | exponential | 103, 93, 95 | 112, 85, 81 |
| | joint | 107, 107, 143 | 130, 118, 273 |
| | split | 103, 93, 104 | 139, 83, 136 |

**Simulated.** The median $r$ given in the same two classes:

| world (truth) | today | exponential | joint | split |
|---|---|---|---|---|
| shape 2, 100–999 | 0.76–0.87 | 1.94–2.24 | 1.95–2.03 | 1.70–1.90 |
| shape 2, 1,000+ | 0.08–0.12 | 2.28–2.46 | 1.93–2.07 | 1.63–1.90 |
| shape 0.5, 100–999 | 0.24–0.34 | 0.46–0.51 | 0.46–0.52 | 0.49–0.57 |
| shape 0.5, 1,000+ | 0.02–0.10 | 0.41–0.49 | 0.43–0.53 | 0.50–0.61 |

**Simulated.** Far above the training months (largest training count 23,000 to 95,000): the mean given for a count of 10,000,000 last month, as a multiple of the right mean (9,500,000), and the $r$ given there. Three seeds.

| world | exponential | joint | split |
|---|---|---|---|
| shape 2 | 0.50, 0.57, 0.55 ($r$ 3.2, 4.5, 3.0) | 0.05, 0.01, 0.35 ($r$ 2.4, 2.7, 2.3) | 0.02, 0.01, 0.45 ($r$ 2.0, 2.5, 1.9) |
| shape 0.5 | 1.2, 0.68, 0.53 ($r$ 0.41, 0.37, 0.22) | 10.7, 0.99, 384 ($r$ 0.46, 0.57, 0.30) | 8.4, 0.20, 19 ($r$ 0.48, 0.71, 0.43) |

**Simulated.** 36 months, each month's draw fed back: the total at month 36 in % of the exact expected total, mean over 64 trajectories; or the month of the stop. "Truth" is 64 continuations of the true process, which shows how noisy this measure is.

| world | truth | today | exponential | joint | split |
|---|---|---|---|---|---|
| shape 2 | 226, 63, 67 | 50, 37, 56 | 52, 59, 124 | 262, 46, 155 | 62, 49, 52 |
| shape 0.5 | 25, 49, 55 | 18, 31, 48 | 28, 53, 55 | stopped month 6, 80, stopped month 5 | stopped month 6, 40, stopped month 11 |

### 8.4 Reading

1. **The size one month ahead is repaired by both ways of training.** Today's body gives 20–39% of the true mean in cells with 100–999 and 1–6% above; the gate arms give 93–143% and 81–273%.
2. **Split training works here, against my prediction.** **Argued:** in this world the chance of no deaths is an exact power of last month's count, so the gate's logit is a straight line in the network's input, $\log(1 + \text{count})$.
   The gate learns that line where "deaths or none" still varies (counts below 100), and a network continues a straight line correctly (`LOG_LINK.md` section 3.2). The world is kind to the idea in this respect. Whether the record is, I do not know.
3. **Above the training range the exponential body's mean stays proportional to the count, whatever its $r$ does** (0.50 to 1.2 times the right mean, while its $r$ drifts between 0.22 and 4.5).
   **The gate arms' mean bends with their $r$:** down where $r$ drifts up (to 0.01 times the right mean), up where it drifts down (to 384 times). This is Proposition 5 in a trained network.
4. **With draws fed back, bending up ends in a stop.** In the world with shape 0.5 a single draw can be many times its mean, lands above the training range, and the next mean is then more than proportional to it. That happened in 4 of 6 runs.
5. In the world with shape 2 nothing stopped, and at month 36 no arm is clearly better or worse than another; the truth's own 64 continuations range from 63% to 226%.

### 8.5 What today's real gate says (not a simulation)

**Checked** on the two saved runs of today's model (`quick_gate_logit_by_last_month.py`, output in the `.txt` beside it). Forecast month 1, state-based deaths, start months pooled.
The gate was trained with a weight of 2 on cells with deaths, so its odds are halved here. "$r$ needed" is the $r$ with which a negative binomial with the class's mean gate has the class's recorded mean.
The last two columns take the gate cell by cell with one fixed $r$ and give the implied mean in % of the recorded mean.

| run | deaths last month | cell-months | recorded mean next month | recorded share with deaths | gate | $r$ needed | implied, $r = 0.3$ | implied, $r = 0.5$ |
|---|---|---|---|---|---|---|---|---|
| A | 10–31 | 765 | 16.7 | 73% | 73% | 0.33 | 65,098% | 571% |
| A | 32–99 | 373 | 34.7 | 87% | 83% | 0.40 | 139,691% | 912% |
| A | 100–315 | 60 | 91.8 | 95% | 87% | 0.36 | 449,322% | 1,321% |
| A | 316–999 | 9 | 243 | 100% | 87% | 0.31 | 151,288% | 439% |
| A | 1,000–3,161 | 2 | 1,473 | 100% | 95% | 0.37 | 2,970% | 35% |
| B | 10–31 | 689 | 12.2 | 66% | 57% | 0.21 | 885% | 72% |
| B | 32–99 | 244 | 41.5 | 77% | 64% | 0.19 | 869% | 45% |
| B | 100–315 | 113 | 218 | 95% | 80% | 0.23 | 1,447% | 33% |
| B | 316–999 | 69 | 382 | 99% | 90% | 0.32 | 10,741% | 81% |
| B | 1,000–3,161 | 23 | 2,065 | 100% | 90% | 0.26 | 2,068% | 22% |
| B | 3,162+ | 18 | 2,126 | 100% | 92% | 0.28 | 1,033% | 14% |

Reading.

- Class by class, the $r$ that would make today's gate carry the recorded size is steady: 0.31 to 0.40 in run A and 0.19 to 0.32 in run B, over recorded means from 12 to 2,100. That is in the region of the record's own $r$. The idea is not far-fetched on the record.
- Cell by cell with one fixed $r$ it fails badly: 14% to 1,321% of the recorded mean with $r = 0.5$, and 869% to 449,322% with $r = 0.3$. A few cells with a gate very close to 1 get enormous means. This is the sensitivity of section 5 on real gate values.
- So today's gate, as it is, cannot simply be given this role. Both outputs would have to be trained together for it. The table says nothing about how a jointly trained model would do.
- Non-state and one-sided deaths are in the output file. For non-state the gate is too low in cells with 100 or more deaths last month (52% to 62% against a recorded 77% to 82%, classes with more than one cell), and the $r$ needed is 0.11 to 0.12.

## 9. Pseudocode

```
network outputs per cell and type:   z (the gate's logit),  s (raw shape)

activate(z, s):
    r = softplus(s)
    x = softplus(z) / r                 # x = -log p;  no clamp
    return (x, r)

chance of none      = exp(-r * x)       # = 1 - sigmoid(z), exactly
mean                = r * (exp(x) - 1)
log-likelihood(y)   = lgamma(y + r) - lgamma(r) - lgamma(y + 1) - r * x + y * log(1 - exp(-x))
draw                = Poisson(Gamma(shape r, scale exp(x) - 1))
stop with an error if the mean or a draw is not finite; the size limit of ADR-082 applies as today

joint training:   loss = -mean over all cells of log-likelihood(next month's count)
split training:   loss = cross-entropy(z; deaths or none) - mean log-likelihood with z held fixed
```

The log-likelihood never forms the mean, so it cannot overflow. Only the mean and the draw can.

## 10. Where this leaves the idea

- **It holds a real insight.** Today's softplus mean is this very form with $r$ fixed at infinity in the link (Proposition 2). That is a second, independent way to see why today's mean is too flat for counts with $r$ near 0.5.
- **It repairs the same cause as the exponential mean**, and by the same mechanism: a training signal that does not fade in large cells (Proposition 3).
- **It adds one thing the exponential mean does not have:** the chance of no deaths and the size come from one distribution, so the gate and the body cannot contradict each other.
- **It adds one risk the exponential mean does not have:** the size depends on two outputs whose errors must cancel (Proposition 5), and in the simulation that produced stops when draws were fed back in the world with a small $r$.
- **The variant in section 7** (gate and mean from the network, $r$ solved) would keep the first and avoid the second. It is not simulated.
- Which arms are run is not mine to decide. If the exponential mean passes its test on the pods, this form is a second step to weigh, not a replacement.

## 11. What I do not know

- Whether two output heads of HydraNet would keep their errors cancelled outside the training data (section 5). Only a trained model can show it.
- What $r$ this form would learn in the largest cells of the record.
- Whether the gate, trained jointly, would still be as good at "deaths or none" as it is today. Proposition 3 says its signal for cells without deaths is unchanged and its signal for cells with deaths changes from "raise the chance" to "match the size".
- Whether the threshold rule (a cell below 0.20 is set to none) has any place here. In this form the chance of none is already inside the distribution.

## Sources

| Source | Used for | Status |
|---|---|---|
| Lawless 1987, "Negative binomial and mixed Poisson regression" | the mean and the shape are estimated independently | from memory; the independence itself is computed in `gate_shape_tables.py` |
| `LOG_LINK.md` sections 3.2, 3.3, 5 | extrapolation of a head, information about $\log m$, fed-back draws | this folder |
| `RESULT_COMPOSE.md` | combining gate and body after training | this folder |
| baseline session's review of `LOG_LINK.md` | the record's own $r$ (0.43 to 0.52 state-based) | Read, not recomputed |
| views-hydranet v0.3.1 `distributions/negative_binomial.py:40` | today's link | checked today |
