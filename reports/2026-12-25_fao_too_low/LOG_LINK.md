# The link of the body's mean: maths, pseudocode and the planned test

2026-12-25. Written before any package code and before any pod. For review by the markov and baseline sessions.
Revised the same day after the reviews of the markov and baseline sessions; section 10 lists what changed.

Every statement carries one mark.
**Definition** fixes a meaning. **Proved** follows from the definitions, with the proof given.
**Assumption** is taken as true and can be false. **Checked** was measured in this session on the thing it is about.
**Read** comes from a paper, with a note on whether I verified it. **Simulated** is a result on synthetic data.

## 0. The claim in five lines

1. (Checked) The body's mean grows with the logarithm of last month's deaths. In the largest cells it is about 2% of recorded deaths.
2. (Proved + Assumption) The cause is the pair "inputs are log(1 + deaths)" and "mean = softplus(raw)", made worse by the negative binomial loss.
3. (Checked) A repair fitted at month 1 does not carry to months 18 and 36, because each month's draw is fed back in. A repair fitted separately per forecast month was not tried.
4. (Definition) The proposed change is one line: mean = exp(raw). Nothing else changes.
5. (Proved for the first-order description of section 5, at $b = 1$) The change removes a strong pull towards small values and replaces it with no pull at all. A 2% error per month in the learned month-to-month ratio becomes a factor 2 after 36 months.
6. (Both reviews; recomputed by me) The run is a sound test of the cause at month 1. Whether the size then survives to months 18 and 36 depends on whether the network's recurrent state carries a cell's longer history. The maths here cannot predict that, in either direction.

## 1. Setting

**Definition.** Cell $i$, month $t$, count $Y_{i,t} \in \{0,1,2,\dots\}$ of one violence type.

**Checked** (v0.3.1, `utils/hydranet_inference.py` line 658: "the model's dynamic inputs are `log1p(counts)` with no standardisation").
The network reads $x_{i,t} = \log(1 + Y_{i,t-1})$, and the same for earlier months through its recurrent state.

**Checked** (v0.3.1, `distributions/negative_binomial.py` line 40). The body has two raw outputs per cell, $r$ and $s$, and

$$\mu = \zeta(r), \qquad \theta = \zeta(s), \qquad \zeta(u) = \log(1 + e^{u}) \ \text{(softplus)}.$$

**Definition.** $X \sim \mathrm{NB}(\mu, \theta)$ has $E[X] = \mu$, $\mathrm{Var}[X] = \mu + \mu^2/\theta$, and log-likelihood

$$\ell(\mu,\theta;y) = \log\Gamma(y+\theta) - \log\Gamma(\theta) - \log y! + \theta \log\frac{\theta}{\theta+\mu} + y \log\frac{\mu}{\theta+\mu}.$$

Its derivative in the mean is $\partial \ell / \partial \mu = \dfrac{\theta\,(y-\mu)}{\mu\,(\theta+\mu)} = \dfrac{y-\mu}{\mathrm{Var}[X]}$.

**Definition.** The *link* is the function that turns $r$ into $\mu$. Today it is softplus. The *log link* is $\mu = e^{r}$.

## 2. What was measured

Model: copper_kettle configuration, negative binomial body, package 0.3.1. Two trained models: run A (outcomes up to month 504)
and run B (outcomes from 505). 13 start months each. Mean of the body averaged over the 16 trajectories.
Scripts: `cause.py`, `quick_mean_by_last_month.py`. Data: `cause_A.csv`, `cause_B.csv`.

**Checked.** State-based deaths, forecast month 1, means per cell-month within each size class of last month's deaths:

| deaths last month | run A: recorded next | run A: body's mean | run A: mean / log(1+last) | run B: recorded next | run B: body's mean | run B: mean / log(1+last) |
|---|---|---|---|---|---|---|
| 1 | 2.2 | 2.7 | 3.9 | 3.1 | 3.7 | 5.3 |
| 2–3 | 3.6 | 4.1 | 3.3 | 2.8 | 5.6 | 4.6 |
| 4–9 | 7.0 | 5.6 | 2.9 | 5.3 | 7.9 | 4.2 |
| 10–31 | 16.7 | 8.4 | 2.9 | 12.2 | 11.0 | 3.9 |
| 32–99 | 34.7 | 11.6 | 2.9 | 41.5 | 16.3 | 4.2 |
| 100–315 | 91.8 | 14.9 | 3.0 | 218 | 27.0 | 5.2 |
| 316–999 | 243 | 16.6 | 2.7 | 382 | 33.5 | 5.3 |
| 1,000–3,161 | 1,473 (one cell, two cell-months) | 16.5 | 2.2 | 2,065 | 37.7 | 5.1 |
| 3,162 and more | (none) | | | 2,126 | 42.5 | 4.8 |

- How much data this is: with 100 or more deaths last month, run A has 71 cell-months (in 41 cells, counted by the baseline session) and run B 223; with 1,000 or more, run B has 41 cell-months
  (in 20 cells; the largest cell holds 28% of the class's deaths, baseline session). Sums in these classes hang on a few cells.
- The last column of each run is nearly constant over four orders of magnitude: $\mu \approx c \cdot \log(1 + Y_{t-1})$ with $c \approx 3$ (run A) and $c \approx 5$ (run B).
- Non-state deaths: the same ratio is 2.4 falling to 1.5 (A) and 2.5 falling to 2.0 (B). One-sided: 1.4 to 1.1 and 1.3 to 1.2.
- The largest mean the body gave in any cell, any trajectory, month 1: state-based 26 (A) and 60 (B); non-state 15 and 16; one-sided 10 and 11.
- Slope of $\log \mu$ on $\log(1+Y_{t-1})$ over the classes from 10 upwards, state-based: 0.14 (A), 0.22 (B). Persistence would give 1.
- Median $\theta$ in cells with 100–999 deaths last month: 0.04–0.17. With 1,000 or more (state-based): 0.07 (A), 0.03 (B).
- Share of missing deaths: in run B, month 1, state-based, the cells with 100 or more deaths last month hold 46% of recorded deaths and get 2–11% of them.

**Checked** (`quick_undo_compression.py`). A map $\log E[Y] = a + b\mu + c\log\mu$, fitted by Poisson maximum likelihood on earlier start
months of the same model (month-1 pairs only), applied to later start months:
- month 1: Poisson deviance of the mean falls 7–16% in all six cases; state-based cells with 100–999 deaths last month go from 10–16% to 76–119% of recorded; with 1,000 or more from 2% to 36%;
- months 18 and 36: deviance changes by −9% to +9%; in run B the cells with 100–999 go from 2% to 8% and those with 1,000 or more from 3–4% to 10–14%;
  in run A, which has few such cells, the cells with 100–999 go from 25–49% to 44–84%.

So at month 1 the size is in the body's mean, compressed. At months 18 and 36 most of it is no longer there.

## 3. Why the mean is compressed

### 3.1 What the right answer requires of the network

**Assumption P (persistence, one month ahead).** For large cells, $E[Y_t \mid Y_{t-1} = y] = \alpha + \rho\,y$ with $\rho$ of order 1.
- (Checked, class sums) State-based, classes of 100 and more: recorded next over recorded last is 0.47–0.77 in run A and 0.24–1.24 in run B. Such ratios of sums are decided by a few very large cell-months.
- (Read: baseline session, on run B's recorded file, months 156–551, not recomputed by me) A negative binomial regression $\log E[Y_t] = a + b\log(1+Y_{t-1})$ gives $b = 0.99$ for cells with 100 or more
  and 0.96 for cells with 10 or more; the implied ratio next over last is 0.78 at 100 deaths and 0.74 at 1,000. So one month ahead $b \approx 1$ and $\rho \approx 0.75$.
- (Read: same source) With the mean of the 11 months before last month added: $b_{\text{last}} = 0.82$, $b_{\text{history}} = 0.23$. Part of the persistence sits in the history.
- (Checked by me, `Recorded` on run B's file, months 156–551) Recorded deaths $h$ months later over recorded deaths now, by class of the current month:

  | class | $h$ = 1 | 6 | 12 | 18 | 36 |
  |---|---|---|---|---|---|
  | 100–999 | 0.78 | 0.65 | 0.66 | 0.51 | 0.25 |
  | 1,000 and more | 0.47 | 0.17 | 0.23 | 0.30 | 0.05 |

  (The baseline session's own table, with a slightly different window, has 0.72, 0.54, 0.57, 0.43, 0.25 and 0.39, 0.13, 0.21, 0.29, 0.05.)
  A chain that only knows last month, with 0.75 per month, would give $0.75^{36} = 0.00003$ at month 36. The record keeps a quarter. The difference is the history.

**Proposition 1 (Proved).** Under Assumption P, with $x = \log(1+y)$, the raw output that gives the right mean is

$$\text{softplus link:}\quad r^{*}(x) = \zeta^{-1}\!\big(\alpha + \rho(e^{x}-1)\big) = \rho\,e^{x} + O(1), \qquad
\text{log link:}\quad r^{*}(x) = \log\!\big(\alpha + \rho(e^{x}-1)\big) = x + \log\rho + o(1).$$

*Proof.* Solve $\zeta(r) = \alpha + \rho(e^x - 1)$ and $e^r = \alpha + \rho(e^x-1)$ for $r$; $\zeta^{-1}(m) = m + \log(1 - e^{-m}) = m + o(1)$. ∎

Under the softplus link the network must compute an exponential of its input. Under the log link it must compute a straight line with slope 1.

### 3.2 What a network gives where it has seen little data

**Assumption L (linear beyond the data).** Where training data are sparse, $r$ is close to linear in $x$: $r \approx d + b\,x$.

Ground: (Read, verified in the library) Xu et al. 2021, Section 3.1, Theorem 1: a two-layer ReLU network trained by gradient descent in the
kernel regime becomes linear along any direction outside the training range. HydraNet is a convolutional recurrent network with
batch normalisation, so the theorem does not cover it. For HydraNet this is an assumption, supported by the measurement in section 2.
Cells with 100 or more state-based deaths in a month are rare: about 5 of 64,742 per month in run A's start months and 17 in run B's (Checked).

**Proposition 2 (Proved).** Under Assumption L, for large $y$:

$$\text{softplus link:}\quad \mu \approx d + b\log(1+y) \quad\text{(logarithmic in last month's deaths)}, \qquad
\text{log link:}\quad \mu = e^{d}\,(1+y)^{b} \quad\text{(a power of last month's deaths)}.$$

*Proof.* $\zeta(u) = u + o(1)$ for large $u$; $e^{d+bx} = e^d (1+y)^b$. ∎

The softplus line is the measured pattern of section 2 with $b = c$. Under the log link, persistence is the case $b = 1$, $e^{d} = \rho$.

### 3.3 The learning signal

**Proposition 3 (Proved).** The derivative of the log-likelihood in the raw output is

$$\text{log link:}\quad \frac{\partial \ell}{\partial r} = \frac{\theta\,(y-\mu)}{\theta+\mu}, \qquad
\text{softplus link:}\quad \frac{\partial \ell}{\partial r} = k(\mu)\cdot\frac{\theta\,(y-\mu)}{\theta+\mu}, \qquad k(\mu) = \frac{1-e^{-\mu}}{\mu}.$$

*Proof.* Chain rule with $\partial\ell/\partial\mu$ from section 1. Log link: $\partial\mu/\partial r = \mu$. Softplus: $\partial\mu/\partial r = \sigma(r)$, and
$e^{\mu} = 1 + e^{r}$ gives $\sigma(r) = e^{r}/(1+e^{r}) = 1 - e^{-\mu}$. ∎

| $\mu$ | 0.01 | 0.1 | 1 | 10 | 100 | 1,000 |
|---|---|---|---|---|---|---|
| $k(\mu)$ | 0.995 | 0.95 | 0.63 | 0.10 | 0.010 | 0.001 |

Three consequences (Proved from Proposition 3):

1. **For small means the two links are the same at the same raw value.** (A retrained network need not give the same raw value, so for the trained models this is a heuristic; prediction P4 tests it.) $k \to 1$, and $\zeta(r) = \log(1 + e^{r})$, so the softplus mean is $\log(1+m)$ where $m$ is
   the log-link mean: 99.5% of it at $m = 0.01$, 95% at 0.1, 69% at 1, 24% at 10. 95 to 98% of cells have a mean below 0.1 at month 1 (Checked,
   `cause_A.csv`, `cause_B.csv`: 61,300 to 63,400 of 64,742, by type and run). The change acts mostly on the remaining cells. The weights are shared, so the other cells can change too.
2. **For large means the softplus signal is $1/\mu$ of the log-link signal**, and the raw output has to travel $\mu$ times further:
   multiplying the mean by a factor $g$ needs a change of $\log g$ in $r$ under the log link and of about $(g-1)\mu$ under softplus.
3. **A single free raw value, as an illustration.** Let one cell have its own $r$, changed by plain gradient ascent with rate $\eta$, target $y \gg \mu \gg \max(1,\theta)$.
   Softplus: $\dot\mu \approx \eta\theta\,y/\mu^{2}$, so $\mu(t) \approx (3\eta\theta\,y\,t)^{1/3}$: the mean grows with the cube root of the time and of the target.
   Log link: $\dot\mu \approx \eta\theta\,(y-\mu)$, so $\mu(t) = y\,(1 - e^{-\eta\theta t})$: the same time for every size.
   The real network shares weights and uses Adam, so this shows only how the signal per cell scales. It is not a model of the training.

**Proposition 3b (Sketch, for one observation).** With the mean too low, the likelihood can be raised by lowering $\theta$ instead of raising $\mu$:
for $y \gg \mu$, $\partial \ell/\partial\theta < 0$ whenever $\theta > \theta^{*}(y,\mu)$, where $\theta^{*} \to 0$ as $y/\mu \to \infty$.
(Checked: the measured $\theta$ in the largest cells is 0.03–0.17, and smallest where the mean is most wrong: in run B's cells with 1,000 or more
state-based deaths the mean is 0.02 of the recorded deaths and the median $\theta$ is 0.03.)

Sketch of proof: $\partial\ell/\partial\theta = \psi(y+\theta) - \psi(\theta) + \log\frac{\theta}{\theta+\mu} + \frac{\mu - y}{\theta+\mu}$. For $y \gg \mu \gg \theta$ and small $\theta$ the last term is about $-y/\mu$
and the first two are about $1/\theta + \log y$, so the derivative is negative when $1/\theta < y/\mu - \log(y\theta/\mu)$, roughly $\theta > \mu/y$. ∎

Small $\theta$ has a second reading that Proposition 3b does not exclude: true zeros and mixed cells inside one size class also give a small $\theta$.

**Proposition 3c (Proved): a small $\theta$ also weakens the log link.** The information of one observation about $\log\mu$ is $\mu\theta/(\theta+\mu) \le \theta$.
So an over-forecast is pushed down by at most $\theta$ per observation, and the standard error of the learned $d$ is at least about $1/\sqrt{n\theta}$ from $n$ independent large cell-months.
Knowing $d$ to 0.02 needs $n\theta \approx 2{,}500$: 1,250 cell-months at $\theta = 2$, 25,000 at $\theta = 0.1$. With 5 to 17 such cells per month (section 3.2) the data may not fix $d$ that well.

Related (Read, from memory, not verified against the paper): Seitzer et al. 2022 show the same effect for Gaussian networks with a learned
variance: the mean's gradient is divided by the variance, so badly fitted points get little signal.

## 4. The proposed change

**Definition.** A new body, the log-link negative binomial:

$$\mu = e^{r}, \qquad \theta = \zeta(s).$$

Loss, draws, gate, the rule that combines gate and body, the feedback of draws, and the training schedule are unchanged.
The starting bias of $r$ is $\log 0.5$, so the starting mean is 0.5 as today.

**What it is not.** It is not a new loss, not a new distribution, not a correction after the forecast, and it adds no number to tune.

**Grounds.** Proposition 1 (the right answer becomes a line), Proposition 3 (the learning signal no longer shrinks with the size),
and common practice for count regression (the log link is the canonical link of the Poisson family; Read, verified in the library:
Murphy 2012, Section 9.3).

## 5. What the change does when draws are fed back

This is the risk. The softplus was chosen to avoid forecasts that grow without limit (Checked: ADR-063, archived, line 55).

**Definition (first-order description).** At large sizes write the trained body as $\mu_t = e^{d}\,(1+Y_{t-1})^{b}$ under the log link
(Proposition 2), and $Y_t \mid Y_{t-1} \sim \mathrm{NB}(\mu_t, \theta)$. This ignores the recurrent state, the neighbours and the gate.

**Proposition 4 (Proved): the mean path.** Let $m_t = E[Y_t]$ and $b > 0$.

1. $b < 1$: $m_t \le e^{d}(1+m_{t-1})^{b}$, so $m_t \le \max(m_0, m^{*})$ for all $t$, where $m^{*}$ is the one solution of $m = e^{d}(1+m)^{b}$. Bounded for every $d$.
2. $b = 1$: $m_t = e^{d}(1 + m_{t-1})$ exactly. Bounded if and only if $d < 0$. For $d = 0$ it grows by 1 per month. For $d > 0$ it grows like $e^{dt}$.
3. $b > 1$: $m_t \ge e^{d}(1+m_{t-1})^{b}$, which grows faster than any geometric rate once above the unstable solution of $m = e^{d}(1+m)^{b}$.
   That solution exists only if $d \le (b-1)\log(b-1) - b\log b$ ($-0.335$ at $b = 1.1$, $-0.098$ at $b = 1.02$); otherwise the mean runs away from any start.
   Where it exists it protects nothing, because a draw can exceed it.

The gate only removes deaths, so the upper bounds (case 1) survive it; the equality of case 2 and the lower bound of case 3 do not.

*Proof.* $u \mapsto (1+u)^{b}$ is concave for $b<1$, linear for $b=1$, convex for $b>1$; apply Jensen's inequality to $E[\mu_t]$, then iterate the
increasing map $m \mapsto e^{d}(1+m)^{b}$. ∎

| $d$ per month ($b = 1$) | −0.05 | −0.02 | −0.01 | 0.01 | 0.02 | 0.05 |
|---|---|---|---|---|---|---|
| factor on the mean after 36 months, $e^{36d}$ | 0.17 | 0.49 | 0.70 | 1.43 | 2.05 | 6.05 |

$b$ matters as much as $d$. From 1,000 deaths with $d = 0$, iterating $m \mapsto (1+m)^{b}$ for 36 months (for $b<1$ an upper bound on the mean, for $b>1$ a lower bound; recomputed by me):

| $b$ | 0.9 | 0.95 | 0.98 | 1 | 1.02 |
|---|---|---|---|---|---|
| after 36 months | 5 | 9 | 37 | 1,036 | 1.3 million |

So under the log link **the forecast of the largest cells is only as stable as the learned $b$ and $d$ are exact**: at $b = 1$, 2% too high per month doubles the total at month 36,
and a slope of 0.9 instead of 1 forgets the size almost as today's link does.

**What Assumption P's numbers do and do not show** (both reviews). The measured one-month ratios are 0.24 to 1.24, so $\log\rho$ is about $-0.76$ to $-0.26$ in run A, not near 0.
A ratio of 0.77 per month compounded over 36 months is 0.00008. Large cells do not vanish like that, so the one-month ratios are partly a return towards the cell's own longer-run level.
The first-order description cannot express that.
With the measured one-month values $b \approx 1$, $d \approx \log 0.75 = -0.29$, case 2 gives the limit $e^{d}/(1-e^{d}) = 3$ deaths: a log-link body that only used last month would let large cells fall away, as today's does.
The scenario "2% too high per month doubles the total" needs $d$ near 0, which the one-month data do not show. **Whether arm E keeps the size at months 18 and 36 depends on the recurrent state carrying the history.**

**Proposition 4b (Proved): a bounded mean is not a bounded variance.** At $b = 1$, $E[Y_t^2 \mid Y_{t-1}] = \mu_t + \mu_t^2(1 + 1/\theta)$, so $E[Y_t^2]$ is multiplied by about $e^{2d}(1+1/\theta)$ per month.
It is bounded only if $d < -\tfrac12\log(1+1/\theta)$: $-0.20$ at $\theta = 2$, $-1.2$ at $\theta = 0.1$.

**With a recurrent state** (markov review; the algebra is mine to check on the pod, not proved here for HydraNet). Write $\log\mu_t = d + a\log\mu_{t-1} + b\log(1+Y_{t-1})$.
At large sizes the persistence is $a + b$, while each draw enters only through $b$. With $a + b = 1$ and small $b$ the level moves by $d + b\log G_t$ per month instead of $d + \log G_t$: much less noise.
This is the favourable case, and it is what a network that reads a long history could learn. It also means the slope on last month alone (prediction P3) can be low while the cause is still the link.

**Proposition 4' (Proved, given $\mu_t = c\log(1+Y_{t-1})$): today's link, for comparison.** $m_t \le c\log(1+m_{t-1})$, an upper bound that contracts to the
solution of $m = c\log(1+m)$: 5.7 for $c = 3$, 11.3 for $c = 4.5$, 14.5 for $c = 5.3$. The mean itself is lower, because with a small $\theta$
$E[\log(1+Y)]$ is far below $\log(1+E[Y])$. A positive solution needs $c > 1$; for one-sided deaths ($c$ of 1.1 to 1.4) it is 0.2 to 0.9. A cell of any size falls to at most about ten deaths
within a few months. (Checked: in run B, cells with 100–999 state-based deaths last month get 11% of recorded deaths at month 1 and 3% at months 18 and 36.)

So today's link is stable because it forgets the size. The log link keeps the size and loses that stability. Within means that depend on last month only, there is no third way.
A mean that returns to the cell's own longer-run level keeps the size and is stable; the count-space term of question 4 is one such form (markov review). It is not proposed now: one variable at a time.

**Proposition 5 (Proved): the typical path is below the mean path.** At large sizes $Y_t \approx \mu_t G_t$ with $G_t \sim \mathrm{Gamma}(\theta, 1/\theta)$, $E[G]=1$.
For $b = 1$: $\log Y_t \approx d + \log Y_{t-1} + \log G_t$, a random walk with drift $d + \psi(\theta) - \log\theta$, and $\psi(\theta) - \log\theta < 0$ for all $\theta$.

| $\theta$ | 0.03 | 0.1 | 0.3 | 1 | 2 | 10 |
|---|---|---|---|---|---|---|
| $\psi(\theta) - \log\theta$ | −30.4 | −8.1 | −2.3 | −0.58 | −0.27 | −0.05 |
| $P(G < 0.01)$ | 0.80 | 0.53 | 0.20 | 0.01 | 0.00 | 0.00 |

With $\theta = 0.1$, more than half of the draws of a cell with mean 2,000 are below 20, and the mean is carried by rare draws many
times too large. Fed back, most trajectories of that cell collapse and a few grow.

Three additions from the markov review, recomputed by me:
- The random walk describes only paths that stay large. $P(Y = 0)$ at mean 2,000 is 0.37 for $\theta = 0.1$ and 0.72 for $\theta = 0.03$; such a path drops to zero in one month.
- A larger $\theta$ does not remove the effect. At $b = 1$, $d = 0$ the typical path after 36 months is $e^{-9.7} = 0.00006$ of the start at $\theta = 2$ and 0.16 at $\theta = 10$.
- One cell starting at 1,000, $b = 1$, $d = 0$: the mean of 16 trajectories at month 36, over the true mean (4,000 repetitions):

| $\theta$ | 2 | 10 | 30 |
|---|---|---|---|
| median | 0.04 | 0.68 | 0.93 |
| 5th to 95th percentile | 0.008 to 1.2 | 0.24 to 2.5 | 0.54 to 1.7 |

So 16 trajectories cannot measure the month-36 mean of a single large cell unless $\theta$ is about 30 or more, or the recurrent state damps the draws (the case $a + b = 1$ with small $b$ above).

**Consequence.** The $\theta$ that the retrained body gives in large cells matters as much as its mean. Today's small $\theta$ there is
explained by Proposition 3b (it covers for the mean being wrong). **Assumption T:** with the mean right, $\theta$ in large cells comes out larger, near what the record itself shows.
Ground (Read: baseline session, maximum likelihood on run B's recorded file, mean from the regression of section 3.1): the shape of a single cell's next month given last month is
0.48 (state-based, 100–999), 0.43 (state-based, 1,000 and more), 0.26–0.31 (non-state, 100 and more), 0.11–0.15 (one-sided, 100 and more).
The body's state-based $\theta$ of 0.03–0.17 is 3 to 15 times below the record's. Assumption T is not proved. It is the second thing the pod run tests.

**The record itself is that wide** (Checked by me, state-based cells with 100 or more deaths, 3,221 cell-months): 11.5% have no deaths the next month; the median of next over last is 0.59;
the 10th to 90th percentile runs from 0 to 1.54. At $\theta = 0.5$ the drift of Proposition 5 is $-1.27$ per month. So trajectories that collapse, beside a few large ones, are what the record does.
That is not a fault of the body. Its cost is that totals of large cells at month 36 are noisy with 16 trajectories, whatever the link.

**The size limit.** The package stops a forecast whose draw exceeds a fixed multiple of the largest training value (ADR-082). The log link
can reach it through Proposition 4 case 2 or 3, or through Proposition 5 with a small $\theta$. A stop is a result, not a failure of the run.

## 6. Simulation

`link_simulation.py`, seeds 0, 1, 2. Synthetic months with a known answer: $Y_t \sim \mathrm{NB}(0.01 + 0.95\,Y_{t-1},\ \theta = 2)$; 3% of 40,000 cells start
with a lognormal size. A small network (one input $\log(1+Y_{t-1})$, two hidden layers of 64) gives mean and shape. Same data and training for
three arms. Written down before running: the softplus arm with the negative binomial loss gives well under half of recorded deaths
where last month had 100 or more, and its 36-month forecast falls far below the truth; the log-link arm does neither and does not explode.

**Simulated**, one month ahead: mean in % of recorded deaths, three seeds:

| arm | last month 100–999 | last month 1,000+ | largest mean / largest recorded |
|---|---|---|---|
| softplus, negative binomial (today) | 28, 30, 36 | 7, 6, 6 | 155/6,795; 133/8,737; 242/22,371 |
| softplus, Poisson loss | 106, 127, 133 | 55, 66, 53 | 1,489; 1,949; 2,699 |
| log link, negative binomial | 89, 103, 107 | 94, 101, 105 | 5,339/6,795; 7,095/8,737; 18,718/22,371 |

**Simulated**, 36 months with draws fed back: mean total over 64 trajectories in % of the exact expected total
$E[\text{total}_t] = 0.95^{t}\,\text{total}_0 + 0.01\,N\,(1-0.95^{t})/0.05$, at months 1 / 6 / 12 / 18 / 24 / 36 (`link_simulation.txt`):

| arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| softplus, negative binomial (today) | 48 / 36 / 36 / 38 / 43 / 51 | 29 / 21 / 22 / 25 / 29 / 37 | 41 / 31 / 34 / 39 / 44 / 56 |
| softplus, Poisson loss | 96 / 127 / 160 / 189 / 217 / 263 | 80 / 122 / 162 / 197 / 232 / 303 | 94 / 155 / 218 / 277 / 336 / 453 |
| log link, negative binomial | 95 / 72 / 59 / 53 / 47 / 53 | 94 / 73 / 68 / 60 / 60 / 62 | 104 / 119 / 117 / 127 / 121 / 125 |
| the one realised world | 86 / 86 / 72 / 100 / 98 / 65 | 78 / 70 / 63 / 48 / 48 / 46 | 93 / 113 / 113 / 48 / 45 / 57 |

- The prediction held one month ahead for the softplus arm and for the log-link arm, in all three seeds.
- With draws fed back, the log-link arm starts at 94–104% and ends between 47% and 127% of the expected total; today's arm starts at 29–48% and ends at 37–56%.
  It neither explodes nor keeps the level exactly: a small error in the learned ratio compounds in either direction (Proposition 4).
- **Withdrawn:** the first version of this section compared the totals with the one realised world and read "up to 2.6 times the truth" as an overshoot.
  The realised world is itself 45–113% of the expected total, and single continuations of the true process range from about 35% to 350%. That reading was noise (markov review).
- Changing only the loss (softplus with Poisson) repairs part of the mean and then grows to 2.6 to 4.5 times the expected total in every seed.
  In this simulation the link is sufficient at month 1 and the loss alone is not.
- Limits: one input, no recurrent state, no neighbours, no gate, no batch normalisation, and a true process that only knows last month with a ratio of 0.95.
  The record has a one-month ratio near 0.75 with the rest carried by the history (section 3.1). So the 36-month rows say little about HydraNet (baseline review).
  The simulation shows that the mechanism of section 3 exists and has the measured shape at month 1.

## 7. Pseudocode

The body (the only new code in the package):

```
class LogLinkNegativeBinomial(NegativeBinomialFamily):      # its own `body` value (ADR-079 and ADR-081; Read, from my notes)

    activate(raw):                      # raw has 2 channels per cell and type
        mean  = exp(raw[0])             # was softplus(raw[0])
        shape = softplus(raw[1])        # unchanged
        if any value of mean is not finite: stop with an error     # no clamp, no upper limit
        return (mean, shape)

    initial_raw_bias():
        return (log(0.5), inverse_softplus(1.0))            # same starting mean 0.5 and shape 1.0 as today

    loss, draw, mean, chance of any deaths:  inherited, unchanged
```

Training and forecasting (unchanged, shown so the reviewer sees where the body sits):

```
train:      for each lesson: (mean, shape) = activate(network(log1p(counts of earlier months)))
                             loss = -mean over all cells of NB log-likelihood(count of the next month; mean, shape)
                             + the gate's weighted cross-entropy, as today

forecast:   for each start month, each of 16 trajectories, each month t = 1..36:
                (mean, shape), gate = network(log1p(Y[t-1]), state)       # Y[0] is the last recorded month
                X ~ NB(mean, shape)
                Y[t] = X if sigmoid(gate) >= 0.20 else 0                  # the tested model's rule, unchanged
                the draw Y[t] is what the next month reads; it is the delivered draw
```

The test (one variable):

```
arm N (control): runs A and B as recorded on 2026-12-24 (package 0.3.1, copper_kettle configuration, NB body, threshold 0.20)
data:            arm E reads the same two recorded-deaths files that runs A and B read (file hashes compared before training); a new download can differ
environment:     the package versions of runs A and B (their versions.json), plus the branch
arm E:           the same configuration, seed, lessons and data; only `body` changed to the log-link negative binomial
both periods (A: outcomes up to 504; B: from 505), 13 start months each, recorder on, diagnostic plots on
package for arm E: the 0.3.1 tag plus only the new body, installed from a branch (no release)
scoring: cause.py and quick_mean_by_last_month.py for section 8; the existing scoring of delivered draws for use
```

## 8. Written down before the run

Test of the cause (month 1, where no draw has been fed back yet):

| | prediction for arm E | today (arm N) | the cause is refuted if |
|---|---|---|---|
| P1 | state-based, cells with 100 or more deaths last month: body's mean at least 50% of recorded deaths, in both periods, with a 90% interval from resampling cells whose lower end is above 25% | 2–16% | below 25% in both periods. One period passing and one failing: not settled |
| P1-ns | non-state, the same: at least 40% | 6–13% | below 20% in both periods |
| P3 | slope of $\log\mu$ on $\log(1+\text{last})$, classes from 10 upwards, state-based: 0.7 to 1.1. Reported beside it: the same slope on the mean of the last 12 months, $d$, and the record's own slope computed the same way (0.96–0.99 by the baseline session's regression) | 0.14 and 0.22 | both slopes below 0.4 |
| P4 | cells with 0–9 deaths last month: body's mean within a factor 1.5 of arm N's (section 3.3, consequence 1) | — | outside a factor 2 |
| P5 | state-based, median $\theta$ in cells with 100 or more deaths last month: between 0.25 and 1.0 (the record's is 0.43–0.52) | 0.03–0.17 | below 0.2: Assumption T is false |
| P6 | state-based, body's mean in cells with 100 or more deaths in the last known month, at months 18 and 36: between 30% and 300% of recorded. Below 30% is called collapse, above 300% explosion | A: 24% and 29%; B: 3% and 3% | — (this tests use at long horizons, not the cause) |

Risks I expect, stated as predictions:

- R1. The run may stop on the size limit at a later forecast month. One rare draw in any cell, trajectory and month is enough. If so: which month, type and cell, and the $b$, $d$ and $\theta$ there.
  Scoring of a stopped run, fixed now (my proposal, for Simon to accept or change): P1 to P5 are read from the months before the stop; the forecast is reported as "stopped at month $t$" and is not scored for use.
- R2. Totals at months 18 and 36 can be from half to several times the recorded number (Proposition 4). They do not test the cause.
- R3. If P5 fails (small $\theta$ stays), trajectories of large cells split into collapsed and very large ones (Proposition 5).
- R4. Even if P5 holds with $\theta$ between 1 and 10, the month-36 mean of a single large cell is not measurable from 16 trajectories (section 5). Month-36 results for the largest cells are then read as distributions over trajectories, not as means.
- R5. $b$ between 0.7 and 1.1 passes P3 and still spans "forgets the size by month 36" to "runs away" (table in section 5). P3 tests the cause at month 1 and says nothing about month 36.

Dropped after review: "largest mean above 500". An exponential link passes it with the wrong dynamics, and one cell decides it. The largest mean is reported, not tested.
One-sided deaths: reported, not tested. Too few large cells (17 cell-months with 100 or more in run B's start months), a $\theta$ near 0.1 in the record, and one training cell-month of 212,016 deaths (baseline session).

Use is a separate question from the cause. It is judged by the same scoring as runs A and B, every type and month separately, never pooled.
**Use is not judged on this one seed.** Changing the body changes the whole training path, so the same seed pairs nothing. For the cause the expected effect (2–16% to 50% or more) is probably larger than the spread between seeds (Estimated, not measured).

Yardsticks for cells with 100 or more state-based deaths in the last known month (Read: baseline session, means of simple forecasts computed from the record, in % of recorded deaths at months 1 / 18 / 36):
last value A 165 / 696 / 845, B 187 / 423 / 401; mean of the last 12 months A 64 / 271 / 329, B 67 / 152 / 145; mean of the last 36 months A 65 / 273 / 331, B 31 / 70 / 67.
Every simple forecast is too high at long horizons, because large cells fall back. Percent of recorded is not a proper score.

## 9. Questions to the reviewers

1. Is Proposition 3 right, and is "the signal is $1/\mu$ of the log-link signal while the distance is $\mu$ times longer" a fair reading under Adam and shared weights?
2. Is Proposition 4 right? Does the first-order description hide something that matters when a recurrent state carries the history?
3. Is Proposition 5 right, and is Assumption T reasonable? If $\theta$ stays small, is there a principled remedy that is not a clamp?
4. Alternatives I name and do not propose now (one variable at a time). Is one of them clearly better grounded?
   - Scale handling as in DeepAR (Read, from memory, not verified): divide the input by a per-series scale and multiply the mean by it.
   - A count-space term in the mean, $\mu = \zeta(r_1)\,\bar y + \zeta(r_2)$ with $\bar y$ a recent average in counts (the linear count autoregression of Ferland, Latour and Oraichi 2006; Read, from memory).
   - The log-linear count autoregression of Fokianos and Tjøstheim 2011, $\log\lambda_t = d + a\log\lambda_{t-1} + b\log(1+Y_{t-1})$, whose stability condition I remember as $|a+b|<1$ for same signs (Read, from memory, not verified). It is the textbook form of what the log link asks the network to learn.
5. For the baseline session: what do the baseline models give in cells with 100 or more deaths last month, at months 1, 18 and 36? Is "recorded next over recorded last" by size class the right measure of $\rho$? How much does a single large cell vary from one month to the next (which $\theta$ would describe it)?
6. Is the control sound: reusing runs A and B instead of rerunning them beside arm E?

## 10. What changed after the reviews

**markov session, 2026-12-25** (it read only this file; I recomputed every number of its that I use).
- Proposition 4: $b > 0$ stated; the condition for the unstable solution; the effect of the gate; the table in $b$; Proposition 4b on the variance; the paragraph on a recurrent state; the reading of Assumption P's numbers.
- Proposition 4': "contracts to" changed to an upper bound; the condition $c > 1$.
- Proposition 5: zeros; larger $\theta$ does not remove the effect; the table for 16 trajectories; Assumption T strengthened to "much larger".
- Proposition 3b marked as a sketch; Proposition 3c added (a small $\theta$ weakens the log link and limits how exactly $d$ can be learned).
- Section 6: the 36-month totals were compared with one realised world, which is itself very noisy. Rerun against the exact expected total; my first reading ("up to 2.6 times the truth is Proposition 4") is withdrawn.
- "There is no free choice" narrowed to means that depend on last month only.
- Section 8: P3 gets the slope on a 12-month mean; P5 gets a number; R1 gets a scoring rule for a stopped run; R4 and R5 added.
- Its overall view, which I share after recomputing: the month-1 test is well founded as a test of the cause; usable month-36 forecasts should not be expected from this change alone.
- On the literature (its search summaries, not the papers): the sufficient conditions known for the log-linear count autoregression exclude $b = 1$, so the edge case is not covered by a theorem either way; for the linear model with negative binomial noise the variance is finite only if $(a+b)^2 + b^2/\theta < 1$.

**baseline session, 2026-12-25** (it worked on run B's recorded file; where I recomputed, the text says so).
- Section 0, claim 3 narrowed: only a map fitted at month 1 was tried.
- Section 2: the one-cell row labelled; the number of cells behind the large classes stated.
- Section 3.1: persistence one month ahead is $b \approx 1$ with $\rho \approx 0.75$, not $\rho$ near 1; the record keeps a quarter of the size at month 36 through the history. I recomputed the table by horizon.
- Section 3.3, consequence 1 marked as a heuristic.
- Section 5: with $d \approx -0.29$ a body that only used last month collapses under the log link too; Assumption T grounded in the record's own shape (0.43–0.52 state-based); the record itself is that wide.
- Section 7: the same data files and environment for arm E, because a new download can differ (the baseline session saw a revised file on 2026-12-25 at country level).
- Section 8: P1 gets an interval and a rule for a split result; P2 dropped as too easy; P5 gets a band from the record; P6 (months 18 and 36) and P1-ns added; one-sided reported only; use not judged on one seed; yardsticks added.
- Its suggestion, not yet done: before the pod, simulate counts with a one-month ratio of 0.75 and a 36-month ratio of 0.25 and see whether a small recurrent log-link model keeps the size without exploding.

## Sources

| Source | Used for | Status |
|---|---|---|
| Xu, Zhang, Li, Du, Kawarabayashi, Jegelka 2021, "How neural networks extrapolate", Section 3.1, Theorem 1 | linear behaviour outside the training range | verified in the library |
| Murphy 2012, "Machine Learning: a Probabilistic Perspective", Section 9.3 | canonical links | verified in the library |
| Seitzer, Tavakoli, Antic, Martius 2022, "On the pitfalls of heteroscedastic uncertainty estimation with probabilistic neural networks" | variance-weighted gradient of the mean | from memory |
| Salinas, Flunkert, Gasthaus, Januschowski 2020, "DeepAR", scale handling | the same problem in another forecaster | from memory |
| Ferland, Latour, Oraichi 2006; Fokianos, Rahbek, Tjøstheim 2009; Fokianos, Tjøstheim 2011; Douc, Doukhan, Moulines 2013 | count autoregressions and their stability | from memory and from the markov session's search summaries; not verified against the papers |
| views-hydranet v0.3.1: `distributions/negative_binomial.py:40`, `utils/hydranet_inference.py:658`; ADR-063 (archived) line 55 | what the code does and why softplus was chosen | checked today |
