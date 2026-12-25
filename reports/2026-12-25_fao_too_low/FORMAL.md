# How gate and body are combined: today's rules and the proposed replacement, in formal terms

2026-12-25. Written to be worked through line by line.

Every statement has one of these marks.

- **[Definition]** a choice of notation, or a rule as the code applies it.
- **[Proved]** follows from the definitions; the proof is given here.
- **[Assumption]** something that has to be true about the network or the world, and may not be.
- **[Checked]** measured today on saved forecasts; the source file is named.
- **[Read]** taken from the independent method review of today; not re-measured by me.

The document has one argument:

1. The network returns two estimates of the same quantity, the chance of any deaths (§2.3).
2. Every rule for making a draw is a way of settling that disagreement (§6).
3. Today's rules settle it in a way that is wrong whenever the network is right (§4).
4. The proposed rule settles it by two assumptions and leaves the size of an event as a remainder (§5, §7).

---

## 1. Setting and notation

**[Definition]**

- Cells $i = 1, \dots, n$, with $n = 64{,}742$.
- Violence types sb, ns, os. Everything below is done for each type separately, so the type is not written.
- $t_0$: the last month with recorded data. Forecast months $h = 1, \dots, 36$ are the months $t_0 + h$.
- $y_{i,t} \in \lbrace 0, 1, 2, \dots \rbrace$: recorded deaths in cell $i$ in month $t$.
- $Y_{i,h}$: the deaths in cell $i$ in month $t_0 + h$, a random variable at the time of the forecast.
- $\sigma(z) = 1 / (1 + e^{-z})$ and $\operatorname{logit}(p) = \log\frac{p}{1-p}$.
- One model makes $R = 16$ trajectories $r = 1, \dots, R$ (4 dropout passes, 4 trajectories in each).

For a cell, a month and a trajectory, where no confusion can arise, I drop the indices and write $Y$, $z$, $\mu$, $\theta$.

**The two true quantities.** Let $\mathcal{I}$ be the information the forecast is conditioned on.

$$\pi := P(Y > 0 \mid \mathcal{I}), \qquad e := E[Y \mid \mathcal{I}], \qquad s := E[Y \mid Y > 0, \mathcal{I}] .$$

**[Proved] Lemma 1 (a count is a chance and a size).** For every distribution on $\lbrace 0, 1, 2, \dots\rbrace$ with $0 < \pi < 1$:

$$P(Y = 0) = 1 - \pi, \qquad P(Y = k) = \pi \, g(k) \quad (k \ge 1), \qquad e = \pi \, s ,$$

where $g(k) := P(Y = k \mid Y > 0)$ is a distribution on $\lbrace 1, 2, \dots\rbrace$ with mean $s$. The pair $(\pi, g)$ is unique.

*Proof.* $P(Y = k) = P(Y > 0) \, P(Y = k \mid Y > 0)$ for $k \ge 1$. Then $e = \sum_{k \ge 1} k \, \pi \, g(k) = \pi s$. $\square$

This is an identity, not a model. In the literature a model written as $(\pi, g)$ is called a hurdle or two-part model (Cragg 1971; Mullahy 1986, Section 2).

---

## 2. What the network returns, and what each part estimates

For each cell, month and trajectory the network returns three numbers.

**[Definition]**

- The **gate**: $z \in \mathbb{R}$, and $p := \sigma(z)$.
- The **body**: $\mu > 0$ and $\theta > 0$, the mean and shape of a negative binomial distribution $X \sim \mathrm{NB}(\mu, \theta)$:

$$f(k; \mu, \theta) = \frac{\Gamma(k + \theta)}{\Gamma(\theta) \, k!} \left(\frac{\theta}{\theta + \mu}\right)^{\theta} \left(\frac{\mu}{\theta + \mu}\right)^{k}, \qquad k = 0, 1, 2, \dots$$

with $E[X] = \mu$ and $\operatorname{Var}(X) = \mu + \mu^2 / \theta$.

- The body's own chance of being above zero:

$$q := P(X > 0) = 1 - f(0; \mu, \theta) = 1 - \left(\frac{\theta}{\theta + \mu}\right)^{\theta} .$$

- The package raises $\mu$ and $\theta$ to at least $10^{-6}$ before it draws or scores. **[Checked]** `nb_core.py`, lines 25 and 28, release 0.3.1. All formulas below use the raised values.

### 2.1 The gate

**[Definition]** The gate is trained on the indicator $\mathbb{1}[y > 0]$, on all cells, with the weighted cross-entropy

$$\ell_{\text{gate}}(p; y) = -\,w \, \mathbb{1}[y > 0] \log p \;-\; \mathbb{1}[y = 0] \log(1 - p), \qquad w = 2 .$$

**[Checked]** $w = 2$ (`loss_class_pos_weight`) in the configuration of all eight FAO models.

**[Proved] Proposition 2 (what the gate estimates).** Let $\pi(x) = P(Y > 0 \mid x)$ for input $x$. The value of $p$ that minimises the expected loss $E[\ell_{\text{gate}}(p; Y) \mid x]$ is

$$p^\ast(x) = \frac{w \, \pi(x)}{w \, \pi(x) + 1 - \pi(x)}, \qquad\text{that is}\qquad \operatorname{logit} p^\ast(x) = \operatorname{logit} \pi(x) + \log w .$$

*Proof.* The expected loss is $-w \pi \log p - (1 - \pi) \log(1 - p)$. It is convex in $p$. Its derivative $-w\pi/p + (1 - \pi)/(1 - p)$ is zero at $p = w\pi / (w\pi + 1 - \pi)$. Then $p/(1-p) = w \, \pi/(1-\pi)$. $\square$

So a perfectly trained gate does **not** return $\pi$. It returns $\pi$ with its odds doubled. The chance itself is recovered by $\sigma(z - \log 2)$.

### 2.2 The body

**[Definition]** The body is trained on the count $y$, on **all** cells including those with $y = 0$, with the negative binomial log-likelihood $\ell_{\text{body}}(\mu, \theta; y) = -\log f(y; \mu, \theta)$.

**[Checked]** `body_supervision: 'all'` in the configuration of all eight FAO models.

**[Proved] Proposition 3 (what the body's mean estimates).** For any fixed $\theta > 0$ and any distribution of $Y$ given $x$ with a finite mean, the value of $\mu$ that minimises $E[\ell_{\text{body}}(\mu, \theta; Y) \mid x]$ is

$$\mu^\ast(x) = E[Y \mid x] .$$

*Proof.* $\log f(y; \mu, \theta) = y \log\frac{\mu}{\theta + \mu} + \theta \log\frac{\theta}{\theta + \mu} + \text{terms without } \mu$. Its derivative in $\mu$ is

$$\frac{\partial}{\partial \mu} \log f = \frac{y \, \theta}{\mu(\theta + \mu)} - \frac{\theta}{\theta + \mu} = \frac{\theta \, (y - \mu)}{\mu \, (\theta + \mu)} .$$

The expected derivative is zero if and only if $\mu = E[Y \mid x]$, and the expected log-likelihood is increasing below that value and decreasing above it. $\square$

Three things Proposition 3 does **not** say.

1. It says nothing about $\theta$, and so nothing about $q$. The mean can be right while $q$ is wrong. $\theta$ is fitted to the whole distribution at once, the zeros and the sizes together, and $q$ equals $\pi$ only if one negative binomial fits both. Example: if the sizes of real events are more spread out than that negative binomial allows, $\theta$ is pulled towards the sizes and $q$ moves away from $\pi$.
2. It is a statement about a perfect minimiser. A finite network that shares its weights over all cells and is stopped early need not reach it in every cell. §9 shows that it does not.
3. It does not hold for the mixture body of three of the FAO models: $w_1 \mathrm{NB}(\mu_1, \theta_1) + (1 - w_1) \mathrm{NB}(\mu_2, \theta_2)$. The mixture is not of the form used in the proof, so its mean $w_1 \mu_1 + (1 - w_1) \mu_2$ has no such guarantee.

This result is the standard one for likelihoods of this form (Gourieroux, Monfort and Trognon 1984). I cite that paper from memory; the proof above does not depend on it.

### 2.3 Two estimates of the same quantity

**[Proved]** From §2.1 and §2.2 the network holds two estimates of $\pi = P(Y > 0)$:

$$\hat\pi_{\text{gate}} = \sigma(z - \log w) \qquad\text{and}\qquad \hat\pi_{\text{body}} = q = 1 - \left(\frac{\theta}{\theta + \mu}\right)^{\theta} .$$

Nothing in the training makes them equal. Each head was trained by its own loss. Every rule for making a draw has to decide what to do when they differ. That is the whole subject of this document.

---

## 3. The rollout

**[Definition]** The network forecasts month by month. In trajectory $r$, the inputs for month $h$ are the recorded data up to $t_0$ and the trajectory's own earlier draws:

$$\left(z^{(r)}_{i,h}, \, \mu^{(r)}_{i,h}, \, \theta^{(r)}_{i,h}\right)_{i = 1..n} = \operatorname{Net}\!\left(y_{\cdot, \le t_0}, \; \tilde Y^{(r)}_{\cdot, 1}, \dots, \tilde Y^{(r)}_{\cdot, h-1}\right),$$

where $\tilde Y^{(r)}_{i,h}$ is the draw made by the rule of §4 from $\left(z^{(r)}_{i,h}, \mu^{(r)}_{i,h}, \theta^{(r)}_{i,h}\right)$. The delivered forecast of one model is the 16 draws $\tilde Y^{(1)}, \dots, \tilde Y^{(16)}$. The FAO product pools 8 models, 128 draws.

---

## 4. The rules used today

### 4.1 `soft_gate` (five models)

**[Definition]** $B \sim \mathrm{Bernoulli}(p)$ and $X \sim \mathrm{NB}(\mu, \theta)$, independent, and

$$\tilde Y = B \cdot X .$$

**[Checked]** `composition.py`, line 57, release 0.3.1.

**[Proved]**

$$P(\tilde Y = 0) = 1 - p + p \, f(0; \mu, \theta), \qquad P(\tilde Y = k) = p \, f(k; \mu, \theta) \quad (k \ge 1),$$

$$P(\tilde Y > 0) = p \, q, \qquad E[\tilde Y] = p \, \mu, \qquad E[\tilde Y \mid \tilde Y > 0] = \frac{\mu}{q} .$$

### 4.2 `threshold_gate` (three models, $\tau$ = 0.14, 0.16, 0.20)

**[Definition]** $\tilde Y = \mathbb{1}[p \ge \tau] \cdot X$. **[Checked]** `composition.py`, line 59.

**[Proved]**

$$P(\tilde Y > 0) = q \cdot \mathbb{1}[p \ge \tau], \qquad E[\tilde Y] = \mu \cdot \mathbb{1}[p \ge \tau] .$$

Every cell with $p < \tau$ has deaths with chance exactly 0.

### 4.3 Why these rules are wrong

**[Proved] Proposition 4.** Suppose both heads are perfect in the sense of Propositions 2 and 3, and the body's $q$ equals $\pi$. Then under `soft_gate`

$$P(\tilde Y > 0) = p \, \pi < \pi \qquad\text{and}\qquad E[\tilde Y] = p \, e < e \qquad\text{whenever } p < 1 .$$

*Proof.* Insert $q = \pi$ and $\mu = e$ into §4.1. $\square$

So the better the two heads are, the more certain it is that the draws are too low: the chance of deaths is multiplied by $p$, and so is the expected number of deaths. With $w = 2$ and a true chance $\pi = 0.05$, $p = 0.095$, and both are about ten times too low.

**[Proved] When `soft_gate` would be right.** The law $\tilde Y = B \cdot X$ is the zero-inflated negative binomial (Lambert 1992 for the Poisson case). It is the correct law if the two heads are trained **together** by the likelihood of that law:

$$P(Y = 0) = 1 - \rho + \rho f(0; \mu, \theta), \qquad P(Y = k) = \rho f(k; \mu, \theta) .$$

Then $\rho$ is not the chance of deaths. It is the chance of a hidden state in which deaths are possible, and $\mu$ is the mean in that state, not the mean over all cells. Our heads are trained **separately**, the gate on $\mathbb{1}[y > 0]$ and the body on $y$ over all cells. So the error can be stated in one sentence:

> **`soft_gate` applies the zero-inflated rule to two heads that were each trained to count the zeros on their own.** The zeros are removed twice.

`threshold_gate` is not a probability rule for the chance of deaths at all: it replaces the gate's chance by 0 or 1.

**[Checked]** On the test model (it uses `threshold_gate` with $\tau = 0.20$), two test periods, 13 start months each, sums over the start months, in % of recorded (`compose2_on_A.csv`, `compose2_on_B.csv`; months 1 / 18 / 36):

| delivered draws | cells with deaths, period A | period B | deaths, period A | period B |
|---|---|---|---|---|
| sb | 68 / 55 / 53 | 70 / 63 / 54 | 56 / 44 / 12 | 18 / 25 / 24 |
| ns | 25 / 15 / 12 | 31 / 20 / 25 | 29 / 17 / 17 | 43 / 26 / 33 |
| os | 31 / 15 / 13 | 37 / 23 / 21 | 50 / 25 / 13 | 41 / 21 / 4 |

---

## 5. The proposed rule

The rule replaces §4 after the rollout is finished. The numbers $z, \mu, \theta$ are those of §3. Nothing is retrained and nothing new is fed back.

### 5.1 Step 1: the chance of deaths

**[Definition]** For one month $h$, average the gate over the trajectories and take its log-odds:

$$\bar p_i := \frac{1}{R} \sum_{r=1}^{R} \sigma\!\left(z^{(r)}_{i,h}\right), \qquad \bar z_i := \operatorname{logit}(\bar p_i) .$$

Let $N$ be the average number of cells with deaths per month in the last 36 recorded months:

$$N := \frac{1}{36} \sum_{t = t_0 - 35}^{t_0} \#\lbrace i : y_{i,t} > 0 \rbrace .$$

Then

$$p'_i := \sigma(\bar z_i + a), \qquad\text{where } a \text{ is the solution of}\quad \sum_{i=1}^{n} \sigma(\bar z_i + a) = N .$$

There is one $a$ for each violence type, start month and forecast month. It is the same for all cells.

**[Proved] Lemma 5.** For $0 < N < n$ the solution $a$ exists and is unique.

*Proof.* $a \mapsto \sum_i \sigma(\bar z_i + a)$ is continuous and strictly increasing, with limits 0 and $n$. $\square$

**Why one shift for all cells.** **[Proved] Proposition 6.** Suppose that between the training data and the forecast month only the overall frequency of cells with deaths changes, from $\tau_0$ to $\tau_1$, while the distribution of the inputs within each class stays the same: $P_1(x \mid Y > 0) = P_0(x \mid Y > 0)$ and $P_1(x \mid Y = 0) = P_0(x \mid Y = 0)$. Then for every $x$

$$\operatorname{logit} \pi_1(x) = \operatorname{logit} \pi_0(x) + \log\frac{\tau_1}{1 - \tau_1} - \log\frac{\tau_0}{1 - \tau_0} .$$

*Proof.* By Bayes' rule $\frac{\pi_j(x)}{1 - \pi_j(x)} = \frac{P(x \mid Y > 0)}{P(x \mid Y = 0)} \cdot \frac{\tau_j}{1 - \tau_j}$ for $j = 0, 1$. Divide the two. $\square$

Together with Proposition 2 this says: if the gate is perfect up to its weight $w$, and only the overall frequency has moved, then the true chance is $\sigma(z + a)$ with **one** constant $a = -\log w + (\text{change in log-odds of the frequency})$. This is the prior correction of King and Zeng (2001, Section 4.1, Eq. 7); the same idea for classifiers in general is in Saerens, Latinne and Decaestecker (2002, cited from memory).

Step 1 therefore rests on two assumptions.

- **[Assumption B1]** The gate is wrong only by a constant in its log-odds. It ranks the cells correctly and its log-odds have the right spread.
- **[Assumption B2]** The number of cells with deaths in the forecast month equals the average of the last 36 months. This is a persistence assumption, the same for month 1 and month 36.

### 5.2 Step 2: the expected deaths

**[Assumption A]** The body's mean is the expected number of deaths, zeros included:

$$E[Y_i] = \mu_i .$$

The ground is Proposition 3. Its limits are the three points listed under it.

### 5.3 Step 3: the size of an event

By Lemma 1, a law for $Y$ is a chance and a size distribution. Step 1 fixes the chance. Step 2 fixes the mean. By Lemma 1 the mean size is then forced:

$$E[Y_i \mid Y_i > 0] = \frac{\mu_i}{p'_i} .$$

**This is the line you called nonsensical, and you were right about how I wrote it.** It is not a result. It is what is left when A and B are both imposed. The proposal has no model of the size of an event. The size is a remainder.

A mean is not yet a distribution. The shape is taken from the body.

**[Definition]** The negative binomial cut at zero, with parameters $m > 0$ and $\theta$:

$$g(k; m, \theta) := \frac{f(k; m, \theta)}{1 - f(0; m, \theta)}, \qquad k = 1, 2, \dots, \qquad\text{with mean}\qquad M(m, \theta) := \frac{m}{1 - \left(\frac{\theta}{\theta + m}\right)^{\theta}} .$$

**[Proved] Lemma 7.** For fixed $\theta > 0$, $m \mapsto M(m, \theta)$ is continuous and strictly increasing on $(0, \infty)$, with $M \to 1$ as $m \to 0$ and $M \to \infty$ as $m \to \infty$. So the equation $M(m, \theta) = c$ has exactly one solution for every $c > 1$ and none for $c \le 1$.

*Proof.* Write $\eta = \log\frac{m}{m + \theta}$, which is strictly increasing in $m$. Then $g(k) = b(k) e^{\eta k} / \sum_{j \ge 1} b(j) e^{\eta j}$ with $b(k) = \Gamma(k + \theta) / (\Gamma(\theta) k!)$. This is an exponential family in $\eta$, so the derivative of its mean with respect to $\eta$ is its variance, which is positive because $g(1) > 0$ and $g(2) > 0$. As $m \to 0$, $\left(\frac{\theta}{\theta + m}\right)^{\theta} = 1 - m + O(m^2)$, so $M \to 1$. And $M(m, \theta) \ge m$, so $M \to \infty$. $\square$

**[Definition]** For each cell and trajectory:

- if $\mu_i > p'_i$: $m_i$ is the solution of $M(m_i, \theta_i) = \mu_i / p'_i$, and the size is $S_i \sim g(\,\cdot\,; m_i, \theta_i)$;
- if $\mu_i \le p'_i$: $S_i = 1$.

The shape $\theta_i$ is not changed. For a mixture body, both component means are multiplied by one common factor, chosen so that the mean of the mixture given that it is above zero is $\mu_i / p'_i$; the weights and shapes are not changed.

### 5.4 The proposed law

**[Definition]**

$$Y'_i = B_i \cdot S_i, \qquad B_i \sim \mathrm{Bernoulli}(p'_i), \quad S_i \text{ as in §5.3}, \quad B_i \text{ and } S_i \text{ independent} .$$

$$P(Y'_i = 0) = 1 - p'_i, \qquad P(Y'_i = k) = p'_i \; g(k; m_i, \theta_i) \quad (k \ge 1) .$$

One draw is made for each trajectory $r$, with that trajectory's own $\mu^{(r)}_i, \theta^{(r)}_i$ and the common $p'_i$. Given these numbers, the draws are independent across cells, across months and across types.

**[Proved] Proposition 8 (what the law does).**

1. $P(Y'_i > 0) = p'_i$.
2. $\sum_i P(Y'_i > 0) = N$.
3. $E[Y'_i \mid Y'_i > 0] = \max(\mu_i / p'_i, \; 1)$.
4. $E[Y'_i] = \max(\mu_i, \; p'_i)$.
5. For $\mu_i > p'_i$: $\operatorname{Var}(Y'_i) = p'_i \, \dfrac{m_i + m_i^2 (1 + 1/\theta_i)}{1 - f(0; m_i, \theta_i)} - \mu_i^2$.

*Proof.* 1 is the definition of $B_i$. 2 is the equation that defines $a$. 3 is the equation that defines $m_i$, or $S_i = 1$. 4 is $p'_i$ times 3. 5: $E[S^2] = E[X^2] / P(X > 0)$ for $X \sim \mathrm{NB}(m, \theta)$, and $E[X^2] = m + m^2(1 + 1/\theta)$. $\square$

Items 3 and 4 hold by construction. They are what was imposed, not evidence that the law is right.

---

## 6. All rules in one frame

By §2.3 the network gives two estimates of the chance of deaths, $p$ (or $p'$) from the gate and $q$ from the body. Each rule is a way of using them. **[Proved]** from §4 and §5.

| rule | chance of deaths | mean size given deaths | expected deaths | what it trusts |
|---|---|---|---|---|
| `soft_gate` (today, 5 models) | $p \, q$ | $\mu / q$ | $p \, \mu$ | neither estimate of the chance: it multiplies them |
| `threshold_gate` (today, 3 models) | $q \cdot \mathbb{1}[p \ge \tau]$ | $\mu / q$ | $\mu \cdot \mathbb{1}[p \ge \tau]$ | the body, in cells the gate lets through |
| body alone | $q$ | $\mu / q$ | $\mu$ | the body for everything |
| plain hurdle | $p'$ | $\mu / q$ | $p' \mu / q$ | the gate for the chance; the body's sizes as they are |
| **proposed** | $p'$ | $\mu / p'$ | $\mu$ | the gate for the chance; the body's mean; the size is the remainder |

The last three agree exactly when $p' = q$. They differ by the factor $p' / q$:

- the plain hurdle changes the **expected deaths** by $p'/q$ and keeps the sizes;
- the proposed rule changes the **sizes** by $q/p'$ and keeps the expected deaths.

Neither is free. When the gate and the body disagree about the chance, one of the body's other two quantities has to give way.

---

## 7. What happens when an assumption fails

**[Proved] Proposition 9 (the error of the size).** Let $\pi_i$, $e_i$ and $s_i = e_i / \pi_i$ be the true chance, mean and mean size in cell $i$. For $\mu_i > p'_i$ the proposed mean size is $\hat s_i = \mu_i / p'_i$, and

$$\log\frac{\hat s_i}{s_i} = \log\frac{\mu_i}{e_i} - \log\frac{p'_i}{\pi_i} .$$

*Proof.* Divide $\hat s_i = \mu_i / p'_i$ by $s_i = e_i / \pi_i$. $\square$

In words: the error of the size is the error of the mean **minus** the error of the chance. The two errors do not average out. They add whenever they have opposite signs.

Three consequences.

**(a) A cell where the chance is too low gets events that are too large.** If $\mu_i$ is right and $p'_i = \pi_i / c$, then $\hat s_i = c \, s_i$.

**(b) The shift moves all sizes in low-chance cells by one factor.** **[Proved]**

$$\frac{p'_i}{\bar p_i} = \frac{e^{a}}{1 + \bar p_i (e^{a} - 1)} \;\longrightarrow\; e^{a} \quad\text{as } \bar p_i \to 0 .$$

So compared with using the gate as it is, the mean size in every low-chance cell is multiplied by about $e^{-a}$. For $a = -\log 2$ that is a factor 2.

**(c) A quiet cell with a small chance and a mean that is not as small gets large events.** Example: $\mu_i = 0.01$ and $p'_i = 0.0005$ give $\hat s_i = 20$ deaths per event, although no part of the network says that events in that cell are of that size.

---

## 8. What the proposed law does not model

**[Proved] Proposition 10 (the spread of the number of cells).** Let $K = \sum_i B_i$ be the number of cells with deaths in one draw. Then

$$E[K] = N, \qquad \operatorname{Var}(K) = \sum_i p'_i (1 - p'_i) < N .$$

$p'_i$ is the same for all 16 trajectories, and Step 1 gives every model the same $N$. So over all 128 pooled draws the number of cells with deaths has a standard deviation below $\sqrt{N}$. For example, with $N = 566$ that is below 24, or 4%.

*Proof.* The $B_i$ are independent Bernoulli variables. $\square$

The recorded number varies far more than that from month to month. So the law is too sure of the number of cells with deaths, and of every sum over cells or over months. Restoring the dependence between cells would need a further step, for example ordering the new draws by the ranks of the model's own trajectories (Schefzik, Thorarinsdottir and Gneiting 2013; Clark et al. 2004). That step is not part of the proposal and is not tested.

**[Proved] The months do not form a path.** By §3, $\left(z^{(r)}_{\cdot,h}, \mu^{(r)}_{\cdot,h}, \theta^{(r)}_{\cdot,h}\right)$ is a function of the old draws $\tilde Y^{(r)}_{\cdot, \lt h}$, not of the new draws $Y'^{(r)}_{\cdot, \lt h}$. So $Y'_{\cdot,h}$ is drawn from what the network says after seeing a past that is too empty (§4.3). The proposal repairs the last step of each month. It does not repair what the network is shown.

---

## 9. What the measurements say about the assumptions

One model (negative binomial body, `threshold_gate` 0.20), two test periods A and B, 13 start months each. Percentages are sums over the 13 start months of the forecast's expected number, divided by the recorded number. Months 1 / 18 / 36.

**The proposed law, in total.** **[Checked]** `compose2_on_A.csv`, `compose2_on_B.csv`, arm `anchored_base36`.

| | cells with deaths, A | B | deaths, A | B |
|---|---|---|---|---|
| sb | 104 / 98 / 93 | 93 / 89 / 75 | 78 / 66 / 18 | 27 / 38 / 38 |
| ns | 80 / 91 / 75 | 91 / 95 / 118 | 56 / 48 / 48 | 80 / 58 / 74 |
| os | 96 / 91 / 76 | 78 / 74 / 67 | 237 / 192 / 100 | 110 / 79 / 15 |

For single start months the cells range from 49% to 156%.

**Assumption A fails by kind of cell.** **[Checked]** `by_kind_A.csv`, `by_kind_B.csv`. Cells are split by whether they had any deaths of that type in the 36 months before the start. $\sum \mu$ in % of recorded deaths, month 1:

| | cells with recent deaths, A | B | cells without, A | B |
|---|---|---|---|---|
| sb | 62 | 21 | 1,111 | 514 |
| ns | 46 | 65 | 188 | 253 |
| os | 130 | 67 | 770 | 420 |

The body's mean is too low where conflict is and too high where it is not. Proposition 3 holds for a perfect minimiser; this network is not one.

**Assumption B1 fails in the same direction.** **[Checked]** same files. $\sum p'$ in % of recorded cells with deaths, month 1:

| | cells with recent deaths, A | B | cells without, A | B |
|---|---|---|---|---|
| sb | 93 | 84 | 300 | 186 |
| ns | 70 | 76 | 174 | 232 |
| os | 77 | 65 | 161 | 138 |

One shift gives the right total by taking cells away where conflict is and leaving too many where it is not.

**The remainder (§7).** **[Read]** from the independent review, 5 of 13 start months per period: the proposed mean size does not rise with $p'$ as recorded sizes do (rank correlation $-0.39$ to $+0.07$; for recorded sizes it is $+0.11$ to $+0.49$ in five of six cases), and cells with no deaths in 36 months get 1.1 to 2.2 times the recorded number of events at the 95th-percentile size.

**The plain hurdle against the proposed rule, same gate.** **[Checked]** `compose2_on_A.csv`, `compose2_on_B.csv`, arms `hurdle_pw` and `anchored_pw` (gate $\sigma(z - \log 2)$ in both). Mean Brier score for "deaths at or above the 80th-percentile size", change against the delivered draws in %, negative is better; month 1 / 18 / 36:

| | plain hurdle, A | proposed sizes, A | plain hurdle, B | proposed sizes, B |
|---|---|---|---|---|
| sb | −4.7 / −0.8 / −0.4 | −0.9 / +0.4 / +0.2 | −14.8 / −0.1 / +0.3 | −9.6 / −0.1 / −0.1 |
| ns | −9.0 / −1.9 / −1.8 | −3.9 / −0.7 / −1.0 | −5.2 / −1.6 / −1.1 | −2.6 / −0.7 / −0.6 |

In 11 of these 12 comparisons the body's own sizes are as good as or better than the remainder. But the plain hurdle's expected deaths for os are 227% to 437% of recorded in period A.

**What is not measured at all.** The five `soft_gate` models and the three models with a mixture body. Seven of the eight FAO models.

---

## 10. Summary in four lines

1. Today's rules are wrong by Proposition 4: they remove the zeros twice. This does not depend on any measurement.
2. The proposed rule is exactly "Assumption A, Assumption B, and the size as the remainder" (§5).
3. In total it gives about the recorded number of cells with deaths. It does not repair sb deaths.
4. Both assumptions fail in the same way, by kind of cell (§9), and by Proposition 9 the failure lands in the size.

---

## Sources

Found in my paper library and checked there today:

- Cragg, J. G. (1971). Some statistical models for limited dependent variables with application to the demand for durable goods. *Econometrica* 39(5). Section 2.
- Mullahy, J. (1986). Specification and testing of some modified count data models. *Journal of Econometrics* 33. Section 2, equations (11) and (12).
- Lambert, D. (1992). Zero-inflated Poisson regression, with an application to defects in manufacturing. *Technometrics* 34(1).
- King, G. and Zeng, L. (2001). Logistic regression in rare events data. *Political Analysis* 9(2). Section 4.1, equation (7).
- Schefzik, R., Thorarinsdottir, T. L. and Gneiting, T. (2013). Uncertainty quantification in complex simulation models using ensemble copula coupling. *Statistical Science* 28(4).
- Clark, M. et al. (2004). The Schaake shuffle. *Journal of Hydrometeorology* 5(1). Section 3b.

Cited from memory, not checked against the paper today:

- Gourieroux, C., Monfort, A. and Trognon, A. (1984). Pseudo maximum likelihood methods: theory. *Econometrica* 52(3).
- Saerens, M., Latinne, P. and Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities. *Neural Computation* 14(1).
