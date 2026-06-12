# Bayesian Posterior & Allocation Planner — Deep Dive (§7.3 / §10)

- **Date:** 2026-06-12
- **Status:** Explainer + recommendations — companion to the design spec
- **Spec:** [`2026-06-01-broker-dealer-ab-testing-framework-design.md`](./2026-06-01-broker-dealer-ab-testing-framework-design.md)
- **Scope:** How §7.3 (Bayesian posterior) and §10 (allocation planner / wheel) actually work, end to end, on a concrete example — including the full estimation mechanics, the nightly training/deployment pipeline for the planner and the wheel, alternatives with pros/cons at every fork, handling of split feature availability (assignment-time vs nightly-training), dynamic/continuous strata, and concrete recommendations.
- **Notation:** `§N` always refers to the spec; `Section N` refers to this document.

**Standing assumptions for this walkthrough**

1. An A/B experiment has run and CUPED (§7.2) has already been applied: the dataset is **one row per parent order** with `y_adj` (the CUPED-adjusted outcome). Parent-level performance is what we care about (Algo-level experiment ⇒ unit = parent order, per §2).
2. The features available at **scenario randomization/assignment time** differ from the features available at **nightly training time** (Section 6).
3. Sign convention throughout: **+ = cost**, so *negative δ means the treatment is cheaper*.

---

## Table of contents

1. [The running example and the data contract](#1-the-running-example-and-the-data-contract)
2. [§7.3 step by step — the Bayesian posterior](#2-73-step-by-step--the-bayesian-posterior)
3. [How estimation actually works](#3-how-estimation-actually-works)
4. [§10 step by step — the allocation planner and the wheel](#4-10-step-by-step--the-allocation-planner-and-the-wheel)
5. [The training pipeline for the planner and the wheel](#5-the-training-pipeline-for-the-planner-and-the-wheel)
6. [The two feature clocks](#6-the-two-feature-clocks)
7. [Dynamic strata and fully continuous features](#7-dynamic-strata-and-fully-continuous-features)
8. [Consolidated recommendations](#8-consolidated-recommendations)

---

## 1. The running example and the data contract

**Experiment:** `exp_vwap_adaptive`, Algo level, unit = **parent order**. Arms: `control` = VWAP-classic, `treat` = VWAP-adaptive, 50/50. Primary metric: arrival slippage in bps. CUPED has already run, so the dataset is one row per parent order:

| field | example | when it exists |
|---|---|---|
| `parent_order_id` | P-88412 | assignment time |
| `arm` | treat | assignment time (logged in `AssignmentRecord`) |
| `x_assign` (= `features_snapshot`) | adv_tier=2, size_bucket=L, session=open, client_tier=A | **assignment time** (what the in-path resolver saw) |
| `x_rich` | realized 5-day vol, time-weighted pre-arrival spread, 30-min pre-arrival momentum, batch cost-model-v2 score | **nightly only** (TCA pipeline joins it later) |
| `y_adj` | 3.4 bps | nightly (after fills + marks + CUPED) |

Two clocks matter throughout:

- **Decision clock** (microseconds, in-path `resolve()`): only `x_assign` exists. Anything the wheel conditions on must live here.
- **Learning clock** (nightly): `x_assign ∪ x_rich` plus outcomes. Anything the *analysis* conditions on can live here, with one restriction (Section 6, Rule 3).

After 10 trading days: **9,400 eligible parents (4,712 control / 4,688 treat)**. Strata for analysis = `adv_tier × size_bucket` = 9 cells. All numbers below are illustrative but internally consistent.

---

## 2. §7.3 step by step — the Bayesian posterior

### 2.1 Step 1 — what question the posterior answers

The estimand is the treatment effect on adjusted cost:

```
δ = E[y_adj | treat] − E[y_adj | control]      (globally, and per stratum: δ_s)
```

One fact frames everything: **because assignment was randomized by hash, the plain difference of means of y_adj is already unbiased.** The hierarchical model does not exist to remove bias — it exists to:

- (a) buy **precision**,
- (b) let **thin strata** reach conclusions by borrowing strength,
- (c) produce the **per-context effect map** that §10's wheel reuses verbatim.

### 2.2 Step 2 — the model

```
y_adj_i ~ StudentT(ν,  α_s(i) + δ_s(i)·1[arm_i = treat],  σ_s(i))

δ_s ~ Normal(δ_global, τ²)          # partial pooling of effects across strata
α_s ~ Normal(α_global, ω²)          # stratum baseline cost levels
δ_global ~ Normal(0, 0.5²) bps      # prior seeded from historical TCA
τ ~ HalfNormal(0.25) ;  ν ~ Gamma(2, 0.1) ;  σ_s ~ HalfNormal(tier-scaled)
```

Reading it line by line:

- **Student-t likelihood**: one 5%-of-ADV order caught in a halt can be a 200 bps outlier; a normal likelihood would let that single order swing the posterior for a week. The t's heavy tails discount it automatically (spec: "one monster order can't swing the posterior"). See Section 3.3b for the mechanism.
- **δ_s ~ Normal(δ_global, τ²)** is the partial pooling. τ is *learned*: if the 9 cells genuinely behave alike, τ shrinks and every cell rides the global estimate; if they genuinely differ, τ grows and cells keep their own estimates. You don't choose between "pool" and "don't pool" — the data does.
- **Prior N(0, 0.5 bps)** encodes "historically, algo tweaks of this kind move arrival slippage by a few tenths of a bp, centered on nothing." This is what makes continuous peeking (§7.4) safe in practice: early noisy data gets regularized toward zero instead of triggering a false ship.

### 2.3 Step 3 — what the raw data says, per cell

| cell (tier·size) | n (C/T) | mean_c | mean_t | raw δ̂_s | SE |
|---|---|---|---|---|---|
| T1·S | 1480/1455 | 3.10 | 2.85 | **−0.25** | 0.18 |
| T1·M | 610/598 | 4.00 | 3.70 | −0.30 | 0.29 |
| T1·L | 120/118 | 6.20 | 5.60 | −0.60 | 0.97 |
| T2·S | 980/975 | 4.40 | 4.30 | −0.10 | 0.32 |
| T2·M | 560/543 | 5.80 | 5.30 | −0.50 | 0.42 |
| T2·L | 88/91 | 9.50 | 8.10 | −1.40 | 1.57 |
| T3·S | 430/420 | 6.00 | 6.10 | +0.10 | 0.69 |
| T3·M | 410/405 | 8.20 | 7.60 | −0.60 | 0.70 |
| T3·L | 34/28 | 14.00 | 11.20 | **−2.80** | 3.81 |

Note the classic TCA shape: cost levels and noise both explode as liquidity falls, and the cells that matter most commercially (illiquid, large) are exactly the ones with 60 orders and a ±3.8 bps standard error. Read naively, T3·L says "treatment saves 2.8 bps!" — but it's 62 orders of noise.

### 2.4 Step 4 — what pooling does to those cells

For a normal approximation, the posterior for each cell is a precision-weighted blend of its own raw estimate and the global one, with weight

```
w_s = τ² / (τ² + SE_s²)
```

With the posterior for τ concentrating around 0.25:

- **T1·S** (SE 0.18): w ≈ 0.66 → posterior δ ≈ −0.25 — essentially keeps its own well-estimated value.
- **T2·L** (SE 1.57): w ≈ 0.025 → posterior δ ≈ −0.29 — its flashy raw −1.40 is shrunk almost entirely to the global effect.
- **T3·L** (SE 3.81): w ≈ 0.004 → posterior δ ≈ **−0.27, 95% interval [−0.76, +0.21]** — the raw −2.80 ± 3.8 became "probably about as good as everywhere else, still uncertain."

This is the spec's "thin strata conclude by borrowing strength": T3·L will never reach significance on its own 62 orders, but it inherits the global evidence — and symmetrically, its 62 orders still contribute their small precision weight to δ_global. Nobody gets to cherry-pick the noisy −2.8 cell into a marketing claim, and nobody waits six months for illiquid names to power up.

### 2.5 Step 5 — the global posterior, and the handoff to §7.4 decisions

Precision-weighting the cells gives a raw global δ̂ ≈ −0.274 bps with SE ≈ 0.125. Combining with the prior N(0, 0.5²):

```
posterior δ_global ≈ Normal(−0.258, 0.121²)
```

The three §7.4 rules read directly off this object:

- **P(beat)** = P(δ < 0) = Φ(0.258/0.121) ≈ **0.983** > 0.95 calibrated threshold → ship signal fires.
- **Expected loss** if we ship = E[max(0, δ)] = μΦ(μ/σ) + σφ(μ/σ) ≈ **0.0007 bps** — if we're wrong, the expected cost of shipping is seven ten-thousandths of a bp. Dollar-denominate against flow and it's the cleanest stop rule for a desk.
- **ROPE**: the 95% HDI [−0.50, −0.02] is *not* inside ±0.15, so this is a real improvement, not a practical tie.

Peeking nightly at this posterior is fine *because* the thresholds were calibrated by simulation and the prior regularizes early noise (the spec's honest caveat in §7.4).

### 2.6 Alternatives at each fork, with pros and cons

**Likelihood (chosen: Student-t)**

| alternative | pros | cons |
|---|---|---|
| Normal + winsorized y_adj | simple, fast, conjugate updates possible | winsor point is arbitrary; discards tail info; if the treatment specifically changes tail risk (often the *point* of an algo change), you've truncated the signal |
| Block bootstrap of means (spec mentions it) | assumption-free, handles within-day correlation | not a generative model — no posterior to feed Thompson sampling in §10, no natural partial pooling |
| asinh-transformed outcome | tames skew without dropping sign | effects become non-bps multiplicative quantities; harder to explain to compliance |
| symbol-day random intercepts (cluster effects) | parents in the same name on the same day share market shocks; fixes overstated precision | extra model complexity; worth it once you check the intra-cluster correlation — naive SEs can be meaningfully too small without it |

> **Recommendation:** Student-t with learned ν as the default. Add symbol-day random intercepts as soon as an ICC check on historical TCA shows nontrivial within-symbol-day correlation (it usually does) — overstated precision is the most dangerous failure mode for a stop rule. Keep block bootstrap as an offline cross-check, not the production engine.

**Pooling structure (chosen: hierarchical cells)**

| alternative | pros | cons |
|---|---|---|
| No pooling (independent δ_s) | per-cell unbiased, simplest | thin cells never conclude; 9 simultaneous noisy reads invite cherry-picking |
| Complete pooling (single δ) | maximum power for the ship/no-ship call | masks heterogeneity entirely — the wheel in §10 has nothing to learn from |
| Additive main effects (δ_s = a_tier + b_size) | far fewer parameters than 9 free cells; sensible when effects are roughly separable | misses genuine interactions (e.g., treatment only helps when *both* illiquid and large) |
| Continuous δ(x): Bayesian regression / GP / BART / causal forest | no arbitrary bins; see Section 7 | heterogeneity claims lean on model class; compute; explainability |

> **Recommendation:** hierarchical cells now (auditable, maps 1:1 to the wheel's context cells), with the Section 7 ladder as the upgrade path. If cell count grows (e.g., adding session → 27 cells), switch the cell prior to additive main effects + interaction shrinkage rather than fully free cells.

**Prior (chosen: historical TCA)**

| alternative | pros | cons |
|---|---|---|
| Flat / weakly-informative | feels "objective" | exactly what makes naive continuous peeking over-declare; you pay it back with harsher calibrated thresholds |
| Spike-and-slab (mass at δ=0) | excellent false-discovery control when running dozens of experiments | harder computation and communication |
| Empirical Bayes over past experiments' effects | best-calibrated option long-term | requires an experiment-history store you don't have on day one |

> **Recommendation:** start with the historical-TCA prior (N(0, 0.5²) bps scale justified by past cross-sectional dispersion); graduate to empirical Bayes across concluded experiments once ~10+ experiments have concluded. Revisit spike-and-slab only if the experiment count grows to the point where false-discovery control across the portfolio becomes the binding constraint.

**Inference engine** — see Section 3.8 for the full table and recommendation.

---

## 3. How estimation actually works

This section is the mechanical answer to "how does the model in Section 2.2 get fit?"

### 3.1 What is actually being estimated

The model has **32 unknown parameters**:

- 9 stratum effects δ_s, 9 stratum baselines α_s, 9 stratum noise scales σ_s
- 2 global means (δ_global, α_global), 2 spread hyperparameters (τ, ω), 1 tail parameter ν

"Estimation" in the Bayesian sense means characterizing the **joint posterior** over all 32 at once:

```
p(δ_g, α_g, τ, ω, ν, {δ_s, α_s, σ_s} | data)
  ∝  ∏ᵢ StudentT(y_adj_i | ν, α_s(i) + δ_s(i)·Tᵢ, σ_s(i))     ← likelihood: 9,400 rows
   × ∏ₛ N(δ_s | δ_g, τ²) · N(α_s | α_g, ω²) · HalfN(σ_s)      ← hierarchy: strata tied together
   × N(δ_g | 0, 0.5²) · HalfN(τ | 0.25) · Gamma(ν | 2, 0.1) …  ← priors
```

With a normal likelihood and no hierarchy this would have a closed form. The Student-t likelihood and the learned τ destroy conjugacy, so there is no formula — the posterior is characterized by **drawing samples from it**. The standard tool is Hamiltonian Monte Carlo with the No-U-Turn Sampler (NUTS), which is what Stan / PyMC / NumPyro run when you write the model down and call `sample()`.

The output is a matrix of, say, **4,000 draws × 32 parameters**, where each row is one complete, internally consistent hypothesis about the world that is plausible given the data. Every number reported downstream (P(beat), expected loss, HDI, the wheel's P(arm best | cell)) is a simple summary over the rows of this matrix. That's the whole interface.

### 3.2 What the sampler physically does

NUTS treats the negative log posterior as a potential-energy surface over the 32-dimensional parameter space and simulates a frictionless particle rolling on it:

1. **Transform to unconstrained space.** σ_s, τ, ω, ν are positive, so the sampler works with their logs (and adds the Jacobian). Now the space is all of ℝ³².
2. **Get gradients for free.** The log posterior is a differentiable function of all 32 parameters; autodiff supplies ∂logp/∂θ exactly. Each gradient evaluation is one vectorized pass over the 9,400 rows — microseconds.
3. **Warmup (≈1,000 iterations).** The sampler tunes the leapfrog **step size** (targeting ~80–90% acceptance) and a **mass matrix** (per-parameter scales, so a move in δ_g — pinned to ±0.12 bps — and a move in ν — spanning 4 to 30 — are taken in proportion). Warmup draws are discarded.
4. **Sampling (≈1,000 iterations × 4 independent chains).** Each iteration: random momentum kick, simulate the trajectory with leapfrog steps, double the trajectory until it starts to U-turn back on itself, pick a point along the path. Long coherent trajectories are why HMC moves through correlated, high-dimensional posteriors that random-walk samplers crawl through.
5. **4 chains from dispersed starting points** exist purely so you can verify they all found the same posterior (Section 3.7).

At this scale — 9,400 rows, 32 parameters — the nightly fit takes on the order of **10–60 seconds**. This is not a big-compute problem; it becomes one only at millions of rows, and there are standard outs (Section 3.8 scaling notes).

### 3.3 The two reparameterizations that make this specific model work

These are the difference between "wrote the model, it sampled badly" and a production-grade nightly job.

#### 3.3a Non-centered parameterization (the funnel problem)

The hierarchy as written — δ_s ~ N(δ_g, τ²) — creates **Neal's funnel**: when the sampler considers small τ, all the δ_s must squeeze into a tiny neighborhood of δ_g; when it considers large τ, they spread out. The joint geometry is a funnel whose neck the sampler physically cannot enter with any fixed step size — visible as "divergences" in the diagnostics, with the posterior for τ coming back silently truncated. This *will* happen in this model, because with only 9 strata, small-τ regions carry real posterior mass.

The fix is to sample standardized offsets instead, and build δ_s deterministically:

```
z_s ~ Normal(0, 1)            # what the sampler actually explores
δ_s = δ_g + τ · z_s           # derived, not sampled
```

Identical model, but the sampled space (z_s, τ) has no funnel — z and τ are a priori independent. Same for α_s with ω.

> **For hierarchies with few groups or weak per-group data — exactly our thin-strata regime — non-centered is mandatory, not optional.**

#### 3.3b The Student-t as a scale mixture (how robustness mechanically works)

A Student-t is a normal whose variance is randomly inflated per observation:

```
y_i | λ_i ~ Normal(μ_i, σ²_s / λ_i),    λ_i ~ Gamma(ν/2, ν/2),  E[λ_i] = 1
```

NUTS doesn't need this decomposition (it uses the t-density directly), but it tells you *what the estimator is doing*: each order effectively carries a weight λ_i in the mean update, and the posterior weight given a standardized residual z is

```
E[λ_i | rest] = (ν + 1) / (ν + z²)
```

Concretely, with ν ≈ 5: a typical order (z = 1) gets weight 6/6 = 1.0; a monster order — the 5%-ADV parent caught in a halt, sitting 6σ from its stratum mean — gets 6/41 ≈ **0.15**, one-seventh of a normal observation's influence, *automatically*, with no winsorization threshold anyone had to pick. And ν itself is learned (Section 3.4), so the degree of downweighting adapts to how heavy the tails actually are. This is the precise mechanism behind the spec's "one monster order can't swing the posterior."

### 3.4 How information flows between the levels during sampling

It helps to see what each parameter's conditional posterior looks like, because that's the structure the sampler is averaging over.

**Each δ_s is a precision-weighted compromise** between its own stratum's data and the global effect. Given the rest, approximately:

```
δ_s | rest ~ Normal( w_s·δ̂_s + (1 − w_s)·δ_g ,  … ),   w_s = τ² / (τ² + SE_s²)
```

where δ̂_s is the stratum's raw difference in means and SE_s ≈ σ_s·√(1/n_c + 1/n_t). At τ ≈ 0.25: T1·S has SE 0.18 → w ≈ 0.66, so it keeps two-thirds of its own raw −0.25; T3·L has SE 3.81 → w ≈ 0.004, so its wild raw −2.8 contributes almost nothing and it rides δ_g. The shrinkage in Section 2.4 isn't a post-processing step — it *is* this conditional, applied draw by draw.

**δ_g pools the strata and meets the prior.** Its conditional is a precision-weighted average of the δ_s draws against the N(0, 0.5²) prior. With 9,400 orders the data precision (~1/0.125²) dwarfs the prior precision (1/0.5²), so the prior contributes ~6% of the weight by day 10 — it mattered on day 1, which is exactly its job (regularizing early peeks).

**τ is learned from how much the strata actually disagree.** Its conditional asks: is the dispersion of the δ_s around δ_g bigger than their individual SEs alone would explain? If the 9 raw effects scatter exactly as their noise predicts, the excess dispersion is ~0 and τ's posterior concentrates near zero → strong pooling everywhere. If liquid and illiquid cells genuinely differ, τ grows and pooling relaxes.

> **Caveat to respect:** τ is informed by only 9 "observations" (the strata), so its HalfNormal(0.25) prior genuinely matters; a sensitivity rerun at HalfNormal(0.5) belongs in the nightly report.

**ν is learned from the residual tails.** The Gamma(2, 0.1) prior (mean 20, mode 10) covers everything from heavy-tailed (ν≈4) to effectively normal (ν≳30); the standardized residuals' tail mass pulls it down or lets it drift up.

This mutual dependence is also the argument for full joint estimation rather than plug-in shortcuts: the posterior for δ_T3·L automatically integrates over the *uncertainty in τ* — in draws where τ is small it hugs δ_g, in draws where τ is large it roams — rather than conditioning on one point estimate of τ as empirical-Bayes methods do.

### 3.5 What comes out, and how every downstream number is computed

The deliverable is the draws matrix. Five illustrative rows (of 4,000):

| draw | δ_g | τ | ν | δ_{T1·S} | δ_{T3·L} |
|---|---|---|---|---|---|
| 1 | −0.31 | 0.18 | 6.2 | −0.27 | −0.29 |
| 2 | −0.22 | 0.31 | 9.0 | −0.24 | −0.05 |
| 3 | −0.25 | 0.12 | 5.1 | −0.26 | −0.27 |
| 4 | −0.41 | 0.45 | 7.7 | −0.28 | −0.74 |
| 5 | −0.10 | 0.22 | 11.3 | −0.19 | −0.18 |

Read the columns: δ_{T1·S} barely moves across draws (its 2,935 orders pin it); δ_{T3·L} tracks δ_g when that draw's τ is small (rows 1, 3) and swings free when τ is large (row 4). That *is* partial pooling, visible in the raw draws.

Every consumer quantity is trivial arithmetic over rows:

- **P(beat)** = fraction of draws with δ_g < 0 → 0.983.
- **Expected loss** = mean of max(0, δ_g) over draws → 0.0007 bps.
- **95% HDI** = quantile band of the δ_g column.
- **§10's P(treat best | cell)** = fraction of draws with δ_s < 0, per cell — the wheel's allocation table is nine column-summaries of this same matrix.
- **Thompson sampling, literally** = draw one row at random and act on its per-cell argmin. The planner doesn't need a separate model; it samples rows of the analysis posterior. This is the concrete meaning of §10.2's "Thompson sampling *is* sampling the posterior we already compute."

### 3.6 Reference implementation

PyMC, with the non-centered hierarchy; Stan/NumPyro are line-for-line equivalent:

```python
with pm.Model(coords={"stratum": strata}) as m:
    s, t, y = stratum_idx, is_treat, y_adj            # 9,400 rows

    delta_g = pm.Normal("delta_g", 0.0, 0.5)          # prior seeded from historical TCA
    alpha_g = pm.Normal("alpha_g", 5.0, 3.0)
    tau     = pm.HalfNormal("tau", 0.25)
    omega   = pm.HalfNormal("omega", 2.0)

    z_d = pm.Normal("z_d", 0, 1, dims="stratum")      # non-centered offsets
    z_a = pm.Normal("z_a", 0, 1, dims="stratum")
    delta_s = pm.Deterministic("delta_s", delta_g + tau * z_d, dims="stratum")
    alpha_s = pm.Deterministic("alpha_s", alpha_g + omega * z_a, dims="stratum")

    sigma_s = pm.HalfNormal("sigma_s", tier_scale, dims="stratum")  # tier-scaled prior
    nu      = pm.Gamma("nu", 2.0, 0.1)

    pm.StudentT("obs", nu=nu, mu=alpha_s[s] + delta_s[s] * t,
                sigma=sigma_s[s], observed=y)

    idata = pm.sample(draws=1000, tune=1000, chains=4, target_accept=0.9)
```

Consumption:

```python
d = idata.posterior["delta_g"].values.ravel()         # 4,000 draws
p_beat   = (d < 0).mean()                             # §7.4 P(beat)
e_loss   = np.maximum(0, d).mean()                    # §7.4 expected loss
p_best_s = (idata.posterior["delta_s"].values < 0).mean(axis=(0, 1))  # §10 wheel table
```

### 3.7 Convergence diagnostics and nightly hardening

A posterior is only as good as its sampler run, so the nightly job gates on diagnostics before publishing:

- **R̂ < 1.01** for every parameter — the 4 chains agree on location and spread (they found the same posterior).
- **Effective sample size** (bulk and tail) comfortably in the hundreds — enough independent information to estimate tail quantities like P(beat) at the third decimal.
- **Zero divergences** — divergences are the funnel's smoke alarm; with the non-centered form they should be absent, and a recurrence means raise `target_accept` or investigate.
- **A posterior-predictive check** — simulate y_adj from the fitted model and compare tail behavior against the real data (validates the t-choice and ν).

If any gate fails: **don't publish** — alert, keep yesterday's posterior and allocations live. This is the analysis-side mirror of the spec's §6.4 fail-safe-to-status-quo principle: a wheel reallocating flow off an unconverged posterior is a silent failure mode, and the gate makes it loud instead.

### 3.8 Alternatives to full nightly NUTS, with pros and cons

| engine | pros | cons | where it fits |
|---|---|---|---|
| **Full NUTS refit nightly** (chosen) | exact (asymptotically), simple to operate, refit-from-scratch can't drift, handles t + hierarchy natively | compute grows with n — irrelevant at 10⁴–10⁵ rows, real at 10⁷ | the §7.3 decision posterior |
| Gibbs with the scale-mixture augmentation (Section 3.3b) | conditionally conjugate updates, easy to hand-roll, the classical approach | slower mixing than NUTS, more bespoke code to maintain | only if you must avoid autodiff frameworks |
| ADVI / variational | seconds instead of minutes | systematically **underestimates posterior variance** — inflates P(beat), the worst possible bias for a stop rule | intraday refreshes between nightly NUTS anchors, never the ship decision |
| Laplace / INLA-style approximation | very fast, accurate for Gaussian-ish posteriors | the t-likelihood and the 9-group τ produce skewed posteriors where tail probabilities (exactly what §7.4 consumes) go wrong | quick what-if scans in the duration simulator |
| Empirical Bayes / MAP (lme4-style point-estimate of τ, ω) | fastest, deterministic | treats τ as known → **understates uncertainty precisely in the thin strata**, the cells partial pooling exists to protect | offline sanity checks, prior elicitation |
| Streaming conjugate normal (per-arm sufficient statistics) | true real-time updates | no heavy tails, no hierarchy | the §7.5 guardrail, which needs speed and asymmetry, not refinement |

> **Recommendation:** full NUTS refit nightly as the only source of ship/no-ship posteriors; streaming conjugate stats for the §7.5 guardrail; ADVI permitted only for cosmetic intraday dashboard refreshes clearly labeled as approximate. Never let a variational posterior touch a stop rule.

**Scaling notes** if flow grows 100×: (1) the likelihood only enters through per-(stratum × arm) sums when ν is effectively normal, so a sufficient-statistics normal approximation on liquid strata + exact t on thin ones is a clean hybrid; (2) refitting on all data-to-date stays the right default — the dataset is append-only and the fit is linear in n, so "incremental posterior updating" buys complexity, not capability, until n is genuinely large.

**Prior seeding mechanics** (the "from historical TCA" line): fit this same hierarchical model across *past* experiments' concluded effects (or, cruder, take the cross-sectional dispersion of strategy-vs-strategy TCA differences) and set the δ_g prior scale to cover that distribution. That's how "0.5 bps" stops being a guess and becomes an empirical-Bayes choice.

---

## 4. §10 step by step — the allocation planner and the wheel

### 4.1 One engine, one question

The planner answers: *given each arm's posterior, the experiment's importance dials, and its risk cap, what fraction of eligible flow does each arm get next cycle?* The three modes are three formulas for that fraction, applied to the **same posterior object from Section 3**, written back to the registry as split weights, consumed by the same `resolve()`. Nothing about the in-path machinery changes — which is the entire point of §10.6's "configuration evolution, not a rewrite."

The nightly-training constraint fixes the planner cadence: **allocations update once per night and are frozen intraday**. That turns out to be statistically valuable, not just operationally convenient (Section 4.4). The full nightly pipeline that computes, validates, and deploys these allocations is Section 5.

### 4.2 Mode 1 — `fixed` (A/B today)

The planner returns the configured 50/50 regardless of the posterior. The posterior's only job is the §7.4 stopping decision. Pure explore.

### 4.3 Mode 2 — `info_gain` (adaptive A/B)

Still pure explore — the objective is *information*, not outcome — but flow is steered to where it teaches the most. Two distinct levers:

**(a) Between arms, within the experiment — Neyman allocation.** The variance of δ̂ is σ_c²/n_c + σ_t²/n_t, minimized by sampling each arm in proportion to its outcome noise: split_a ∝ σ_a. Example: in T2·L the treatment's adjusted outcomes are noisier (σ_t = 12.6 vs σ_c = 8.4 bps) → the optimal split there is 12.6/(12.6+8.4) = **60/40 toward treatment**, not 50/50. With equal noise, 50/50 is already optimal — which is why plain A/B defaults there.

**(b) Between cells (and between experiments sharing a layer) — the spec's `∝ var(post)·dist_to_threshold`.** Score each context cell by how uncertain it still is and how far it sits from a decision, and tilt the *diversion* share accordingly:

| cell | posterior var | decision state | flow action |
|---|---|---|---|
| T1·S | 0.02 | P(beat)=0.96, effectively decided | trim toward its exploration floor |
| T2·L | 0.06 | wide, undecided | boost diversion share |
| T3·L | 0.06 | wide, undecided | boost (tiny flow anyway — pooling does most of the work) |

Honest caveat: `var·dist_to_threshold` is a transparent, tunable heuristic, not an optimum.

| alternative | pros | cons |
|---|---|---|
| **Top-two Thompson sampling** | *the* textbook method when the objective is best-arm identification — which is exactly what "adaptive A/B" is; anytime guarantees; no hand-tuned score | less explainable to a committee than a two-factor score |
| Knowledge gradient | decision-theoretically optimal one-step lookahead | heavier computation, much harder to audit |

> **Recommendation:** ship the spec's heuristic first (transparency wins early); implement top-two Thompson as a config-flagged alternative and A/A-test the allocator itself before trusting it with importance-weighted flow.

### 4.4 Mode 3 — `thompson` (the wheel)

Mechanics, walked end to end. Say the allocator flips at **day 4**, when evidence is still partial. Nightly, for each context cell, take the posterior draws of δ_s and count the fraction in which each arm is best — that count *is* P(arm best | cell), and Thompson sampling means *allocating at that probability*:

| cell | P(treat best) | after floor ε=0.15 and risk_cap=0.80 | written to registry |
|---|---|---|---|
| T1·S | 0.88 | 0.80 / 0.20 | split = {treat: 80, control: 20} |
| T2·M | 0.74 | 0.74 / 0.26 | {74, 26} |
| T2·L | 0.62 | 0.62 / 0.38 | {62, 38} |
| T3·S | 0.55 | 0.55 / 0.45 | {55, 45} |
| T3·L | 0.66 | 0.66 / 0.34 | {66, 34} |

Then one order flows through the spec's §6.1 resolve machinery, unchanged: a T2·L parent arrives → `resolve()` computes u = hash01(salt, …, parent_id) = 0.41 → 0.41 < 0.62 → **treat**, and the assignment record logs the arm *and the probability vector and config version*. That log line is §10.5's governance answer — "routed to VWAP-adaptive because P(best | tier 2, large) = 0.62 under config v17" — fully replayable.

Three guard clauses in the spec's loop, and why each is load-bearing:

- **`clip(…, ε, cap)`** — the floor is not generosity, it's *statistical life support*: ε > 0 keeps every arm's propensity positive in every cell, which is precisely the positivity condition that keeps future causal reads possible (Section 7 leans on this hard). The cap is the best-ex constraint: never bet more than 80% of a cell's flow on a still-unproven arm.
- **`apply_stickiness`** — hysteresis so a client's similar orders don't flip arms night to night on posterior wobble (e.g., only move a cell's allocation when it changes by more than 10 points). Client-experience consistency, and it also reduces interference.
- **Guardrail veto (§7.5)** stays in force — Thompson exploits, the guardrail still cuts.

**Why the wheel is "nearly free" with this dataset:** the reward model E[y_adj | arm, cell] *is* the §7.3 hierarchical model — no new model is trained. And a subtle point worth stating: building the wheel on **y_adj instead of raw y is sound**, because the CUPED correction θ(X − E[X]) is the same for both arms given the context, so the *ranking* of arms within a cell is unchanged; the adjustment only shrinks the noise the wheel has to fight through.

**The nightly cadence as a statistical feature:** because propensities are frozen within each day, every day is a clean randomized experiment *conditional on (cell, day)*. That makes "batched Thompson" analysis straightforward — stratify by day, and the §7.3 model keeps working under the wheel. Continuously-updating propensities would force fully sequential off-policy machinery immediately.

### 4.5 Alternatives in §10, with pros and cons

**Bandit policy (chosen: Thompson)**

| alternative | pros | cons |
|---|---|---|
| UCB | no randomness; deterministic, simple audit story | deterministic choice ⇒ propensities collapse to 0/1 ⇒ off-policy analysis and per-cell balance die; behaves poorly with delayed/batched feedback (can't diversify within a batch) |
| ε-greedy | trivially simple | explores *uniformly*, wasting the exploration budget on arms the posterior already condemns; Thompson explores in proportion to remaining plausibility |
| EXP4 / adversarial bandits | robust if the environment games you | far too conservative; you pay adversarial-worst-case regret in a world that is merely non-stationary |
| Top-two Thompson | the right tool for the *adaptive A/B* stage (identification objective) | once you're exploiting (true wheel), plain Thompson is the better objective match |

> **Recommendation:** Thompson for the wheel, top-two Thompson for the adaptive-A/B stage, never UCB in this architecture (propensity collapse is disqualifying given how much of the framework depends on logged positive propensities).

**Reward model the wheel samples from (chosen: hierarchical Bayes per cell)** — alternatives once context goes continuous (Section 7):

| alternative | pros | cons |
|---|---|---|
| Bayesian linear/GLM Thompson (LinTS) | fast, well-understood, exact posterior sampling | assumes linearity |
| GP-Thompson | excellent uncertainty | O(n³) unless sparse/random-feature approximations |
| **BART / causal forests** | flexible, good uncertainty, the strongest "model tree" option for heterogeneity | slower; learned structure must be distilled before running in-path |
| Gradient-boosted trees + bootstrap | best raw fit | bootstrap uncertainty is ad hoc — risky as the thing Thompson literally samples |
| Neural / NeuralTS | maximum flexibility | governance opacity is a real cost in a best-ex regime |

**Non-stationarity handling** — exponential discounting of old likelihood terms (simple, one knob; effective sample size shrinks forever), sliding windows (transparent; cliff effects), or a state-space/dynamic model on δ_t (principled; the most machinery).

> **Recommendation:** exponential discounting with a half-life of a few weeks as the default; promote to a state-space δ_t only if discount-rate sensitivity analysis shows decisions actually flip with the knob.

---

## 5. The training pipeline for the planner and the wheel

Section 3 explained how the *posterior* gets fit; this section is the same treatment for the *planner*: what the nightly job physically does, stage by stage, from raw fills to a new allocation pushed to the resolvers.

### 5.1 What "training" means here — one model, two consumers

The first thing to internalize: at rungs 0–2 of the maturity ladder (Section 7.4), **the planner has no separate learner.** The §7.3 posterior fit (Section 3) is the single trained object; "training the wheel" = fitting that posterior + computing column summaries of the draws matrix. The ship/no-ship decision (§7.4) and the allocation (§10) are two summaries of one matrix — which means there is *no train/serve skew between analysis and wheel by construction*.

What is genuinely new in the planner pipeline is everything *around* the fit: attribution, constraint application, pre-deployment validation, compilation, and deployment. At rung 3 (continuous context), a true model-training stage appears — reward teacher → policy student → distilled artifact (Section 5.4).

### 5.2 The nightly cycle, stage by stage

```
        INTRADAY (allocations frozen, config version-pinned per parent)
 orders ──▶ resolve() ──▶ assignment log (WAL)        fills / marks / NBBO
                                  └───────────┬───────────────┘
        NIGHTLY (T+0 evening → T+1 open)      ▼
  S1  Attribution join        completed parents only; lost records dropped
  S2  Covariate + CUPED       x_rich joined; pooled θ; y_adj written
  S3  Posterior fit           Section 3 (NUTS + diagnostic gates)   [rung 3: +3a–3e]
  S4  Posterior summaries     P(best|cell), var, P(beat), E-loss per cell
  S5  Allocation computation  fixed | info_gain | thompson
  S6  Constraint application  guardrail mask → clip(ε,cap) → renorm → stickiness → integerize
  S7  Pre-deployment gates    OPE value check · exposure delta · SRM targets · starvation forecast
  S8  Publish                 registry version++ → compile artifact → push snapshot
        T+1: resolvers pin the new version for new parents; propensities logged per decision
```

**S1 — Attribution join.** Join the assignment log to fills/marks/NBBO on `parent_order_id`. Only **completed** parents enter: all fills received and the longest markout horizon (5m) matured. In-flight or partially-filled parents are deferred whole to the next night — never include partial outcomes, because partial fills are themselves treatment-affected (a mediator, Section 6 Rule 3). Unattributable records are dropped, not guessed (spec §6.4). Output: one candidate row per completed parent.

**S2 — Covariate and CUPED build.** Join `x_rich`; estimate θ = Cov(Y, X)/Var(X) **pooled across arms** — estimating θ per arm reintroduces bias through the adjustment itself — and write `y_adj = y − θ(x − x̄)`. (Our standing assumption "y_adj is given" begins at the output of this stage.) Optionally θ per stratum for extra variance reduction.

**S3 — Posterior fit.** Exactly Section 3, with its diagnostic gates (R̂, ESS, divergences, posterior-predictive). A failed gate stops the pipeline here — see Section 5.6.

**S4 — Posterior summaries.** Pure arithmetic over the draws matrix (Section 3.5): per (experiment, cell) → P(arm best | cell), posterior variance of δ_s, P(beat), expected loss, distance to the stop threshold. Milliseconds.

**S5 — Allocation computation (the mode switch).** This is the `alloc = {…}[e.allocator]` line of §10.3:

- `fixed` → return the configured splits unchanged.
- `info_gain` → Neyman splits within the experiment (∝ posterior σ per arm) plus `var·dist_to_threshold` scores to tilt diversion shares across cells/experiments (Section 4.3).
- `thompson` → alloc_a(cell) = P(a best | cell), straight from S4.

Note the implementation choice buried in the `thompson` line: this is **probability matching** — per-order Thompson sampling implemented as per-cell split *weights*, where the resolver's deterministic hash draw u realizes the randomization order by order. The alternatives (and why this one wins) are in Section 5.7.

**S6 — Constraint application.** Order matters; apply in this sequence:

1. **Guardrail mask** — arms paused by §7.5 get allocation 0; renormalize the survivors.
2. **Clip** every surviving arm to [ε, risk_cap].
3. **Renormalize** to sum to 1 — and note that renormalizing can push a value back outside its bound, so iterate clip→renorm to convergence (a two-arm case never needs more than one pass; K-arm cases occasionally do — "water-filling").
4. **Stickiness/hysteresis** vs *yesterday's published* allocation: move only if the change exceeds the hysteresis band (e.g., 10 points), and rate-limit the per-night move (e.g., max ±15 points).
5. **Integerize** to basis points for the registry schema.

Worked example on the day-4 table from Section 4.4, with hysteresis band 10 and rate limit ±15:

| cell | raw P(best) | after clip [0.15, 0.80] | yesterday | published |
|---|---|---|---|---|
| T1·S | 0.88 | 0.80 | 0.75 | **0.75** (Δ=5 < 10 → hold) |
| T2·L | 0.62 | 0.62 | 0.50 | **0.62** (Δ=12 > 10 → move; within ±15) |

**S7 — Pre-deployment gates.** Four checks before anything is published:

- **Off-policy value check:** estimate the expected cost of *tomorrow's proposed* allocation on the logged data (estimator in Section 5.4, stage 3e) and compare against the incumbent allocation. Block on regression beyond tolerance. The principle: *never deploy a policy that the data in hand says is worse than what's already running, no matter what the model believes.*
- **Exposure-delta report:** which cells and clients shift, by how much — the compliance artifact for §9's approval workflow.
- **SRM target refresh:** tomorrow's SRM monitor (§8.5) must test realized proportions against the *new* configured targets per (cell, config_version) — publish the expected proportions alongside the config, or the monitor false-alarms on every reallocation.
- **Starvation forecast:** reuse §8.3's `simulate_flow_share` — after floors and caps, does every still-learning arm get at least its minimum viable flow?

**S8 — Publish.** Write a new immutable registry version; compile the deployable artifact — a per-cell split table at rungs 0–2, a policy tree/grid at rung 3 (Section 5.4); push the snapshot to resolvers. New parents pin the new version at arrival (spec §6.3); in-flight parents finish under the old one. Tomorrow's data arrives under the new propensities — which are logged on every decision.

**Compute budget:** S1 is the long pole (TCA attribution, minutes); S3 is 10–60 s (Section 3.2); S4–S6 are milliseconds; S7's OPE is seconds. The whole cycle fits trivially in a nightly window — cadence is constrained by *outcome maturation* (markouts, late fills), not compute.

### 5.3 What gets "trained" in each mode

| mode | trained object | what S5 computes | anything else? |
|---|---|---|---|
| `fixed` | posterior only (feeds §7.4 stopping) | configured splits, passed through | no |
| `info_gain` | same posterior | Neyman splits + var·dist diversion scores | no |
| `thompson` (rungs 0–2) | same posterior | P(best \| cell) counting over draws | no |
| `thompson` (rung 3) | posterior **+ reward teacher + policy student + distilled tree** | P(best \| x) over continuous context | yes — Section 5.4 |

The first three rows are the punchline of Section 5.1: flipping `allocator` from `fixed` to `thompson` changes *one formula in S5* and nothing else in the pipeline. That is the spec's migration path (§10.6) made concrete.

### 5.4 Rung 3 — the full training pipeline, when context goes continuous

When the wheel graduates from 9 static cells to continuous context (Section 7), a genuine ML pipeline appears between S3 and S5. Five sub-stages:

**3a — Reward (teacher) model fit.** Fit E[y_adj | arm, x] on the *full* pre-treatment feature set x = x_assign ∪ x_rich — Bayesian GLM with arm × feature interactions, or BART for nonlinearity. Two hard requirements: the model must produce **uncertainty** (Thompson samples it — a point estimate cannot be Thompson-sampled), and if the structure is tree-learned, use **honest estimation** (sample-split: half learns structure, half estimates effects) so the heterogeneity isn't overfit.

**3b — Student projection.** The deployable policy may only see `x_assign` (Section 6, Rule 1). Fit a student model on the teacher's predictions over the empirical order distribution, restricted to x_assign inputs. Track the **teacher–student gap** (R², and expected-cost gap in bps): that number is simultaneously a model diagnostic and the business case for promoting a feature into the in-path snapshot (Section 6, Rule 4).

**3c — Policy computation.** For each context x (the empirical sample of recent orders, or a grid over x_assign): draw posterior samples of per-arm expected cost from the student; P(a best | x) = the argmin frequency. This is the continuous generalization of S4's per-cell counting.

**3d — Distillation / compilation.** The resolver needs microsecond lookups, so compile the P(a best | x) surface into a shallow decision tree (or grid table) whose leaves hold constant allocation vectors. Measure **distillation fidelity**: policy-disagreement rate and expected-cost loss vs the undistilled policy (gate at, say, < 0.02 bps). The output is a versioned artifact — and note what it *is*: dynamic strata, produced as an output of training rather than an input to it (Section 7.3).

**3e — Off-policy evaluation (OPE) gate.** Before the compiled policy π ships, estimate its value on the last N days of logged tuples (x, a, p_logged, y_adj) with the **doubly-robust** estimator:

```
V̂_DR(π) = (1/n) Σᵢ [ Σ_a π(a|xᵢ)·m̂(xᵢ,a)   +   (π(aᵢ|xᵢ) / pᵢ) · (yᵢ − m̂(xᵢ,aᵢ)) ]
            └── model term (low variance) ──┘   └── IPW correction (kills model bias) ──┘
```

where m̂ is the reward model and pᵢ the *logged* propensity. DR is consistent if *either* m̂ or p is correct — and here p is not estimated, it is **logged ground truth**, so the estimate is unbiased with the model term only reducing variance. This is a materially stronger position than observational-ML OPE ever enjoys. Compare V̂_DR(π) against the incumbent policy and the holdout; block on regression. This stage *is* S7's off-policy value check, upgraded for continuous context.

### 5.5 The feedback loop across days — why repeated retraining stays valid

Day t's orders are collected under policy π_t; night t fits on *all* data to date; day t+1 runs π_{t+1}. Three facts keep this loop statistically sound:

1. **Within-day propensities are frozen**, so each (cell, day) is a clean conditionally-randomized experiment — at rungs 0–2, day-stratified analysis is all the correction the posterior needs (Section 4.4).
2. **Propensities are logged**, so at rung 3 the fit can weight by IPW/DR — and the adaptive-data caveat (arms unlucky early get under-sampled, biasing naive means) is handled by exactly those weights (the adaptively-weighted-estimator literature, Hadad et al. style).
3. **The exploration floor never closes**, so positivity holds forever and the global holdout keeps providing a model-free lift benchmark.

**Warm start, not cold start:** the wheel inherits the A/B's posterior on day one (spec §10.6, Stage 1→2 is a config flip) — the first wheel allocation is computed from everything the A/B already learned, not from a uniform prior. Same mechanism for a **new arm added to a live wheel**: it enters at the exploration floor with its prior seeded from historical TCA, and earns flow as its posterior tightens.

### 5.6 Failure modes and operational hardening

- **Any stage fails ⇒ publish nothing.** Resolvers keep running yesterday's config version untouched — the planner-side mirror of the spec's §6.4 fail-safe-to-status-quo. A planner that half-publishes is worse than one that skips a night.
- **Idempotent and rerunnable:** the whole pipeline must be a pure function of (data-to-date, config, RNG seed). Seed the MCMC and version every artifact, so any historical night's allocation is exactly reproducible — that is the §10.5 audit answer extended to the training side.
- **Data-quality gates run *before* the fit:** SRM check of yesterday's realized vs configured proportions per (cell, config_version); a breach quarantines the experiment out of the planner entirely (§8.5) — don't let a leaking experiment steer flow.
- **Allocation-churn monitor:** track night-over-night allocation movement; a noisy posterior plus weak hysteresis shows up as thrash long before it shows up as cost.
- **Shadow mode first:** for the first 1–2 weeks of any new allocator, compute and log the allocations without applying them, and compare the would-have-been decisions against the running ones. Flipping `allocator` is a one-field change precisely so that the *risky* part — trusting it — can be staged.

### 5.7 Pipeline-level alternatives, with pros and cons

**Cycle cadence (chosen: nightly batch)**

| alternative | pros | cons |
|---|---|---|
| **Nightly batch** | matches outcome maturation (markouts, late fills, overnight TCA); within-day frozen propensities = clean day-stratified inference; trivial compute window | adapts with a one-day lag |
| Intraday micro-batches (e.g., hourly) | faster adaptation to regime shifts | markouts immature at decision time; needs streaming posterior approximations (Section 3.8's ADVI caveat applies); propensity bookkeeping per window; inference complexity jumps |
| Per-order streaming updates | textbook bandit | destroys batched-inference simplicity; audit and replay become much harder; outcome delay makes it mostly illusory anyway (the data you'd react to doesn't exist intraday) |

> **Recommendation:** nightly, until a measured opportunity cost (how much did the frozen allocation lose vs an oracle intraday one — computable offline from the logs) justifies the complexity. The honest answer is usually "very little," because outcomes mature slowly.

**Thompson implementation (chosen: probability matching via split weights)**

| alternative | pros | cons |
|---|---|---|
| **Probability matching:** publish P(best\|cell) as split weights; hash draw realizes it per order | smooth propensities; replayable via the deterministic hash; consistent client experience; SRM-checkable | none material |
| Per-cycle sampled policy: draw one posterior row per night, deploy its argmin as a deterministic day-policy | "purer" batched TS, simpler artifact | day-to-day exposure is lumpy (a cell flips 100%/0% overnight); propensities per day are 0/1 → off-policy reads need across-day aggregation; poor stickiness |
| Per-order posterior sampling in the resolve path | textbook | RNG in the hot path breaks replayability — the hash *is* the RNG in this architecture; never do this |

**OPE estimator for the S7/3e gate (chosen: doubly robust)**

| alternative | pros | cons |
|---|---|---|
| **Doubly robust (DR)** | unbiased here (propensities are logged truth) with model-reduced variance | needs both the reward model and the logs plumbed in |
| IPS/IPW only | unbiased, no model needed | high variance, degrades badly as ε shrinks or policies diverge |
| Model-only (plug-in m̂) | lowest variance | inherits model bias — and it's circular: the model validating the policy is the model that proposed it |

> **Recommendation:** DR as the gate, but *report all three side by side* every night; large disagreement between them is itself a red flag (model misspecification or propensity logging bugs) that blocks deployment pending investigation.

**Deployable policy artifact (chosen: compiled tree/table)**

| alternative | pros | cons |
|---|---|---|
| **Compiled tree / per-cell table** | microsecond lookup; human-readable; versioned like config; distillation fidelity is measurable | one distillation step to maintain |
| Serve student-model coefficients in-path (e.g., LinTS) | no distillation gap | computing P(best\|x) per order needs per-order probability math in the hot path; harder audit; more in-path code surface |
| Precomputed per-(symbol × bucket) mega-tables | simplest possible lookup | size grows combinatorially; loses the compression a tree gives |

---

## 6. The two feature clocks

Assignment-time features (`x_assign`, the resolver's `features_snapshot`) differ from nightly-training features (`x_rich`). The framework absorbs this cleanly under four rules:

**Rule 1 — the policy/stratification context must be ⊆ `features_snapshot`.** The wheel can only condition on what existed at the microsecond it picked an arm. This is exactly why §5.5 of the spec logs `features_snapshot` in every `AssignmentRecord`: it is the *contract* defining the wheel's input space, and training the deployed policy strictly on snapshot fields is what prevents train/serve skew.

**Rule 2 — analysis covariates may be any *pre-treatment* feature, including ones only computed nightly.** Randomization makes covariate adjustment optional for unbiasedness, so conditioning on a richer set at analysis time (classic post-stratification) is not just allowed, it's the cheapest precision win available: realized pre-arrival vol and the heavy batch cost-model-v2 score go straight into the §7.3 regression even though the resolver never saw them. Smaller σ_adj feeds directly through §7.4's `time-to-decision ∝ σ²/δ²` — richer nightly covariates literally shorten experiments.

**Rule 3 — never adjust on post-assignment variables.** Realized volatility *during* the order, fill counts, venue mix — these are downstream of (and potentially caused by) the treatment. Conditioning on a mediator biases δ; e.g., if VWAP-adaptive dampens realized vol, "controlling for realized vol" subtracts out part of the very effect being measured. Such variables are for diagnostics and decomposition dashboards only. **This is the one genuinely sharp edge in the whole feature question.**

**Rule 4 — bridge slow features across the gap with precomputed tables.** Most "nightly-only" features are slowly varying per symbol or client. The nightly job can emit `symbol → {vol_regime, cost_score}` lookup tables pushed with the config snapshot, so yesterday's rich features become *today's* assignment-time features at zero latency. After this pattern, the only features genuinely stuck on the learning clock are truly per-order intraday quantities (size vs today's volume, limit aggressiveness, live book state) — those you either compute in-path or live without.

For what remains out of reach, the **teacher–student pattern** (operationalized in Section 5.4): fit the rich "teacher" reward model E[y_adj | arm, x_assign, x_rich] nightly (use it for §7.3 precision regardless), then fit a "student" — the teacher's prediction projected onto x_assign alone — as the deployed policy.

- *Pros:* extracts all the signal the deployable space can express; the teacher-vs-student R² gap *quantifies in bps* what each missing feature is worth — exactly the business case for promoting a feature into the in-path snapshot.
- *Cons:* two models to monitor; drift between them is a new failure mode.

> **Recommendation:** start by training the policy only on `x_assign` (no skew risk); adopt teacher–student when the duration simulator or the wheel's measured lift says the missing-feature gap is material. Enforce Rule 1 mechanically — a schema/CI check that the deployed policy's feature list ⊆ `features_snapshot` fields — and enforce Rule 3 by maintaining an explicit allowlist of pre-treatment covariates in the analysis config.

**Net effect on the two sections:** §7.3's conclusions are unaffected (better, actually — richer pre-treatment covariates only help). §10's ceiling is capped by what `x_assign` can express: the wheel cannot exploit a distinction it cannot see at decision time, no matter how clearly the nightly model sees it.

---

## 7. Dynamic strata and fully continuous features

Short answer: **everything still works.** Strata appear in three distinct places, and none of them is load-bearing for validity — the things actually carrying the conclusions are *randomization, logged propensities, pre-treatment covariates, the exploration floor, and the global holdout*. Static strata are just the piecewise-constant special case of a continuous effect model.

### 7.1 Place (a) — analysis (§7.3): replace δ_s with δ(x)

Swap the 9-cell hierarchy for a continuous effect surface — Bayesian regression δ(x) = β′x with shrinkage priors on β, a GP over x, or BART/causal forests. Every §7.3/§7.4 conclusion survives because the decision quantities are *functionals* of the posterior:

- The global ship/no-ship reads off the **ATE = E_x[δ(x)]** averaged over the eligible-flow distribution — one posterior, so P(beat), expected loss, and ROPE compute exactly as before.
- Any segment question ("does this help large illiquid orders?") is the same integral restricted to a region — no bins required.

Trade-offs: you gain power (no resolution thrown away at bin edges, no cliff where 4.9% ADV and 5.1% land in different worlds) and you remove the arbitrary-bin-edge degree of freedom. You pay in three currencies: *heterogeneity* claims (not the ATE — randomization protects that) now lean on the model class; compute; and compliance explainability.

One methodological requirement: if the heterogeneity structure is *learned* from the same data (trees especially), use **honest estimation** — sample-split so one half learns the partition and the other half estimates effects within it (the Athey–Imbens honest-trees discipline), or rely on properly calibrated Bayesian regularization. Otherwise the per-segment posteriors overfit and the wheel inherits the overfit.

**Dynamic strata** are the middle rung and often the sweet spot: learn the partition nightly with a causal tree (honest splitting), then fit the §7.3 hierarchy on the *learned* cells. Pros: data finds the boundaries ("the real break is at 3% ADV, not your guessed 5%"), and the output stays a human-readable partition for dashboards and best-ex review. Cons: partition churn night-to-night — version the partition like any config, and add hysteresis so cells don't redraw on noise.

### 7.2 Place (b) — assignment (§6 of the spec): valid under three conditions

The hash gives every unit the same marginal assignment probabilities regardless of how strata are defined — keying the hash on a stratum never *created* the unbiasedness, so redefining strata can't destroy it. What stratification actually does at assignment time is (i) let split weights *differ by context* (which the wheel needs) and (ii) organize balance bookkeeping. Dynamic strata at assignment are valid provided:

1. The stratifier is a **deterministic function of (features_snapshot, config_version)** — no peeking at anything downstream of assignment;
2. It is **versioned and logged** (SRM checks must run per stratifier-version, or they false-alarm across a bin redraw);
3. The **realized propensities are logged per decision** (the spec already does this in §10.5).

Fully continuous at assignment is a small refactor of the spec's §6.1: replace the `stratum → split` lookup with `policy_table.lookup(x_assign)` returning an allocation vector, keep `u = hash01(salt, unit_id)`, and pick the arm as the inverse-CDF of that allocation at u. Still a pure function, still microseconds, still replayable from logs.

> **Practical note:** once strata are dynamic, take the stratum *out of the hash key* (hash on salt‖unit only) — otherwise a bin redraw changes every unit's u and breaks cross-night stickiness. Version pinning (§6.3 of the spec) protects in-flight orders either way.

### 7.3 Place (c) — the wheel (§10): a standard contextual bandit, compiled

Nightly: fit the (possibly rich, teacher-style) reward model; project to `x_assign`; compute P(arm best | x) over the deployable feature space; **compile it to a fast structure** — a tree or grid over x_assign — and push it with the config snapshot (the full pipeline is Section 5.4). Linear-Thompson, GP-Thompson, or BART-Thompson are all fine generators; the in-path artifact is always just a compiled lookup plus the hash draw.

A particularly good pattern: **distill the continuous policy into a tree** — train continuously but deploy "dynamic strata as output," which is fast, auditable ("large illiquid → flavor A"), and exactly the partition-learning the spec promises in §10.2.

Inference *under* the adaptive wheel stays valid because of four things the architecture already does:

1. **Exploration floor ε** ⇒ every arm keeps positive probability everywhere (positivity/overlap) — without it, causal reads in exploited regions become literally impossible;
2. **Logged propensities** ⇒ inverse-propensity-weighted / doubly-robust estimators recover unbiased effects from wheel-collected data;
3. **Nightly-frozen propensities** ⇒ each (cell, day) batch is a clean conditionally-randomized experiment, so day-stratified analysis sidesteps most sequential-inference subtleties;
4. **Global holdout (§8.4)** ⇒ a model-free measurement of the wheel's net lift over static production — the final arbiter that doesn't believe any of your models.

One honest caveat to respect: under adaptive allocation, *naive* per-arm means are biased (arms that got unlucky early receive less traffic, so their bad luck never averages out). The fixes are the propensity-weighted estimators above — the adaptively-weighted estimator literature (Hadad et al. style) exists precisely for this — or simply leaning on the day-batched structure. The spec's architecture has all the raw material (logs, floor, holdout); this is an analysis-engine discipline, not a redesign.

### 7.4 Verdict and the maturity ladder

Conclusions in §7.3 and §10 never depended on strata being static — or on strata existing at all. They depend on randomization within logged propensities, pre-treatment-only adjustment, a positive exploration floor, and the holdout. Strata are a regularization-and-interpretability choice, so climb deliberately:

| rung | analysis | wheel | you gain | you must add |
|---|---|---|---|---|
| 0 (spec default) | static cells + pooling | per-cell Thompson | simplicity, auditability | — |
| 1 | static cells + continuous covariates in the regression | unchanged | precision, shorter runtimes | nothing — covariates are free under randomization |
| 2 | dynamic strata (honest causal tree, refit cells) | tree's cells as context | data-found boundaries, still human-readable | partition versioning, hysteresis, SRM per version |
| 3 | fully continuous δ(x) (GP/BART/linear-TS) | compiled continuous policy | maximum power and resolution | propensity-weighted inference, distillation for the in-path artifact, more compliance explanation |

Each rung is validated the same way: **does the global holdout confirm the lift the model claims?** That check is rung-independent — which is exactly why the spec made the holdout structural rather than optional.

> **Recommendation:** launch at rung 1 (rung 0's simplicity plus free precision — there is no reason to skip the covariates), move to rung 2 once at least one experiment demonstrates real heterogeneity (τ posterior clearly away from zero), and gate rung 3 on having propensity-weighted estimation and policy-distillation tooling in place — not on modeling appetite.

---

## 8. Consolidated recommendations

### Build now (the launch configuration)

1. **Model:** hierarchical Student-t exactly as Section 2.2, **non-centered parameterization** (mandatory at 9 strata — Section 3.3a), learned ν, tier-scaled σ_s priors.
2. **Engine:** full NUTS refit nightly (4 chains × 1k/1k); streaming conjugate normal stats for the §7.5 guardrail only; no variational posterior ever feeds a stop rule.
3. **Diagnostics as release gates:** R̂ < 1.01, ESS > ~400, zero divergences, posterior-predictive tail check. Any failure ⇒ keep yesterday's posterior and allocations, alert — never publish an unconverged posterior to the planner.
4. **Prior:** N(0, 0.5²) bps on δ_global, justified from historical TCA dispersion; HalfNormal(0.25) on τ with a HalfNormal(0.5) sensitivity rerun in the nightly report (τ has only 9 observations — its prior matters).
5. **Analysis covariates:** rung 1 from day one — add the nightly-only pre-treatment features (`x_rich`) to the regression. They are free precision and directly shorten experiments via `time-to-decision ∝ σ²/δ²`.
6. **Cluster correction:** check the symbol-day intra-cluster correlation on historical TCA; if nontrivial (likely), add symbol-day random intercepts before trusting any SE.
7. **Log propensities on every decision from day one**, even in fixed A/B where they're trivially 50/50. It costs nothing now and is the single prerequisite that keeps every future rung (adaptive A/B, wheel, continuous context) statistically valid.

### Build next (the adaptive stages)

8. **Adaptive A/B:** ship the spec's `var·dist_to_threshold` heuristic first (transparent, committee-friendly); implement **top-two Thompson** behind a config flag as the principled alternative; A/A-test the allocator itself before trusting it.
9. **Wheel:** plain Thompson per cell, reading P(arm best | cell) straight off the Section 3.5 draws matrix. Keep the **nightly-frozen propensity cadence** even when infrastructure could go faster — within-day-fixed propensities make each day a clean conditionally-randomized experiment and keep the analysis simple. Floor ε = 10–15%, risk caps mandatory, stickiness hysteresis ~10 points.
10. **Never UCB** in this architecture: deterministic choices collapse propensities to 0/1 and kill off-policy analysis, per-cell balance, and the audit story simultaneously.
11. **Non-stationarity:** exponential discounting (half-life of weeks) as the default; escalate to a state-space δ_t only if decisions prove sensitive to the discount knob.

### Planner & wheel pipeline (Section 5)

12. **Implement the nightly cycle as idempotent, rerunnable stages** (S1–S8): any stage failure publishes nothing and resolvers keep yesterday's version — the planner-side mirror of the spec's §6.4 fail-safe.
13. **Seed and version everything:** seeded MCMC, versioned partitions/policies/artifacts, so any historical night's allocation is exactly reproducible for audit (replay = same data + config + seed).
14. **Gate every allocation/policy push on an off-policy value check** (doubly robust) against the incumbent; report DR, IPS, and model-only estimates side by side and block on regression *or* large estimator disagreement.
15. **Implement Thompson as probability matching** — publish P(best|cell) as split weights and let the deterministic hash realize the randomization per order. Never sample in the resolve path; the hash *is* the RNG.
16. **Constraint order in S6 is fixed:** guardrail mask → clip(ε, cap) → renormalize (iterate) → stickiness/rate-limit vs yesterday's published allocation → integerize.
17. **Shadow mode first:** run any new allocator for 1–2 weeks computing-but-not-applying, and compare against the incumbent before flipping it live.
18. **Refresh SRM targets with every config version** so the §8.5 monitor tests realized proportions against current intent — otherwise every legitimate reallocation looks like a leak.
19. **Warm-start, never cold-start:** the wheel inherits the A/B posterior at the §10.6 Stage 1→2 flip; new arms enter at the exploration floor with TCA-seeded priors.

### Feature-clock discipline

20. **Enforce mechanically:** CI/schema check that the deployed policy's feature list ⊆ `features_snapshot`; an explicit allowlist of *pre-treatment* covariates for the analysis config (Rule 3 — no post-assignment variables — is the sharpest edge in the system).
21. **Bridge pattern:** promote slow-moving nightly features (per-symbol vol regime, batch cost scores) into assignment time via lookup tables pushed with the config snapshot.
22. **Teacher–student** only when justified: train the policy on `x_assign` alone first; adopt distillation when the measured teacher-vs-student gap (in bps) makes the business case.

### Strata evolution

23. Climb the maturity ladder (Section 7.4) in order — rung 1 at launch, rung 2 (honest-tree dynamic strata, versioned partitions, SRM per stratifier-version) once heterogeneity is demonstrated, rung 3 (fully continuous, compiled policies, IPW/doubly-robust estimation) only when the supporting tooling exists.
24. When strata become dynamic, **drop the stratum from the hash key** (hash on salt‖unit) so bin redraws don't churn u and break stickiness.
25. **The global holdout is the rung-independent arbiter** — every modeling upgrade must prove its lift against it before it earns trust.
