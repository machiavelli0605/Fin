# A/B Testing Framework for a Broker-Dealer Algorithmic Trading Platform — Design Spec

- **Date:** 2026-06-01
- **Status:** Design approved (brainstorming complete) — pending implementation plan
- **Scope:** Architecture and methodology for running many simultaneous, independently-controlled execution experiments across three nested decision levels (Algo slicing → SOR → Execution Venue), with a designed evolution path to a contextual "wheel."

---

## 1. Problem & goals

A broker-dealer receives orders from many clients, each with a chosen execution strategy served by the BD's algorithmic trading platform. The platform slices each parent Algo order into child orders, and sends each child to a Smart Order Router (SOR) whose **waterfall** decision logic (parameterized by the Algo platform's instructions) decides how/if/where/when to fill it across venues (lit, dark, ELPs, principal internalization).

The BD wants to **A/B test execution strategies at all three levels simultaneously** — for example, concurrently:
1. Two flavors of VWAP for a particular client (Algo level),
2. ELP-1 vs ELP-2 (Venue level),
3. Whether SOR principal-internalization phases should sit further up the waterfall (SOR level).

Each test may have an **uneven split**, and several tests run at once on overlapping (sometimes whole) order flow.

### The four considerations (requirements), mapped to the design

| # | Requirement | Where it lives in this design |
|---|---|---|
| 1 | Reduce bias by balancing order distribution across variants on chosen features (continuous/categorical; order/stock/account) | §6.2 stratified hashing (assignment) + §7.2 CUPED/regression (analysis) |
| 2 | Determine how long a test must run for statistical confidence on an outcome variable | §7.4 Bayesian decision rules + duration simulator |
| 3 | Turning a test off / adding a new one must not affect others; multiple tests can run on the whole order set | §6 independent salts + §8.3 admission control + §8.4 isolation guarantees |
| 4 | Future extension to an Algo/SOR/Venue **wheel** — pick a variant by order characteristics to maximize an outcome | §10 the allocation planner *is* the wheel; A/B and wheel are one engine with a swapped objective |

---

## 2. Foundational decisions

| Fork | Decision | Rationale |
|---|---|---|
| **Outcome metric** | Each experiment declares its **own primary** (arrival/IS or VWAP slippage are the usual two); a standard secondary panel (markout, fill rate, % spread paid, reversion) is always tracked. The metric layer is pluggable. | Different experiments at different levels care about different things; the framework should not force one metric. |
| **Unit of randomization** | **Level-dependent**: Algo = parent order, SOR = child order, Venue = routing decision. A per-experiment `unit_override` is allowed for interference-sensitive cases. | Matches where each decision is actually made; child/decision-level units give more samples for SOR/Venue tests. |
| **Statistical method** | **Bayesian decision-theoretic** — posterior on the effect, decisions via P(beat) / expected-loss / ROPE, priors seeded from historical TCA, continuous monitoring with simulation-calibrated thresholds. | Enables principled early stopping (saves money), handles thin strata via partial pooling, and is the natural bridge to a Thompson-sampling wheel. |
| **Bias control** | **Both layers**: stratified hashing at assignment time + CUPED/regression (doubly-robust) at analysis time. Stateful minimization is the reserved fallback for chronically thin strata. | Hashing keeps assignment stateless/isolated/auditable; CUPED delivers speed-to-significance and doubles as the wheel's reward model. |
| **Isolation architecture** | **Orthogonal layers organized by knob namespace** (Approach A). Experiments on different knobs run orthogonally (full overlap); experiments on the same knob are routed (mutually exclusive) within one layer; conditional effects use interaction terms. Approach A subsumes full-factorial and traffic-partitioning as special settings. | Satisfies every requirement with one primitive and provides the cleanest path to the wheel. |
| **Importance control** | Four independent dials per experiment — **allocation weight, diversion priority, precision target, risk cap** — with an information-gain-proportional default. Distinct from the within-experiment uneven split. | "Importance" hides several different controls; conflating them biases results. |

---

## 3. Core concepts & terminology

- **Knob** — a specific tunable decision/parameter at one level (e.g., the slice schedule, the ELP choice, the internalization position in the waterfall). Every knob is declared once in the **Knob Catalog** with its level, type, valid range, and **production default**.
- **Knob namespace** — the identifier of the knob(s) an experiment writes. **The collision key.**
- **Experiment** — a population (eligibility) + arms (variants) on one knob namespace, with assignment, measurement, decision, importance, and guardrail config.
- **Arm / variant** — one leg of an experiment; `control` reproduces the current production default. Within-experiment **split weight** allows uneven splits.
- **Layer** — *materialized, not hand-authored*: the set of experiments that **share a knob namespace** and therefore must route against each other (an order is in ≤ 1 experiment per layer). Layers are mutually orthogonal via independent hash salts.
- **Orthogonal vs routed:**
  - Different knobs → **orthogonal**: every eligible order is in all of them at once (independent salts). Most sample-efficient.
  - Same knob → **routed**: a router carves eligible flow across the colliding experiments (+ holdout); each then splits into arms.
- **Eligibility predicate** — which orders may enter an experiment (order/stock/account/market features). Defines the population.
- **Unit** — what gets hashed for assignment: parent order (Algo), child order (SOR), routing decision (Venue).

**The keystone insight (why overlapping experiments work):** if two experiments randomize on *independent salts*, each one's treatment is *balanced* across the other's arms. A co-running experiment therefore adds **variance, not bias** to another's effect estimate — and CUPED/the model absorbs the variance. Orthogonalization converts cross-level confounds into noise. This is what lets many experiments run on the whole flow simultaneously.

---

## 4. Architecture overview

### 4.1 Core idea — a decision-interception layer

Each level already makes a decision. Instead of reading a hardcoded policy, each level **asks one resolver** "for *this* order/child/decision, what variant config applies?" The resolver evaluates all live experiments (eligibility → router → arm) and returns merged **knob overrides**; the level applies them and emits an **assignment event**. Outcomes are joined back by ID. The framework is a cross-cutting layer, not logic scattered through Algo/SOR/Venue code.

### 4.2 Components (8) and the closed loop

```
        ┌───────────────────────────────────────────────┐
        │  EXPERIMENT REGISTRY  (source of truth)         │
        │  per exp: eligibility · knob-namespace · arms · │
        │  allocation · importance · risk cap · status    │
        └───────────────┬───────────────────────────────┘
                        │ versioned config push
                        ▼
   ╔════════════════════════════════════════════════════════╗
   ║   EXPERIMENT DECISION SERVICE  (stateless resolver)      ║
   ║   in-path at all 3 levels: eligibility → router → arm    ║
   ║   via stratified hashing; returns knob overrides         ║
   ╚══╦═══════════════╦══════════════════╦═══════════════════╝
      │ Algo knobs    │ SOR knobs        │ Venue knobs
      ▼               ▼                  ▼
  ┌────────┐  child ┌────────┐  route ┌──────────┐
  │  ALGO  │───────▶│  SOR   │───────▶│  VENUE   │──▶ fills
  │ slicing│ orders │waterfall│        │  router  │
  └────────┘        └────────┘        └──────────┘
      └──────── assignment events ─────────┘
                        ▼
              ┌───────────────┐    ┌──────────────────┐
              │ ASSIGNMENT LOG│    │ fills/marks/NBBO  │
              └───────┬───────┘    └─────────┬────────┘
                      └────────┬─────────────┘ join
                               ▼
                     ┌───────────────────┐
                     │ OUTCOME / TCA      │ slippage·markout·
                     │ + pre-trade covars │ fill·reversion
                     └─────────┬─────────┘
                               ▼
                     ┌───────────────────┐   ┌──────────────┐
                     │ ANALYSIS ENGINE    │──▶│ GUARDRAIL /  │
                     │ CUPED+regression,  │   │ KILL-SWITCH  │
                     │ Bayesian posterior │   └──────┬───────┘
                     └─────────┬─────────┘          │ disable/throttle
                               ▼                     │
                     ┌───────────────────┐           │
                     │ ALLOCATION PLANNER │◀──────────┘
                     │ info-gain → reward │
                     └─────────┬─────────┘
                               └──▶ writes allocations/status back to REGISTRY
```

1. **Experiment Registry** — definitions + immutable version history; only writer of salts and layer membership; validates and pushes config snapshots.
2. **Experiment Decision Service (EDS)** — stateless in-path resolver (§6).
3. **Assignment Log** — append-only spine of every assignment event.
4. **Outcome / TCA pipeline** — computes the metric panel + pre-trade covariates, joins to assignments.
5. **Analysis Engine** — CUPED/regression + Bayesian posterior (§7).
6. **Guardrail / kill-switch** — real-time asymmetric risk monitor (§7.5).
7. **Allocation Planner** — info-gain (A/B) → reward (wheel) allocation (§10).
8. **Dashboards / reporting** — posteriors, balance/SRM diagnostics, A/A health, holdout drift, audit (§8.5).

It is a **closed loop**: Registry → EDS → 3 levels → logs → TCA → Analysis → Planner/Guardrail → back to Registry.

### 4.3 Assumptions (to validate — see §11)

- Asset class is primarily **equities**; framework is asset-agnostic but examples are equities.
- The BD **owns and can instrument** the Algo platform, SOR, and routing logic.
- Available data: child-order routing logs, fills, **NBBO/depth at decision time**, and **post-trade marks**.
- Flow is sufficient for power on liquid names but **thin on illiquid names** (hence stratification + CUPED + partial pooling).
- **Best-execution obligations** (FINRA 5310 / SEC Reg Best-Ex / MiFID II) require caps, kill-switches, per-client eligibility, and full audit baked in.

---

## 5. Data model

### 5.1 `Experiment` (central object)

```yaml
Experiment:
  id: exp_elp_2403
  level: SOR                         # ⇒ unit = child_order (level-dependent rule)
  knob_namespace: sor.venue.elp_selection   # COLLISION KEY → decides the layer
  eligibility:                       # population filter: order/stock/account/market
    all: [ asset_class == EQUITY, symbol.adv_tier in [1,2,3] ]
  arms:
    - {id: control, variant: {elp_selection: PROD_DEFAULT}, split: 50, control: true}
    - {id: A,       variant: {elp_selection: ELP_1},        split: 25}
    - {id: B,       variant: {elp_selection: ELP_2},        split: 25}   # uneven split lives here
  assignment:
    salt: "elp_2403::v1"             # independent salt = isolation (#3)
    stratify_on: [symbol.adv_tier, order.size_pctADV_bucket, market.session_bucket]
    unit_override: null              # default = level's natural unit; pin to parent if interference-sensitive
  measurement:
    primary:   arrival_slippage_bps  # per-experiment metric (could be vwap_slippage_bps)
    secondary: [markout_30s, fill_rate, eff_spread_paid]   # always tracked
    cuped_covariate: pretrade_cost_model_bps              # variance reduction (analysis-side bias control)
    adjustment: doubly_robust
  decision:                          # Bayesian (#2)
    prior: from_TCA(symbol.adv_tier)
    rope_bps: 0.15                   # region of practical equivalence
    stop_when: "P(beat control) > 0.95  OR  E[loss] < tol"
    min_n: 2000 ; max_runtime: 20d
  importance: {weight: 1.0, priority: 5, precision_target_bps: 0.2, risk_cap_pct: 30}  # the 4 dials
  guardrail: {watch: arrival_slippage_bps, breach: "arm worse than control by >1.0bps @95%", action: auto_pause_arm}
  allocator: fixed_split             # A/B today; swap to `thompson` → wheel (#4), no schema change
  status: live                       # draft → validated → A/A → live → paused → concluded → rolled_out/archived
```

### 5.2 `Layer` (materialized from shared knob namespace)

```yaml
Layer:
  namespace: sor.waterfall.internalization_position   # exp3 & exp4 both write this → same layer → routed
  level: SOR
  salt: "layer::sor.waterfall.internalization_position::v1"
  holdout_pct: 50                    # global control reserved within the layer
  members: [{exp_intl_earlier: 35}, {exp_intl_even_earlier: 15}]   # router splits eligible flow
```

### 5.3 `Knob` (the catalog — the keystone enabling collision detection)

```yaml
Knob:
  id: sor.waterfall.internalization_position
  level: SOR ; type: ordinal ; prod_default: position_3
  owners: [exp_intl_earlier, exp_intl_even_earlier]   # >1 live owner ⇒ MUST share a layer
```

The catalog is what lets the Registry **reject** silently-colliding experiments and lets the resolver **merge** overrides from orthogonal layers safely (distinct namespaces ⇒ provably no conflict). It also defines the `prod_default` used for fail-safe fallback.

### 5.4 Feature taxonomy (used by eligibility, stratification, CUPED, and later the wheel's context)

- **Order:** size %ADV, side, urgency, limit type, notional, parent strategy.
- **Stock:** ADV/ADV-tier, spread, volatility, tick size, sector, price.
- **Account:** client, strategy, consent/eligibility status, historical behavior.
- **Market state:** time-of-day/session bucket, volatility regime, spread regime, book imbalance, auction proximity.

### 5.5 `AssignmentRecord` (the measurement spine)

`(decision_id, parent_order_id, child_id, level, experiment_id, layer_id, arm_id, salt_version, features_snapshot, config_version, timestamp)`

---

## 6. Resolution engine (the in-path verb)

### 6.1 Algorithm — one pure function, run at each level

```
resolve(context, level, cfg_snapshot) -> (overrides, records):
    live   = [e for e in cfg_snapshot.experiments              # 1. population filter
              if e.level==level and e.status==LIVE and eligible(e.eligibility, context)]
    layers = group_by(live, key = e.knob_namespace)            # 2. collision grouping → layers
    overrides, records = {}, []
    for L in layers:
        u = context.unit_id(level, override=any(e.unit_override))   # parent / child / routing-decision id
        r = hash01(L.salt, stratum(context, L.stratify_on), u)      # 3. stratified DIVERSION draw
        m = route(r, L.members, L.holdout_pct)                      #    → one member, or HOLDOUT
        if m is HOLDOUT: records += rec(L, u, GLOBAL_CONTROL); continue
        a   = hash01(m.salt, stratum(context, m.stratify_on), u)    # 4. ARM draw (independent salt)
        arm = pick_arm(a, m.arms)                                   #    by split weight (uneven ok)
        overrides.merge(arm.variant)                                # 5. safe: distinct namespaces
        records += rec(L, m, u, arm, snapshot(context), cfg.version)
    return (overrides or prod_defaults), records                   # 6. apply; emit records async
```

Two-stage hashing: **diversion** (which experiment in the layer) then **arm** (which leg), each with its own salt.

### 6.2 Hashing properties

`hash01(salt, stratum, unit_id) = H(salt‖stratum‖unit_id) mod M / M ∈ [0,1)`

- **Replayable** — assignment is a pure function of logged `(unit_id, salt, stratum, cfg_version)`; any assignment is reconstructable for audit/debug.
- **Isolated (#3)** — each experiment/layer uses its *own* salt, so adding/removing/re-splitting one cannot move any other's assignments. Independent salts make orthogonal layers statistically independent.
- **Per-stratum unbiased** — keying on `stratum` decorrelates assignment from balancing features and draws each stratum from the same target proportions. **Honest caveat:** statelessly this is *asymptotic* balance; small strata wobble in finite samples — mopped up by CUPED/regression, with stateful minimization as the thin-stratum fallback.
- **Merge-safe** — overrides come from distinct namespaces by construction (collisions are forced into one layer), so the merge can never conflict.

### 6.3 Where it runs (latency path)

- **Resolve is in-process & synchronous** — an embedded library fed a versioned config snapshot; no per-child network call (microseconds; no added network failure mode).
- **Assignment records emitted async** — fire-and-forget to a durable queue, off the critical path.
- **Version pinning** — `cfg_version` is snapshotted at **parent-order entry and pinned for the order's whole life**, so a mid-flight config push never changes an in-progress order's regime.

### 6.4 Failure & safety (best-ex-grade)

- **Fail safe to status quo** — missing/stale config or any resolver exception ⇒ fall back to each knob's `prod_default`. Never fail *into* an untested variant; never block the order.
- **Audit durability** — assignment records for live routing decisions are written to a local WAL **before** the override is applied (batched at the high-frequency Venue level), then replicated to the analysis store.
- **Lost record ⇒ excluded** — an unattributable decision is dropped from analysis rather than guessed.

---

## 7. Measurement & analysis

### 7.1 Attribution (fills → per-unit outcome)

The TCA pipeline joins each assignment record to its fills/marks and computes a **standard metric panel** per unit; each experiment names its `primary` from the panel. Panel (side-signed, ＋ = cost):

- **Arrival slippage / IS** = `(exec_vwap − arrival_mid)·sgn / arrival_mid` (bps).
- **VWAP slippage** = `(exec_vwap − interval_vwap)·sgn` over the order's active interval.
- **Markout(τ)** = `(mid(t_fill+τ) − exec_price)·sgn` for τ ∈ {1s,10s,30s,5m} (adverse selection/reversion).
- **Fill rate, effective/realized spread** (passive & venue quality).

**Two attribution rules:**
1. **Each experiment measures at its own unit, never split** — Algo uses the whole parent outcome; SOR uses child outcome; Venue uses routing-decision outcome. Same flow, different granularities, no double counting.
2. **Nested co-treatments average out** — orthogonal co-running experiments are balanced across an experiment's arms → variance, not bias.

Cost metrics are heteroskedastic (scale with vol & spread), so the modeling target is **spread-/volatility-normalized** slippage.

### 7.2 Variance reduction (CUPED / regression)

`Y_adj = Y − θ·(X − E[X])`, `θ = Cov(Y,X)/Var(X)`, `X` = a strictly **pre-trade** covariate (pre-trade cost-model estimate is ideal). Generalizes to a regression on `treatment + {size%ADV, vol, spread, ADV-tier, momentum, time}`.

**Guarantee:** because assignment is randomized by design, the propensity is known exactly → regression adjustment is **unbiased regardless of model misspecification**; the model only buys precision. The covariate→cost model is **also the wheel's reward model** (§10) — built once, reused.

### 7.3 Bayesian posterior

- **Hierarchical / partial pooling:** effect `δ = E[Y_adj|treat] − E[Y_adj|control]` varies by stratum but shrinks toward a global δ → lets thin strata conclude by borrowing strength.
- **Prior from historical TCA** — regularizes early noise.
- **Heavy tails** — Student-t likelihood or winsorized/robust means / block bootstrap, so one monster order can't swing the posterior.

### 7.4 Decision rules and "how long?" (#2)

Three rules off the posterior:
- **P(beat)** = `P(δ < 0)` > threshold (e.g., 0.95) → ship.
- **Expected loss** = `E[max(0, δ)]` < tol → dollar-denominated; the cleanest BD stop.
- **ROPE** — whole HDI within ±`rope_bps` → practical tie; keep the simpler/cheaper variant.

**Peeking is fine, with rigor:** continuous monitoring does not inflate the posterior; thresholds are **calibrated by simulation** to bound the false-decision rate. (Honest caveat: naive "stop the instant P(beat)>0.95" can over-declare under a flat prior; the calibrated threshold + sensible prior controls it.)

**Run length:** there is **no fixed N**. An experiment runs until a P(beat)/expected-loss threshold fires, the HDI lands inside ROPE, or it hits `max_runtime`/`max_n` (inconclusive → report posterior, decide by prior + importance). A **duration simulator** forecasts time-to-decision up front from the prior on δ, post-CUPED variance, eligible flow rate, and thresholds. Governing intuition:

```
time-to-decision  ∝  σ²_adj / ( δ² · flow_rate )
```

CUPED halving variance ~halves runtime; big effects resolve fast; partial pooling lets thin names ride the global effect.

### 7.5 Guardrail / kill-switch (real-time risk)

A separate, faster, **asymmetric** monitor — quick to cut losses, slow to crown winners. It watches the cost metric per arm with an **always-valid** bound (confidence sequences), so it can fire at any instant without inflation: when `P(arm worse than control by > harm_threshold)` crosses high confidence → **auto-pause the arm**, reallocate to control, alert. `risk_cap` bounds exposure ex ante; the guardrail cuts ex post. Together they make randomizing live client flow best-ex-defensible.

---

## 8. Registry, lifecycle & isolation

### 8.1 Registry = control plane

Immutable version history (every edit = a new version; nothing mutated in place → full audit + replay). Only writer of unique salts and layer membership. Validates on write; pushes versioned snapshots to resolvers.

### 8.2 Lifecycle state machine

```
 draft ──validate──▶ validated ──deploy──▶ A/A ──pass──▶ live ⇄ paused
   ▲   (schema · catalog          (zero-effect ·    │   (guardrail / human;
   │    collision · power sim)      SRM · calibration)│    flow → control)
   └──────reject / revise───────────────────────────┤
                                                     ▼ (decision rule fires)
                                                 concluded ──▶ rolled_out  (winner → new prod_default)
                                                          └──▶ archived    (retained for audit/replay)
```

Each arrow is a gate. `rolled_out` updates the knob's `prod_default`, so the next experiment baselines against the new status quo.

### 8.3 Admission control & collision detection (keystone for #3)

```
register(e):
  schema_valid(e)                                   # types, required guardrail+risk_cap
  owners = catalog.live_owners(e.knob_namespace)
  if owners and not composable(e, owners):           # same knob, can't co-apply
       require e JOINS layer(namespace) as routed member   (else REJECT)
  share = simulate_flow_share(e.eligibility, layer)  # how much flow will it really get?
  if share < min_viable: warn "won't reach power in max_runtime"
  e.salt = fresh_unique_salt()
  e.status = validated
```

A colliding experiment is forced into a router (or rejected) *before* it can perturb anything; the flow-share simulation warns of starvation up front.

### 8.4 Isolation, proven

- **Turning one off can't move another's assignments** — each experiment hashes on its own salt; pausing X leaves every other experiment's `hash01(salt_Y, …)` unchanged. X's flow returns to its layer holdout/control.
- **Version pinning** lets in-flight orders finish under their pinned regime; changes apply to new orders only.
- **Global holdout** — a small fraction of flow reserved from *all* experiments, seeing pure production; measures the cumulative effect of everything shipped and catches interaction pathologies. (Industry-standard "holdback.")

### 8.5 Trust & health checks (auto-quarantine)

- **SRM (Sample Ratio Mismatch)** — if realized arm proportions deviate from configured beyond chance, there's a leak/bug → auto-quarantine; don't trust the read.
- **Balance diagnostics** per stratum, **A/A** health, and **interaction scans** across concurrently-live experiments — a strong interaction triggers an alert → add an interaction term or move the pair into a mutual-exclusion layer (closes the marginal-vs-conditional caveat).

---

## 9. Governance & best-execution wrapper

- **Approval workflow** — owner + reviewer + compliance sign-off before `live` for client-facing flow; `guardrail` and `risk_cap` are mandatory to leave `validated`.
- **Client consent & eligibility** — registry tracks which clients' flow is experimentable; opt-outs enforced by the eligibility predicate; disclosures recorded.
- **Fairness & no-harm** — randomization + per-stratum balance means no client systematically gets the worse arm; asymmetric guardrail + caps + never-fail-into-untested-variant prevent disadvantaging clients to gather data; concluded losers roll back automatically.
- **Replay/audit** — from the assignment log + immutable config versions, reconstruct exactly what any client's order experienced and why — the best-ex paper trail, generated for free.

---

## 10. Allocation planner & the wheel (#4)

### 10.1 One engine, three modes

The planner answers a single question — *given each arm's posterior, importance, and risk cap, how much flow does it get?* — with three settings on an explore→exploit spectrum:

```
 FIXED A/B ──────────── ADAPTIVE A/B ──────────── CONTEXTUAL WHEEL
 static split            info-gain allocation        reward allocation (Thompson on context)
 pure explore            pure explore                 explore + EXPLOIT
 objective: —            objective: information       objective: outcome
        └────────── same resolve() · same posterior · same config object ──────────┘
                          only the `allocator` field + objective change
```

A/B = "allocate to learn, then commit." Wheel = "allocate to earn while still learning."

### 10.2 Why the wheel is nearly free

- **Thompson sampling *is* sampling the posterior we already compute** — assign each unit to arm `a` with probability `P(a is best | context)`.
- **Contextual = the features/model already built** — the reward model `E[outcome | arm, context]` is the hierarchical CUPED model from §7.2; eligibility/stratification/by-stratum posterior *are* the contextual model. The wheel learns the partition (e.g., flavor-A for large illiquid orders, flavor-B for small liquid ones) rather than hand-coding it.

### 10.3 Planner control loop (closes the §4 loop)

```
each cycle (intraday or daily):
  for layer L · experiment e · context-cell x:
     post = analysis.posterior(e, x)                       # reuse §7
     alloc = { fixed:     e.arms.split,
               info_gain: ∝ var(post)·dist_to_threshold,   # learn fastest where uncertain
               thompson:  P(arm best | x, post) }[e.allocator]
     alloc = clip(alloc, exploration_floor ε, risk_cap)    # never 0 (keep learning), never > cap
     alloc = apply_stickiness(alloc, client/order_type)    # consistent treatment for similar orders
  registry.write(allocations) → push to resolvers          # closed loop
  # guardrail (§7.5) can still veto/pause any arm at any instant
```

A BD's wheel, not a textbook bandit: **risk-capped constrained** objective, **exploration floor ε** + data discounting for **non-stationarity**, and **stickiness** for consistent client treatment.

### 10.4 Multi-level & composition

Wheels run independently at Algo, SOR, and Venue, composed through the *same orthogonal layers* — zero new isolation code. Modes can mix live (one knob on a wheel, another in A/B, another frozen). The global holdout measures the wheels' cumulative lift over static production.

### 10.5 Governance for a learned policy

Every decision logs sampled probabilities + context + chosen arm → fully replayable ("routed to ELP-2 because P(best|features)=0.78"). The global holdout proves net benefit before trust; the same caps/guardrails/consent apply.

### 10.6 Migration path (the answer to "can we extend it?")

```
Stage 0  fixed A/B                     ← start
Stage 1  adaptive A/B (info-gain)      ← flip allocator; conclude faster
Stage 2  single-knob wheel (e.g. ELP)  ← flip allocator→thompson; reward model already built;
                                          validate it beats static via global holdout
Stage 3  wheels at all 3 levels        ← composed via the same orthogonal layers
```

Same config object, same `resolve()`, same posterior, same guardrails at every stage. **The wheel is a configuration evolution, not a rewrite.**

---

## 11. Assumptions & open questions

To confirm before/while planning implementation:

1. **Scale** — rough parent-orders/day, child-orders/day, and #clients (to size power/duration feasibility, especially for thin names).
2. **Asset class** — equities only, or multi-asset (futures/options/FX)? Multi-asset changes benchmarks, venues, and microstructure metrics.
3. **SOR ownership** — fully owned/instrumentable, or any third-party black-box components at the SOR/Venue levels?
4. **Client consent model** — opt-in vs opt-out, disclosure requirements, per-client experiment eligibility specifics.
5. **Allocation cadence** — intraday vs daily planner cycles; latency budget for the in-path resolver.
6. **Composite metric** — if/when a single weighted scorecard is wanted as the wheel's reward (vs per-experiment primaries).
7. **Tech stack** — language/runtime for the resolver library and analysis engine; existing TCA/market-data infrastructure to integrate with.

---

## 12. Glossary

- **ADV** — average daily volume; ADV-tier buckets liquidity.
- **CUPED** — Controlled-experiment Using Pre-Experiment Data; variance reduction via a pre-treatment covariate.
- **ELP** — Electronic Liquidity Provider.
- **HDI** — Highest Density Interval of a posterior.
- **IS** — Implementation Shortfall (arrival-price slippage).
- **Markout** — price move after a fill; proxy for adverse selection/reversion.
- **ROPE** — Region of Practical Equivalence.
- **SOR** — Smart Order Router.
- **SRM** — Sample Ratio Mismatch; a trust check on realized vs configured split.
- **Switchback** — time-/cluster-based assignment to mitigate interference.
- **Thompson sampling** — bandit policy that assigns proportional to the posterior probability an arm is best.
- **TCA** — Transaction Cost Analysis.
- **Wheel** — a policy that routes by order characteristics to maximize an outcome (a contextual bandit).
