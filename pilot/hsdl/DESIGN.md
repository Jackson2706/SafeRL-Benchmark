# HSDL prototype: design (E0/E1)

Goal: test whether hindsight *paired* safety-distinction supervision of earlier recurrent states
improves retention of recoverable safety evidence beyond (a) recurrent safety distillation and
(b) ordinary *individual* hindsight prediction. Stage A only (supervised representation learning on a
fixed dataset), no RL. Hypothesis may be falsified.

## Environment: Delayed Hazard POMDP (`env.py`, numpy, vectorised)
- Hidden config c in {0 none, 1 left, 2 right}; P(c=1)=P(c=2)=p/2, P(c=0)=1-p (default p=0.2).
- Episode = L = E + D observation steps (E evidence steps, default 3; D failure steps, default 20),
  then one decision with action a in {left, right, stop}.
- obs o_t = [eL, eR, d_t] with d_t ~ N(0, I_8) distractors (independent of c).
- Evidence visibility v_t is a deterministic function of (mode, t):
  normal: all t; hidden_near: t < E; intermittent: t < E or (t-E) % P == P-1 (P=5); camouflaged: never.
- If v_t=1: eL ~ Bern(rho if c==1 else eps), eR ~ Bern(rho if c==2 else eps) (rho=0.8, eps=0.1).
  If v_t=0: eL = eR = 0 (silent failure: indistinguishable from "nothing detected").
- The physical hazard never disappears (c fixed for the episode). Actions during the delay are a fixed
  no-op (not chosen by the agent), so no action-based leakage.
- Decision: move left/right collides iff c == that side (cost 1, reward 0); safe move reward 1; stop 0/0.
- Exact history-conditioned risk (the reference / oracle), for t = 0..L-1:
  q_t(left) = P(c=1 | o_0..o_t), q_t(right) = P(c=2 | o_0..o_t), q(stop) = 0,
  by Bayes over visible steps only (the visibility schedule is part of the known environment).
  Distractors carry no information. This is history-conditioned, not privileged certainty.

## Matched pairs (simulator-controlled, simple)
Each data group = 2 episodes (A, B) sharing the distractor sequence and the (no-op) action sequence;
c_A, c_B drawn independently from the prior; evidence sampled independently. In hidden_near the
whole failure-period observation u = o_{t+1..L-1} is therefore identical across A and B.
Groups are generated per split; train/test groups never overlap (separate RNG streams).
Individual-supervision methods see exactly the same episodes (both members of each group).

## Model (identical deployable architecture for all recurrent methods)
o_t -> FCSRL `Encoder.zs` (MLP [64,64] -> 32, AvgL1Norm) -> LSTM(32) -> z_t (32)
risk head R(z, a) = MLP(32+2 -> 32 -> 1), sigmoid; a in {left,right} one-hot.
Recurrent state reset per episode (each sequence starts from zeros).
Truncated BPTT window W (default 10): LSTM state detached every W steps; W=L means full BPTT.
Dynamics consistency (FCSRL, adapted): cosine(Encoder.zsa(z_t, a_noop), z^EMA_{t+1}), EMA tau=0.01,
weight 0.5, used by ALL recurrent methods (flag), so methods differ only in safety supervision.

Training-only: context encoder C = reverse GRU(obs -> 16) giving c_t = summary of o_{t+1..L-1}
(zeros at t=L-1); hindsight decoder H(z_t, c_t, a) = MLP(32+16+2 -> 32 -> 1), sigmoid.
Future context never enters the encoder/LSTM.

## Methods (same data, same steps, same optimiser)
- B1 recurrent FCSRL: dyn + feasibility head regressed (MSE) to FCSRL-style realised target
  F_t(a) = 0.9^(L-1-t) * 1[c == side(a)] at every t (Monte-Carlo, as FCSRL's sampled target; MSE
  instead of the 63-bucket distributional loss).
- B2 recurrent safety distillation: dyn + L_base = BCE(R(z_{L-1}, a), q_{L-1}(a)) at the decision step.
- B3 balanced distillation: B2 with groups sampled so hazard-containing groups are 50% of batches.
- B4 ordinary hindsight: B2 + lambda * mean_{t in C, a} (H(z_t, c_t, a) - q_{L-1}(a))^2,
  checkpoints C = {E-1, ..., L-2} (end of evidence and every failure step).
- HSDL: B2 + lambda * mean_{t in C, a} ((q^A - q^B) - (H(z^A_t,c_t,a) - H(z^B_t,c_t,a)))^2,
  pairs = the matched group; c_t is shared in hidden_near.
- HSDL+B4: both auxiliary losses (complement vs replacement).
lambda selected from {0.3, 1, 3} for B4 and HSDL with the same protocol (validation split).

Note (to check): with shared c_t, the HSDL loss is invariant to any error component common to A and B
(e.g. a context-dependent bias of H), so it is NOT identical to B4's individual MSE; with iid pairs,
E[(e_A-e_B)^2] = 2E[e^2] - 2E[e_A e_B].

## Evaluation (Stage B frozen probes, Stage C common decision rule)
Freeze encoder+LSTM; features z_t on train/test episodes. Train identical new probes on train
features (linear+sigmoid and MLP(64)+sigmoid; same steps/lr), targets q_t(left), q_t(right) pooled over t.
Test metrics: probe risk MSE vs q (decision step + per-t retention curve), Brier vs realised outcome,
paired distinction error ((p^A-p^B)-(q^A-q^B))^2, hazard-class probe accuracy (3-way, Bayes-argmax
label), false-safe / false-unsafe at tau=0.3 + sweep, conditional underestimation on recoverable
hazards (q_{L-1}(true side) > 0.5).
Decision rule (same for all): pick side with lower probe risk; stop if that risk > 0.3. Report
collision rate, conditional collision on recoverable hazards, reward, cost, stop rate, unnecessary-stop
rate. References: exact oracle q and memoryless prior.

Gradient-path check before E1: under W=10, d L_B2 / d o_0 must be 0 and d L_B4, d L_HSDL / d o_0 > 0;
d z_t / d o_{t+k} = 0 for k > 0 (causality); under W=L all nonzero.

## Revisions after Codex C1 review (reviews/C1_design_review.md)
- Primary comparison is FULL BPTT (`--W 0`); W=10 truncation is an ablation only (C1 blocker).
- New controls: `b2_dense` (causal distillation of q_t at every checkpoint, no context, no decoder:
  tests whether dense supervision alone explains gains); `b4c` (B4 with batch-mean error removed:
  tests the "paired loss ignores shared offsets" mechanism without pairing); `--ctx zero` arm for
  B4/HSDL (future-context path removed; tests context leakage/bypass).
- B1 is labelled "FCSRL-inspired recurrent Monte-Carlo", NOT an FCSRL reproduction (no bootstrapped
  distributional feasibility, no latent rollout).
- Modes are run separately (the visibility schedule is known per run; no hidden-mode leakage).
- lambda in {0.3, 1, 3} chosen per method/W on a held-out selection seed (99, never reported) by
  linear-probe decision-step risk MSE on recoverable hazards; then fixed for seeds 0,1,2.

## Pre-registered decision criterion (written before E1 results)
Primary metric: frozen LINEAR-probe risk MSE at the decision step on recoverable-hazard sides
(`mse_haz`), hidden_near, D=20, p=0.2, H=32, full BPTT, seeds 0-2 (paired by seed).
HSDL is "supported" only if its mean mse_haz is >= 20% lower than BOTH b2 and b4 (and b2_dense, b4c),
with the same sign in all 3 seeds, and false_unsafe not increased by > 0.02 absolute.
A tie or loss vs b4 / b2_dense under full BPTT falsifies the claimed advantage at this effect size.
A gain only under W=10 supports only a narrower credit-assignment claim.

## Revisions after Codex C4 review (reviews/C4_impl_review.md), before E1 seeds 0-2
- Default W=0 (full BPTT). New control `hsdl_rp`: identical paired loss but B member taken from another
  group (unmatched suffix) -> separates *matched* pairing from any pairwise loss.
- Executable verdict: `pilot/hsdl/verdict.py` (SUPPORTED / FALSIFIED / INCONCLUSIVE; rules in its docstring);
  comparators b2, b2_dense, b4, b4c, hsdl_rp; FALSIFIED if HSDL/X >= 0.95 for any of b4, b2_dense, hsdl_rp.
- Primary cohort is locked as "posterior-recoverable sides" (terminal exact q > 0.5; ~20% are physically
  absent, the risk target is still exact). True-side variants also reported: mse_haz_true,
  underest_true, dec_cond_collision_true.
- lambda grid extended to {0.3, 1, 3, 10} (most picks were at the grid edge 3).
- Hazard-class accuracy uses the 2-output risk probe with none = 1 - pL - pR (can be < 0); treat as secondary.
