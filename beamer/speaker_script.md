# Speaker script — *Snapshot Ensembles & Knowledge Distillation*

**Deck:** `beamer/main.pdf` · 17 main content slides (printed page numbers 3–19),
cover (1), outline (2), thank-you (20), 4 backup slides (21–24) for Q&A.

**Total speaking time:** 13:55 — within the 10–15 minute envelope.
**Split:** Đào Minh Tâm = cover + outline + slides 3–10 (0:00–6:50, ≈ 6:50);
Đặng Xuân Bách = slides 11–20 (6:50–13:55, ≈ 7:05). One handoff, at slide 10 → 11.
**Word count:** ≈ 1,775 spoken words (≈ 130 wpm).

How to use: each block gives the slide, the speaker, a duration and the
cumulative clock, the spoken prose, bracketed `[Visual cue]` markers, and a
transition into the next slide. The prose is written to be said, not read —
do not read the bullets aloud verbatim.

---

## Pacing overview

| # | Slide | Speaker | Duration | Cumulative |
|---|---|---|---|---|
| 1 | Cover | Đào Minh Tâm | 0:20 | 0:20 |
| 2 | *Outline* | Đào Minh Tâm | 0:15 | 0:35 |
| 3 | Two multipliers stand between us and ensembles | Đào Minh Tâm | 0:50 | 1:25 |
| 4 | Four questions, one controlled protocol | Đào Minh Tâm | 0:40 | 2:05 |
| 5 | Snapshot ensembling: one run, six minima | Đào Minh Tâm | 0:50 | 2:55 |
| 6 | Knowledge distillation: soft targets, T²-corrected | Đào Minh Tâm | 0:50 | 3:45 |
| 7 | Protocol: one split, five networks, fixed budgets | Đào Minh Tâm | 0:40 | 4:25 |
| 8 | Reproduction: the snapshot advantage survives | Đào Minh Tâm | 0:55 | 5:20 |
| 9 | From one run to an ensemble | Đào Minh Tâm | 0:45 | 6:05 |
| 10 | Why it works: competent disagreement | Đào Minh Tâm | 0:45 | 6:50 |
| 11 | Where intuition fails: the interpolation barrier | Đặng Xuân Bách | 0:50 | 7:40 |
| 12 | Calibration and the anatomy of the error | Đặng Xuân Bách | 0:50 | 8:30 |
| 13 | Distillation matrix: same student, three supervisions | Đặng Xuân Bách | 0:55 | 9:25 |
| 14 | The capacity gap: a better teacher, a worse student | Đặng Xuân Bách | 0:45 | 10:10 |
| 15 | Low data: dark knowledge pays most when labels are scarce | Đặng Xuân Bách | 0:35 | 10:45 |
| 16 | Ablations: cycles, restart rate, budget | Đặng Xuân Bách | 0:50 | 11:35 |
| 17 | Modifications: what actually helps the student | Đặng Xuân Bách | 0:50 | 12:25 |
| 18 | Accuracy versus cost: three deployment points | Đặng Xuân Bách | 0:35 | 13:00 |
| 19 | Conclusions | Đặng Xuân Bách | 0:45 | 13:45 |
| 20 | Thank you | Đặng Xuân Bách | 0:10 | 13:55 |

---

## Slide 1 — Cover · **Đào Minh Tâm** · 0:20 · Cumulative 00:20

**[Visual cue]** HUST title slide; **Group 21** heading with the two member names underneath.

> Good morning. We are **Đào Minh Tâm** and **Đặng Xuân Bách**. Today we
> present our final project: reproducing Snapshot Ensembles and Knowledge
> Distillation on CIFAR-100, and asking one question — do the two savings
> actually compose?

**→ Transition:** "Let me show you the road map first."

---

## Slide 2 — Outline · **Đào Minh Tâm** · 0:15 · Cumulative 00:35

**[Visual cue]** Seven outline entries, no sub-items.

> Seven short parts: the problem and our design, the method, the reproduction,
> the diagnostics, the distillation results, the ablations and modifications,
> and finally cost and conclusions.

**→ Transition:** "Let us start with why ensembles are expensive in the first place."

---

## Slide 3 — Two multipliers stand between us and ensembles · **Đào Minh Tâm** · 0:50 · Cumulative 01:25

**[Visual cue]** Left bullets, then the four-row cost table on the right; point
at the *Infer* column.

> An ensemble is the most reliable way to buy accuracy: members make different
> mistakes, so averaging cancels part of the error. But you pay twice. Training
> costs *M* runs, and inference costs *M* forward passes — often unacceptable on
> an edge device.
>
> The table makes the bookkeeping explicit. A true ensemble multiplies both
> costs. Snapshot ensembling removes the training multiplier: one run, *M*
> minima, *m* passes at test time. Distillation removes the inference
> multiplier: one extra student run, then one model.
>
> So the question is not "does ensembling help" — it is whether both savings
> survive when we chain them together.

**→ Transition:** "That question breaks into four measurable ones."

---

## Slide 4 — Four questions, one controlled protocol · **Đào Minh Tâm** · 0:40 · Cumulative 02:05

**[Visual cue]** RQ1–RQ4 list; gesture at the two columns below.

> RQ1: can we reproduce the published CIFAR-100 numbers at a fixed budget?
> RQ2: where does the gain come from — diversity, calibration, or a particular
> error type? RQ3: do snapshot soft targets beat hard labels and single-teacher
> distillation? And RQ4: do our modifications improve the accuracy–cost
> frontier?
>
> The protocol is deliberately boring, which is the point: a stratified 45k/5k
> split, validation only for model selection, 5 architectures, 64 logged runs.
> The 10k test split is read once per configuration. No tuning against test.

**→ Transition:** "Now the two methods, in the form we actually implemented them."

---

## Slide 5 — Snapshot ensembling: one run, six minima · **Đào Minh Tâm** · 0:50 · Cumulative 02:55

**[Visual cue]** The cyclic-cosine equation, then the right-hand plot: six teeth,
red dots on the axis.

> Snapshot ensembling splits one run into *M* cycles and anneals the learning
> rate with a shifted cosine inside each cycle — indexed by iteration, not by
> epoch. The restart ejects the optimiser from the basin it just fell into;
> annealing drives it back down into a different, accurate minimum, and we save
> the weights at the end of each cycle.
>
> The plot is not a sketch — it is the schedule our code produces for six cycles
> over 300 epochs. Six teeth, six snapshots. At test time we average the last
> *m* of them.

**→ Transition:** "That gives us a strong teacher. Now we compress it."

---

## Slide 6 — Knowledge distillation: soft targets, T²-corrected · **Đào Minh Tâm** · 0:50 · Cumulative 03:45

**[Visual cue]** Temperature softmax, then the KD objective; point at the `T²`
factor.

> Distillation transfers a softened teacher distribution instead of a one-hot
> label. Temperature *T* exposes the relative probabilities of the wrong classes
> — the dark knowledge — and for an ensemble we average the members' softmaxes,
> as in the first line.
>
> The objective is a hard-label term plus a KL term, and the detail that matters
> is *T²*. Without it, raising the temperature silently shrinks the soft
> gradient by *T²*: you would be tuning the loss, not the softness. With it, the
> gradient stays O(1) and, at high temperature, distillation becomes logit
> matching.
>
> The main matrix keeps the nominal *T* = 4, gamma = 0.9 for comparability
> with the reference; validation selects *T* = 8 and gamma = 0.5. Remember
> the *T* = 8.

**→ Transition:** "Before any numbers, the protocol."

---

## Slide 7 — Protocol: one split, five networks, fixed budgets · **Đào Minh Tâm** · 0:40 · Cumulative 04:25

**[Visual cue]** The five-row architecture table; point at the DenseNet-100 row.

> Five networks. DenseNet-40 is the workhorse: 300 epochs, six cycles.
> Wide-ResNet-32-4 is the middle teacher at 200. DenseNet-100 is the flagship
> but compute-limited — batch 32, 150 epochs — and it is marked that way
> everywhere.
>
> Two students: ResNet-20, and a CIFAR-adapted MobileNetV2 that changes the
> inductive bias, not just the size. Every comparison shares the split, the
> augmentation and the budget. We report test error throughout, with NLL and
> ECE, and we always say whether teacher targets were on the fly or cached.

**→ Transition:** "So, did we reproduce it?"

---

## Slide 8 — Reproduction: the snapshot advantage survives · **Đào Minh Tâm** · 0:55 · Cumulative 05:20

**[Visual cue]** The three-row table; then the bar chart, especially the
`Δ = +0.60` label on the last group.

> This is the gate. Our step-decay DenseNet-40 reaches 26.19 % against 24.42
> published — 1.77 points above. The six-snapshot ensemble reaches 22.53
> against 21.93 — 0.60 above.
>
> The pattern repeats: Wide-ResNet lands at 23.24 single and 20.69 as an
> ensemble, and three of its five rows are better than the paper. DenseNet-100,
> under its reduced budget, has a final snapshot at 20.21 — 0.96 points above
> the published 19.25 single-model reference, since no separate step-decay run
> exists — and reaches 18.93 as an ensemble.
>
> Below the table, the top three match the paper's ordering: snapshot at
> 0.2, single-cycle, snapshot at 0.1. Our no-cycle ensemble then beats our
> single model, whereas the paper has the single model slightly ahead of
> no-cycle. The method reproduces; the residual gap sits on the single-model
> run.

**→ Transition:** "Two sanity checks before we interpret anything."

---

## Slide 9 — From one run to an ensemble · **Đào Minh Tâm** · 0:45 · Cumulative 06:05

**[Visual cue]** Left: training loss; trace one sawtooth. Right: the two ensemble
curves and the red true-ensemble line.

> On the left, the loss of the cyclic run: it drops as the rate anneals, then
> jumps at every restart. That sawtooth is the signature of a schedule stepped
> per iteration; the usual implementation bug leaves it smooth.
>
> On the right, the deployment question. Last-*m* falls from 25.89 to 22.53 and
> saturates; the cumulative curve lags because early cycles are weaker. The red
> line is the yardstick — a true ensemble of independently trained models. Six
> snapshots from one run land between a two-model and a three-model true
> ensemble.

**→ Transition:** "But *why* does averaging help? That is the interesting part."

---

## Slide 10 — Why it works: competent disagreement · **Đào Minh Tâm** · 0:45 · Cumulative 06:50

**[Visual cue]** The two correlation heat maps; then the numbers table.

> These are pairwise correlations of the six snapshots' softmax outputs. The
> cyclic ensemble is uniformly, moderately correlated: mean 0.892, disagreement
> 21 %, oracle 86.9 %, and the ensemble captures 3.36 of the 12.8 points between
> the best member and the oracle.
>
> The no-cycle control is the trap. Its mean correlation is *lower*, 0.823, and
> it disagrees more — but its gain is only 1.38 points. It saves three weak
> early checkpoints, around 36 % error each: diverse errors, useless ones.
> Diversity is only worth something when it comes from competent members.

**→ Transition (handoff):** "That is where I stop. **Đặng Xuân Bách**, over to you —
> including the places where our own intuition was wrong."

---

## Slide 11 — Where intuition fails: the interpolation barrier · **Đặng Xuân Bách** · 0:50 · Cumulative 07:40

**[Visual cue]** The shaded raw band, then the red dashed BatchNorm curve.

> Thanks **Đào Minh Tâm**. Let me start with the result that changed how we read
> the original paper.
>
> If snapshots live in different basins, interpolating between their weights
> should show a barrier. And it does: raw evaluation peaks at 84 %, which looks
> like decisive evidence of separate basins.
>
> Then we re-estimate the BatchNorm running statistics on 6,400 training images
> after interpolating, because interpolating affine parameters and running means
> is not the same as averaging functions. The barrier almost disappears: every
> path stays between 26 and 35 %.
>
> So the barrier was mostly mismatched activation statistics. Output-space
> diversity does not imply disjoint basins — and barrier plots that skip the
> recomputation overstate separation.

**→ Transition:** "The ensemble also changes something else that accuracy hides."

---

## Slide 12 — Calibration and the anatomy of the error · **Đặng Xuân Bách** · 0:50 · Cumulative 08:30

**[Visual cue]** Table rows 1–2; then the intra/inter bars.

> Everything here is test error, so it is comparable with the rest of the talk.
> The single DenseNet-40 has 26.19 % error, NLL 1.307, ECE 14.27. The ensemble
> has 22.53 %, NLL 0.862, ECE 2.84 — more accurate and better calibrated, and
> notably *less* confident: mean confidence falls from 88 to 80 %, so this is
> not just sharper predictions.
>
> The students agree: snapshot distillation gives 29.45 % with ECE 13.93,
> against 16.56 for single-teacher distillation.
>
> On the right, the error anatomy: errors inside a superclass fall from 942 to
> 852, across superclasses from 1677 to 1401 — a 9.6 % versus 16.5 % relative
> reduction. The ensemble is a general error reducer, not a fine-grained
> specialist.

**→ Transition:** "That was the teacher side. Now the students."

---

## Slide 13 — Distillation matrix: same student, three supervisions · **Đặng Xuân Bách** · 0:55 · Cumulative 09:25

**[Visual cue]** Rows 1–4 of the table (ResNet-20), then rows 7–9 (MobileNetV2).

> Read this table inside a block: same student, same epochs, three supervision
> regimes. ResNet-20 goes from 33.74 % scratch to 29.98 % with a single
> DenseNet-40 teacher, and to 29.45 % with the snapshot ensemble — and ECE drops
> from 16.56 to 13.93. The ensemble targets do not merely sharpen the student;
> they transfer the ensemble's better-calibrated uncertainty.
>
> MobileNetV2 shows the same direction: 31.30 % down to 26.96 % with a single
> teacher.
>
> One honest caveat: the cached-target control. Precomputing teacher logits on
> clean images instead of the student's augmented batch costs 0.70 points on an
> otherwise identical run. Every row states its protocol, and we never compare
> across the two implicitly.

**→ Transition:** "And here is the result we did not expect."

---

## Slide 14 — The capacity gap: a better teacher, a worse student · **Đặng Xuân Bách** · 0:45 · Cumulative 10:10

**[Visual cue]** The scatter: circles far left (DenseNet-100) sit *higher* than
circles on the right.

> Teacher accuracy does not predict student accuracy. DenseNet-40 gives the best
> ensemble student at 29.45 %. DenseNet-100 is the most accurate teacher —
> 18.93 % — and its student reaches 30.97 %: on cached targets, 0.82 points
> worse than the cached DenseNet-40 baseline.
>
> The same inversion appears in the on-the-fly single-teacher rows: 29.98 for
> DenseNet-40 and 31.17 for Wide-ResNet. DenseNet-100's 31.39 is cached and
> uses its final snapshot as a proxy, so it is not protocol-matched.
>
> Part of it is a sharpness mismatch, and it is measurable: at *T* = 8 the
> Wide-ResNet student recovers to 29.89, matching the DenseNet-40 student. The
> capacity gap is real, but temperature is one of its components.

**→ Transition:** "If soft targets are information, they should matter most when
> information is scarce."

---

## Slide 15 — Low data: dark knowledge pays most when labels are scarce · **Đặng Xuân Bách** · 0:35 · Cumulative 10:45

**[Visual cue]** The three bar groups and the three red deltas.

> We trained ResNet-20 on 10, 25 and 100 % of the split, with hard labels and
> with ensemble soft targets. At 100 % the gain is 4.29 points; at 25 % it is
> 11.52; at 10 % it is 16.13 — from 69.11 down to 52.98.
>
> The widening is monotone, and it is the dark-knowledge prediction: when each
> example carries almost no label information, the teacher's soft distribution
> supplies far more per example.

**→ Transition:** "Now the ablations — how sensitive is all of this?"

---

## Slide 16 — Ablations: cycles, restart rate, budget · **Đặng Xuân Bách** · 0:50 · Cumulative 11:35

**[Visual cue]** Left panel: the V-shape over *M*. Right panel: the minimum at
alpha 0.2.

> On the DenseNet-40 workhorse, one variable at a time. Cycles have a broad
> optimum at six to eight — 22.53 and 22.73 — and two cycles cost 1.53 points.
> The restart rate is more decisive: 0.2 gives 22.53, while 0.05 gives 26.02,
> because the optimiser never leaves the basin.
>
> The budget sweep needs care. At 60 epochs snapshots are far better, 28.18
> against 34.41, and still better at 120. The curves appear to cross afterwards
> — but that sweep compares snapshots at alpha 0.1 with single-cycle runs at
> 0.2. At matched alpha 0.2 and 300 epochs the snapshot wins, 22.53 against
> 23.61. The crossover is a restart-rate artefact; we show both rather than hide
> one.

**→ Transition:** "Which leaves our own modifications."

---

## Slide 17 — Modifications: what actually helps the student · **Đặng Xuân Bách** · 0:50 · Cumulative 12:25

**[Visual cue]** Rows: uniform 30.15 (reference), decoupled KD 29.98
(highlighted), logit standardisation 30.06 with ECE 34.57.

> All of these are cached-target runs, so the reference is the cached uniform
> baseline at 30.15, not the 29.45 on-the-fly run.
>
> Decoupled KD is the best cached objective: 29.98 with the 0.225/0.675
> weighting and the best calibration, ECE 13.30 (the 0.45/0.45 weighting
> scores 29.97). Logit standardisation gains 0.09 points of error and destroys
> calibration — ECE 34.57 — because removing the logit norm removes the
> confidence information. Validation weighting is a tie; inverse-entropy and
> logit averaging are worse. SWA as a one-model teacher reaches 24.79, still
> behind the six-snapshot 22.53; the SWA-trained KD row is a ResNet-20 student
> trained with SWA on cached ensemble targets at 30.04, not distilled from the
> SWA teacher.
>
> All of these cached-rule differences sit inside the 1.08-point single-seed
> noise floor. The largest effect is not a target rule at all: keeping teacher
> and student on the same augmented batch is worth 0.70 points.

**→ Transition:** "Finally, what this costs in practice."

---

## Slide 18 — Accuracy versus cost: three deployment points · **Đặng Xuân Bách** · 0:35 · Cumulative 13:00

**[Visual cue]** Three clusters: grey singles, blue students, red ensembles.

> Three deployment stories. Distilled students keep the deployed model
> unchanged and gain about four points: 33.74 to 29.45, and 31.30 to 26.96.
> Output ensembles reuse the same architecture but store *m* checkpoints and
> pay *m* passes — the six-snapshot ensemble is about 30 ms per image at batch 1
> against 1.97 ms for the student. And the flagship is simply expensive: one
> DenseNet-100 pass is 164 ms per batch of 64.
>
> Latency is tied to one GPU, so we interpret ratios only.

**→ Transition:** "Let me close."

---

## Slide 19 — Conclusions · **Đặng Xuân Bách** · 0:45 · Cumulative 13:45

**[Visual cue]** Five bold lead-ins; pause after the third.

> Five things. **Reproduced:** the snapshot advantage survives on DenseNet-40
> and Wide-ResNet-32-4, with DenseNet-100 extending scaling under a compute
> limit; residual ensemble gaps of 0.60, −0.87 and 1.52 points.
> **Explained:** the gain is competent disagreement plus calibration — ECE 14.27
> to 2.84 — not basin separation, since the 84 % barrier becomes 26–35 % once
> BatchNorm is recomputed. **Distilled:** four points at equal inference cost,
> but a more accurate teacher can be a worse teacher — cached snapshot-KD 30.15
> versus 30.97, and on-the-fly single-KD 29.98 versus 31.17. **Modified:**
> decoupled KD is the best cached objective, and nothing beat keeping teacher
> and student aligned. **Limits:** one split, a 1.08-point single-seed
> tolerance, a compute-limited DenseNet-100, one GPU, and 64 runs / 70
> GPU-hours in total.
>
> Next steps: multi-seed repeats, calibration-aware distillation, and
> snapshots with pruning or quantisation.

**→ Transition:** "Thank you — we are happy to take questions."

---

## Slide 20 — Thank you · **Đặng Xuân Bách** · 0:10 · Cumulative 13:55

**[Visual cue]** Native HUST end slide. Both presenters step forward.

> Thank you for your attention. The backup slides cover the full matrix, the
> budget sweep, target delivery and the raw efficiency measurements.

---

### Q&A pointers (not spoken unless asked)

- **"Why is the DenseNet-40 single model 1.77 points off?"** Not seed variance:
  three seeds reach 26.19–26.94 % (SD 0.38). Not the split: a 49k/1k control
  reaches 26.38 %. Float32 re-evaluation moves the result by at most 0.06
  points, but only tests inference, not bf16 training. It is a systematic
  implementation-stack difference specific to the PyTorch DenseNet-40
  single-model setup (padding/normalisation order, bf16 + torch.compile,
  per-step decay timing); the same architecture's ensemble is within 0.60.
- **"Is the capacity gap just the cache?"** No: the cached control isolates the
  protocol at 0.70 points, and the single-KD rows (on the fly for DenseNet-40
  and Wide-ResNet) show the same inversion.
- **"Why is there no accuracy column?"** We report test error everywhere so
  every delta in the talk is in error points; ECE and NLL carry the reliability
  information.
- **"DenseNet-100 fairness"** Batch size 32, 150 epochs, restart rate 0.1
  scaled to match the noise scale of the published 0.2 — marked compute-limited
  in every table.
