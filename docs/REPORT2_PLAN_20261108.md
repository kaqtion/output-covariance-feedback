# Report 2 Plan — 8 to 19 November 2026

*Written 8 November 2026; updated the same day to add work package B (properly trained CNN backbones). This replaces the timeline in [FINAL_RESEARCH_DIRECTION.md §6](FINAL_RESEARCH_DIRECTION.md), which assumed every experiment would finish by 25 October. The claims, their fallback wording and the standing rules are unchanged and stay in [PROJECT_PLAN.md](PROJECT_PLAN.md).*

---

## 0. Where we are

- Report 1 was finished on 7 October. Nothing has been run since.
- **In hand:**
  - C1: OCF's feedback equals `WΣ` at the readout (proved).
  - C2: competitive with backpropagation (BP) on weakly pretrained CNNs (two seeds).
  - C4: OCF moves the pretrained weights 3.5–7.4× less than BP.
  - C8: BP wins on strongly pretrained networks.
  - C5 and C6 were dropped on 4 October.
- **Missing:** almost everything Report 2 is graded on: the four comparison methods, SVHN, robustness, data scale and the held-out evaluation.
- **Deadlines:**
  - Report 2 and the code: **Thursday 19 November**, 11 days away.
  - Presentation and demo: last week of November.
  - Paper: afterwards (§7).

---

## 1. Are the backbones weak? Yes.

All numbers are on the CIFAR-10 scoring half with 500 training images per class, and each rule uses its own stopping-selected rate. The CNN rows come from the uniform protocol at seed 43 ([P3 results](P3_RESULTS_20260921.md)), where fc3 is trained by BP in both arms. The ResNet-20 row comes from the [pilot](RESNET_GENERALITY_RESULTS_20260918.md), which used a different protocol.

| Backbone | Pretraining | CIFAR-100 source acc. | Head only | BP | OCF |
| --- | --- | ---: | ---: | ---: | ---: |
| bp_tiny | 1.5k updates | 16.4 | 43.6 | 51.0 | **55.5** |
| ebd_s1 | EBD | 16.0 | 36.5 | 51.5 | 52.1 |
| bp_short | 5k updates | 26.0 | 48.9 | 52.9 | 53.6 |
| bp_long | 50k updates | 31.6 | 32.6 | **49.5** | 32.6 |
| bp_s1 | 25k updates | 35.0 | 44.5 | **54.3** | 51.0 |
| bp_leaky01 | 25k, leaky 0.1 | 36.8 | 53.3 | 58.1 | 57.9 |
| ResNet-20 | 160 epochs | 67.8 | 67.3 | **80.6** | 65.4 |

**How weak.** A small CNN trained the standard way (cross-entropy loss, data augmentation, batch normalization) typically reaches roughly 50–60% on CIFAR-100. Our CNNs reach 16–37%. Our ResNet-20 reaches 67.8%, which is normal for that network, and with it BP fine-tuning gives a normal-looking 80.6% on CIFAR-10.

**Why they are weak.** It is mostly deliberate, plus one inherited constraint:
- the pretraining recipe was kept compatible with EBD: mean-squared-error loss, no augmentation, frozen biases, batch 16 at a constant Adam rate;
- pretraining length (1.5k–50k updates) is the experimental variable.

Without augmentation, longer training overfits. bp_long (31.6%) is below bp_s1 (35.0%) and transfers worst.

**Will Report 2 look realistic? There are two separate questions.**
- **Is it fair? Yes.** Every method runs on the same backbones, data and selection rule, so the relative comparisons hold.
- **How does it look? Modest.** CNN results will stay around 50–58% on CIFAR-10. In the backprop-free literature that is normal: a 2026 backprop-free method trained from scratch reaches 60.5% on CIFAR-10, and the conditioned-DFA paper's BP baseline is 66.9%. But any reader who knows CIFAR will notice that OCF's only clear win is on a backbone pretrained for 1,500 updates.

**What Report 2 does about it:**
1. Add **bp_leaky01**, the strongest custom CNN, to every comparison run. OCF tied BP on it at seed 43.
2. Keep **ResNet-20** in the results as the standard-strength row. It shows the pipeline gives normal numbers with a normal backbone, and it states the boundary honestly.
3. Report the **gain over linear probing** and the **share of BP's gain recovered** next to absolute accuracy.
4. Add one paragraph explaining the backbone design (strength is the variable; the recipe is EBD-compatible) and the literature norms.
5. **Train properly strong CNNs with the same architecture** (work package B, added 8 November). Every method can then run on a realistic strong backbone, because the ResNet-20 runner supports only head, BP and OCF. The comparison methods on ResNet-20 stay in the paper phase (§7).

---

## 2. What Report 2 must contain

These come from the course rubric and from what Report 1 promised (`report1/main.tex`, final section). **Anything we cut is named in Report 2 with the reason. No promise is dropped silently.**

| Requirement | Where it was promised | Work package | Priority |
| --- | --- | --- | --- |
| One proposed method, fully backprop-free | Rubric; Report 1 §III | E2b | Must |
| Four state-of-the-art comparisons: BP, DFA, Kolen–Pollack (KP), FWM | Rubric; Report 1 Table IV | E2b, E1, K | Must |
| Local-loss training (Mono-Forward style) | Report 1 Table IV; it also replaces KP if KP fails | LL | Should |
| Five metrics: accuracy, macro precision, macro recall, macro F1, macro AUC | Rubric; Report 1 §V | M (no new runs) | Must |
| Weight displacement | Report 1 §V | M (free) | Must |
| CIFAR-100 → SVHN | Report 1 abstract and §II | S | Should |
| Robustness to corruptions | Report 1 §V | E3 | Should |
| Held-out assessment evaluation | Report 1, final section | F | Should |
| A standard-strength CNN with every method run on it | Added 8 November (realism) | B | Must |
| Data scale (2,000 images per class) | Report 1 §II | D | Could |
| Full code | Rubric | repository | Must |
| 8–10 pages | Rubric | W | Must |

---

## 3. Work packages

**Rules for every new run:**
- Write the protocol and hash it before launch.
- Select only on the stopping half.
- Report grid edges; don't quietly extend a grid.
- Set **`save_checkpoints: true`**. Runs A–C saved no checkpoints, and the held-out evaluation, robustness, retention and the demo all need them.
- Run one GPU process at a time, since one saturates the GPU.
- Timings come from Run A: an OCF arm takes about 8 min and a BP arm about 5.5 min (40 epochs).

### K — Kolen–Pollack validity check
- **Question:** does our direct KP implementation learn from scratch on a small task? Its published version does.
- **Pass:** KP goes into E2b.
- **Fail:** KP is reported as having failed the check, and local losses take its slot, as Report 1 already says.
- **Cost:** under 1 h.

### E2b — main table: fully backprop-free fine-tuning
- **Question:** without any backprop, which rule fine-tunes pretrained CNNs best? This decides **C3** on CNNs.
- **Arms per backbone:**
  - linear-probe reference;
  - OCF on all layers (4 rates);
  - OCF on fc3 only, the depth-selective variant (2 rates);
  - DFA (4 rates);
  - KP (4 rates);
  - BP on all layers as the reference (2 rates around Run A's selection).
- **Grids:** centred on the known selections (the 10-epoch calibration and Run A), with one extra half-decade below.
- **Backbones:** bp_tiny, ebd_s1, bp_s1, bp_leaky01; target seed 54; CIFAR-10 with 500 images per class.
- **Cost:** about 16 arms per backbone, roughly 8 h of GPU in total, overnight.
- **E2b-LL:** a follow-up run adding local-loss arms (4 rates × 4 backbones, about 2 h) once LL exists. It doesn't block the main launch.
- **Outcomes:** use the C3 wording in PROJECT_PLAN §3. One branch is new: if local losses lead on the strong backbones, write: "OCF is the strongest feedback-broadcast rule; local-loss training, which trains an auxiliary classifier per layer, is stronger on strongly pretrained backbones."

### LL — local-loss rule
- Put a linear classifier `G_k` on each hidden layer (pooled for conv layers).
- Each layer is updated only through its own classifier's error, and each `G_k` is trained locally.
- Write tests.
- **Cost:** about half a day.

### B — properly trained CNN backbones (added 8 November)
- **Question:** on a standard-strength CNN with the same architecture, how do OCF and the other backprop-free rules compare? This gives every method a realistic strong row.
- **Why it is cheap:** pretrain the same layer shapes with batch norm, then fold batch norm into each layer's weights and biases. The folding is exact at inference. The fine-tuning code already copies biases from the snapshot and keeps them frozen, so the folded network loads unchanged into every existing rule.
- **Recipe, declared before the pilot:**
  - same shapes (conv 128/64/64 with average pooling, fc3 1024);
  - batch norm after each hidden layer during pretraining only;
  - cross-entropy loss;
  - SGD with momentum 0.9 and a cosine schedule;
  - weight decay 5e-4;
  - crop and flip augmentation;
  - batch 128, float32;
  - the **training partition only**. Development is used for source accuracy, as before. Assessment is never touched.
  - Export as a float64 source snapshot.
- **Target, declared before training:** at least 50% CIFAR-100 development accuracy. If the pilot misses it, report what was reached; no open-ended tuning. *My estimate for this architecture is 50–58%, which is untested.*
- **Backbones:**
  - `bp_strong_s1`, `s2`, `s3` (ReLU);
  - `bp_strong_leaky01_s1`, a dense-gated version that feeds the novelty track (does dense gating help OCF on a strong backbone?).
- **Checks:**
  - the folded network's logits equal the batch-norm network's logits;
  - the transfer loader keeps the biases frozen;
  - gate density and shared-feedback diagnostics at the anchor (minutes).
- **Downstream:** add all four backbones to E2b (about 2.5 h each) and to S (about 1.2 h each).
- **Expected:** on the strong ReLU backbones, BP will probably beat OCF, as it did on bp_s1 and ResNet-20. The open questions are whether OCF still beats DFA, KP and local losses there, and whether the leaky version changes the picture.
- **Cost:** about 1 day of code, about 1–1.5 h of GPU for the pilot plus 2–3 h for the final training, and about 15 h of GPU downstream.

### E1 — FWM's benchmark
- **Use FWM's released code** ([github.com/eai-lab/FeedbackWeightMatching](https://github.com/eai-lab/FeedbackWeightMatching)). Its `fcn/` folder runs an MLP from CIFAR-100 to CIFAR-10, which is our own task.
- Add a dense OCF trainer to their codebase (a running `Cov(ŷ, h_k)`, with feedback `F_kᵀe`), so BP, DFA, FWM and OCF all run under one protocol. Use 3 seeds.
- **Timebox: half a day to get their code running.** If it doesn't run in that time, cite their reported numbers, state that we could not reproduce them, and let C3 rest on the CNN result.
- The repository has no license file. Use it only for the comparison, cite it, and don't redistribute it.
- **Cost:** about 1 day including runs.

### S — SVHN target
- Build an SVHN loader with the same partition scheme (training / development / protected assessment, with stopping and scoring halves), plus tests.
- **Arms:** head only, BP, OCF, DFA, and the better of KP and LL, on bp_tiny, bp_s1 and bp_leaky01.
- This also starts the paper's regime question: does OCF do better when the target needs real conv adaptation (a large domain gap) and gating is dense (leaky)?
- **Cost:** about 3 h of code and about 4 h of GPU.

### E3 — robustness
- Generate corruptions in place on the scoring half: noise, blur, contrast, brightness and JPEG, each at 5 severities.
- Evaluate the selected E2b checkpoints.
- **Cost:** about 3 h of code and minutes of GPU.

### F — held-out assessment evaluation
- Build the one-time evaluator. It loads the locked checkpoints, writes an explicit unlock record and an append-only access log, and evaluates once.
- Run it only after the recipes are locked.
- **Cost:** about 3–4 h of code and minutes to run.

### M — metrics and tables
- Compute the five metrics from the saved score files for every arm (`classification_metrics` already exists).
- Add weight displacement, gain over linear probing, and the share of BP's gain recovered.
- **Cost:** about 2 h.

### E2 — controlled variant (optional; cut first)
- Add DFA and KP to Run A, with fc3 trained by BP in every arm.
- Run A already covers controlled OCF vs BP.
- **Cost:** about 4 h.

### D — data scale (optional)
- 2,000 images per class; the config already exists (`configs/transfer/data_scale_2000.json`). Arms take about 4× longer.
- Run it only if the GPU is idle after S.

---

## 4. Schedule

**GPU budget with B:** about 33 h, run one at a time:

| Work | GPU time |
| --- | ---: |
| K | 1 h |
| E2b on the weak backbones, including LL | 10 h |
| S on the weak backbones | 4 h |
| B training | 3 h |
| E2b on the strong backbones | 10 h |
| S on the strong backbones | 5 h |

This fits the 19 November date only if the queue never sits idle, and it shortens the writing time. If the deadline has moved, keep the order and spread it out.

| Day | GPU (serial; keep the queue full) | Code and writing |
| --- | --- | --- |
| **Sun 8 – Mon 9** | K; E2b smoke; launch E2b on the weak backbones (night) | K script; E2b protocol hashed; **B pretraining script, batch-norm folding, equivalence test**; LL rule and tests |
| **Tue 10** | B pilot, then final B training (day); E2b-LL; launch E2b on the strong backbones (night) | SVHN loader and tests; F evaluator; anchor diagnostics on the B backbones |
| **Wed 11** | Launch S on the weak and strong backbones (about 9 h) | FWM repository and OCF trainer; E3 script |
| **Thu 12** | E1 (3 seeds) | Audits; metric tables; **lock recipes** (write a lock record) |
| **Fri 13** | F (once); E3 evaluation | Figures; start the results section |
| **Sat 14 – Tue 17** | Only the optional E2 or D if idle | Write Report 2; code README for submission |
| **Wed 18** | — | Full read-through; check every number against its run directory; compile |
| **Thu 19** | — | **Submit Report 2 and the code** |
| **Nov 20–27** | — | Demo (from saved checkpoints) and presentation |

**Suggested split for a team of four:**
- **GPU track:** K, E2b, S, F, launching B's runs.
- **Backbone and FWM track:** B code, then E1.
- **Methods track:** LL, E3, M.
- **Writing track:** update the introduction, related work and method from Report 1; make the figures.

**If we fall behind, cut in this order:**
1. E2
2. D
3. E3
4. `bp_strong_leaky01`
5. S, reduced to two backbones
6. B seeds 2–3 (keep `bp_strong_s1`)
7. LL (report local losses as "not evaluated", and say why)

**Never cut:** K, E2b (OCF, DFA, KP, BP) on the weak backbones, `bp_strong_s1` with its E2b runs, the timeboxed E1 attempt, M, the writing.

---

## 5. Decision rules (fixed before the results)

- **C3 wording:** follow the branches in PROJECT_PLAN §3, plus two new ones:
  - local losses lead on the strong backbones (wording in E2b above);
  - FWM's code cannot be run (wording in E1 above).
- **If KP fails K:** report the failed validity check, and local losses become the fourth state-of-the-art method.
- **If fully backprop-free OCF collapses on a backbone:** report it. The fc3-only arm is selected on the stopping half like every other arm; it is not swapped in after seeing results.
- **Boundary wording (C8):** "OCF outperforms BP only on weakly pretrained backbones; on standard-strength networks, BP wins."
- **Assessment partition:** read once, after the lock.

---

## 6. Report 2 outline (8–10 pages)

1. **Introduction:** from Report 1, tightened. Fix the over-strong claim (§8).
2. **Related work:** the Report 1 table, plus GrAPE and SFF.
3. **Data:** CIFAR-10 and SVHN as actually run.
4. **Method:** from Report 1, plus whatever changed.
5. **Implementation.**
6. **Metrics.**
7. **Results:**
   - main E2b table: 4 backbones × 7 methods. The main text shows accuracy and macro F1; the appendix gives all five metrics;
   - FWM benchmark table;
   - SVHN table;
   - regime map: OCF − BP against source accuracy, including ResNet-20;
   - weight displacement against accuracy;
   - robustness curves;
   - held-out assessment numbers.
8. **Discussion:**
   - the weak-backbone regime;
   - the regularization signature, which dropout recovers when BP is available;
   - limitations: backbone strength, scale, the classes × width memory cost, one target seed per cell in E2b.
9. **Conclusion.**

---

## 7. After Report 2 (paper phase, December–January)

In order, each gated by a short decisive check:

1. **A domain-gap regime map** with dense-gated backbones on SVHN. B's leaky backbone starts it; extend to more seeds and a GELU activation, which needs a derivative added to the CNN.
2. **ResNet-20 with DFA, KP and local losses.** The ResNet runner currently accepts only head, BP and OCF.
3. **Source-task retention compared with BP + dropout.** This could restore part of the dropped C6.
4. **A second target seed** for every E2b cell, since E2b has one seed per cell.
5. **Test-time adaptation without backprop**, only if a 1-day check passes first.

The venue follows the C3 result (PROJECT_PLAN §9). TMLR is the most likely.

---

## 8. Corrections to carry into Report 2

- **"Convolutional layers have no remedy at all" is too strong.** Scalable Forward-Forward (Krutsylo, arXiv 2501.03176) fine-tunes BP-pretrained ResNet-18 and MobileNetV3 with local losses and backprop inside blocks (ResNet-18: 90.73% vs BP's 91.77%). Write "no feedback-alignment-family method fine-tunes convolutional layers" instead.
- **Cite as related work:** GrAPE (Caillon et al., ICLR 2026), which scales DFA to deep ResNets trained from scratch with occasional BP steps, and the covariance weight mirror (Ikemoto, arXiv 2607.26483).
- **Check venue status.** Mono-Forward and several other references are arXiv preprints, and the course requires ranked venues. Check each before citing.
