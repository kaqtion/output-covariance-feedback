# Final Research Direction

## Output-Covariance Feedback: Backpropagation-Free Fine-Tuning of Pretrained Convolutional Networks

*Confirmed 4 October 2026, after a proposed pivot to in-situ learning on imperfect hardware was checked and rejected ([verification](HARDWARE_PIVOT_VERIFICATION_20261004.md)).*

This is the direction of Report 1. It is the reference for Report 2 (due 19 November 2026), the demo, and the paper that follows. The full claims register, evidence and protocol are in [PROJECT_PLAN.md](PROJECT_PLAN.md). This page records the decision and maps the remaining work onto the deliverables.

---

## 1. The direction in one paragraph

Fine-tuning a pretrained network normally needs backpropagation, which neuromorphic, in-memory and physical hardware and many edge devices cannot run. Backprop-free rules such as direct feedback alignment (DFA) were designed for training from scratch, and they fail to fine-tune networks pretrained with backpropagation. The one published remedy, feedback-weight matching (FWM, ICLR 2026), handles only fully connected layers and overwrites the pretrained weights.

We propose **output-covariance feedback (OCF)**. Each hidden layer receives the output error through a running estimate of the covariance between the network's output and that layer's activity. At a layer feeding a linear readout, this feedback equals the readout weights times the activity covariance (Proposition 1). OCF is therefore the backpropagated signal preconditioned by that covariance.

We fine-tuned CIFAR-100-pretrained CNNs on CIFAR-10. On weakly pretrained backbones, OCF matched or beat learning-rate-tuned backpropagation in both target seeds while moving the pretrained weights far less. On strongly pretrained backbones, backpropagation won.

**The remaining work decides one question: is OCF the best backprop-free way to fine-tune a convolutional network,** compared with DFA, Kolen–Pollack feedback and FWM?

---

## 2. Why this direction, and not the hardware pivot

The pivot's case rested on Proposition 2: OCF's last-layer credit never points against the true credit, while a digital twin's credit can. The check found three problems.
- **The proposition is narrow.** It holds only for representation-level credit at an affine readout. It does not cover parameter gradients, deeper layers or non-affine readouts.
- **It does not separate OCF from a twin.** Under random device error of up to 200%, a twin's credit never turned negative (0 of 12,800 samples at each severity). At realistic mismatch, a twin gives backpropagation with a nearly correct gradient, and OCF versus backpropagation has already been measured.
- **The territory is taken.** Model-free physical learning, twin-mismatch correction, drift compensation and DFA-based adaptation of pretrained networks on crossbars are all published.

One remark survives. OCF's feedback is measured from forward-pass statistics, so at the last hidden layer it reflects the readout the hardware actually computes, without needing a model of it. The remark supports Report 1's motivation and claims nothing more.

---

## 3. Claims

The full wording, evidence and fallbacks are in [PROJECT_PLAN.md §3](PROJECT_PLAN.md).

| ID | Claim | Status |
| --- | --- | --- |
| **C1** | At a layer feeding a linear readout, OCF's feedback is exactly `WΣ` | ✅ Proved; verified to 6.4×10⁻¹⁵ |
| **C2** | OCF fine-tunes pretrained convolutional layers competitively with tuned backpropagation on weakly pretrained backbones | ✅ Two seeds; 5 of 5 cells agree in sign |
| **C3** | OCF outperforms the other backprop-free rules on convolutional fine-tuning, and matches or beats FWM on FWM's own benchmark | ⬜ **Decisive**: E1, E2, E2b |
| **C4** | OCF fits the training data less closely than backpropagation, and moves conv2 3.5–7.4× less on backprop-pretrained backbones | ✅ Descriptive only |
| **C7** | Less feature distortion gives better robustness under distribution shift | ⬜ E3 |
| **C8** | On strongly pretrained networks, backpropagation wins | ✅ |
| ~~C5, C6~~ | ~~The covariance causes the benefit; regularizers don't reproduce it~~ | ❌ Dropped on 4 October (Runs B, C) |

**The honest framing, fixed now.** OCF's advantage over unregularized backpropagation behaves like regularization, and dropout largely recovers it when backpropagation is available. OCF's value is that it delivers this effect **without** backpropagation. That is why C3 decides the paper.

Each of C3's possible outcomes already has a fixed wording (PROJECT_PLAN §3), so a paper exists in every branch.

---

## 4. Course requirements

| Requirement | How it is met |
| --- | --- |
| Real-world problem | Fine-tuning pretrained vision networks where backpropagation is unavailable (Report 1, §I) |
| One proposed method | OCF, fully backprop-free: every hidden layer is updated by OCF, and the readout by its local delta rule |
| Four state-of-the-art methods | Backpropagation, DFA, Kolen–Pollack feedback, FWM (Report 1, Table IV) |
| Five metrics | Accuracy, macro precision, macro recall, macro F1, macro AUC, already computed for every arm |
| Code | This repository (141 tests) |
| 8–10 pages | Report 2 |
| Demo | §7 |

---

## 5. Remaining work, in order

| # | Work | Decides | Cost |
| --- | --- | --- | --- |
| **K** | Kolen–Pollack validity check: confirm our direct Kolen–Pollack implementation learns from scratch on a small task, its documented property. If it fails, replace it with zeroth-order fine-tuning (MeZO-style), which Report 1 already reviews | Whether the comparator is credible (the earlier port failed in stage 2A) | Under an hour |
| **E2** | DFA and Kolen–Pollack on bp_tiny, ebd_s1 and bp_s1 (seed 54), in the controlled variant, reusing Run A's OCF and backprop arms | C3 on convolutions | 24 arms, about 5 h; code exists |
| **E2b** | Fully backprop-free runs: OCF, DFA and Kolen–Pollack each train *every* hidden layer, on the same three backbones, with grids centred on the rates E2 and Run A select | Licenses the word "backprop-free". Runs A–C trained FC3 by backprop in every arm | About 18 arms, about 4 h |
| **E1** | FWM's benchmark: CIFAR-100→SVHN with a backprop-pretrained 6-layer MLP; backprop, DFA, FWM and OCF; three seeds | C3 against FWM, and the venue (gate G3) | About 1.5 days to build, a few hours to run. First step: get the FWM paper and any released code |
| **E3** | Corruption robustness of the selected OCF and backprop checkpoints | C7 | About 0.5 day plus 2 h |
| **D** | Data-scale run at 2,000 images per class (config ready; you launch it into a fresh output directory) | Whether the weak-backbone lead survives more data | One run |
| **E4** | Fair ResNet-20 boundary *(optional)* | Strengthens C8 | About 30 min plus a small code change |
| **F** | Final evaluation on the protected assessment partition, once, after every recipe is locked | Every reported number | Short; needs a deliberate, documented evaluation path |

**Changes since the 3 October plan:**
- The hardware pivot was considered and rejected.
- E2b was added.
- The Kolen–Pollack check was added, with zeroth-order fine-tuning as the fallback comparator.
- The timeline below replaces PROJECT_PLAN §6.

---

## 6. Timeline

> **Superseded on 8 November 2026** by [REPORT2_PLAN_20261108.md](REPORT2_PLAN_20261108.md). Nothing below was run on schedule; the table is kept for the record.

| Dates | Work |
| --- | --- |
| **Oct 4–7** | Report 1: fill in names and IDs, compile, submit. No content change is needed |
| **Oct 8–11** | K, then queue E2 overnight. Start building E1 and get the FWM paper |
| **Oct 12–18** | E1 runs, E2b, E3, and the data-scale run |
| **Oct 19–25** | Lock recipes, run the final assessment evaluation, make figures |
| **Oct 26 – Nov 12** | Draft Report 2 and build the demo |
| **Nov 13–19** | Revise; submit Report 2 and the code |
| **Late Nov** | Presentation and demo |
| **Dec – Jan** | Paper version; venue set by gate G3 |

---

## 7. Demo

Show the same pretrained CNN fine-tuned on CIFAR-10 by backpropagation, DFA and OCF, side by side:
- accuracy curves replayed from the recorded runs;
- a backward-pass counter (OCF: 0);
- per-layer weight displacement;
- the five metrics;
- the regime map (OCF minus backpropagation, plotted against backbone strength).

Add a live panel where an uploaded image is classified by each fine-tuned model. Build it from saved checkpoints so it runs on a laptop.

---

## 8. Publication path

Gate G3 decides the venue (PROJECT_PLAN §9).

Today's evidence supports a strong course project. For a paper, TMLR or a workshop is realistic now. ICML is realistic only if E1 and E2 both come out clearly in OCF's favour.

The rules in PROJECT_PLAN §10 still hold:
- write and hash the readings before each run;
- select on the stopping half only;
- read the assessment partition once;
- start no new direction — if a result is bad, apply its fixed wording.
