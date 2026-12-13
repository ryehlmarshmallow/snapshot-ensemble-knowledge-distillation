# Snapshot Ensembles & Knowledge Distillation (Train 1, Get M for Free)
**Course:** Introduction to Deep Learning — Final Project
**Benchmark Dataset:** CIFAR-100 (50,000 train / 10,000 test, 100 fine classes across 20 coarse superclasses, 32x32 RGB)

---

## 1. Project Objectives & Final Deliverables

This research project requires us to:
1. Read, present, and reproduce the core algorithms (Snapshot Ensembling and Knowledge Distillation) on CIFAR-100.
2. Analyze model success and failure cases to explain *why* the methods work (and where they break down).
3. Conduct systematic ablation studies.
4. Propose and evaluate well-motivated algorithmic or loss modifications.

**Required Submission Artifacts:**
1. **Source Code:** Clean, modular, reproducible PyTorch codebase with `pyproject.toml`, `uv.lock`, training/evaluation/analysis scripts, and a clear `README.md`.
2. **Technical Report (`report/report.pdf`):** Formal academic PDF compiled via LaTeX (plain academic style, publication-quality figures/tables, proper BibTeX citations, no emojis). Include team member placeholders (`[Member 1 Name - Student ID]`, etc.) on the title page.
3. **Presentation Slides (`slides/presentation.pptx`):** Formal, well-structured academic slide deck summarizing motivation, math, experimental setup, reproduction results, diversity/failure analysis, ablations, modifications, efficiency tradeoffs, and takeaways.

---

## 2. Reference Materials & Workspace Conventions

* **Local Reference Papers:**
  * `references/1704.00109v1.pdf` — Huang et al., *Snapshot Ensembles: Train 1, Get M for Free* (ICLR 2017).
  * `references/1503.02531v1.pdf` — Hinton, Vinyals, & Dean, *Distilling the Knowledge in a Neural Network* (NIPS 2014 Deep Learning Workshop / arXiv:1503.02531).
* **External Inspection Allowed:** You may freely `curl` additional reference papers (e.g., SWA, DKD, Logit Standardization, WideResNet, DenseNet) or `git clone` official codebases (e.g., `https://github.com/gaohuang/SnapshotEnsemble` for exact Torch7 hyperparameter cross-checking) into `external/`.
* **Git Hygiene (`.gitignore`):** Immediately create/update `.gitignore` to ignore `.venv/`, `data/`, `checkpoints/`, `runs/`, `external/`, `__pycache__/`, `*.pyc`, `report/*.aux`, `report/*.log`, `report/*.out`, `report/*.bbl`, `report/*.blg`, `report/*.toc`. Do not commit large binaries, weights, or cloned repos.

---

## 3. Environment & Hardware Constraints

* **Python & Package Management:**
  * Use `uv` exclusively to manage a local `.venv` in the project root, keeping all dependencies declared in `pyproject.toml` and locked in `uv.lock` (`uv init` / `uv add` / `uv sync` / `uv run`). Avoid untracked one-off `uv pip install` calls.
  * **Always use the latest stable versions** of PyTorch, `torchvision`, and all supporting packages (`numpy`, `scipy`, `matplotlib`, `scikit-learn`, `python-pptx`, etc.) whenever possible. Do **not** hardcode outdated version pins (such as `torch==2.9.1`) or force legacy CUDA wheel indices (such as `cu128`).
  * For PyTorch GPU wheels, target the **latest CUDA 13.x** build compatible with the local NVIDIA driver (e.g., via `uv`'s `--torch-backend=auto` without a conflicting `--index-url`, or by configuring the latest CUDA 13 index in `[tool.uv.sources]` in `pyproject.toml`). Verify `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`, and `torch.compile` immediately after installation.
  * **Prefer Python 3.14 (standard GIL build, NOT free-threaded `3.14t`).** Fall back to **Python 3.13** only if PyTorch CUDA wheels or a critical dependency fail to install cleanly on 3.14.
  * Avoid legacy `torch.jit` APIs; ensure `DataLoader` datasets/transforms are picklable (`forkserver` compatibility on Linux Python 3.14).
* **Hardware Target:** Single NVIDIA RTX 4060 Laptop GPU (**8 GB VRAM**) and 16 GB system RAM.
  * Always train at native CIFAR-100 **$32 \times 32$** resolution (never upscale to $224 \times 224$).
  * Use `torch.amp.autocast("cuda", dtype=torch.bfloat16)` and `torch.compile` where beneficial.
  * For memory-heavy models (specifically DenseNet-100, $L=100, k=24$), enable `bfloat16` and gradient checkpointing on dense block concatenations if needed so peak VRAM stays safely below 8 GB.
  * **GPU Serialization Rule:** Never run multiple GPU training jobs simultaneously. Parallelize non-GPU work (coding, figure generation, LaTeX writing, slide creation) via Agent Teams if helpful, while keeping GPU runs strictly queued one at a time.
* **Reproducibility:** Log full configs, random seeds, per-epoch metrics, wall-clock training time, inference latency (ms/image and throughput), parameter counts, and MACs/FLOPs into structured JSON/CSV files under `results/`.

---

## 4. Core Algorithms & Implementation Specifications

### 4.1 Dataset & Standard Preprocessing (CIFAR-100)
* Download automatically via `torchvision.datasets.CIFAR100(root="data", download=True)`.
* **Train augmentation (exact Huang et al. Section 4.1):** 4-pixel zero-padding on each side, random $32 \times 32$ crop, random horizontal flip ($p = 0.5$), channel normalization using CIFAR-100 mean `(0.5071, 0.4867, 0.4408)` and std `(0.2675, 0.2565, 0.2761)`.
* **Test transform:** Channel normalization only.
* Retain mapping between the 100 fine labels and 20 coarse superclass labels (available in the CIFAR-100 metadata) for failure-case analysis.
* When selecting hyperparameters or validation-weighted ensemble weights, use a stratified validation split (e.g., 45k train / 5k val) or clearly document the evaluation protocol to avoid test-set leakage.

### 4.2 CIFAR-Adapted Architectures (NO Stock ImageNet Stems)
Implement clean CIFAR-specific architectures with a **$3 \times 3$, stride 1** stem and **no initial max-pool**:
1. **Teacher 1 — DenseNet-40 ($L=40, k=12$, ~1.0M params):** Fast ablation workhorse. Standard DenseNet (non-bottleneck, matching Huang et al. 2017 Table 1).
2. **Teacher 2 — Wide-ResNet-32-4 (~7.4M params):** 32-layer Wide-ResNet with widen factor 4 (matching Huang et al. 2017 Section 4.2).
3. **Teacher 3 — DenseNet-100 ($L=100, k=24$, ~27.2M params):** Flagship high-capacity teacher matching Huang et al. 2017 Table 1.
4. **Student 1 — CIFAR ResNet-20 (~0.27M params):** Ultra-compact same-family residual student (~100x compression vs. DenseNet-100).
5. **Student 2 — CIFAR MobileNetV2 (~2.2M params, stride-1 stem & adjusted early downsampling):** Cross-architecture lightweight student using depthwise-separable convolutions.

### 4.3 Snapshot Ensembling (Huang et al., ICLR 2017)
* **Optimizer:** SGD with Nesterov momentum `0.9`, weight decay `1e-4` (or `5e-4` for WRN if verified against paper/repo), mini-batch size `64`.
* **Iteration-Level Cyclic Cosine Annealing (Eq. 2):**
  $$\alpha(t) = \frac{\alpha_0}{2}\left(\cos\left(\frac{\pi \bmod(t - 1, \lceil T/M \rceil)}{\lceil T/M \rceil}\right) + 1\right)$$
  Step the learning rate **every mini-batch iteration** $t \in \{1, \dots, T\}$, not per epoch.
* **Checkpointing:** Save full model weights at the end of every cycle $c \in \{1, \dots, M\}$ immediately before restarting the LR to $\alpha_0$.
* **Test-Time Ensembling:** Average softmax outputs of the last $m \le M$ snapshots:
  $$h_{\text{Ensemble}}(x) = \frac{1}{m}\sum_{i=0}^{m-1} h_{M-i}(x)$$
  Evaluate for all $m \in \{1, \dots, M\}$ (both from the end—last $m$—and cumulatively from Cycle 1 for comparison with paper figures).

### 4.4 Knowledge Distillation (Hinton et al., 2015)
* **Temperature-Scaled Softmax (Eq. 1):** $q_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$.
* **Ensemble Soft Targets:** Compute teacher ensemble outputs **on-the-fly** during student training (under `torch.inference_mode()` + `bfloat16`) so the teacher sees the exact same augmented crop/flip as the student on every step.
* **Standard KD Loss:**
  $$\mathcal{L}_{\text{KD}} = (1 - \gamma)\,\mathcal{L}_{\text{CE}}\!\left(y, \sigma(z_s)\right) + \gamma\,T^2\,\mathrm{KL}\!\left(p_{\text{teacher}}^{(T)} \,\|\, \sigma(z_s / T)\right)$$
  Include the $T^2$ factor so soft-target gradient magnitudes remain scale-invariant across temperatures.

---

## 5. Experimental Suite

### Phase 1: Core Snapshot Ensemble Reproduction (Fair Fixed Budget)
Verify implementation against Huang et al. Table 1 error rates on CIFAR-100:

* **DenseNet-40 ($B=300$ epochs, $M=6$ cycles of 50 epochs):**
  1. `Single Model` (Standard step LR: $\alpha_0=0.1$, decay $\times 0.1$ at 50% and 75% epochs).
  2. `NoCycle Snapshot Ensemble` (Standard step LR, saving 6 snapshots every 50 epochs).
  3. `SingleCycle Ensemble` (Re-initialize model from scratch at the start of every 50-epoch cosine cycle).
  4. `Snapshot Ensemble` with $\alpha_0 = 0.1$ and $\alpha_0 = 0.2$.
  5. `True Ensemble` upper bound: 6 independently trained DenseNet-40 models (300 epochs each, 1,800 total epochs) to reproduce Figure 4 (right).
* **Wide-ResNet-32-4 ($B=200$ epochs, $M=5$ cycles of 40 epochs):**
  * `Single Model`, `NoCycle`, `SingleCycle`, `Snapshot Ensemble` ($\alpha_0 = 0.1$ and $\alpha_0 = 0.2$).
* **DenseNet-100 ($B=300$ epochs, $M=6$ cycles of 50 epochs):**
  * `Single Model`, `SingleCycle` (if time permits), and `Snapshot Ensemble` ($\alpha_0 = 0.2$, targeting ~17.4–18.5% error).

### Phase 2: Snapshot Ensemble -> Compact Student Knowledge Distillation
Train both compact students (**ResNet-20** and **CIFAR-MobileNetV2**, $B=200$ epochs, cosine LR) across three supervision regimes for each teacher (DenseNet-40, Wide-ResNet-32-4, DenseNet-100):
1. **Student From Scratch** (hard CE labels only).
2. **Single-Teacher KD** (distilled from the Standard-LR single teacher).
3. **Snapshot-Ensemble KD** (distilled from the $M$-model Snapshot Ensemble teacher).

Also measure a **Low-Data Regularization Check** (inspired by Hinton et al. Section 6): train ResNet-20 on **10% and 25%** of CIFAR-100 training data comparing hard labels vs. Snapshot Ensemble soft targets to demonstrate how dark knowledge prevents overfitting.

### Phase 3: "Why It Works (and Fails)" Deep Diagnostic Analysis
Generate data and publication-ready plots for:
1. **Training Loss Dynamics (Figure 2 reproduction):** Cyclic cosine loss spikes/valleys vs. standard step-decay curve.
2. **Scaling with Ensemble Size $m$ (Figures 3 & 7–9 reproduction):** Individual snapshot error vs. cumulative and last-$m$ ensemble error, highlighting early-cycle drag.
3. **Parameter-Space Barrier Curves (Figure 5 reproduction):** Linearly interpolate weights $\theta(\lambda) = \lambda \theta_M + (1-\lambda)\theta_i$ for $\lambda \in [0, 0.1, \dots, 1.0]$ (recomputing BatchNorm running stats along the path as well as raw interpolation—compare both and note BN sensitivity!) between the final snapshot and earlier snapshots for Cyclic vs. NoCycle runs.
4. **Activation-Space Diversity (Figure 6 reproduction):** $M \times M$ pairwise Pearson correlation matrix of softmax outputs and pairwise prediction disagreement rate for Cyclic vs. NoCycle snapshots.
5. **Calibration & Confidence Analysis:** Compute Top-1 Accuracy, Top-5 Accuracy, Negative Log-Likelihood (NLL), and Expected Calibration Error (ECE, 15 bins) for Single Teacher, Snapshot Ensemble, Scratch Student, Single-KD Student, and Ensemble-KD Student.
6. **Failure-Case & Superclass Error Audit:**
   * Decompose CIFAR-100 errors into **intra-superclass** (fine-grained confusion among the 5 sibling classes) vs. **inter-superclass** errors to verify where ensemble soft targets help most.
   * Identify the **capacity-gap failure mode**: analyze whether distilling from DenseNet-100 (27.2M) into ResNet-20 (0.27M) underperforms distilling from DenseNet-40 or WRN-32-4, and explain why via soft-target entropy / student fit.
7. **Deployment Efficiency Frontier (Include in Report):**
   * Primary **hardware-independent** metrics: Accuracy vs. Parameters and FLOPs/MACs (showing the compression ratio from $M$-model Snapshot Ensemble to compact student).
   * Secondary **hardware-measured** metrics: Batch-1 and Batch-64 GPU inference latency (ms, averaged over 1,000 runs after warmup) and Peak VRAM. Explicitly document the exact benchmarking environment in table/figure footnotes (GPU model, precision, PyTorch version) and emphasize **relative speedups** (e.g., $N\times$ faster than the Snapshot Ensemble) to avoid hardware bias.

### Phase 4: Systematic Ablation Studies (DenseNet-40 Workhorse)
Sweep one variable at a time while holding all others fixed:
1. **Cycle Count:** $M \in \{2, 4, 6, 8, 10\}$ at fixed $B=300, \alpha_0=0.2$ (Table 3 reproduction).
2. **Restart Learning Rate:** $\alpha_0 \in \{0.05, 0.1, 0.2, 0.3\}$ at fixed $B=300, M=6$.
3. **Training Budget:** $B \in \{60, 120, 180, 240, 300\}$ at fixed $M=6$ comparing Snapshot Ensemble vs. SingleCycle Ensemble (Figure 4 middle reproduction).
4. **KD Hyperparameters (WRN-32-4 or DenseNet-40 -> ResNet-20):** Temperature $T \in \{1, 2, 4, 8, 16\}$ (testing Hinton et al. Section 3's finding on intermediate temperatures for tiny students) and loss weight $\gamma \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$.

### Phase 5: Proposed Algorithmic & Loss Modifications
Design, implement, and rigorously benchmark **three modifications** motivated by the diagnostic findings:

1. **Snapshot-Aware Ensemble Target Formulation (Quality & Confidence Weighting):**
   Compare four teacher-target aggregation rules for KD (using the same saved Snapshot Ensemble):
   * (a) Uniform probability average: $\frac{1}{m}\sum_i \sigma(z_i/T)$ (arithmetic mean).
   * (b) Logit average / geometric mean: $\sigma\left(\frac{1}{m}\sum_i z_i/T\right)$.
   * (c) Validation-accuracy weighted average (down-weighting weak early cycles).
   * (d) **Sample-adaptive inverse-entropy weighting:** weight snapshot $i$ on sample $x$ proportional to $\exp(-H(p_i(x))/\tau)$ so confident, well-calibrated snapshots dominate on samples where another snapshot is uncertain.
2. **Per-Snapshot Logit Standardization + Decoupled Knowledge Distillation (DKD):**
   * Snapshots from distinct local minima can exhibit mismatched logit norms/variances, distorting temperature-scaled averaging.
   * Test **Z-score logit standardization** per snapshot per sample prior to temperature scaling and ensembling, and combine/compare with **Decoupled Knowledge Distillation (DKD)** separating Target-Class KD (TCKD) from Non-Target-Class KD (NCKD) to independently control dark knowledge transfer.
3. **Output-Space Ensemble + KD vs. Weight-Space Averaging (SWA):**
   * Benchmark **Stochastic Weight Averaging (SWA)** (averaging weights along a cyclic/constant-LR tail with BN stat recomputation—$1\times$ training cost, $1\times$ inference cost, teacher-sized) against **Snapshot Ensemble** ($1\times$ train, $M\times$ inference) and **Snapshot Ensemble $\rightarrow$ KD Student** (compact $1\times$ inference), plus **SWA-trained KD Student** on the accuracy-vs-efficiency Pareto frontier.

---

## 6. Execution Workflow & Verification Gates

1. **Bootstrap & Sanity Check:** Initialize `uv` project (Python 3.14, fallback 3.13) with the latest stable packages and CUDA 13 PyTorch wheels, configure `.gitignore`, build core modules, and run a 2-epoch smoke test on all 5 architectures + KD + interpolation scripts to verify shapes, VRAM, AMP, and zero bugs before launching full runs.
2. **Verify Paper Reproduction First:** Complete DenseNet-40 and WRN-32-4 Phase 1 runs and check that test errors track Huang et al. Table 1 closely (within ~1% tolerance). Diagnose and fix any discrepancy (e.g., weight decay, stem stride, per-iteration LR stepping) before launching ablations or DenseNet-100.
3. **Run Full Experiment Matrix & Save All Artifacts:** Persist every checkpoint, raw metric JSON/CSV, and figure script so every plot and table in the report is 100% generated from saved experiment outputs (never hard-coded or fabricated numbers).
4. **Compile LaTeX Report (`report/report.pdf`):**
   * Formal, plain academic LaTeX (clean layout, `booktabs` tables, vector PDF/high-DPI figures, BibTeX references, no emojis).
   * Sections: Abstract, Introduction & Problem Motivation, Theoretical Foundations (both papers), Experimental Methodology, Reproduction Results, Diversity & Failure-Case Analysis, Ablation Studies, Proposed Modifications, Efficiency & Deployment Tradeoffs, Conclusion & Future Work.
   * Verify zero LaTeX compilation errors, zero broken references (`??`), and inspect rendered PDF pages visually.
5. **Build Presentation Slides (`slides/presentation.pptx`):**
   * Build a clean, formal academic slide deck covering the report's narrative (one clear concept or main figure per slide, concise bullets, no text overflow, placeholder team roster on Slide 1). Let the content dictate the slide count naturally rather than forcing a fixed number.
   * Inspect rendered slides to verify layout, readability, and zero overlapping text.
6. **Maintain `PROGRESS.md`:** Log completed runs, exact commands, wall-clock times, key metrics, and any deviations or troubleshooting decisions.