# Test evidence — vision ADP

## 2026-11-02 incremental official-test access isolation

- Baseline live `main` inspected: `9b1d7fb96a4a2e71e056a7bd8eaef01130fc897e`.
- New V01 and V02-V11 coordinated adapter implementation:
  `a07034219e7f4eac0f8fb8f39409e66687352663`.
  Both now index held-out test images and labels **only after** the
  controller/estimator's full `fit()` completes. The old paired source
  V03/V04 adapter already followed this order.
- New runtime regression source:
  `41e7410405adf8bcba5028499079e5880db8bd98`,
  `tests/test_runner_vision_test_isolation.py`.
  Guarded data arrays raise on any held-out test-row access until the
  actual fixed-model search has completed, covering both V01 and V02.
  The original holdout-only dedicated CI https://github.com/Anurag9000/simple-adp/actions/runs/41491589807 **succeeded**. After that, source runner parameter accounting and expanded test assertions were added; their new full-suite and focused workflows are separate, pending results.
- Runner function-map spans refreshed:
  `fe8447b478289d19fec42574bbf7a07eec204e18`.
- Last inspected **pre-change** complete repository CPU pytest run:
  https://github.com/Anurag9000/simple-adp/actions/runs/41488650402
  (success). This does not prove the new changes passed.
- Not yet executed here: physical CUDA, full multi-seed V01–V11 scientific
  benchmarks, full published-source parity beyond V03/V04.

---

Baseline GitHub main inspected: a2e6b6325a80ca6da41b1898ebf71c6ec8829a62.

Before publishing this increment, source/contract audit was performed against
live source. Locally, an isolated substitute-head V01 shape/freeze/manifest
smoke passed 2 tests on CPU (torch 2.10.0), but it is **not** evidence that
the actual repository's TabularADP search or runner has passed.

Authoritative repository tests are in tests/test_visual_v01.py.
The .github/workflows/visual-adp-v01.yml workflow requests these tests and
the existing core regression tests on a fresh Python installation.
Do not mark as executed until a matching GitHub Actions run is inspected.
No CIFAR-10/100, Fashion-MNIST, CUDA, pretrained-backbone or multi-seed
scientific result has been executed in this increment.

## Verified GitHub Actions on main
- Commit: 1be6b214d4edcc78fbe9eb1246bf10ffe2d80b57
- Visual V01 CPU smoke + legacy core workflow: https://github.com/Anurag9000/simple-adp/actions/runs/40918821989 — **success**, 27 passed in 3.57s (tests/test_visual_v01.py and tests/test_core.py).
- Original-versus-variance controller contract workflow: https://github.com/Anurag9000/simple-adp/actions/runs/40918821988 — **success**.
- This proves bounded CPU unit/integration coverage; no real-image CIFAR, pretrained backbone, runner, full CUDA or multi-seed experiment has been executed.

## Verified second CPU test pass (image partitioning)
- Commit: 51322fca736591ffa8ea9b35f23745bb10427e17
- Visual ADP V01, new image split tests, and legacy core: https://github.com/Anurag9000/simple-adp/actions/runs/40919599860 — **success**, 30 passed in 5.67s.
- Original-versus-variance contracts: https://github.com/Anurag9000/simple-adp/actions/runs/40919599981 — **success**.
- Evidence level: offline synthetic image tests, native ADP head training, V01 save/load, deterministic partition tests, core regressions. Real torchvision dataset files and pretrained weight downloads were not used.

## Second opt-in coordinated worker CI (verified)
- Commit: 94be53aef5d7a96da88ea2942bb85069a9b2023a
- Run: https://github.com/Anurag9000/simple-adp/actions/runs/40921830940
- **Success, 226 passed in 24.48s** across V01 runner, plugin, model,
  visual estimator, image split, and original core tests.
- Failed prior attempts revealed systemd re-exec in pytest and a scientifically
  invalid variance counterpart for third-party adapters; both were fixed.
- Concrete pretrained-model factory tests remain pending CI on the next commit.

## Concrete frozen torchvision encoder CI (verified)
- Code commit: eca4b61c688d66137a7bf8b52379a491eddf0c89.
- CI run: https://github.com/Anurag9000/simple-adp/actions/runs/40922695070 — **success, 228 passed in 21.02s**.
- Tested local torchvision ResNet18 state-dict reconstruction, classifier removal, frozen parameter and inference equivalence, SHA256 rejection, deterministic construction, malformed input rejection; previous V01 runner and core tests rerun.
- Standalone ADP original-versus-variance contract: https://github.com/Anurag9000/simple-adp/actions/runs/40922695059 — **success**.
- ConvNeXt-Tiny/ViT-B16 source constructors are statically implemented but not yet exercised by this workflow; actual pretrained checkpoint provenance, real CIFAR training, scientific evaluation and CUDA are not verified.

## V02 residual adapter stage evidence (verified)
- Code commit: 77fa4f62b487183db044c5effeccb961c293ca1b.
- CI: https://github.com/Anurag9000/simple-adp/actions/runs/40923983465 — **success, 231 passed in 19.74s**.
- Native variance/source-contract CI: https://github.com/Anurag9000/simple-adp/actions/runs/40923983499 — **success**.
- V02 specific executed tests: differentiable frozen downstream CNN, nonzero
  local MLP gradients, frozen parameter/buffer bitwise digest invariance,
  source RR/all/DEN-RR width and D1/Dcur depth operators, real local structural
  parameter transfer, whole-image native StageTrainer and exact architecture
  snapshot reconstruction without consuming RNG.
- Scope **only** candidate training/mutation. V02 full canonical search,
  acceptance/rollback across 14 methods, exact interruption resume and central
  runner are not implemented or tested. No real-image scientific validation.

## V02 dedicated-search standalone validation
- Commit: c2ef9657ba0eb7734d5f8716d062e095c461af33
- CI: https://github.com/Anurag9000/simple-adp/actions/runs/41393058629
- **239 passed in 27.07s**, including five dedicated V02 controllers,
  complete candidate search/selection and mid-stage exact batch resume.
- Standalone native variance-contract workflow for the same commit succeeded.
- Subsequent coordinated runner V02 adapter is pending a separate test run.

## V02 D1 progressive test addition (pending CI)
- Added a synthetic full-image trace for width-one insertion, widths 1->2->3
  optimization-only ladder, no intermediate best selection and exact
  interruption/restart inside a warmup stage. No numerical claim until
  corresponding workflow passes.

## Progressive D1 CI (verified)
- Commit: 230bdd4f7d0c5b484d19d90fe3ac3add4e118c2c
- Workflow: https://github.com/Anurag9000/simple-adp/actions/runs/41393792798
- **241 passed in 35.75s**, including interrupted progressive D1 width-one
  insertion, intermediate optimization-only stages and exact warmup replay.
- Standalone original-versus-variance contract workflow succeeded.

## Full generic V02 phase-search increment (pending CI)
- Eight generic method configurations x two profiles, phase transition,
  signed profile identity, exact mid-batch interruption, generic V02 worker
  execution and paired variance worker have been added. Do not call runtime
  verified until the corresponding Actions test run is inspected.

## All 14 canonical V02 IDs and generic runner profiles verified (2026-11-02)
- Commit: b51eac1ea9555e2398d05afc8e5384e32e5603ec.
- CI: https://github.com/Anurag9000/simple-adp/actions/runs/41394281464.
- **259 passing tests in 35.61s** on selected synthetic CPU suite.
- Tested generic phase transitions, both source profiles, signed profile-specific
  stage checkpoints, interruption/recovery, V02 full-image worker and native
  variance-shadow counterpart, while retaining V01/tabular regression checks.
- Original ADP native loss/variance contract workflow also succeeded.
- No real pretrained source backbones, CIFAR scientific benchmarks, CUDA or
  complete repository-wide test suite were executed in this increment.

## V03/V04 standalone native FFN tests (pending CI)
- New tests: tests/test_visual_native_ffn.py covers ViT attention/CLS token FFN,
  ConvNeXt-style depthwise/channel FFN, fixed-state hash, actual gradients,
  native RR/all/D1/Dcur, GELU/weights transfer, exact checkpoint restoration,
  fixed model and generic search, and mid-batch fault/restart.
- Do not count new routes or scientific jobs as executed until verified by CI.

## V03/V04 coordinated runner test addition (pending CI)
- Test: test_native_ffn_runner_executes_and_pairs_variance, for V03/V04.
- Checks source job registration, distinct family identity, genuine worker
  completion, fixed growth site, signed model exports, matched split/seed,
  variance shadow and corrected generic source route.
- No real dataset benchmark or CUDA coverage claimed.

## V03/V04 full runner integration verified (2026-11-02)
- Commit: 02dba9579030e946f768a4bd18ec426a7517b0c7.
- Workflow: https://github.com/Anurag9000/simple-adp/actions/runs/41397841490.
- **269 passed in 41.31 seconds** on the selected synthetic CPU suite,
  including V03 and V04 worker execution, matched variance and generic route.

## V05 PoolFormer new tests (pending CI)
- Enlarged V03/V04 native FFN test matrix to V05 for gradient flow,
  mutation, signed replay, fixed model, generic controller and runner job.
- Explicitly asserts parameter-free `Pool(x)-x` and checks that changes to
  the pooling kernel invalidate the frozen-state verification.

## V06a/V06b shift operators, models and paired jobs (pending CI)
- tests/test_visual_native_ffn.py now includes V06a/b in the frozen backbone,
  native growth, snapshot, interrupted resume, fixed control and generic
  method suite. Explicit mathematical shift geometry/zero boundary tests
  compare distinct S2 versus axial mixing, prove no learnable mixer weights
  and verify backprop through both spatial permutations.
- tests/test_runner_vision.py extends native worker/variance route tests to
  both V06a and V06b, preserving the same split and seed provenance.
- Do not claim CI success or a real pretrained backbone here yet.

## V05 PoolFormer native FFN verified (2026-11-02)
- Commit: debf351a6fa5edb280abeb5ea1534697cbead81e.
- CI: https://github.com/Anurag9000/simple-adp/actions/runs/41398371660.
- **275 passed in 21.92s**, selected synthetic CPU suite with V05
  pooling-operator frozen identity, native growth, restarts, worker routes,
  generic method and criterion counterpart.
- No real-image scientific runs or pretrained source weights.

## V06a/V06b zero-padded shift and paired runner CI verified (2026-11-02)
- Code commit: 3bff656fceeaa62e0feef6398124a261366d7273.
- Workflow: https://github.com/Anurag9000/simple-adp/actions/runs/41399092726.
- **288 passed in 40.71s** on selected CPU tests, including both shift
  geometries/no-wrap boundaries, no-trainable-spatial-weights check,
  local MLP growth, signed exact resume, generic/fixed methods and V06a/b
  coordinated worker original-versus-shadow-BGD variance counterpart.
- Standalone original-versus-variance controller contract CI also succeeded.
- No pretrained published architecture, real CIFAR training or CUDA validation.

## V07 Mixer dual site-scoped search and worker tests (pending CI)
- tests/test_visual_mixer.py covers both independent site contracts,
  end-to-end gradients through frozen opposite Mixer MLP, RR/all/DEN RR/D1/
  Dcur growth, fixed dimensional interfaces, copied weights, frozen hash,
  strict state reconstruction, signed mid-batch exact resume and generic/fixed
  controllers. tests/test_runner_vision.py covers both route families,
  22+21 route inventory, matched split/seed, criterion and worker execution.
- CI and real-world pretrained scientific jobs not yet verified.

## V07 two independent site CI (verified)
- Commit c0c6bfae7c3f6bd37c0a70f471f77f440dd6f41b.
- Workflow https://github.com/Anurag9000/simple-adp/actions/runs/41407812970
- **299 selected CPU tests passed in 42.75s**, including both V07
  token/channel scopes and end-to-end paired workers; native original/variance
  contract workflow also passed.

## V07 synchronous-both proposed tests (pending CI)
- Added dual local-MLP gradient/frozen-backbone checks, synchronized RR/all/
  D1/Dcur, cursor-resolved snapshot, exact mid-batch restart, joint capacity
  ceiling and source D1 serial warmup, plus coordinated-both source/variance
  worker. Explicitly separate from V08 adaptive multi-site scheduling.

## V10/V11 native spatial mixer tests (pending CI)
- tests/test_visual_native_ffn.py now includes V10/V11 in growth, frozen
  operator, signed resume and generic/fixed matrix. Dedicated V10 checks
  dense fixed token matrix/affine hash and local width expansion. V11 checks
  complex64 nontrivial Fourier filter, rfft2/irfft2 axes/shapes, gradients,
  frozen-filter strictness and depth expansion.
- tests/test_runner_vision.py extends the native source/variance and generic
  worker smoke matrix for both new architecture IDs.
- CI and real dataset scientific execution pending; do not infer pretrained
  source behavior from these bounded controls.

## V07 both site and V10/V11 verified CI (2026-11-02)
- V07 303 passed: https://github.com/Anurag9000/simple-adp/actions/runs/41409201374
- V10/V11 315 passed: https://github.com/Anurag9000/simple-adp/actions/runs/41409409751
- The earlier V07 neuron-cap fixture was corrected to count the fixed
  local output dimensions per source total_neurons(). Both new runs passed.

## V08 three fixed sites implementation tests (pending CPU CI)
- tests/test_visual_multistage.py covers early/middle/late model placement,
  source growth and warm start, exact frozen backbone and unselected adapter
  hashes, signed stage eviction/restart, generic search and fixed controls.
- tests/test_runner_vision.py extends independent-site method/variance
  matched jobs and end-to-end worker execution for each V08 site.
- No simultaneous-growth or adaptive-site scheduling claim.

## V08 independent early/middle/late stage CI verified (2026-11-02)
- Commit 916c560c94a2d1d474f6e5e7c356fa4786ecb1a5.
- https://github.com/Anurag9000/simple-adp/actions/runs/41410224145:
  **331 passed in 53.35s**. Original/variance controller contract also passed.

## V09 fixed hard-routing bank tests (pending CPU CI)
- New tests/test_visual_adapter_bank.py covers immutable hard gating,
  label-free/batch-order-independent member routing, local-only backprop,
  trainable/immutable bank isolation, source RR/all/DEN/D1/Dcur,
  snapshot and RNG identity, exact signed batch recovery and generic/fixed
  controllers across all three members.
- tests/test_runner_vision.py exercises all three bank adapter routes with
  matching original/variance seeds/split identities, immutable routing-count
  JSON diagnostics, artifact outputs and corrected generic controller.
- Fresh Actions status pending. No pretrained source or real-image benchmark.

## V09 frozen hard-router bank selected CI verified (2026-11-02)
- Code commit `1d5c1ae3472671fe162b47a97ac73df4a6ab2b5e`.
- Workflow https://github.com/Anurag9000/simple-adp/actions/runs/41413752172
- **347 passed in 67.91 seconds** selected CPU suite; nonselected bank
  isolation, frozen router, accurate route count export, source growth,
  exact interruption recovery and loss/variance matched worker were tested.
- Original-vs-variance method contract workflow also succeeded.
- No learned routing or pretrained bank experiment performed.

## V08 predefined multi-site source policy tests (pending CI)
- New tests/test_visual_multistage_schedule.py covers real separate local
  MLPs and active-only gradients, frozen CNN invariance, source RR/all/D1/Dcur
  growth within the selected site, per-site cursor and snapshot exactness,
  explicit early/middle/late trace, mid-middle-site crash/replay, aggregate
  capacity ceiling, generic phase/fixed controls and invalid site order.
- tests/test_runner_vision.py adds the fourth V08 family, signed per-job
  schedule trace, 22 original/21 variance route matching and source workers.
- No pretrained scientific run; CI pending.

## V08 scheduled multisite ablation selected CI — verified (2026-11-02)
- Initial code `53f7d7a33b6a78439363bb9c7419aedacf3d0e99`.
- First workflow https://github.com/Anurag9000/simple-adp/actions/runs/41415150793
  failed test collection due to a Python dictionary-comprehension syntax
  error in snapshot restore; resolved by follow-up fixes.
- Successful follow-up workflow:
  https://github.com/Anurag9000/simple-adp/actions/runs/41415527242.
- **354 selected CPU tests passed in 69.35s**, including all prior V01–V11
  controlled families, V09 fixed bank, V08 scheduled three-site real local
  growth, aggregate capacity, exact middle-site interrupted resume, and
  original/variance matched worker. Variance contract workflow also passed.
- These are synthetic CPU implementation tests, not full pretrained real
  CIFAR-10/100, Fashion-MNIST, full-suite, or GPU scientific validation.

## 817-job full opt-in vision manifest closure (verified CI)
- New test: test_opt_in_full_visual_route_inventory_has_exact_817_paired_jobs.
- Tests all 19 architecture/site-policy families enumerate 22 original
  method/profile jobs and exactly 21 source-matched variance counterparts;
  no fixed-control duplicates, identity collisions, split/fold/seed/profile
  changes or loss/variance pairing gaps. This test creates a plan only,
  and executes **zero** training jobs. CI verified at
  https://github.com/Anurag9000/simple-adp/actions/runs/41416422457.

## 817-job opt-in plan check succeeded (2026-11-02)
- CI https://github.com/Anurag9000/simple-adp/actions/runs/41416422457
- **355 selected CPU tests passed in 50.96s**, including the new no-training
  method/profile/architecture/scope original-versus-variance manifest closure.
- No 817-job execution or real pretrained dataset was performed.


## V01 real-data experiment runner tests (pending selected CI)

Added \`tests/test_vision_experiment.py\` to test the explicit grayscale
repeat/bilinear resize bridge, frozen model/geometry contract, random
backbone opt-in, deterministic split/manifest, test-partition materialization
only after fit, signed experiment result and model checksum checks.
All samples in these tests are **offline synthetic fixtures**, not real
CIFAR-10/CIFAR-100/Fashion-MNIST or published pretrained weights.
A real source-model checkpoint or a functioning experiment CLI alone is not
evidence of accuracy or reproducible real-data science. CI pending.

## Verified V01 official Fashion-MNIST + pretrained ResNet18 smoke (2026-11-02)
- 360 selected CPU offline tests passed:
  https://github.com/Anurag9000/simple-adp/actions/runs/41450351931.
- A separate network-enabled workflow completed on real official images
  and published torchvision pretrained weights:
  https://github.com/Anurag9000/simple-adp/actions/runs/41451103405.
- Data: 40 train / 20 validation / 20 official test; source model
  `ResNet18_Weights.IMAGENET1K_V1`, SHA256
  `eff99529cc4a2ad4edac486be5a9e9724e7f4e0ccc0e3b319dd07b7e48306592`.
- Validation accuracy 0.15; test accuracy 0.15; test macro-F1 0.095;
  test log-loss 4.2930310860. Small-scale **integration smoke only**;
  no statistical generalization or comparative scientific claim.
- Artifacts uploaded and verified: Fashion-MNIST V01 manifest,
  result JSON, published source provenance and inference model.

## V01 exact experiment resume verified (2026-11-02)

- New offline fixture test interrupted the native V01 head after a batch,
  preserved signed manifest/checkpoint and resumed identically.
- GitHub Actions https://github.com/Anurag9000/simple-adp/actions/runs/41452649913:
  **361 selected CPU tests passed in 47.32 seconds**.
- New reporting fields (candidate search history, confusion matrix,
  parameter counts) are committed in `8e2d618b67d2db27fb0de298202c8ce31aa6d714`;
  the extended integrity tests are pending fresh CI.

## V01 per-job full-search history and result integrity verified (2026-11-02)
- https://github.com/Anurag9000/simple-adp/actions/runs/41453060345:
  **361 selected CPU tests passed in 64.78s**, including source ADP candidate
  history JSON, class-ordered confusion matrices, selected/frozen model
  parameter counts and candidate-history SHA256 tamper rejection.
- Original loss-vs-variance controller contract workflow also succeeded.
- Tests use offline synthetic fixtures; earlier official Fashion-MNIST smoke
  remains valid but was executed before per-candidate search_history.json was
  added. The richer artifacts require a new real-data run.

## Matched loss/variance/fixed V01 suite — verified (2026-11-02)
- Source code: `abbefac35c6644717a0202143705916d4e082d7a`.
  One-seed published pretrained ResNet18 + official Fashion-MNIST:
  https://github.com/Anurag9000/simple-adp/actions/runs/41462840053.
  3 completed jobs, identical source weights and split indices,
  300/100/100 official image subsets, signed source/model/result JSON.
- Three-seed extended source/model comparison:
  https://github.com/Anurag9000/simple-adp/actions/runs/41463589627.
  **9 completed jobs** on seeds 11/23/37, all matched source and split
  within each seed. Official-test accuracy fixed=[.28,.38,.35],
  loss=[.54,.57,.57], variance=[.30,.38,.34]. Not a statistical benchmark.
- Offline signed comparison contract originally failed one test fixture
  asserting validation count 8 for 32 samples and 20% stratification;
  actual correct source validation size is 6. Corrected test in
  `5a1d09e31958026277b6c5428e61f3d229869b8b`.
- Dedicated CI:
  https://github.com/Anurag9000/simple-adp/actions/runs/41463404061
  **15 passed**. Full selected image/core CI:
  https://github.com/Anurag9000/simple-adp/actions/runs/41463404204
  **365 passed in 73.32 seconds**.
- Official CIFAR-10 source download in run 41451620431 was cancelled
  after ~30 min at ~60%; no CIFAR metrics. Independent workflows keep
  successful Fashion evidence and CIFAR download failures separate.

## V04 exact torchvision ConvNeXt FFN source transfer — verified (2026-11-02)

- Source+tests: `af64f94f90571400f63a331e038a9a0d72b052b6`.
- CI: https://github.com/Anurag9000/simple-adp/actions/runs/41465492673
  **4/4 passed in 9.97s** against a complete, randomly initialized
  torchvision ConvNeXt-Tiny source state_dict.
- Tests establish exact original-source CNN feature tensor equality
  before mutation, byte-identical original FFN tensor transfer,
  GELU nonlinearities, strict frozen tensor and source-file hashes,
  local/head-only gradients, real internal source width/depth expansion,
  exact frozen-source snapshots and one native full-image trained stage.
- This does **not** prove published pretrained model state was used in the
  test. A distinct published-weight real-image experiment was committed
  as `7d380260066318dabc83ccd7695dcba754f2d43f`,
  https://github.com/Anurag9000/simple-adp/actions/runs/41466060451;
  **verified completed successfully** with published pretrained weights.

## Published pretrained ConvNeXt-Tiny real internal FFN growth verified

- Real official-weight/official-image workflow:
  https://github.com/Anurag9000/simple-adp/actions/runs/41466060451,
  commit `7d380260066318dabc83ccd7695dcba754f2d43f`.
- **Success**: full strict original torchvision `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`
  state, real `features[1][0]` internal channel FFN transfer and true
  width growth from **384 to 385**, trained with full-image backprop.
  All other pretrained source parameters frozen and SHA256 verified.
- Official Fashion-MNIST fit/validation/test: 40/20/20.
  Validation accuracy 0.40, official-test accuracy 0.45, test macro-F1
  0.422222, with one seed and one epoch per stage.
- Artifact ID 13151101792, selected source model ~103MB with
  provenance, exact source/selected-model checksums, stage history,
  evaluation metrics and official split manifest.
- This is a real pretrained internal FFN **micro-smoke only**. No large
  pretrained V04 experiment grid, V03/V05–V11 source proof, or CUDA
  execution has been claimed.

## Source-faithful coordinated V04 worker / 43-job identity test — verified
- First run 41469833279 rejected invalid synthetic global max_width=385
  because the default runner architecture grid includes wider widths.
  Fixture corrected to max_width=512, without changing the source model
  or its required 384 initial FFN width.
- Corrected test CI https://github.com/Anurag9000/simple-adp/actions/runs/41470335656:
  **3/3 passed in 21.36s**. Assertions include original 817-job plan
  unchanged; gated 43 source additions, exact 22/21 source/variance pairing,
  distinct SHA-bound identities, rejection of source checksum/path mutation,
  and an actual full original-torchvision source worker producing inference
  artifact + frozen-source hash. Source weights in fixture were *random*;
  this test is not a pretrained benchmark.
- Complete selected CPU suite is separately queued/running at
  https://github.com/Anurag9000/simple-adp/actions/runs/41470335650:
  **373 passing selected CPU tests in 112.18s**.

## Verified source V03 ViT-B16 architecture and central runner (2026-11-02)

- Exact full architecture source test CI:
  https://github.com/Anurag9000/simple-adp/actions/runs/41472976307,
  **4 passed in 23.28s**. Original first source FFN tensor values and
  whole source encoder features are equal before mutation. Width, frozen
  source SHA256, strict restore and native training tested with a complete
  random initialization from torchvision, not published pretrained weights.
- Strict coordinated source V03 test CI:
  https://github.com/Anurag9000/simple-adp/actions/runs/41473641002,
  **3 passed in 51.52s**. Default 817-job plan unchanged; explicit V03
  gate adds 43 source-bound jobs (22/21 original/variance), matches
  split/seed/model, refuses SHA or file drift, and executes one full-source
  ViT CPU worker saving a model artifact.
- Published pretrained experiment https://github.com/Anurag9000/simple-adp/actions/runs/41474035681
  is a separate real-data workflow **pending**. The full selected CPU
  regression after source V03 runner integration is also separately pending.

## Published pretrained V03 original ViT FFN real official image execution

- https://github.com/Anurag9000/simple-adp/actions/runs/41474035681
  passed on actual torchvision published weights
  `ViT_B_16_Weights.IMAGENET1K_V1` and official Fashion-MNIST.
- 20/10/10 images, original 3072→3073 genuine first transformer
  local FFN, output test accuracy 0.40; artifact ID 13157600366.
- Random-source ViT source equivalence tests 4/4 passed
  (https://github.com/Anurag9000/simple-adp/actions/runs/41472976307).
  Central source ViT worker test 3/3 passed
  (https://github.com/Anurag9000/simple-adp/actions/runs/41473641002).
  Selected CPU regression 380 passed in 180.05s
  (https://github.com/Anurag9000/simple-adp/actions/runs/41473641019).
- Mid-batch exact-full-ViT restart case appended in
  `43269193141177c9b4661eccf6f5a7d6585912bd`; new dedicated
  verification run 41474722199 is pending.

## V03 original full ViT exact interrupted batch recovered — verified

- Dedicated full-source V03 workflow
  https://github.com/Anurag9000/simple-adp/actions/runs/41474722199:
  **5/5 passed in 94.01s**. New test interrupts original ViT
  after batch 1, checkpoint-reloads full model and optimizer/RNG/batch
  state, checks byte-identical selected history, score, frozen SHA,
  selected width and prediction probabilities against uninterrupted
  training; mismatched search seed is rejected.
- New all-test suite `.github/workflows/full-repository-cpu-regression.yml`
  triggers `python -m pytest -q tests` on CPU (all declared extras);
  https://github.com/Anurag9000/simple-adp/actions/runs/41475398340
  is pending and must not be described as passed until verified.

## V03 full source + selected visual regression follow-up

- https://github.com/Anurag9000/simple-adp/actions/runs/41474722290:
  **381 selected CPU tests passed in 233.07s** after adding
  exact source-ViT interrupted batch/relaunch validation.
- Initial whole repository `python -m pytest -q tests`:
  https://github.com/Anurag9000/simple-adp/actions/runs/41475398340,
  pending verification, rather than a confirmed green suite.

## Visual parameter accounting follow-up (2026-11-02)

- The code at `src/simple_adp/visual_accounting.py` partitions unique
  composite parameters into frozen, total trainable, eligible MLP, actively
  trainable eligible MLP and other trainable counts. V08's three potential
  sites include two inactive frozen sites without misreporting them as
  currently trainable. Per-site linear MACs are **one MLP invocation only**.
- Coordinated V01, V02-V11, source V03 and source V04 worker results now
  return this read-only signed job payload extension. Original model
  snapshots, source tensors and canonical method registry are not changed.
- Added `tests/test_visual_accounting.py` for exact arithmetic, actual
  width growth, inactive eligible sites and alias/foreign/non-MLP rejection.
  Expanded `tests/test_runner_vision_test_isolation.py` to assert actual
  coordinated output count partitions.
- AST source-function map check on the updated runner sources:
  https://github.com/Anurag9000/simple-adp/actions/runs/41492296951
  **success**. The dedicated parameter/holdout job and complete current-main
  pytest still require a successful run before runtime-tested designation.

## Official controlled-family Fashion-MNIST matrix workflow

- First scheduled live run
  https://github.com/Anurag9000/simple-adp/actions/runs/41493011813
  **failed before any worker started**. The actual CI log identified
  `ValueError: width grid exceeds max_width`: the matrix requested
  `RunnerSettings.max_width=4` although the canonical runner validates
  its global default width grids (up to 512), independently of the subset of
  jobs being executed. The dataset was successfully downloaded.
- Commits `f1e1587d945e135b2cc2403bac473a82fd75f6bf` and
  `a06c084416eea806606c47078365f1504991ee3b` restore canonical
  source-runner width and depth caps (512/5); actual controlled smoke
  remains bounded by tiny initial widths, `max_neurons=128`, one
  growth proposal, one training epoch per stage, one seed and 40/20/20
  official Fashion-MNIST samples.
- Corrected live run:
  https://github.com/Anurag9000/simple-adp/actions/runs/41493354984.
  **Pending result; no completed workers or metrics are claimed.**
  The script saves independently labeled partial success/failure rows
  and exits nonzero if any of the 38 selected native worker routes fails.
- Real source-faithful pretrained V03/V04 runs are separate from this
  controlled-family one-epoch matrix. This smoke never certifies scientific
  accuracy improvements or equal total search budgets.

## Real-image matrix exposed worker serialization contract (2026-11-02)

- Source settings corrected to canonical width/depth limits in
  `a06c084416eea806606c47078365f1504991ee3b`. The CI job
  https://github.com/Anurag9000/simple-adp/actions/runs/41493354984
  then executed **all 38 native workers to successful worker completion**
  (from recorded per-row post-worker checks), but the matrix run
  correctly **failed**: every parent `runner.worker.run_spec` record
  omitted the new `parameter_accounting` payload even though each
  model adapter had computed it. This is a real output-contract gap;
  the matrix artifacts preserve all 38 failure labels and worker records.
- Fixed `runner/worker.py` to conditionally propagate the adapter's
  exact accounting into the normal persisted `result.json`, without
  changing tabular outputs, in
  `d27a404cd67a9a57866cdf58379e15e02ae9ffc7`.
  Added V01/V02 signed worker tests in
  `tests/test_runner_vision.py` (`8ab1d745a88b67d929d6eaad66739375d4c67de0`).
- The mandatory AST map was refreshed in
  `cd59ab5226154613904415604831d88eabaf2ee3`;
  the dedicated source map check
  https://github.com/Anurag9000/simple-adp/actions/runs/41493727646
  **passed**.
- Fresh 38-route real-image run with serialization fix:
  https://github.com/Anurag9000/simple-adp/actions/runs/41493795442.
  **Pending outcome as of this documentation update.**

## Final bounded Fashion-MNIST matrix execution evidence

- **38/38 worker jobs passed**, zero failures, at
  https://github.com/Anurag9000/simple-adp/actions/runs/41493795442.
  The live job log prints each completed worker, 19 distinct controlled
  architecture/site identities × two registered methods (`MLP-Fixed` and
  `ADP-W-RR`). RR jobs asserted that at least two actual search
  stages ran; each completed normal signed worker result contains a
  valid `parameter_accounting` partition, real validation/test metrics
  and an actual selected architecture.
- Evidence artifact (retained by workflow):
  https://github.com/Anurag9000/simple-adp/actions/runs/41493795442/artifacts/13166111100.
  It includes the official image matrix result JSON and normal worker
  files, with per-worker method, split hash, selected architecture,
  candidate-stage count, metrics and parameter partitions.
- This is **one seed, tiny subsets of original Fashion-MNIST train/test,
  one epoch per architecture stage and one RR proposal per ADP job**.
  It is runtime validation of every controlled architecture; no claim of
  competitive image recognition performance, matched total training
  budget, full-depth source-faithful backbone coverage, CUDA operation
  or multi-seed generalization.
- Two preceding failed CI invocations are preserved in the prior
  evidence sections with their exact causes and fixes. They are not
  counted as completed scientific experiments.


## 2026-11-03 continuation: measured inference, optimizer budget, calibration

**Last verified baseline prior to this continuation:**
whole-repository CPU suite
https://github.com/Anurag9000/simple-adp/actions/runs/41493761060
was successful. The original real-image 38-route matrix also passed:
https://github.com/Anurag9000/simple-adp/actions/runs/41493795442.

**Observed inference MACs** were then integrated into V01–V11,
source V03/V04 and the signed central worker. The separate
`visual_compute.py` uses forward hooks to count real
`nn.Linear`/`nn.Conv2d` invocations (including repeated
per-token/per-position operations), safely restores module modes and
RNG, and returns `whole_model_flops=null`.
`tests/test_visual_compute.py` covers exact Conv2d/Linear arithmetic,
width-growth differences across spatial positions, repeated calls,
invalid shapes, frozen state invariance and a conditional CUDA check.
The focused CPU suite
https://github.com/Anurag9000/simple-adp/actions/runs/41575556560
**passed**. The 38-route official Fashion-MNIST matrix
https://github.com/Anurag9000/simple-adp/actions/runs/41575563341
**passed** with new compute fields.

**Native candidate budget** now accumulates actual StageTrainer optimizer
steps, epochs and D1 depth warmup/catch-up stages in signed
`VisualResidualSearch.search_state_.training_budget`, while per-candidate
history records observed optimizer steps and parameter counts.
`tests/test_visual_search_v02.py` now checks both batch-exact restart
budget equality and progressive D1 warmup cost. The V01 native
tabular-head controller is not rewritten, so its analogous budget
is not invented. Old checkpoints lacking prior budget provenance are
marked partial (`complete=false`).

**Calibration** adds post-selection, source-label-mapped top-label
10-bin ECE and multiclass Brier metrics to vision validation/test
results. `tests/test_visual_metrics.py` checks boundary confidences,
known numeric examples, noncontiguous class labels, invalid probability
schemas and the difference between ECE and Brier. Native
`ClassificationTask` training, validation selection and metric
definitions are unchanged.

**Verification boundary:** the latter budget and calibration
changes are committed on `main` but their latest whole-repository
and official-image follow-up CI runs were still queued/running
at documentation time. They are not marked runtime-tested here.
No physical CUDA runtime, multi-seed improvement experiment or full
model FLOP accounting has been verified in this continuation.


### Native budget runtime evidence refinement

The native `training_budget` implementation was present in
commit `1be0929932c6e957aa6b52b85970c313874fd875`.
The full 38/38 controlled official-image fixed/RR worker matrix
https://github.com/Anurag9000/simple-adp/actions/runs/41575726025
**passed** with the native worker budget fields.
The focused V01/V02 isolation and budget result check
https://github.com/Anurag9000/simple-adp/actions/runs/41575803153
also **passed**. These demonstrate bounded CPU operation and
serialization; the newer D1 interrupted-resume assertions
(`tests/test_visual_search_v02.py`) require their separate
full-suite verification.

The calibration extension subsequently added valid metric directions
(minimize ECE and Brier), checked both at the adapter and official
matrix level. Its newest CI remains pending and has not been marked
verified or credited with a new benchmark score.


## 2026-11-03 follow-up: regression repair and attention accounting

An earlier complete-repository run
https://github.com/Anurag9000/simple-adp/actions/runs/41576843808
ended with **19249 passing, 2 failing, 1 CUDA-skipped**.
The first failure was the stale source function-map AST snapshot,
which subsequently passed
https://github.com/Anurag9000/simple-adp/actions/runs/41576882956.
The remaining failure was an **incorrect new test assertion** in
`test_v02_supported_methods_execute_real_composite_selection[ADP-D-D1]`
that assumed every method trains exactly two stages. Genuine D1
performs one additional width-1 depth-warmup stage for that case;
the signed counter correctly reported 3 stages and 12 optimizer
steps. The test now includes the source-faithful warmup cost;
controller behavior was not altered.

The compute tracer adds separately analytical dense
`nn.MultiheadAttention` MAC estimates, with unit tests for
self-attention, cross-attention with different key/value dimensions,
sequence-first and repeated attention use, no output-projection
double counting, RNG/mode preservation, and hook removal
on failed inference. The instrumented official 38-route
Fashion-MNIST run including V03 attention passed:
https://github.com/Anurag9000/simple-adp/actions/runs/41582544787.
The focused CPU compute/isolation contract also passed:
https://github.com/Anurag9000/simple-adp/actions/runs/41582508146.
These tests do not measure actual attention kernel FLOPs, FFT,
GPU energy or backward compute. CUDA test remains hardware-conditional.

`visual_budget_audit.audit_visual_worker_pairs` now audits the
38-route matrix's fixed-versus-RR work balance without claiming
that a one-seed, one-epoch-per-candidate micro-smoke is scientific.
Missing or partial native budgets and inconsistent split/architecture
identity fail closed as unknown. A separate pure test suite
`tests/test_visual_budget_audit.py` covers all those conditions.
The subsequent budget-audit CI is not claimed passed unless
the matching workflow run actually completes.


### Extension to official RGB CIFAR-10 and class-complete CIFAR-100

The coordinated image smoke driver now accepts
`--dataset fashion_mnist|cifar10|cifar100`,
explicitly downloads the matching **official torchvision** image
dataset outside the default dataset provider, then executes the
same 38 signed `SuitePlan` worker jobs. The Fashion-MNIST
default artifact format and filename remain backward compatible.
`tests/test_visual_official_matrix_cli.py` rejects nonexistent
datasets and any Fashion/CIFAR-10 partition under ten items,
or any CIFAR-100 partition under 100, *before download*.
New `.github/workflows/visual-official-cifar-matrix.yml` tests
genuine CIFAR-10 RGB source with 40/20/20 subsets, not
synthetic grayscale stand-ins.

CIFAR-10 successful run evidence is **pending** from the
new workflow. CIFAR-100 has CLI + provider support but no
completed official-source worker CI verified in this change.
Neither is a full model-quality result.


## 2026-11-03 logical memory guard implementation checkpoint

Latest **pre-memory-change** official RGB execution:
- CIFAR-10 https://github.com/Anurag9000/simple-adp/actions/runs/41583545865
  **38/38** controlled native signed worker routes passed.
- CIFAR-100 https://github.com/Anurag9000/simple-adp/actions/runs/41583684320
  **38/38** controlled native signed worker routes passed,
  all 100 classes represented in each bounded partition.
- Full test suite https://github.com/Anurag9000/simple-adp/actions/runs/41583583237
  **19,272 passed, 1 CUDA-only skipped** (confirmed runner logs).

The subsequent `src/simple_adp/visual_memory.py` and
`VisualResidualSearch` memory admission implementation adds:
dtype-aware trainable/frozen/registered-buffer logical bytes,
per-device and per-dtype audits, signed optional initial/candidate
payload limit, fail-closed over-cap proposal handling, D1 warmup
memory trace, and native coordinated worker propagation of cap
and memory artifacts. New tests cover shared Parameter-object
aliasing, complex dtypes and buffers, exact signed replay, cap
mismatch, rejected growth, failure record, and V01 unsupported
guard behavior. The focused and whole-suite workflows covering
the **new code** must complete separately before reporting their
pass counts. No physical CUDA memory peak or OOM guarantee was
established.


### First visual memory focused pass

The initial native model-memory admission integration (before the
subsequent per-stage memory trace extension) passed **69 CPU tests
with 1 hardware-conditional CUDA test skipped**:
https://github.com/Anurag9000/simple-adp/actions/runs/41589705134.
This covered the dtype-aware logical payload API, signed byte-cap
initialization/proposal rejection, legacy V01 fail-closed behavior
and the coordinated worker wiring. The newer native memory timeline,
D1 trace and three official-dataset matrix extensions have separate
queued CI jobs and must not be credited with this earlier pass.


### Candidate preallocation prevention — newest revision

`src/simple_adp/visual_memory.py` now forecasts standard local
FFN memory after width and depth mutations, including
BatchNorm1d registered buffers, before allocating the proposed
candidate. `src/simple_adp/visual_search.py` applies this
forecast to generic/dedicated ADP, fixed grids, V07 synchronous
sites, V08 schedules and D1 catch-up stages. Failure is signed
as `before_candidate_construction=true`; uncertain layouts
continue through the existing postconstruction cap.

New tests compare exact logical byte forecasts against actual
`rebuild_mlp` and native growth across all 19 controlled
adapter variants. Tests also patch growth/fixed constructors
to throw if an over-limit candidate is allocated, verifying
that preflight instead declines the proposal. **Latest
preflight CI is pending** as of this evidence update and is
not included in the prior successful 90-test focused run.
The physical CUDA device and real source V03/V04 preflight
memory peaks remain untested.


### Source-faithful preallocation prediction and multi-seed official work

The first complete preconstruction controlled-image test pass
**127 passed, 1 CUDA skipped**:
https://github.com/Anurag9000/simple-adp/actions/runs/41592128312.
After adding nominal Adam/AdamW working tensor payload,
the focused source-independent path passed
**129 tests, 1 skipped**:
https://github.com/Anurag9000/simple-adp/actions/runs/41592535617.
Genuine torchvision pretrained-compatible source FFN forecast
equivalence tests were added *inside* existing source growth tests,
so they reuse the same real full-backbone fixture. Their independent
source CI runs completed:
- V03 ViT-B/16 source: **5 passed**,
  https://github.com/Anurag9000/simple-adp/actions/runs/41592646848.
- V04 ConvNeXt-Tiny source: **5 passed**,
  https://github.com/Anurag9000/simple-adp/actions/runs/41592638223.

The `visual_budget_audit.audit_visual_multiseed_worker_pairs`
helper now refuses incomplete, duplicate, noninteger or cross-seed
fixed/RR evidence. The official-image script can execute
`--model-seeds 2` as 76 real signed worker jobs rather than
reusing a single seed. Pure tests verify grouped counts and
source identity failure modes, while
`.github/workflows/visual-official-multiseed.yml`
executes the two-seed official Fashion data. **The newest 76-job
workflow is pending** at this evidence checkpoint; do not
credit it with a successful execution until CI confirms it.


### Optimizer-step-balanced controlled jobs (pending real-image verification)

`scripts/visual_official_fashion_matrix.py --step-balanced`
now reuses native `RunnerSettings.max_epochs_vanilla` and
`max_epochs_adp` to request fixed two-epoch versus
initial+grown one-epoch stages, with real mini-batches.
`tests/test_runner_vision_step_balanced.py` runs
genuine native fixed and RR toy-image signed workers,
checks matching dataset/seed/split/source identity,
confirms actual two training epochs and optimizer steps,
and ensures the budget auditor still refuses full-FLOP
or scientific-gain claims. The CLI rejects zero/negative
batch sizes before any dataset download.

A dedicated official-image CPU matrix is
https://github.com/Anurag9000/simple-adp/actions/runs/41593647892.
At this evidence checkpoint that CI had not completed,
so this feature is not yet labeled real-image verified.


### Official fixed-vs-RR step-balanced Fashion run: **verified**

`--step-balanced --batch-size 16` was executed on official
Fashion-MNIST 40/20/20 subsets using the unmodified native
source controllers and all 19 controlled architecture/sites:
https://github.com/Anurag9000/simple-adp/actions/runs/41593647892.
Its retained result artifact is
`fashion-mnist-stepbalanced-visual-workers`, artifact ID
`13211018409`. I read
`official_fashion_vision_matrix_stepbalanced.json` from
that exact artifact; its persisted audit reported:

- **38 completed workers, zero failed.**
- **18/18 native V02–V11 fixed/RR pairs with exactly equal
  optimizer-step counts: 6 fixed and 6 growth.**
- Zero native step-count mismatches.
- **One unknown pair**, the original V01 legacy tabular-head
  controller without native step accounting. V01 cannot be
  credited with equal work or retroactively assigned zero work.
- Dataset ID, split hash, derived seed and architecture/site
  identity matched within each reported pair.
- `full_training_flops_matched=null` and
  `scientific_performance_conclusion=null`.

The selected architecture varied independently by adapter.
Some ADP candidates were rejected on validation and returned
to the original widths; others were selected after growing.
Partial observed/analytical inference MACs often differed
even in the **equal-step-count** pairs, conclusively showing
that equal optimizer steps do **not** entail equal per-step
model arithmetic. One small-seed, tiny-split integration
run does not establish classifier superiority or any
statistically reliable accuracy gain. Full source models
V05–V11 and real CUDA peaks remain unverified.


### Observed process resource-window implementation checkpoint

The new `visual_resources` helper captures current
Linux process RSS, lifetime process VmHWM and optional
on-device PyTorch CUDA allocator readings *without*
resetting peak stats, perturbing model RNG, or accessing
test data. The fit interval is explicitly bounded by
the V01, native inner-FFN, or genuine source-`fit`
calls, not inferred from per-stage logical model
bytes. The resulting signed `fit_process_resources`
is persisted in `runner.worker` records and each
official-image matrix row. Tests in
`tests/test_visual_resources.py` check actual CPU
RSS/RNG invariance, missing /proc, negative deltas,
nondecreasing lifetime high-water, invalid process or
device mixing, mocked CUDA counters and optional
physical CUDA execution. Held-out-isolation and
worker tests assert both the new report and unchanged
test materialization order.

**The new resource instrumentation CI is pending
at this checkpoint.** The prior full suite
https://github.com/Anurag9000/simple-adp/actions/runs/41593730866
passed **19,346 tests and skipped 1 hardware-only CUDA test**,
but does not include the added process-resource code.
No actual CUDA machine was available in that full CPU
regression.


### Isolated signed visual workers for per-job process HWM

An opt-in fresh-process official matrix has been added.
`tests/test_runner_vision_isolated_process.py`
builds a real native signed toy dataset job, launches
`runner.worker` in its own Python subprocess,
verifies the process PID differs from the caller,
checks the signed `run_signature` and native RSS
observation, and confirms the worker result and
individual log file exist. Separate tests force
child process failure and mismatched result signature
to ensure the matrix refuses both.

The official 38-worker Fashion-MNIST experiment
uses the same original native `run_spec` path
with `--step-balanced --isolated-workers`:
`.github/workflows/visual-official-isolated-memory.yml`.
The new CI outcomes are pending at this checkpoint;
do not claim the 38 fresh-process smoke is passed
until the corresponding workflow actually finishes.
Physical CUDA memory measurement is still unverified.


### Measured real-image RSS evidence and isolated worker focused pass

The resource telemetry's initial focused run
https://github.com/Anurag9000/simple-adp/actions/runs/41604543571
ended **153 passed, 2 skipped, 1 failing** because a unit
test used case-sensitive wording to compare an accurate
limitations string; no native training assertion failed.
The assertion was corrected on main. The next focused
run https://github.com/Anurag9000/simple-adp/actions/runs/41605042362
passed **154 tests, 2 CUDA-only skips**.

The unchanged in-process source matrix on official Fashion
now verifies actual `fit_process_resources` in 38/38 jobs:
https://github.com/Anurag9000/simple-adp/actions/runs/41605309264.
Its artifact `fashion-mnist-stepbalanced-visual-workers`
(ID `13216666056`) contains the signed
`official_fashion_vision_matrix_stepbalanced.json`
plus 38 worker records. Verified sample fields include
`rss_current_before_bytes`, `rss_current_after_bytes`,
`rss_current_delta_bytes`, `lifetime_peak_rss_before_bytes`,
`lifetime_peak_rss_after_bytes`, `device=cpu`,
`cuda_pytorch_allocator=null`, and
`exact_fit_window_peak_rss_bytes=null`. All 38 workers
completed, the real fixed/RR budget audit remained
consistent, and no full-resource peak was fabricated.

After introducing fresh-process signed worker isolation
and tampered-identity failure tests, the focused contract
passed **156 tests, 2 CUDA-only skips**:
https://github.com/Anurag9000/simple-adp/actions/runs/41605534455.
The 38-worker *official* process-isolated matrix
https://github.com/Anurag9000/simple-adp/actions/runs/41605486116
was still running when this note was entered, and must
be confirmed separately before citing as completed.


### Isolated-process official source execution — verified results

The first official bounded Fashion-MNIST
`--step-balanced --isolated-workers` workflow completed
**38 of 38 signed workers successfully**, with no failures:
https://github.com/Anurag9000/simple-adp/actions/runs/41605486116.
The actual source artifact
`official-visual-isolated-memory-budget-matrix`
(ID `13215889941`) was downloaded and its JSON examined.
Its `official_fashion_vision_matrix_stepbalanced_isolated.json`
recorded `worker_process_scope=one-process-per-signed-run`
and **38 distinct fit-resource process IDs for 38 jobs**.
The grouped native budget audit recorded **18 same-step
pairs, zero unequal-step pairs, and one unknown V01
legacy pair**. This is true job isolation, not just a
mock/subprocess unit test.

On that GitHub-hosted Linux CPU runner, observed
`lifetime_peak_rss_after_bytes` values ranged
approximately **1,111,314,432–1,112,145,920 bytes**,
and before/after fit RSS deltas ranged
approximately **44,703,744–56,217,600 bytes**.
These are **whole-child-process RSS observations**,
not model-specific or exact fit peaks, and this
tiny-source test is *not* a resource performance
benchmark. CUDA allocator fields remained null, as
expected for CPU-only jobs.

The initial workflow used a top-level log archive
glob while signed run IDs actually contain nested
path segments. Thus its uploaded artifact captured
the summary and 38 signed result records but **not
the nested child logs**. A subsequent workflow-only
commit replaced the log glob with `**/*.log` and
triggered a separate official rerun; log archival is
not marked verified until the rerun completes.


### Paired isolated-process RSS audit added

`src/simple_adp/visual_resource_audit.py`
provides a **strictly descriptive** paired comparison
of actual independently executed worker resource
reports, gated by the original fixed/RR identity
and run-seed auditor. Dedicated pure
`tests/test_visual_resource_audit.py` covers
valid two-seed comparisons, V01 missing native
optimizer records, shared-process rejection,
duplicate or incomplete workers, cross-dataset/
seed/split/site leakage, missing RSS, claimed exact
interval peak and CUDA metrics miscast as CPU RSS.
The official isolated Fashion-MNIST workflow now
persists `paired_isolated_process_rss_audit` when
all 38 workers complete.

This new paired-audit code has not yet received
completed focused CI at this note. The earlier
separately verified isolated matrix
41606221098 retained 38 signed results, 38 nested
child logs and the old conservative budget audit.
The *new* paired RSS summary requires its own
CI verification.


### Verified signed paired CPU resource audit

The first source run containing the new
`paired_isolated_process_rss_audit` completed
**38 of 38 original official Fashion-MNIST workers**:
https://github.com/Anurag9000/simple-adp/actions/runs/41607106789.
Its retained artifact
`official-visual-isolated-memory-budget-matrix`
(ID `13216704019`) was downloaded, and the
`official_fashion_vision_matrix_stepbalanced_isolated.json`
parsed and independently checked.

The saved archive contains **77 files**:
one matrix JSON, **38 signed worker result JSONs** and
**38 nested individual subprocess log files**.
All worker jobs succeeded, all **38 actual process IDs
were distinct**, and the descriptive resource audit
contained **19 fixed/RR pairs**. The native budget
audit retained **18 same-optimizer-step pairs**,
zero unequal native pairs and **one unknown V01
head-controller pair**. The resource audit's
`scientific_performance_conclusion` and
`full_training_flops_matched` remain null.

As an example of *descriptive rather than causal*
memory differences, the V02 pair in that artifact
observed a fixed process lifetime HWM of
**1,112,113,152 bytes** and a growth HWM of
**1,112,059,904 bytes**, so
`growth_minus_fixed_lifetime_highwater_bytes`
was **−53,248 bytes**. The difference between
the two fit-endpoint RSS changes was
**+159,744 bytes**. Neither metric measures
the exact training-interval peak, activation
allocation, backward FLOPs, device-wide VRAM or
an ADP benefit. One tiny official-image seed
cannot support a performance-significance claim.


### Verified true multi-seed *descriptive* paired metrics

A new standalone, post-run, read-only descriptive effect auditor
(`src/simple_adp/visual_paired_metrics.py`) and CLI
(`scripts/visual_paired_metrics_analysis.py`) were added.
The corrected official two-seed Fashion execution
https://github.com/Anurag9000/simple-adp/actions/runs/41616572651
**succeeded**, created an additional artifact
`official_fashion_vision_matrix_2seeds_paired_metrics.json`
inside GitHub artifact ID **13222170910**, and recorded:
19 independently reported architecture/site variants,
two actual derived seeds, 76 completed worker records, and
zero claimed confidence intervals, p-values or model superiority.

The first two-seed report is an illustrative held-out
micro-sample, not a scientific benchmark. No changes were
made to the source dataset loaders, fixed baseline training,
ADP parameter growth, optimizer, architecture-selection
validation objective or test access controls.

The new unit tests enforce metric direction, seed pairing,
distinct worker IDs, complete class-compatible metrics,
finite/range-checked probabilities-derived scores,
cross-seed architecture consistency and no malformed-input
output. Latest focused CLI/paired-metrics and whole-repository
test runs for those added tests are pending until a matching
CI result completes; the previously successful 19,376-test
full-suite revision predated these new analyzer tests.


### Original worker artifact SHA-256 binding and suite-signature contract

After the initial 76-job paired metric artifact succeeded
(41616572651, artifact 13222170910), inspection of the
actual archived original `result.json` files verified that
all 76 jobs share **one** 64-hex `run_signature` for
their suite plan but retain 76 distinct job IDs. The
new `verify_visual_worker_result_artifacts` therefore
checks that common plan signature, rejects cross-plan
files, compares original worker metrics and dataset/
split/site/seed provenance against the matrix, and
records a deterministic SHA-256 digest of all original
result-file bytes. This audit is enabled on the
six official image worker workflows via
`--results-root`.

Unit tests additionally reject missing/tampered worker
files, path traversal, output source overwrite and
staging-file collisions. Latest focused and official
CI for this **post-artifact-verification addition**
remain separate from the earlier 201-test pass and
must be verified from their own run results.

The previous whole-repository run 41616499845 ended
with 19,393 passing, 2 skipped and **two PyTorch
checkpoint write I/O errors** during full-source ViT
and a later small V01 save. The logs show
`basic_ios::clear` and an invalid zip position
but do not explicitly prove ENOSPC. The complete
full-suite workflow now frees unrelated hosted-runner
SDKs before execution and captures disk diagnostics
on failure, without skipping any original tests.


## 2026-11-03 continuation: executed training-forward partial MACs

`src/simple_adp/visual_train_compute.py` adds a side-effect-free
opt-in module-hook observer over the *actual* training forward
of every minibatch. New unit tests cover convolution/linear
batch arithmetic, dense self-attention without output
projection double-counting, no validation forward
contamination, failed forward rollback, hook cleanup,
invalid batch geometry and stage counter restoration.

The original `StageTrainer` now optionally persists
`training_forward_macs` after every successful optimizer
step. Native visual architecture search records exact
per-stage work across initial, growth and D1 warmup
stages and aggregate work under a checkpoint-signed
opt-in setting. Tests interrupt at the second training
batch and verify exact resumed work, rather than just
counting completed epochs. A coordinated `RunnerSettings`
opt-in signs this control into the plan and worker
specifications; the original V01 route remains unmeasured.

`src/simple_adp/visual_training_work_audit.py` independently
rejects tampered stage totals, fake full FLOPs, mismatched
optimizer batch counts, cross-seed dataset/split changes and
duplicate/missing original jobs. Its ratio of growth/fixed
partial forward MAC work remains descriptive. Real-image
workflow `.github/workflows/visual-official-forward-work.yml`
runs 38 original Fashion workers, step-balanced and
forward-observed, and retains original job artifacts.

**This newly implemented work is not yet claimed CI-passed
or scientifically validated** pending the matching focused
regression and real-image workflow results. Earlier
19,404-pass full-repository evidence predates this
opt-in addition.

## CNN(1-5) -> FCN family (2026-12-22)
No evidence yet. `tests/test_visual_cnn_fcn.py` was written but has not been run.
