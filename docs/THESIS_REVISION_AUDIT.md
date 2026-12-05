# Manuscript revision audit — 2026-09-14

Scope: substantial revision of the ignored `thesis/thesis_el.md`, retaining all
eight numbered chapters. No training, test inference, data/checkpoint changes,
or frozen-protocol edits. DOCX/PDF were not regenerated and remain older drafts.

## Evidence and changes

- Abstracts, Chapters 1, 5, 6 and 8 now tell the completed experimental story.
  Chapter 6 retains the original XYZ/three-seed/strategy discussion and adds
  representation results, overfitting analysis, frozen test tables, camera/class
  findings and explicit limits. Chapter 7 now separates observations, code
  checks and unperformed adaptation; future camera work is not an unfinished
  experiment required to validate the current PKU results.
- Numerical sources: `xyz_seed42/summary.json`, `xyz_three_seeds/summary.json`,
  `xyz_strategies/summary.json`, `representations/summary.json`, and
  `final_test/comparison/summary.json`, plus final per-class/per-camera and
  top-confusion reports. Paths are relative to `docs/experiments/`.
- Frozen protocol: `FINAL_EVALUATION_PROTOCOL.md` at `82b4cbf`; evaluation code
  at `48071b4`. Four seed-42 checkpoints, no ensemble or retraining on validation.
- Chapter 4 checked against `skeleton_io.py`, `transforms.py` and the image
  generator: training-only sampled percentile bounds, 50-by-time layout,
  bilinear resizing and limitations of zero-based missingness are now explicit.
- Chapter 7 checked against mapping, shared representation, smoothing and
  collection code plus `WEBCAM_INPUT_AUDIT.md` / `LIVE_DEMO_PROGRESS.md`.
  A 33-to-25 mapping is approximate, uses one person, and is not sensor equivalence.
- Removed unsupported implication that supervised MediaPipe adaptation was
  performed. Removed claim that individual early/middle layers were proved
  necessary. Kept full-fine-tuning explanation as interpretation, with the
  head learning-rate confound explicit. No significance claims added.
- All five linked figures are existing artifacts; no fabricated visualization.
  The manuscript itself remains gitignored. No scientific source was rewritten.

## Citation audit

The existing 12 references were retained. Basic method descriptions were checked
against primary source pages/abstracts, not treated as a complete full-paper review.

| Reference | Verification in this pass | Remaining qualification |
|---|---|---|
| [1] PKU-MMD | arXiv metadata/abstract confirms original dataset scope and sizes; author list expanded | Local conversion is not an official benchmark reproduction; traceability to original segmentation still limited |
| [2] ResNet | arXiv primary paper page | Projection shortcut caveat added; do not treat it as evidence of transfer benefit in this experiment |
| [3] Li et al. | arXiv abstract supports image mapping/multi-scale pretrained CNN framing | Removed augmentation specifics not rechecked in full paper; no exact reproduction claim |
| [4] MediaPipe | Official Pose Landmarker guide | General landmark documentation does not validate this mapper or guarantee depth accuracy |
| [5] Kinect | Microsoft CameraSpacePoint documentation | Confirms Kinect axes, not the correctness of MediaPipe-to-Kinect signs |
| [6] Pan/Yang | Publisher page blocked by JavaScript; author-hosted manuscript located | Definitions supported by author manuscript; final pagination/style should be checked against publication |
| [7] ImageNet | Publisher page blocked; official ImageNet paper/about page located | Bibliography should additionally document exact torchvision weight enum/version and, if required, ILSVRC citation in final formatting audit |
| [8] ST-GCN | AAAI primary publication page/abstract | Related work only, not an evaluated baseline |
| [9] DANN | JMLR primary page/abstract | Explicitly not implemented here |
| [10] View-adaptive RNN | CVF HTML unavailable; matching authors' arXiv abstract verified | Check final conference pagination/style |
| [11] Ke representation | CVF HTML unavailable; matching authors' arXiv abstract verified | Cylindrical coordinates/clips/MTLN confirmed; no numerical cross-paper comparison |
| [12] 2s-AGCN | CVF HTML unavailable; matching authors' arXiv abstract verified | Adaptive graph/joint-bone streams confirmed; no claim of implementation |

Primary fallback links:

- [Pan/Yang author manuscript](https://home.cse.ust.hk/~qyang/Docs/2009/tkde_transfer_learning.pdf)
- [ImageNet original paper](https://www.image-net.org/static_files/papers/imagenet_cvpr09.pdf)
- [Zhang et al.](https://arxiv.org/abs/1703.08274)
- [Ke et al.](https://arxiv.org/abs/1703.03492)
- [Shi et al.](https://arxiv.org/abs/1805.07694)

## Still unresolved — not hidden in the prose

1. Institution/department/supervisor/student details, required template and final
   title approval are absent. The manuscript front matter still says not ready
   for submission for this reason and the pending final quality audit.
2. No labeled webcam evaluation, adaptation comparison, measured end-to-end
   latency, or post-fix camera accuracy. The anecdotal failures must remain
   qualitative. No further experiments were started or prescribed as necessary.
3. Recording-disjoint is not proven subject-disjoint. Generated-image history
   lacks individual PNG fingerprints. Zero-valued landmarks are an ambiguous
   missingness proxy; temporal interpolation does not propagate a sensor mask.
4. Full vs head uses different learning rates. Motion/FFT have one seed and
   execution-environment differences. None supports universal causal claims.
5. Historical status reports still contain past-tense snapshots such as “test
   not run”; they were not silently rewritten. Current final results and the
   revised methodology take precedence for the completed-project account.
6. Final page layout, numbered captions, table widths, bibliography style and
   an action-index legend for the dense 51-class confusion figure need a
   document-level audit. Existing DOCX/PDF do not reflect this revision.

## Recommended final quality audit

First perform a supervisor/student read-through for understanding, factual
ownership and natural Greek. Then check every numerical table against its JSON
source, complete citation metadata and administrative details, and rebuild the
submission-format document with page-by-page visual inspection. Keep all model
selection/test artifacts frozen. No additional experimentation is needed for
the stated undergraduate-thesis question.
