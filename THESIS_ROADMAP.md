# Thesis Roadmap: Transfer Learning for Human Activity Recognition

## 1. Proposed thesis direction

### Working title

**Transfer Learning for Skeleton-Based Human Activity Recognition: Comparison of
Spatiotemporal Representations and Cross-Device Generalization**

Greek alternative:

**Μεταφορά Μάθησης για Αναγνώριση Ανθρώπινης Δραστηριότητας με Δεδομένα
Σκελετού: Σύγκριση Χωροχρονικών Αναπαραστάσεων και Γενίκευση μεταξύ Συσκευών**

### Central idea

The thesis will investigate whether knowledge transferred from an ImageNet model
can improve skeleton-based human activity recognition. Skeleton sequences will be
converted into image representations so pretrained convolutional neural networks
can process them.

The project will include:

1. a controlled experimental comparison of transfer-learning strategies;
2. a comparison of multiple skeleton representations;
3. evaluation under leakage-safe and, where possible, official dataset protocols;
4. a cross-device experiment from Kinect skeletons to MediaPipe landmarks;
5. a working application that classifies an action recorded from a camera.

The current PKU XYZ-image ResNet-18 model is the first baseline, not the complete
thesis result.

## 2. Motivation

Human activity recognition has applications in healthcare, assisted living,
surveillance, human-computer interaction, sports analysis, and robotics. Raw RGB
video contains appearance and background information, whereas skeleton data
provides a compact representation of human pose and movement.

Large labeled skeleton datasets are expensive to collect. Transfer learning may
reduce training requirements by reusing features learned from a large source
dataset or model. Although ImageNet consists of natural images, previous research
has demonstrated that skeleton sequences can be encoded as color images and used
to fine-tune pretrained CNNs.

Relevant starting references:

- Li et al., *Skeleton Based Action Recognition Using Translation-Scale Invariant
  Image Mapping and Multi-Scale Deep CNN*: https://arxiv.org/abs/1704.05645
- Pham et al., *Learning to Recognize 3D Human Action from a New Skeleton-Based
  Representation Using Deep Convolutional Neural Networks*:
  https://arxiv.org/abs/1812.10550
- Pham et al., *Exploiting Deep Residual Networks for Human Action Recognition
  from Skeletal Data*: https://arxiv.org/abs/1803.07781
- Tas and Koniusz, *CNN-Based Action Recognition and Supervised Domain Adaptation
  on 3D Body Skeletons via Kernel Feature Maps*:
  https://arxiv.org/abs/1806.09078
- MediaPipe Pose landmark documentation:
  https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/pose.md

The final written thesis should expand this into a proper literature review and
use the university's required citation format.

## 3. Research questions

The experimental work should answer the following questions.

### RQ1 — Benefit of transfer learning

Does an ImageNet-pretrained CNN outperform the identical architecture trained
from random initialization on skeleton-image representations?

This is the most important research question. A thesis about transfer learning
must measure transfer learning against a non-transfer baseline.

### RQ2 — Skeleton representation

How does the skeleton representation affect action-recognition performance?

Candidate representations:

1. normalized XYZ position image;
2. motion/velocity image;
3. FFT magnitude image;
4. optional DST image.

### RQ3 — Fine-tuning strategy

Which fine-tuning strategy gives the best balance between accuracy, training time,
and overfitting?

- classification head only;
- final ResNet block plus classification head;
- complete network fine-tuning;
- training the complete architecture from scratch.

### RQ4 — View and subject generalization

How well does the model recognize actions from unseen recording conditions,
camera views, or subjects?

### RQ5 — Cross-device transfer

Can a model trained with Kinect skeletons generalize to skeletons extracted from
ordinary RGB video using MediaPipe? How much labeled MediaPipe data is required to
adapt it successfully?

### RQ6 — Practical deployment

Which model provides the best trade-off between classification quality, model
size, memory consumption, and inference latency for a usable application?

## 4. Dataset and evaluation protocol

### 4.1 Primary dataset

The first experiments use PKU-MMD Part I:

- approximately 21,455 segmented action clips in the provided conversion;
- 51 action classes;
- 41 single-person and 10 interaction classes;
- two possible skeletons per frame;
- 25 joints per skeleton;
- X, Y, and Z coordinates;
- left, middle, and right camera views.

### 4.2 Current custom split

The implemented baseline uses a recording-disjoint split:

- training: 15,035 samples (70.08%);
- validation: 3,201 samples (14.92%);
- test: 3,219 samples (15.00%);
- all 51 classes occur in every partition;
- no original recording ID appears in multiple partitions;
- all camera views and action segments from one original recording remain in the
  same partition.

This prevents adjacent segments and synchronized camera views from leaking across
partitions.

### 4.3 Official protocols

Before making comparisons with published PKU-MMD results, investigate whether the
provided metadata can reproduce the official:

- cross-subject protocol;
- cross-view protocol.

If subject identities are unavailable, the custom recording-disjoint protocol may
be used, but it must be described as a custom protocol. Its numerical accuracy
should not be compared directly with papers using a different split.

One useful cross-view experiment would train on two camera views and test on the
third. The test camera must not influence model or hyperparameter selection.

### 4.4 Locked test set

The test partition must remain unused during model selection. Decisions about
representations, architecture, epochs, learning rate, and early stopping use only
training and validation results. Evaluate the final selected configurations on the
test set once.

## 5. Representations to compare

Every representation must be generated from the same raw CSV files and use the
same manifests. Parameters such as coordinate clipping bounds must be fitted only
on the training partition.

### 5.1 XYZ skeleton image — current baseline

```text
CSV: frames x 2 people x 25 joints x XYZ
                      |
        root and body-scale normalization
                      |
          resample to 224 time positions
                      |
  image: 50 joint rows x 224 time columns x RGB
                      |
             resize to 224 x 224
```

- horizontal dimension: time;
- vertical dimension: joints for person 1 followed by person 2;
- red channel: X coordinate;
- green channel: Y coordinate;
- blue channel: Z coordinate;
- black rows: absent person/joints.

Advantages:

- preserves pose and temporal order;
- represents interactions between two people;
- maps naturally to an ImageNet-pretrained CNN.

Limitations:

- sequences must be temporally resampled;
- convolution treats the representation as an image rather than an explicit
  skeleton graph;
- joint-row ordering influences which relationships are locally visible.

### 5.2 Motion or velocity image

Compute the difference between consecutive normalized skeleton frames:

```text
velocity[t] = position[t] - position[t - 1]
```

Advantages:

- emphasizes movement direction and speed;
- suppresses static pose and absolute location;
- may distinguish actions with similar poses but different motion.

Limitations:

- removes or weakens static pose information;
- amplifies noisy joint estimates;
- requires careful handling of missing people and temporal resampling.

Possible variants:

- velocity only;
- acceleration;
- position and motion combined in one representation;
- a two-branch model that processes position and motion separately.

### 5.3 FFT magnitude image

Apply a temporal Fourier transform independently to each joint-coordinate signal.

Advantages:

- exposes periodic patterns;
- may benefit actions such as waving, clapping, jumping, and rubbing hands;
- summarizes motion over the complete sequence.

Limitations:

- magnitude-only FFT loses phase and exact event timing;
- actions with reversed temporal order can have similar spectra;
- global frequency analysis does not localize short movements in time.

FFT and DFT must not be presented as different mathematical representations. FFT
is an efficient algorithm for computing the DFT. If both provided folders are
investigated, first verify whether their generation differs in any other way.

### 5.4 Optional DST image

The discrete sine transform may be included as an additional frequency-domain
representation. Its boundary assumptions differ from the DFT, but it has similar
limitations regarding local temporal information.

DST should be treated as optional if time or compute is limited. A smaller set of
well-controlled experiments is stronger than many poorly documented experiments.

## 6. Transfer-learning experiments

### 6.1 Essential comparison

Train the same ResNet-18 architecture in two conditions:

1. ImageNet-pretrained weights;
2. random initialization.

Keep constant:

- dataset manifests;
- representation;
- model architecture;
- optimizer and learning-rate policy;
- number of epochs and early stopping;
- batch size;
- random seed;
- augmentation;
- evaluation metrics.

This isolates the effect of transfer learning.

### 6.2 Fine-tuning comparison

Compare:

1. frozen backbone, train classification head only;
2. unfreeze the final ResNet block and head;
3. unfreeze the complete model.

The current baseline uses five head-only epochs followed by partial fine-tuning of
ResNet layer 4 and the classification head.

### 6.3 Recommended experiment matrix

An achievable first matrix is:

| Representation | Random initialization | ImageNet transfer |
|---|---:|---:|
| XYZ position | Yes | Yes |
| Motion/velocity | Yes | Yes |
| FFT magnitude | Yes | Yes |

After selecting the best representation, compare frozen, partial, and full
fine-tuning only for that representation.

This limits GPU cost while answering the main research questions.

### 6.4 Repeated experiments

Where time permits, run each important configuration with three random seeds.
Report mean and standard deviation rather than presenting one favorable run as a
definitive result.

## 7. Metrics and reporting

Report more than overall accuracy.

### Classification quality

- top-1 accuracy;
- top-5 accuracy;
- macro-F1;
- weighted-F1;
- balanced accuracy;
- per-class precision, recall, and F1;
- normalized confusion matrix;
- per-camera accuracy and macro-F1.

Macro-F1 is important because it gives every action class equal weight.

### Efficiency

- training time per epoch;
- total training time;
- inference latency per clip;
- throughput;
- peak GPU memory;
- model parameter count;
- exported model size.

### Training behavior

- training/validation loss curves;
- training/validation accuracy and macro-F1 curves;
- best epoch;
- evidence of overfitting;
- early-stopping behavior.

### Per-representation analysis

Do not report only which representation wins overall. Examine which action classes
benefit from position, motion, or frequency information. This analysis can explain
why a method works rather than merely ranking it.

## 8. MediaPipe cross-device experiment

### 8.1 Main technical problem

PKU/Kinect and MediaPipe do not produce equivalent skeletons.

Kinect data provides:

- 25 joints;
- depth-sensor 3D coordinates;
- up to two people;
- Kinect-specific joint definitions and noise characteristics.

MediaPipe Pose provides:

- 33 landmarks;
- pose landmarks normalized relative to the image;
- estimated world coordinates centered between the hips;
- different landmark definitions and monocular depth uncertainty.

Therefore, converting MediaPipe output into a 25-joint array is necessary but not
sufficient. The source and target distributions will remain different.

### 8.2 Proposed conversion pipeline

```text
Webcam or video
      |
MediaPipe Pose extraction
      |
33-to-25 joint mapping and construction of missing center joints
      |
visibility filtering, interpolation, and smoothing
      |
root/body-scale normalization
      |
temporal resampling
      |
the selected skeleton-image representation
      |
trained action classifier
```

The mapping must be documented explicitly. Constructed joints, such as spine
centers, should be calculated reproducibly from available landmarks.

### 8.3 Stronger transfer-learning experiment

Create a small target-domain MediaPipe dataset for a manageable subset of actions.
Then evaluate:

1. zero-shot: apply the PKU model directly to MediaPipe clips;
2. few-shot transfer: fine-tune with 1, 5, 10, or 20 MediaPipe examples per class;
3. optional full target training as an upper/lower reference where data permits.

Plot target-domain performance against labeled examples per class. This directly
measures whether source-domain learning reduces target data requirements.

### 8.4 Action selection

Begin with approximately 8-15 single-person actions that are distinguishable from
body motion alone. Avoid initially:

- two-person interactions;
- actions dependent primarily on an unseen object;
- visually very similar actions without sufficient pose information;
- classes whose MediaPipe landmarks are unreliable or heavily occluded.

After validating the pipeline, additional actions can be introduced.

## 9. Final application

### 9.1 Recommended first product

Build a trimmed-action classification application:

1. user selects or records a video;
2. user performs one complete action;
3. MediaPipe extracts and visualizes landmarks;
4. preprocessing creates the selected representation;
5. the model returns top predictions and confidence;
6. the application displays processing time and warnings for low-quality tracking.

This matches the training data, which consists of segmented action clips.

### 9.2 Possible interface features

- webcam recording and video-file input;
- skeleton overlay and landmark confidence;
- action countdown and recording duration;
- top-3 predictions with probabilities;
- representation preview;
- selected model/experiment display;
- inference latency;
- prediction history;
- option to save a labeled target-domain example with consent.

### 9.3 Continuous recognition as future work

Continuous real-time recognition is a different and harder task. It requires:

- detecting action start and end;
- sliding temporal windows;
- a background or “no action” class;
- prediction smoothing;
- handling transitions between actions;
- evaluation with action-detection metrics.

It should be implemented only after trimmed classification works reliably. It may
be presented as future work if it exceeds the thesis scope.

## 10. Suggested thesis contributions

A realistic contribution statement could include:

1. a reproducible leakage-safe pipeline for converting 3D skeleton sequences into
   CNN-compatible representations;
2. a controlled study measuring the benefit of ImageNet transfer learning over
   training from scratch;
3. an experimental comparison of position, motion, and frequency representations;
4. analysis of per-action and per-camera behavior;
5. a cross-device Kinect-to-MediaPipe adaptation study using limited target data;
6. a working camera/video action-classification prototype.

These are meaningful contributions without claiming to invent an entirely new
neural-network architecture.

## 11. Suggested written thesis structure

### Chapter 1 — Introduction

- motivation and application area;
- problem statement;
- objectives and research questions;
- claimed contributions;
- document structure.

### Chapter 2 — Background

- human activity recognition;
- RGB, depth, and skeleton modalities;
- convolutional neural networks and ResNet;
- transfer learning and fine-tuning;
- temporal and frequency-domain representations;
- domain shift and domain adaptation.

### Chapter 3 — Related work

- skeleton-based action recognition;
- skeleton-to-image encodings;
- graph and temporal models;
- transfer learning for action recognition;
- cross-dataset and cross-device adaptation;
- MediaPipe-based recognition systems.

### Chapter 4 — Dataset and preprocessing

- PKU-MMD structure;
- data auditing;
- leakage-safe and official protocols;
- coordinate normalization;
- XYZ, motion, FFT, and optional DST generation;
- MediaPipe landmark processing.

### Chapter 5 — Proposed methodology

- model architecture;
- transfer-learning stages;
- training strategy;
- reproducibility controls;
- application pipeline.

### Chapter 6 — Experimental setup

- hardware and software;
- experiment matrix;
- hyperparameters;
- evaluation metrics;
- statistical methodology.

### Chapter 7 — Results and discussion

- transfer versus scratch;
- representation comparison;
- fine-tuning comparison;
- per-class and per-camera analysis;
- cross-device/few-shot results;
- errors, limitations, and overfitting.

### Chapter 8 — Application

- architecture and interface;
- MediaPipe integration;
- performance and usability examples;
- practical limitations.

### Chapter 9 — Conclusions and future work

- answers to research questions;
- summary of contributions;
- limitations;
- continuous recognition, graph models, and broader target-domain data.

## 12. Recommended implementation order

### Phase A — Complete the current baseline

1. finish the current XYZ ImageNet-transfer run;
2. evaluate the saved best checkpoint on the locked test set;
3. produce training curves, confusion matrix, and per-camera metrics;
4. document preprocessing and runtime.

### Phase B — Prove the transfer-learning contribution

1. train the identical XYZ ResNet-18 from scratch;
2. compare convergence, best validation result, test metrics, and training time;
3. compare head-only, partial, and full fine-tuning if compute permits.

### Phase C — Compare representations

1. implement and verify motion-image generation;
2. implement and verify FFT-image generation;
3. train scratch and transfer configurations using identical manifests;
4. analyze overall and per-class differences;
5. add DST only if it provides a meaningful additional hypothesis.

### Phase D — Cross-view protocol

1. locate official PKU subject/view metadata;
2. implement the official protocol if possible;
3. otherwise run and clearly document an L/M-to-R cross-view experiment.

### Phase E — MediaPipe target domain

1. implement video-to-MediaPipe extraction;
2. define and test the 33-to-25 joint mapping;
3. select a small action subset;
4. record a consented target dataset;
5. measure zero-shot performance;
6. run few-shot fine-tuning experiments;
7. finalize the trimmed-action application.

## 13. Scope control

The project should prioritize scientific clarity over the number of models.

### Essential

- pretrained versus scratch;
- XYZ baseline;
- at least motion and FFT comparisons;
- leakage-safe evaluation;
- proper metrics and analysis;
- a functional trimmed-video prototype.

### Valuable if time permits

- official cross-subject/cross-view protocols;
- three-seed repetitions;
- few-shot MediaPipe adaptation;
- full fine-tuning comparison;
- one lightweight deployment model such as MobileNet.

### Optional/future work

- DST if FFT already answers the frequency question;
- continuous action detection;
- two-person MediaPipe tracking;
- ST-GCN or Transformer comparison;
- mobile deployment;
- unsupervised domain adaptation.

The thesis does not need to solve every possible action-recognition problem. A
well-controlled comparison with honest limitations and a working prototype is
stronger than a large set of inconsistent experiments.

## 14. Immediate next steps

1. allow the current XYZ transfer-learning run to finish;
2. evaluate `best.pt` with script 06;
3. save and interpret final test metrics;
4. add a configuration for training the identical model from scratch;
5. implement motion and FFT generators that reuse the existing manifests;
6. discuss the experiment matrix and official PKU protocol with the supervisor;
7. begin the literature-review bibliography while experiments are running.

