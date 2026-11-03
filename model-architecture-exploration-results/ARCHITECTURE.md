# Selected architectures

Abbreviations: ECG = electrocardiogram (electrical heart signal); PPG =
photoplethysmogram (optical pulse signal); CNN = convolutional neural network;
SE = Squeeze-and-Excitation; SBP/DBP = systolic/diastolic blood pressure;
MLP = multilayer perceptron (fully connected network). All outputs are mmHg
after reversing training-label standardization.

## Population CNN + SE

**Data used:** source training participants contribute to one shared model.
A separate validation cohort determines the checkpoint, and a test cohort
provides the final evaluation.

```mermaid
flowchart LR
  X["10 s signal window\n125 Hz; 2 x 1250"] --> M["Input mask\nPPG-only or ECG + PPG"]
  M --> S["Conv7 stride2\n8 x 625"]
  S --> B1["Residual block\n16 x 313"]
  B1 --> B2["Residual block\n32 x 157"]
  B2 --> B3["Residual block\n48 x 79"]
  B3 --> SE["SE channel attention\n48 → 6 → 48"]
  SE --> A["Temporal average\n48 features"]
  A --> H["Readout\n48 → 32 → 2"]
  H --> Y["SBP / DBP"]
```

Each residual block uses a kernel-7 convolution with stride 2, BatchNorm and
SiLU activation, followed by a kernel-5 convolution and BatchNorm. A projected
skip connection is added, then SiLU is applied. The 79 positions are overlapping
learned temporal features, not 79 independent ten-second recordings.

SE averages each learned channel over time, passes the resulting 48 values
through linear 48→6→48 layers (ReLU then sigmoid), and multiplies each feature
channel by its gate. Temporal global averaging then produces the 48 features
used by the population readout. The readout has dropout 0.15 during population
training, linear 48→32, SiLU, and linear 32→2. Stored parameters: **38,296**.

The PPG version still has a two-channel internal tensor, but ECG is zeroed
before the encoder in **both** ordinary and paired/reference paths. It is a
separately trained PPG-only model, not a dual-trained model with a sensor removed
at prediction time.

## Personal PairSE model

**Data used:** source participants contribute to a reusable pair initializer.
Each new person's own development data then determine the settings and fitted
parameters of their personal model.
The references below always belong to the person being predicted.

```mermaid
flowchart LR
  Q["Current ECG/PPG or PPG"] --> E["Shared CNN + SE encoder"]
  R["Same person's earlier reference signal"] --> E
  E --> F["Current/reference features hc, hr\nPopulation predictions pc, pr"]
  B["Known reference SBP / DBP: yr"] --> C["Pressure-change head\n100 → 64 → 32 → 2"]
  F --> C
  F --> O["yr + population delta\n+ learned change correction"]
  C --> O
  B --> O
  O --> Y["Current SBP / DBP\nAverage over known references"]
```

Using source-standardized feature vectors `hc`, `hr` and source-standardized
BP values, the exact prediction is:

```text
delta = pc - pr
given = concatenate(hc - hr, hr, yr, delta)      # 48 + 48 + 2 + 2 = 100
identity = concatenate(zeros(48), hr, yr, zeros(2))
prediction = yr + delta + change(given) - change(identity)
```

`change` is a 100→64→32→2 MLP with SiLU hidden activations. Its last layer is
zero-initialized when building a new source initializer, so learning starts
from the reference BP plus the population prediction difference. Subtracting
the identity correction makes a signal paired with itself return its reference
BP. This is not simply a fixed per-person offset: the correction also depends
on current/reference signal features.

| Personal component | Updated? |
|---|---|
| Early CNN layers through the 32-channel block | Frozen |
| Final 32→48-channel residual CNN block | **Updated** |
| Final SE attention gate | **Updated** |
| Pressure-change MLP | **Updated** |
| Original population readout | Frozen |
| Source feature/target normalization, BatchNorm running statistics | Frozen |

There are **33,336 trainable parameters** during tail adaptation. We save
separate SBP/DBP endpoint copies because each person's best learning rate and
number of updates can differ between the two targets.

## Design references and our adaptation

- [Hu et al., Squeeze-and-Excitation Networks, CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html):
  the channel-gating idea; here it is applied to the final stage of a compact
  one-dimensional physiological-signal residual network.
- [PulseDB dataset paper](https://doi.org/10.3389/fdgth.2022.1090854): source
  ECG/PPG segments and ABP-derived scalar reference labels.
- [Leitner et al., personalized BP transfer learning](https://doi.org/10.1109/JBHI.2021.3085526):
  background for transferring population learning to individual participants.
- [Schlesinger et al., estimation and tracking of BP](https://pmc.ncbi.nlm.nih.gov/articles/PMC7188414/):
  background for reference-conditioned BP change estimation.

Our PairSE feature concatenation, identity-subtracted correction and individually
selected tail adaptation are the implementation evaluated in this project.
The citations motivate components; this package is not a verbatim reproduction
of a single published architecture. The [report](reports/Bad_Blood_V2_Final_Report_20261015.pdf)
documents the comparisons that led to the selected methods.
