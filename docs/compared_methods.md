# Settings of the compared methods

Code letters as in Table 5 of the article. O: own implementation from the article. O†: own implementation of the principle with the
rate prior. The published methods marked O or O† were implemented for this work because no public code was found for them.

## Common conditions

* Sound sampled at 1 kHz, one rate for each 10 s, identical recordings and mixtures for all methods.
* Settings were selected on the 55 development women of Shiraz and were not changed at the other hospitals.
* Rate path: Viterbi search over 90-210 bpm in steps of 1 bpm. It maximises the sum of `weight x score`, the transition term
  `-0.5 (change / step)^2` and the prior `-0.5 ((rate - 139) / 11)^2 x prior weight`.
* Smoothing `a`: result = (1 - a) x rate + a x median of the recording.

## Signal processing

| Method | Code | Script | Score | Weight | Step (bpm) | Prior weight | a |
|---|---|---|---|---|---|---|---|
| Autocorrelation | O† | `fhrlib.py: acf_curve` | envelope, 25-200 Hz | 3 | 12 | 0.5 | 0 |
| Template subtraction | O† | `comp.py: ts_acf` | autocorrelation after removal of the maternal beat | 1 | 12 | 0.05 | 0 |
| Cyclic frequency | O† | `fhrlib.py: cyclic_curve` | spectral correlation, 25-200 Hz | 3 | 12 | 2 | 0.5 |
| NMF | O† | `comp.py: nmf_hmm` | autocorrelation of the selected component | 3 | 12 | 2 | 0 |
| NMF + HMM | O† | `comp.py: nmf_hmm` | beat tracking on the selected component | 1 | 3 | 2 | 0 |
| Folding, 25-200 Hz | O | `mich.py: dec` | Eq. (2), bands 1-5 | 1 | 6 | 1 | - |
| Folding, all bands | O | `mich.py: dec` | Eq. (2), bands 1-10 | 1 | 6 | 1 | - |
| Folding, known band | O | `mich.py: dec`, `confirm.py` | Shiraz: bands 5-8 (140-350 Hz) | 10 | 3 | 1 | - |
| | | | Bangalore, Naples: bands 1-3 (25-90 Hz) | 2 | 3 | 0.3 | - |
| | | | exercise sound: bands 1-4 (25-140 Hz) | 2 | 3 | 0.3 | - |
| Folding, selected band | O† | `score13.py: own_band` | band with the largest mean score of the recording | 2 | 3 | 0.3 | - |

Further settings:

* **Template subtraction.** Maternal period from the largest autocorrelation value at 50-115 bpm. Beats are tracked by dynamic
  programming within 0.75-1.25 periods. The template is the median of up to 21 neighbouring beats, scaled by 0-2.
* **NMF.** Spectrogram with Hann window of 128 samples and step of 20 samples, 20-220 Hz, 6 components, 150 iterations with the
  Kullback-Leibler updates. The component with the largest autocorrelation at 90-210 bpm is selected.
* **Cyclic frequency.** Spectrogram with Hann window of 128 samples and step of 32 samples, three harmonics.
* **Folding.** Five harmonics, five blocks, ridge parameter 5k for harmonic k (`wtc2.py: fetal_fast`), windows of 10 s with a step of 5 s.

## Methods with the validation rule of 15 bpm

| Method | Code | Script | Settings |
|---|---|---|---|
| Filter selection | O | `hac48.py` | 48 Butterworth filters (lower edge 10, 20, 30 Hz; width 30-190 Hz, upper edge up to 200 Hz), windows of 4 s, lags of 0.3-0.75 s, valid range of the lag-frequency product 0.95-1.05 |
| Cyclic, validated | O | `cyc23.py` | 20-200 Hz, windows of 4 s, rates of 80-200 bpm, at least two harmonics |

The articles leave some choices open. They are marked `[open]` in the scripts. Windows without a valid rate receive the interpolated
rate of the neighbouring windows.

The original study of the cyclic frequency selects the band for each dataset. With its bands, the mean absolute error in the first
tests is 19.2 bpm (10-40 Hz), 17.4 bpm (20-50 Hz) and 21.6 bpm (30-60 Hz) for 14 women of Bangalore, and 20.2 bpm (30-150 Hz, windows
of 10 s) for 20 women of Naples. The band of 20-200 Hz has an error of 20.8 bpm in the larger test. The choice of the band does not
change the result of the comparison.

## Label-trained networks

| Method | Code | Script | Network | Training |
|---|---|---|---|---|
| CNN-BiLSTM | O | `cnn.py`, `superseg.py: trainc` | 13 cepstral coefficients (20-400 Hz, 20 filters, step 20 ms), three convolutions (32, 64, 64 channels, length 7), bidirectional LSTM with 64 units, dropout 0.3 | 150 epochs, batch 32, AdamW, one-cycle rate up to 0.003, weight decay 0.01, smooth absolute error |
| TS + CNN | O | `evaluate.py: ts_cnn` | template subtraction with a path near the CNN-BiLSTM rate (standard deviation 3 bpm), weight 1/30 relative to the score, step 6 bpm | - |
| Supervised variant | O | `review_nets.py`, name `supervised` | network of DTRA with one rate per 10 s | 1000 steps, batch 12, crops of 20 s, AdamW, one-cycle rate up to 0.002, weight decay 0.02, smooth absolute error |

* Labels: CTG value of every 10 s of the development women. Mixtures with maternal sound and stretched time as for DTRA.
* Five seeds are averaged. The CNN-BiLSTM rate is smoothed with a = 0.25.
* The supervised variant uses the mean over the bands, the blocked bands and the band gate, as DTRA does.
* Weights: `weights/label_trained/segcnn_<seed>.pt` (CNN-BiLSTM, trained on all development women) and
  `weights/label_trained/supervised/net_<seed>_<fold>.pt` (supervised variant; fold 9 has no held-out persons).

## Methods with public code

| Method | Code | Source |
|---|---|---|
| Müller | A | https://github.com/mulkr/standard-fpcg-evaluation (commit 57b8f7c), run by `run_muller.py` |
| Chen, Ruffo, Balogh, Zahorian, Tang | B | same repository, unchanged |
| Renna, two decoders | B | same repository, pretrained models; semi-Markov decoder run by `run_renna_hsmm.py` |

The two run scripts handle recordings for which the original timing step stops with an empty search range. The exact rule is given in
the first lines of each script.

## Proposed method

The settings of DTRA and DTRA-L are listed in Table 3 of the article and are contained in `dtra/`.

The supervised variant receives the same mixtures, blocked bands and band gate as DTRA.

## Adaptation methods (Section 6)

Script `review_nets.py`, scoring `review_uda.py`. Body of the network, recordings, mixtures, folds, seed and number of steps are
those of DTRA. The output is one rate per 10 s.

| Method | Name | Settings |
|---|---|---|
| Rate targets | `rate targets` | rates of the two-clock teacher as targets for all recordings |
| Self-training | `self-training` | mean of five label-trained networks as target where their standard deviation is below 5 bpm; cardiotocography for Shiraz |
| CORAL | `coral_<weight>` | squared distance of the covariance matrices of the last layer / (4 x 64), weight 0.1, 1 or 10 with a ramp |
| DANN | `dann_<weight>` | hospital classifier (64-64-1) on the mean feature, gradient reversal, weight 0.1, 1 or 10 with a ramp |

The three weights were compared on one fold of the test recordings. The best weight was trained on all folds.
