# DTRA: dual-track rhythm adaptation for fetal heart rate estimation

Code, trained networks and scores of the article *Label-free dual-track rhythm adaptation for fetal heart rate estimation from
abdominal sound with unknown microphones*.

A passive microphone on the abdomen records the heart sounds of the fetus and of the mother. DTRA adapts to the microphone of a
hospital with unlabelled recordings only. It selects the frequency bands in which a periodic rhythm predicts unseen sound,
generates training targets with a signal model of two phase clocks, and trains a network that separates a fetal and a maternal
track. The selected bands also form a gate at the input of the network. An owner decision assigns the detected rhythm. The
output is a rate estimate and not a diagnosis.

## Installation

```
git clone https://github.com/Murali713/DTRA-fetal.git
cd DTRA-fetal
pip install -r requirements.txt      # Python 3.12 or later, no graphics processor
```

## Quick start

```
python example.py                    # synthetic mixture: fetal beat 142 bpm, louder maternal beat 81 bpm
python example.py recording.wav      # own recording, one rate per 10 s
python -m pytest                     # unit tests, including a test of the separation of persons in the training
```

```python
from dtra import DTRA, consensus
from dtra.adaptation import adapt

rate = DTRA().estimate(x, fs)                          # networks of the article, bands selected from the recording
nets, bands = adapt(sounds, mothers)                   # new hospital: person -> recordings (1 kHz), mother -> recording
rate = DTRA(nets, bands=bands).estimate(x, fs)         # band gate of the hospital
final = consensus(rate, label_trained_rate)            # DTRA-L
```

## Reproduction of the paper

```
python run_all.py          # all result tables and figures from the scores of every person, about one minute
python check_results.py    # comparison of results/tables with the tables of the paper in reference_results/
```

The scores in `scores/` contain the error of every method for every person and condition. For Shiraz and for the tests with exact
heartbeats, they also contain the estimate of every window. The complete computation from the public recordings requires several
hours on two processor cores and is described in `pipeline/README.md`.

## Structure

```
dtra/            rhythm.py      envelopes, rhythm score, phase clocks, rate path
                 method.py      band gain and gate, dual-track network, owner decision, consensus (DTRA, DTRA-L)
                 adaptation.py  two-clock teacher, mixtures with randomly filtered maternal sound, training
experiments/     tables and figures of the paper
pipeline/        scripts of the study: data preparation, compared methods, training, scoring
weights/         trained networks, net_<seed>_<fold>.pt; fold 9 has no held-out persons
                 design18_four_hospitals: final method; design18_with_exercise_sound: test with exact heartbeats
                 label_trained: CNN-BiLSTM and supervised variant, five seeds each
scores/          errors per person and estimates per window, including the second reference without folding and the
                 Mendeley recordings
reference_results/   tables of the paper
docs/            settings of the compared methods
docs/protocols/  test plans with date, written before the scoring of each test
tests/           unit tests
```

`dtra/` is a revised form of the scripts in `pipeline/`. Its estimates, band gains and teacher targets were compared with the
output of these scripts on recordings of the study and are identical.

## Comparison protocol

* All methods receive the same recordings, the same maternal sound at the same levels and the same error measure.
* A tested person is never part of the training, neither as recorded person nor as mother. `pipeline/check_fairness.py` verifies
  this for every fold.
* The settings of the compared methods were tuned on the same 55 development women as the settings of DTRA.
* Development data: 55 women of Shiraz, 157 segments of exercise sound, and mixtures with the sound of 13 EPHNOGRAM adults. The
  networks without the owner decision and without the band gate had a higher error than folding on parts of these data (12.10
  against 9.87 bpm, 10.83 against 9.66 bpm and 4.04 against 3.08 bpm). The owner decision and the band gate were introduced for
  this reason.
* The hospital tests and the 78 test segments of the exercise sound were scored once before the band gate was introduced and
  again with the final method. The scores of the first run are part of release v1.0.1.
* The final test with the maternal sound of 61 pregnant women (CirCor) was specified in `docs/protocols/frozen_protocol_final18.json`
  after all settings had been fixed and was scored once.
* At Bangalore and Naples, the reference is the rate of the clean sound, since no simultaneous cardiotocography exists. With a
  second reference without folding, DTRA also has the lowest error under added maternal sound (`independent_reference.csv`).

| Compared method | Implementation |
|---|---|
| Müller et al. (2025) | code of the authors |
| Chen, Ruffo, Balogh, Zahorian, Tang, Renna | public benchmark of Müller et al. |
| Filter selection and cyclic frequency of Bhaskaran and Arora, CNN-BiLSTM of Moya-Albor et al. | own implementation from the article |
| Autocorrelation, template subtraction, NMF, NMF + HMM, folding, TS + CNN, supervised variant | own implementation |

The published methods with own implementation were implemented for this work because no public code was found for them.

**All settings of the compared methods are listed in [docs/compared_methods.md](docs/compared_methods.md).**

The public benchmark (github.com/mulkr/standard-fpcg-evaluation, commit 57b8f7c, GPL-3.0) is not part of this repository.

## Data

The recordings are not copied here. They are available from their providers:

* Shiraz University Fetal Heart Sounds Database, PhysioNet, doi:10.13026/42eg-8e59
* IIScFHSDB (Bangalore), PhysioNet, doi:10.13026/9vvw-cx05
* Fetal PCG Database (Naples), PhysioNet, doi:10.13026/C2PD5B
* Raw fetal PCG dataset, Mendeley Data, doi:10.17632/k5z7hf6vbb.1
* EPHNOGRAM, PhysioNet, doi:10.13026/tjtq-5911
* CirCor DigiScope Phonocardiogram Dataset, version 1.0.3, PhysioNet, doi:10.13026/tshs-mw03

`scores/figure_data.pkl` and `scores/map_data.pkl` contain short processed excerpts of these recordings for the figures. They are
subject to the licenses of the datasets.

## Remarks

* The code was developed with the assistance of Claude (Anthropic).
* Random seeds are fixed. Small differences can occur with other library versions; `check_results.py` reports them.
* Python pickle files are read by the scripts. Pickle files of unknown origin should not be opened.

## License

The code and the networks are available under the MIT License.
