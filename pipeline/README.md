# Scripts of the study

The scripts read and write a working folder. They are placed in its subfolder `lib`. The variable `FHR_EXT` gives the folder of the
additional public recordings.

| Step | Script |
|---|---|
| working files from the raw recordings | cells of `preparation_and_development.ipynb` |
| envelopes in ten bands | `bank.py`, `wtc.py`, `fhrlib.py` |
| band gain, two-clock teacher | `site13.py`, `teach12.py`, `teach16.py`, `v2.py` |
| mixtures | `mix10.py`, `mix12.py`, `site13.py`, `site16.py` |
| mixtures of the final method (random maternal filter and tempo) | `mix17.py`, `mix17e.py` |
| training of the final method, the supervised variant, the adaptation methods and the ablations | `review_nets.py`, `review_teach.py` |
| training code and data of the preceding versions | `listen.py`, `design13.py`, `design16.py` |
| rate, consensus, owner decision | `score5.py`, `own16.py`, `final_step.py` |
| tests at the hospitals | `score13.py`, `full13.py`, `confirm.py` to `confirm4.py`, `complete.py` |
| tests with exact heartbeats | `ephno_get.py`, `score15.py`, `score16.py`, `score17.py`, `complete.py` |
| maternal sound of the final test | `circor_get.py`, `circor.py` |
| all tests with the final method, merge of the scores | `score18.py`, `merge18.py`, `sens18.py`, `figdata18.py` |
| adaptation methods and ablations | `review_uda.py`, `net18.py` |
| development of the band gate | `review_pred.py`, `review_table.py`, `gate.py`, `eval17.py` |
| compared methods | `comp.py`, `fhrlib.py`, `cnn.py`, `hac48.py`, `cyc23.py`, `superv.py`, `run_muller.py`, `run_renna_hsmm.py` |
| separation of persons | `check_fairness.py` |

In `review_nets.py`, the final method has the name `D18` (hospitals) and `E18` (with the training part of the exercise sound).

The working files were created in a notebook. Its code cells are included in the order of execution, without outputs. It is a
development record and not a single script; earlier versions of the method are contained in it.

Names in the scripts and score files: `Ours` is DTRA, `Consensus (ours)` is DTRA-L, `Label-trained network` is the supervised
variant, `Folding, told the band` is folding in the known band and `Folding, band chosen per recording` is folding in the
selected band.
