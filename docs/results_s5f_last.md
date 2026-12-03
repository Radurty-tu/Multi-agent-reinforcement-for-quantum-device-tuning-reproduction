# Results: s5f

Test: 100 devices from `eval_seeds(seed=23)` (disjoint from the validation devices used to select `best.pt`); checkpoint reported: `last.pt`. Mean ± population std over training seeds (descriptive; one-seed rows show no spread); convergence = all agents within the radius at some step of a 100-step episode.

Per-seed raw summary: [results_s5f_last.json](results_s5f_last.json).

| variant | trained on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @2 % | steps @5 % | steps @10 % | final score |
|---|---|---|---|---|---|---|---|---|---|
| ippo | 4 dots | 3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.3 ± 0.5 | – | – | 12.5 ± 5.1 | 0.927 |
| qadapt | 4 dots | 3 | 0.0 ± 0.0 | 0.3 ± 0.5 | 1.3 ± 0.9 | – | 38.0 | 12.8 ± 3.2 | 0.924 |
| centre floor | 2 dots | – | 0.0 | 1.0 | 3.0 | – | – | – | 0.874 |
| centre floor | 3 dots | – | 0.0 | 0.0 | 0.0 | – | – | – | 0.863 |
| centre floor | 4 dots | – | 0.0 | 0.0 | 0.0 | – | – | – | 0.870 |
| centre floor | 6 dots | – | 0.0 | 0.0 | 0.0 | – | – | – | 0.868 |
| centre floor | 8 dots | – | 0.0 | 0.0 | 0.0 | – | – | – | 0.862 |

![curves](figures/s5f_last_curves.png)

