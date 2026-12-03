# Results: s5f

Test: 100 devices from `eval_seeds(seed=23)` (disjoint from the validation devices used to select `best.pt`); checkpoint reported: `best.pt`. Mean ± population std over training seeds (descriptive; one-seed rows show no spread); convergence = all agents within the radius at some step of a 100-step episode.

Per-seed raw summary: [results_s5f.json](results_s5f.json).

| variant | trained on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @2 % | steps @5 % | steps @10 % | final score |
|---|---|---|---|---|---|---|---|---|---|
| ippo | 4 dots | 3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.3 ± 0.5 | – | – | 26.6 ± 7.8 | 0.939 |
| qadapt | 4 dots | 3 | 0.0 ± 0.0 | 0.3 ± 0.5 | 2.0 ± 1.4 | – | 41.0 | 26.8 ± 9.8 | 0.937 |
| centre floor | 2 dots | – | 0.0 | 1.0 | 3.0 | – | – | – | 0.874 |
| centre floor | 3 dots | – | 0.0 | 0.0 | 0.0 | – | – | – | 0.863 |
| centre floor | 4 dots | – | 0.0 | 0.0 | 0.0 | – | – | – | 0.870 |
| centre floor | 6 dots | – | 0.0 | 0.0 | 0.0 | – | – | – | 0.868 |
| centre floor | 8 dots | – | 0.0 | 0.0 | 0.0 | – | – | – | 0.862 |

## Zero-shot to other array sizes

| variant | trained on | evaluated on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @5 % |
|---|---|---|---|---|---|---|---|
| ippo | 4 | 2 | 1 | 1.0 | 13.0 | 21.0 | 7.1 |
| ippo | 4 | 3 | 1 | 0.0 | 0.0 | 6.0 | – |
| ippo | 4 | 6 | 1 | 0.0 | 0.0 | 0.0 | – |
| ippo | 4 | 8 | 1 | 0.0 | 0.0 | 0.0 | – |
| qadapt | 4 | 2 | 1 | 3.0 | 3.0 | 13.0 | 2.7 |
| qadapt | 4 | 3 | 1 | 0.0 | 0.0 | 5.0 | – |
| qadapt | 4 | 6 | 1 | 0.0 | 0.0 | 0.0 | – |
| qadapt | 4 | 8 | 1 | 0.0 | 0.0 | 0.0 | – |

![curves](figures/s5f_curves.png)

