# Results: s5e

Test: 100 devices from `eval_seeds(seed=23)` (disjoint from the validation devices used to select `best.pt`); checkpoint reported: `last.pt`. Mean ± population std over training seeds (descriptive; one-seed rows show no spread); convergence = all agents within the radius at some step of a 100-step episode.

Per-seed raw summary: [results_s5e_last.json](results_s5e_last.json).

| variant | trained on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @2 % | steps @5 % | steps @10 % | final score |
|---|---|---|---|---|---|---|---|---|---|
| gamma09 | 4 dots | 3 | 11.3 ± 4.5 | 51.7 ± 18.3 | 60.0 ± 16.4 | 50.0 ± 6.5 | 20.4 ± 4.9 | 11.9 ± 3.2 | 0.974 |
| mappo | 4 dots | 3 | 22.3 ± 6.6 | 64.7 ± 6.8 | 78.3 ± 3.3 | 42.8 ± 7.2 | 12.2 ± 0.8 | 7.9 ± 1.2 | 0.986 |

![curves](figures/s5e_last_curves.png)

