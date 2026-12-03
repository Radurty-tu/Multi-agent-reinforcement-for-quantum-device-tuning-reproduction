# Results: s5d

Test: 100 devices from `eval_seeds(seed=23)` (disjoint from the validation devices used to select `best.pt`). Mean ± std over training seeds; convergence = all agents within the radius at some step of a 100-step episode.

| variant | trained on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @2 % | steps @5 % | steps @10 % | final score |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 4 dots | 3 | 9 ± 10 | 37 ± 26 | 49 ± 35 | 39.9 ± 2.2 | 21.6 ± 2.4 | 10.1 ± 2.0 | 0.980 |
| ippo | 4 dots | 3 | 21 ± 6 | 60 ± 4 | 78 ± 2 | 32.1 ± 3.2 | 16.0 ± 0.6 | 9.8 ± 1.2 | 0.985 |
| oracle | 4 dots | 3 | 21 ± 18 | 55 ± 16 | 75 ± 4 | 42.1 ± 7.5 | 23.3 ± 9.4 | 12.8 ± 2.8 | 0.985 |
| qadapt | 4 dots | 3 | 18 ± 9 | 64 ± 5 | 77 ± 9 | 48.1 ± 9.2 | 23.0 ± 5.9 | 9.1 ± 0.0 | 0.986 |
| single | 4 dots | 3 | 0 ± 0 | 0 ± 0 | 1 ± 1 | – | – | 13.2 ± 10.2 | 0.916 |
| centre floor | 4 dots | – | 0 | 0 | 1 | – | – | – | 0.922 |

![curves](figures/s5d_curves.png)

