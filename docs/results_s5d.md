# Results: s5d

Test: 100 devices from `eval_seeds(seed=23)` (disjoint from the validation devices used to select `best.pt`). Mean ± std over training seeds; convergence = all agents within the radius at some step of a 100-step episode.

| variant | trained on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @2 % | steps @5 % | steps @10 % | final score |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 4 dots | 3 | 9 ± 10 | 37 ± 26 | 49 ± 35 | 39.9 ± 2.2 | 21.6 ± 2.4 | 10.1 ± 2.0 | 0.980 |
| dreamer | 4 dots | 1 | (no test results yet) | | | | | | |
| facmac | 4 dots | 3 | 57 ± 15 | 85 ± 10 | 96 ± 1 | 24.9 ± 1.9 | 15.9 ± 1.2 | 11.7 ± 1.0 | 0.996 |
| ippo | 4 dots | 3 | 21 ± 6 | 60 ± 4 | 78 ± 2 | 32.1 ± 3.2 | 16.0 ± 0.6 | 9.8 ± 1.2 | 0.985 |
| maddpg | 4 dots | 3 | 66 ± 19 | 96 ± 2 | 100 ± 0 | 30.2 ± 6.2 | 10.0 ± 3.0 | 5.1 ± 0.2 | 0.999 |
| oracle | 4 dots | 3 | 21 ± 18 | 55 ± 16 | 75 ± 4 | 42.1 ± 7.5 | 23.3 ± 9.4 | 12.8 ± 2.8 | 0.985 |
| qadapt | 4 dots | 3 | 18 ± 9 | 64 ± 5 | 77 ± 9 | 48.1 ± 9.2 | 23.0 ± 5.9 | 9.1 ± 0.0 | 0.986 |
| single | 4 dots | 3 | 0 ± 0 | 0 ± 0 | 1 ± 1 | – | – | 13.2 ± 10.2 | 0.916 |
| centre floor | 4 dots | – | 0 | 0 | 1 | – | – | – | 0.922 |

## Zero-shot to other array sizes

| variant | trained on | evaluated on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @5 % |
|---|---|---|---|---|---|---|---|
| ippo | 4 | 2 | 1 | 71 ± 0 | 90 ± 0 | 91 ± 0 | 7.3 ± 0.0 |
| ippo | 4 | 3 | 1 | 33 ± 0 | 72 ± 0 | 85 ± 0 | 16.2 ± 0.0 |
| ippo | 4 | 6 | 1 | 2 ± 0 | 35 ± 0 | 69 ± 0 | 26.2 ± 0.0 |
| ippo | 4 | 8 | 1 | 0 ± 0 | 19 ± 0 | 59 ± 0 | 35.3 ± 0.0 |
| qadapt | 4 | 2 | 1 | 68 ± 0 | 81 ± 0 | 81 ± 0 | 8.7 ± 0.0 |
| qadapt | 4 | 3 | 1 | 35 ± 0 | 77 ± 0 | 86 ± 0 | 17.1 ± 0.0 |
| qadapt | 4 | 6 | 1 | 0 ± 0 | 39 ± 0 | 71 ± 0 | 35.6 ± 0.0 |
| qadapt | 4 | 8 | 1 | 0 ± 0 | 25 ± 0 | 71 ± 0 | 36.6 ± 0.0 |

![curves](figures/s5d_curves.png)

