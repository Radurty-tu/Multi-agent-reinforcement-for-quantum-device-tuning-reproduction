# Results: s5d

Test: 100 devices from `eval_seeds(seed=23)` (disjoint from the validation devices used to select `best.pt`); checkpoint reported: `best.pt`. Mean ± population std over training seeds (descriptive; one-seed rows show no spread); convergence = all agents within the radius at some step of a 100-step episode.

Per-seed raw summary: [results_s5d.json](results_s5d.json).

| variant | trained on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @2 % | steps @5 % | steps @10 % | final score |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 4 dots | 3 | 8.7 ± 9.6 | 37.0 ± 26.4 | 49.3 ± 35.2 | 39.9 ± 2.2 | 21.6 ± 2.4 | 10.1 ± 2.0 | 0.980 |
| dreamer | 4 dots | 1 | (no test results: run diverged or incomplete) | | | | | | |
| dreamerv2 | 4 dots | 1 | 1.0 | 22.0 | 54.0 | 23.0 | 45.5 | 22.6 | 0.993 |
| facmac | 4 dots | 3 | 57.3 ± 14.5 | 84.7 ± 10.1 | 96.0 ± 0.8 | 24.9 ± 1.9 | 15.9 ± 1.2 | 11.7 ± 1.0 | 0.996 |
| ippo | 4 dots | 3 | 21.0 ± 6.2 | 60.3 ± 3.8 | 78.0 ± 2.2 | 32.1 ± 3.2 | 16.0 ± 0.6 | 9.8 ± 1.2 | 0.985 |
| maddpg | 4 dots | 3 | 66.3 ± 19.3 | 96.0 ± 2.2 | 100.0 ± 0.0 | 30.2 ± 6.2 | 10.0 ± 3.0 | 5.1 ± 0.2 | 0.999 |
| oracle | 4 dots | 3 | 20.7 ± 18.2 | 54.7 ± 16.3 | 74.7 ± 4.2 | 42.1 ± 7.5 | 23.3 ± 9.4 | 12.8 ± 2.8 | 0.985 |
| qadapt | 4 dots | 3 | 17.7 ± 8.7 | 64.3 ± 4.6 | 77.3 ± 8.7 | 48.1 ± 9.2 | 23.0 ± 5.9 | 9.1 ± 0.0 | 0.986 |
| single | 4 dots | 3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.0 ± 0.8 | – | – | 13.2 ± 10.2 | 0.916 |
| centre floor | 4 dots | – | 0.0 | 0.0 | 1.0 | – | – | – | 0.922 |

## Zero-shot to other array sizes

| variant | trained on | evaluated on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @5 % |
|---|---|---|---|---|---|---|---|
| ippo | 4 | 2 | 1 | 71.0 | 90.0 | 91.0 | 7.3 |
| ippo | 4 | 3 | 1 | 33.0 | 72.0 | 85.0 | 16.2 |
| ippo | 4 | 6 | 1 | 2.0 | 35.0 | 69.0 | 26.2 |
| ippo | 4 | 8 | 1 | 0.0 | 19.0 | 59.0 | 35.3 |
| qadapt | 4 | 2 | 1 | 68.0 | 81.0 | 81.0 | 8.7 |
| qadapt | 4 | 3 | 1 | 35.0 | 77.0 | 86.0 | 17.1 |
| qadapt | 4 | 6 | 1 | 0.0 | 39.0 | 71.0 | 35.6 |
| qadapt | 4 | 8 | 1 | 0.0 | 25.0 | 71.0 | 36.6 |

![curves](figures/s5d_curves.png)

