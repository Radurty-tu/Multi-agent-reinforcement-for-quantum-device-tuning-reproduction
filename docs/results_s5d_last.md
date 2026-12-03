# Results: s5d

Test: 100 devices from `eval_seeds(seed=23)` (disjoint from the validation devices used to select `best.pt`); checkpoint reported: `last.pt`. Mean ± population std over training seeds (descriptive; one-seed rows show no spread); convergence = all agents within the radius at some step of a 100-step episode.

Per-seed raw summary: [results_s5d_last.json](results_s5d_last.json).

| variant | trained on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @2 % | steps @5 % | steps @10 % | final score |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 4 dots | 3 | 5.0 ± 4.5 | 32.3 ± 23.0 | 44.0 ± 33.1 | 42.8 ± 5.1 | 23.7 ± 0.4 | 12.8 ± 0.7 | 0.971 |
| dreamer | 4 dots | 1 | (no test results: run diverged or incomplete) | | | | | | |
| dreamerv2 | 4 dots | 1 | 1.0 | 22.0 | 54.0 | 23.0 | 45.5 | 22.6 | 0.993 |
| facmac | 4 dots | 3 | 59.3 ± 11.7 | 83.3 ± 11.9 | 90.0 ± 9.2 | 23.9 ± 0.5 | 16.0 ± 1.0 | 12.2 ± 0.5 | 0.994 |
| ippo | 4 dots | 3 | 23.3 ± 3.4 | 60.7 ± 3.3 | 72.7 ± 6.3 | 40.0 ± 12.3 | 16.0 ± 0.6 | 9.0 ± 1.6 | 0.983 |
| maddpg | 4 dots | 3 | 78.7 ± 9.1 | 93.3 ± 7.3 | 97.0 ± 2.9 | 18.9 ± 1.9 | 9.8 ± 1.7 | 6.6 ± 1.0 | 0.998 |
| oracle | 4 dots | 3 | 20.0 ± 17.3 | 47.3 ± 8.7 | 67.0 ± 8.3 | 41.0 ± 8.5 | 23.1 ± 9.6 | 12.9 ± 2.6 | 0.980 |
| qadapt | 4 dots | 3 | 14.3 ± 3.9 | 45.7 ± 1.2 | 51.3 ± 1.2 | 42.0 ± 9.9 | 17.7 ± 0.4 | 9.3 ± 0.8 | 0.968 |
| single | 4 dots | 3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | – | – | – | 0.886 |
| centre floor | 4 dots | – | 0.0 | 0.0 | 1.0 | – | – | – | 0.922 |

![curves](figures/s5d_last_curves.png)

