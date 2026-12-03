# Results: s5e

Test: 100 devices from `eval_seeds(seed=23)` (disjoint from the validation devices used to select `best.pt`). Mean ± std over training seeds; convergence = all agents within the radius at some step of a 100-step episode.

| variant | trained on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @2 % | steps @5 % | steps @10 % | final score |
|---|---|---|---|---|---|---|---|---|---|
| gamma09 | 4 dots | 3 | 23 ± 8 | 78 ± 9 | 82 ± 9 | 43.7 ± 6.2 | 18.5 ± 1.8 | 7.9 ± 1.3 | 0.987 |
| mappo | 4 dots | 3 | 22 ± 7 | 65 ± 7 | 78 ± 3 | 42.8 ± 7.2 | 12.2 ± 0.8 | 7.9 ± 1.2 | 0.986 |

![curves](figures/s5e_curves.png)

