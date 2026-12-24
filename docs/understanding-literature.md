# Learning a hidden behaviour by watching: what the papers say

Read 25 Dec 2026 for step 2 of [E7](understanding-plan.md). "Full" means the main text was read; parts that could
only be reached as a summary are marked and nothing here rests on them.

| Paper | What it does | What it means for step 2 |
|---|---|---|
| Lee et al. (2020), *Context-aware dynamics model*, [arXiv 2005.06800](https://arxiv.org/abs/2005.06800). Main text; the last half of the page (appendix) not read | An encoder turns the last steps of (change of state, action) into a latent vector; a forward and a backward predictor both have to use it, over several future steps. World parameters are redrawn every episode; tests lie outside the training range. Returns outside the range: HalfCheetah 2,020 to 7,087, Ant 1,075 to 2,121, but no better or worse on some tasks. The latent sorts itself by the hidden mass in a PCA plot; no probe | Closest to candidate **d**. Train on prediction only, over several steps, in worlds redrawn every time. Go beyond the plot: read the hidden value back with a probe on unseen worlds |
| Forgione, Pura and Piga (2023), *From system models to class models*, [arXiv 2308.13380](https://arxiv.org/abs/2308.13380). First three quarters read | A transformer trained on an endless stream of random simulated systems foresees a new one from its record, without retraining; squared error. Error grows seven-fold (0.009 to 0.066) when the new systems leave the class | An endless stream of worlds rather than a fixed set. Expect failure outside the range and test it |
| Zhang et al. (2025), CAPTURE, *Dynamics as prompts*, [arXiv 2410.20357](https://arxiv.org/abs/2410.20357). Full | A transformer reads past trajectories and names the simulator's parameters; histories of two or three rounds were best; better than one-step estimation after some rounds, worse at the first (0.47 against 0.40 m). It did not compare with fitting the parameters by replay | Candidate **c**. Candidate **b**, fitting by replay, is the comparison they left out, and has to be in ours |
| Lambert et al. (2020), *Objective mismatch*, [arXiv 2002.04523](https://arxiv.org/abs/2002.04523). Main text | Over thousands of models, prediction quality and control reward correlate between −0.06 and 0.59. A model can be altered so that it predicts slightly better and controls almost half as well | Prediction error alone may not decide step 2. Our own city C is an example: total time 15 to 20% off, same plans |
| Bang et al. (2025), *Route recommendations under learned partial driver compliance*, [arXiv 2504.02993](https://arxiv.org/abs/2504.02993). Full | A random forest learns how likely drivers follow a recommendation; recommendations are then optimised with it. One 4x4 grid, tested on the same grid. Against assuming that all comply: **0.2% less travel time**, 9% less deviation from the wanted flows | The nearest work in traffic. It agrees with our ordinary days (no difference) and did not look at days near a jam, or at unseen networks |

Online calibration of behaviour in route guidance goes back to at least Peeta and co-workers (2009) and the
consistency work of Ben-Akiva and Bottom (2000, 2001); seen as search results only.

No paper was found that learns a hidden traffic behaviour by watching and shows a better flow for it on unseen
cities. Five searches do not show that none exists.
