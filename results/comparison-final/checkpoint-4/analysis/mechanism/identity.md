# Token identity, L2R vs PARD

Items whose outputs before the first stop token are the same id sequence. `n_length`: one output is a strict prefix of the other. `n_diverge_after_cut` (FLORES+): the first divergence falls after the FLORES newline cut of both outputs, so chrF++ cannot differ.

| benchmark | lang | n_items | n_identical | share_identical | n_length | n_diverge_after_cut |
|---|---|---|---|---|---|---|
| mgsm | en | 200 | 169 | 0.8450 | 0 |  |
| mgsm | es | 200 | 30 | 0.1500 | 0 |  |
| flores | en | 962 | 844 | 0.8773 | 1 | 14 |
| flores | es | 962 | 646 | 0.6715 | 0 | 62 |
| ifeval | en | 491 | 343 | 0.6986 | 0 |  |
| ifeval | es | 491 | 239 | 0.4868 | 0 |  |

Exploratory (preregistration §8). Not reviewed by a human.
