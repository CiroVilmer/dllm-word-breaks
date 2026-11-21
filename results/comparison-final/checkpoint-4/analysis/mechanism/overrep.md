# Over-representation at the first divergence

`ratio` = share of the type among co-revealed first divergences / its share among all co-revealed PARD tokens. 95% percentile bootstrap over items (2000 resamples, seed 0). Empty = undefined.

| benchmark | lang | type | n_first_div | n_first_div_coreveal | share_first_div | share_coreveal_baseline | ratio | ci_low | ci_high |
|---|---|---|---|---|---|---|---|---|---|
| mgsm | en | word_internal | 4 | 31 | 0.1290 | 0.0538 | 2.3968 | 0.5657 | 4.8192 |
| mgsm | en | digit | 3 | 31 | 0.0968 | 0.2247 | 0.4307 | 0.0000 | 0.9357 |
| mgsm | en | word_start | 20 | 31 | 0.6452 | 0.3947 | 1.6344 | 1.1829 | 2.0618 |
| mgsm | en | punct_space | 4 | 31 | 0.1290 | 0.3267 | 0.3949 | 0.0828 | 0.8044 |
| mgsm | en | other | 0 | 31 | 0.0000 | 0.0000 |  |  |  |
| mgsm | es | word_internal | 14 | 170 | 0.0824 | 0.1446 | 0.5695 | 0.3015 | 0.8611 |
| mgsm | es | digit | 2 | 170 | 0.0118 | 0.2531 | 0.0465 | 0.0000 | 0.1197 |
| mgsm | es | word_start | 46 | 170 | 0.2706 | 0.3163 | 0.8555 | 0.6466 | 1.0789 |
| mgsm | es | punct_space | 108 | 170 | 0.6353 | 0.2859 | 2.2222 | 1.9666 | 2.4744 |
| mgsm | es | other | 0 | 170 | 0.0000 | 0.0001 | 0.0000 | 0.0000 | 0.0000 |
| flores | en | word_internal | 10 | 117 | 0.0855 | 0.0717 | 1.1922 | 0.5109 | 1.9564 |
| flores | en | digit | 0 | 117 | 0.0000 | 0.0678 | 0.0000 | 0.0000 | 0.0000 |
| flores | en | word_start | 80 | 117 | 0.6838 | 0.6971 | 0.9809 | 0.8618 | 1.1014 |
| flores | en | punct_space | 27 | 117 | 0.2308 | 0.1634 | 1.4119 | 0.9747 | 1.8608 |
| flores | en | other | 0 | 117 | 0.0000 | 0.0000 |  |  |  |
| flores | es | word_internal | 85 | 316 | 0.2690 | 0.1260 | 2.1351 | 1.7556 | 2.5530 |
| flores | es | digit | 0 | 316 | 0.0000 | 0.0748 | 0.0000 | 0.0000 | 0.0000 |
| flores | es | word_start | 178 | 316 | 0.5633 | 0.6412 | 0.8785 | 0.7950 | 0.9672 |
| flores | es | punct_space | 53 | 316 | 0.1677 | 0.1581 | 1.0611 | 0.8123 | 1.3133 |
| flores | es | other | 0 | 316 | 0.0000 | 0.0000 |  |  |  |
| ifeval | en | word_internal | 28 | 148 | 0.1892 | 0.1434 | 1.3193 | 0.8657 | 1.9494 |
| ifeval | en | digit | 6 | 148 | 0.0405 | 0.0483 | 0.8390 | 0.2396 | 1.8943 |
| ifeval | en | word_start | 78 | 148 | 0.5270 | 0.4807 | 1.0963 | 0.9236 | 1.2998 |
| ifeval | en | punct_space | 36 | 148 | 0.2432 | 0.2674 | 0.9098 | 0.6460 | 1.1867 |
| ifeval | en | other | 0 | 148 | 0.0000 | 0.0602 | 0.0000 | 0.0000 | 0.0000 |
| ifeval | es | word_internal | 77 | 252 | 0.3056 | 0.2458 | 1.2431 | 1.0035 | 1.5140 |
| ifeval | es | digit | 1 | 252 | 0.0040 | 0.0313 | 0.1268 | 0.0000 | 0.4761 |
| ifeval | es | word_start | 118 | 252 | 0.4683 | 0.5004 | 0.9358 | 0.8067 | 1.0734 |
| ifeval | es | punct_space | 56 | 252 | 0.2222 | 0.2221 | 1.0007 | 0.7511 | 1.2945 |
| ifeval | es | other | 0 | 252 | 0.0000 | 0.0005 | 0.0000 | 0.0000 | 0.0000 |

Exploratory (preregistration §8). Not reviewed by a human.
