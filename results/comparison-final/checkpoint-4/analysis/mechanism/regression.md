# Item-level regression

OLS of delta = score(L2R) - score(PARD) (FLORES+: sentence chrF++) on a PARD co-reveal count and PARD's length, with an intercept. 95% percentile bootstrap over items (2000 resamples, seed 0).

| benchmark | lang | model | term | coef | ci_low | ci_high | n_items |
|---|---|---|---|---|---|---|---|
| mgsm | en | delta ~ n_sameword + n_tokens | intercept | -0.0152 | -0.0496 | 0.0000 | 200 |
| mgsm | en | delta ~ n_sameword + n_tokens | n_sameword | 0.0002 | 0.0000 | 0.0010 | 200 |
| mgsm | en | delta ~ n_sameword + n_tokens | n_tokens | 0.0000 | -0.0000 | 0.0001 | 200 |
| mgsm | en | delta ~ n_coreveal + n_tokens | intercept | -0.0183 | -0.0606 | 0.0000 | 200 |
| mgsm | en | delta ~ n_coreveal + n_tokens | n_coreveal | -0.0001 | -0.0003 | 0.0000 | 200 |
| mgsm | en | delta ~ n_coreveal + n_tokens | n_tokens | 0.0001 | 0.0000 | 0.0003 | 200 |
| mgsm | es | delta ~ n_sameword + n_tokens | intercept | -0.0440 | -0.1429 | 0.0527 | 200 |
| mgsm | es | delta ~ n_sameword + n_tokens | n_sameword | -0.0004 | -0.0026 | 0.0019 | 200 |
| mgsm | es | delta ~ n_sameword + n_tokens | n_tokens | 0.0003 | -0.0003 | 0.0009 | 200 |
| mgsm | es | delta ~ n_coreveal + n_tokens | intercept | -0.0094 | -0.1029 | 0.0848 | 200 |
| mgsm | es | delta ~ n_coreveal + n_tokens | n_coreveal | 0.0022 | 0.0006 | 0.0047 | 200 |
| mgsm | es | delta ~ n_coreveal + n_tokens | n_tokens | -0.0009 | -0.0021 | -0.0000 | 200 |
| flores | en | delta ~ n_sameword + n_tokens | intercept | 0.1665 | 0.0079 | 0.3408 | 962 |
| flores | en | delta ~ n_sameword + n_tokens | n_sameword | 0.0080 | -0.0334 | 0.0537 | 962 |
| flores | en | delta ~ n_sameword + n_tokens | n_tokens | -0.0003 | -0.0038 | 0.0032 | 962 |
| flores | en | delta ~ n_coreveal + n_tokens | intercept | 0.1630 | -0.0163 | 0.3374 | 962 |
| flores | en | delta ~ n_coreveal + n_tokens | n_coreveal | 0.0187 | 0.0027 | 0.0378 | 962 |
| flores | en | delta ~ n_coreveal + n_tokens | n_tokens | -0.0045 | -0.0094 | 0.0000 | 962 |
| flores | es | delta ~ n_sameword + n_tokens | intercept | 0.4424 | 0.2309 | 0.6520 | 962 |
| flores | es | delta ~ n_sameword + n_tokens | n_sameword | -0.0185 | -0.0630 | 0.0275 | 962 |
| flores | es | delta ~ n_sameword + n_tokens | n_tokens | -0.0010 | -0.0043 | 0.0027 | 962 |
| flores | es | delta ~ n_coreveal + n_tokens | intercept | 0.4527 | 0.2354 | 0.6653 | 962 |
| flores | es | delta ~ n_coreveal + n_tokens | n_coreveal | 0.0009 | -0.0158 | 0.0182 | 962 |
| flores | es | delta ~ n_coreveal + n_tokens | n_tokens | -0.0018 | -0.0061 | 0.0026 | 962 |
| ifeval | en | delta ~ n_sameword + n_tokens | intercept | 0.0210 | 0.0008 | 0.0442 | 491 |
| ifeval | en | delta ~ n_sameword + n_tokens | n_sameword | 0.0001 | -0.0000 | 0.0003 | 491 |
| ifeval | en | delta ~ n_sameword + n_tokens | n_tokens | -0.0001 | -0.0002 | 0.0000 | 491 |
| ifeval | en | delta ~ n_coreveal + n_tokens | intercept | 0.0186 | -0.0098 | 0.0501 | 491 |
| ifeval | en | delta ~ n_coreveal + n_tokens | n_coreveal | 0.0000 | -0.0001 | 0.0002 | 491 |
| ifeval | en | delta ~ n_coreveal + n_tokens | n_tokens | -0.0001 | -0.0002 | 0.0001 | 491 |
| ifeval | es | delta ~ n_sameword + n_tokens | intercept | -0.0267 | -0.0562 | -0.0001 | 491 |
| ifeval | es | delta ~ n_sameword + n_tokens | n_sameword | -0.0004 | -0.0009 | -0.0000 | 491 |
| ifeval | es | delta ~ n_sameword + n_tokens | n_tokens | 0.0001 | 0.0000 | 0.0002 | 491 |
| ifeval | es | delta ~ n_coreveal + n_tokens | intercept | -0.0231 | -0.0549 | 0.0046 | 491 |
| ifeval | es | delta ~ n_coreveal + n_tokens | n_coreveal | -0.0001 | -0.0003 | 0.0001 | 491 |
| ifeval | es | delta ~ n_coreveal + n_tokens | n_tokens | 0.0001 | -0.0000 | 0.0002 | 491 |

Exploratory (preregistration §8). Not reviewed by a human.
