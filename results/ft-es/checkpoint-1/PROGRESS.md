15:00 done: - / next: c1-gate running; then MGSM-es cells es-m0, es-m1, es-m2, E7, D2
15:15 done: - / next: c1-gate running; then MGSM-es cells es-m0, es-m1, es-m2, E7, D2
15:30 done: c1-gate:exit=0 / next: es-m0 running; next es-m1, es-m2, E7 cells, D2 cells, then MGSM-en
15:45 done: es-m0:exit=0 / next: es-m1 running; next es-m2, E7 cells, D2 cells, then MGSM-en
16:00 done: es-m1:exit=0, es-m2:exit=0 / next: es-m1-p25 running; next es-m1-p50, es-m1-p75, es-m2-p25..p75, D2 cells, then MGSM-en
16:15 done: es-m1-p25:exit=0 / next: es-m1-p50 running; next es-m1-p75, es-m2-p25..p75, D2 cells, then MGSM-en
16:30 done: es-m1-p50:exit=0, es-m1-p75:exit=0 / next: es-m2-p25 running; next es-m2-p50, es-m2-p75, D2 cells, then MGSM-en
16:45 done: es-m2-p25:exit=0 / next: es-m2-p50 running; next es-m2-p75, D2 cells cs1.15 and cs1.3, then MGSM-en
17:00 done: es-m2-p50:exit=0 / next: es-m2-p75 running; next D2 cells es-m1-cs1.15, es-m1-cs1.3, then MGSM-en
17:15 done: es-m1-cs1.15:exit=0, es-m2-p75:exit=0 / next: es-m1-cs1.3 running; next MGSM-en en-m0, en-m1, en-m2, then the MGSM-es CPU reports
17:30 done: es-bw-agg:exit=0, es-bw-score:exit=0, es-m1-cs1.3:exit=0, es-report:exit=0, es-rows:exit=0 / next: en-m0 running (GPU) + MGSM-es CPU reports; next en-m1, en-m2, then D1, D2b, timing
17:45 done: en-m0:exit=0, en-m1:exit=0, report-es-interim:exit=0 / next: en-m2 running; next MGSM-en CPU reports, then D1, D2b, timing, ft_report
18:00 done: d1-commits:exit=0, en-bw-agg:exit=0, en-bw-score:exit=0, en-m2:exit=0, en-report:exit=0, en-rows:exit=0 / next: d2b-argmax running; next timing, then final ft_report on es+en
18:15 done: d2b-argmax:exit=0 / next: timing running (GPU); next final ft_report on es+en items, then RESULT.md, COST.md, DONE
18:30 done: - / next: timing running (GPU); next final ft_report on es+en items, then RESULT.md, COST.md, DONE
