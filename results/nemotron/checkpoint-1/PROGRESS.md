20:10 done: checkenv-ar:exit=0, checkenv-diff:exit=0, download:exit=0, gpu-tests:exit=0 / next: mgsm-ar running; next mgsm-l2r (with L2R check), mgsm-pard, mgsm-k4, mgsm-k2, then flores cells
20:25 done: mgsm-ar:exit=0 / next: mgsm-l2r running with L2R trace check; next mgsm-pard, mgsm-k4, mgsm-k2, then flores cells
20:40 done: - / next: mgsm-l2r running with L2R trace check; next mgsm-pard, mgsm-k4, mgsm-k2, then flores cells
20:55 done: mgsm-l2r:exit=0 / next: mgsm-pard running; next mgsm-k4, mgsm-k2, then flores cells
21:10 done: mgsm-pard:exit=0 / next: mgsm-k4 running; next mgsm-k2, then flores cells
21:25 done: mgsm-k4:exit=0 / next: mgsm-k2 running; next flores-ar, flores-l2r, flores-pard, flores-k4, flores-k2; MGSM CPU reports after the GPU cells
21:40 done: mgsm-bw-agg:exit=0, mgsm-bw-score:exit=0, mgsm-k2:exit=0, mgsm-report:exit=0, mgsm-rows:exit=0, report-mgsm-interim:exit=0, token-cost:exit=0 / next: flores-ar (GPU) and MGSM CPU reports running; next flores-l2r, flores-pard, flores-k4, flores-k2
21:55 done: flores-ar:exit=0 / next: flores-l2r running with L2R trace check; next flores-pard, flores-k4, flores-k2, then FLORES+ CPU reports and final tables
22:10 done: - / next: flores-l2r running with L2R trace check; next flores-pard, flores-k4, flores-k2, then FLORES+ CPU reports and final tables
22:25 done: flores-l2r:exit=0 / next: flores-pard running; next flores-k4, flores-k2, then FLORES+ CPU reports and final tables
22:40 done: flores-pard:exit=0 / next: flores-k4 running; next flores-k2, then FLORES+ CPU reports and final tables
22:55 done: flores-k4:exit=0 / next: flores-k2 running (last GPU cell); next FLORES+ CPU reports, final T1-T6, table37 cross-check, RESULT.md, COST.md
23:10 done: flores-k2:exit=0, flores-report:exit=0 / next: FLORES+ CPU reports (report, broken_words@2 score and aggregate, rows), then final T1-T6, table37 cross-check, RESULT.md, COST.md
