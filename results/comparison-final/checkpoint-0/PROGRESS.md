19:43 done: checkenv-llada:exit=0, checkenv-qwen:exit=0, checkenv-v2:exit=0, download:exit=0, gputest-batch-v2:exit=0, gputest-parity-v2:exit=0 / next: check_env x3, then 4 GPU tests, memory check, smoke
19:58 done: gputest-ar-generate:exit=0, gputest-parity-llada:exit=0 / next: memory checks (v2, Qwen) then latency smoke B=1/8/16
20:13 done: memcheck-ar-b16:exit=0, memcheck-v2-b16:exit=0, smoke-v2-b1-es:exit=0 / next: memory checks (v2, Qwen) then latency smoke B=1/8/16
20:28 done: smoke-v2-b1-en:exit=0 / next: memory checks (v2, Qwen) then latency smoke B=1/8/16
20:43 done: smoke-ar-b1-es:exit=0 / next: memory checks (v2, Qwen) then latency smoke B=1/8/16
20:58 done: smoke-ar-b1-en:exit=0, smoke-ar-b16-es:exit=0, smoke-v2-b16-en:exit=0, smoke-v2-b16-es:exit=0 / next: memory checks (v2, Qwen) then latency smoke B=1/8/16
21:14 done: smoke-ar-b16-en:exit=0, smoke-ar-b8-es:exit=0, smoke-v2-b8-en:exit=0, smoke-v2-b8-es:exit=0 / next: memory checks (v2, Qwen) then latency smoke B=1/8/16
21:29 done: smoke-ar-b8-en:exit=0 / next: memory checks (v2, Qwen) then latency smoke B=1/8/16
21:44 done: pilot-flores:exit=0, pilot-mgsm:exit=0 / next: memory checks (v2, Qwen) then latency smoke B=1/8/16
21:59 done: - / next: memory checks (v2, Qwen) then latency smoke B=1/8/16
22:14 done: - / next: memory checks (v2, Qwen) then latency smoke B=1/8/16
22:29 done: pilot-ifeval:exit=0, r3-agreement:exit=0 / next: diagnostics: batch-effect (B=1) running, then drop runs, then cache-off; R3 check on CPU
22:44 done: - / next: diagnostics: batch-effect (B=1) running, then drop runs, then cache-off; R3 check on CPU
22:59 done: diag-batch1-mgsm:exit=0 / next: diagnostics: batch-effect (B=1) running, then drop runs, then cache-off; R3 check on CPU
23:14 done: diag-drop-en:exit=0, diag-drop-es:exit=0, diag-nocache-b1-es:exit=0 / next: diagnostics: batch-effect (B=1) running, then drop runs, then cache-off; R3 check on CPU
23:29 done: diag-nocache-b1-en:exit=0, diag-nocache-b16-es:exit=0 / next: diagnostics: batch-effect (B=1) running, then drop runs, then cache-off; R3 check on CPU
