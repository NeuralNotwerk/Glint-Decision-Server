# d1-2B decider on Intel Arc Pro B50: launch-setting benchmark ledger

Model: LiquidAI/d1-2B-GGUF Q8_0 (unchanged in every row). Engine: llama.cpp SYCL, stock image `ghcr.io/ggml-org/llama.cpp:server-intel` (build 13559) unless a row says otherwise.
Test rows ran on a second instance on the SAME card while a production instance of the same model kept serving, so test numbers are slower than a
dedicated card would give; "prod busy X of run" in the notes is the share of the run during which production had a request in flight.
All rows share: `-hf LiquidAI/d1-2B-GGUF:Q8_0 -ngl 99`, env `UR_LOADER_USE_LEVEL_ZERO_V2=0`. Only the listed flags differ.

Columns: short = 40 serial requests, state 1,500-2,500 chars (~900 tokens with real question sets). long = one 48,000-char request (~14.7k tokens).
short-behind-long = latency of 5 short requests sent 0.3 s apart starting 0.3 s after the long one. req/s at 4 and 8 = closed-loop, 20 s each.
Correctness (notes) = max absolute difference of every returned probability/score over 30 fixed requests versus the baseline flags on the test instance.

| time | config | short p50 / p90 | long time | short-behind-long | req/s serial | req/s at 4 / 8 | VRAM | notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-25 11:02 AM ET | PRODUCTION as deployed: `-b 16384 -ub 16384 -np 8 -c 131072 -kvu` (parts 1-3 only, serial) | 258.4 / 3620.3 ms (max 89,814) | 5132 ms (14,729 tok) | [TIMEOUT >120 s, 4773, 4606, 4466, 4311] ms | 0.15 | - / - | 5632 MiB | NOT idle: clients were sending 8-11k-token requests back to back for the whole run. 2 of 46 short requests got no answer within 120 s; size curve ms 84/153/515/2873 (those 12 happened to land in a quiet moment) |
| 2026-12-25 11:10 AM ET | `-b 16384 -ub 16384 -np 2 -c 16384 -kvu` | - | - | - | - | - | - | FAILED TO START: server did not become healthy.  |
| 2026-12-25 11:12 AM ET | NOTE | | | | | | | The baseline flags do not fit next to production: at `-ub 16384` the engine wants a 2,720 MiB compute buffer on top of 1,752 MiB of weights and its own check refused (1,861 MiB usable left; nothing was allocated, production unaffected). All test rows below therefore use `-b 8192 -ub 8192`, the long request is 24,000 chars (not 48,000) and the size curve stops at 24,000 chars. `-c` has no effect for this model (no KV memory). |
| 2026-12-25 11:25 AM ET | NOTE | | | | | | | Production load during ALL runs below was heavy: clients send ~10k-token requests at about 1.2/s, most cancelled by the client after 2.7-7 s but still computed to the end; the card sits in its power limit most of the time. Every test number is therefore contended and noisy; compare rows only with the test baseline rows, and see "prod busy" in each row. |
| 2026-12-25 11:15 AM ET | `-b 8192 -ub 8192 -np 8 -c 16384 -kvu` | 279 / 348 ms (first 30 only) | - | - | 3.25 | - / - | 3724 MiB idle; card free fell from 368 MiB to under 350 during short requests | ABORTED by the memory guard after ~30 requests (test container stopped before the card filled; production unaffected). `-ub 8192` does not fit next to production either. Load took 134 s. All rows below use `-b 4096 -ub 4096`; the "long" request is 10,000 chars (~3.3k tokens) and the size curve stops at 8,000 chars. |
| 2026-12-25 11:18 AM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu` | 214.7 / 887.6 ms | n/a (harness sent the 48,000-ch request, rejected as larger than -ub; see next row) | n/a (same reason) | 2.51 | 3.58 / 3.47 | 3108 MiB idle, 3183 peak (card min free 909) | TEST BASELINE (production flags except -ub/-c); correctness reference; load 154.3s; CPU 0.0 cores idle, 5.0 cores avg during run; card 66 W avg, clock avg 1941 MHz, throttled 100% of samples, pkg max 61 C; prod busy 0.99 of run; size curve ms 206/309/718/None; correctness reference; 1 request errors; c4 p50/p90/max 563/629/20683 ms; c8 p50/p90/max 554/1222/22161 ms |
| 2026-12-25 11:23 AM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu` | 218.1 / 797.6 ms | 857 ms (10000 ch, 3350 tok) | [869, 884, 857, 821, 751] (median 857) ms | 2.88 | - / - | 3108 MiB idle, 3191 peak (card min free 901) | repeat of the test baseline (run-to-run noise; pack test); load 165.0s; CPU 0.0 cores idle, 9.2 cores avg during run; card 69 W avg, clock avg 1850 MHz, throttled 100% of samples, pkg max 62 C; cancel test: answered in 862 ms (too fast to cancel); shorts sent right after: [272, 255, 300, 286] ms; prod busy 0.99 of run; size curve 500 ch 163 ms, 2000 ch 816 ms, 8000 ch 705 ms; ~47-token request 20.5 ms median (min 19.5); same state, 8 questions: the usual 2 requests [608, 561, 402, 577, 578] ms, 1 merged request [343, 350, 280, 366, 365] ms, 1 request per question [1889, 1633, 3224, 1927, 1384] ms; max |diff| vs baseline 0.0000 (180 values) |

## int4 hardware probe

Tiny SYCL ESIMD DPAS test programs on the same B50 (tens of MB of card memory). Each row is one GPU run; discount any benchmark sample overlapping these times.

| time (start of entry = run end) | container | command | duration | exit |
|---|---|---|---|---|
| 2026-12-25 11:31:57 AM ET | probe-check | `./probe_check check check_dump.bin` | 3.058849181 s wall (container start to exit) | rc=1 |
| 2026-12-25 11:34:03 AM ET | probe-check2 | `./probe_check check check_dump2.bin` | 1.547858500 s wall (container start to exit) | rc=0 |
| 2026-12-25 11:29 AM ET | `-b 4096 -ub 4096 -np 1 -c 16384 -kvu` | 173.4 / 878.5 ms | 768 ms (10000 ch, 3332 tok) | [1215, 1862, 2442, 2520, 2425] (median 2425) ms | 3.39 | 3.59 / 3.2 | 3137 MiB idle, 3191 peak (card min free 901) | load 143.0s; CPU 0.0 cores idle, 7.7 cores avg during run; card 65 W avg, clock avg 1550 MHz, throttled 60% of samples, pkg max 62 C; cancel test: client gave up at 300 ms; shorts sent right after: [805, 298, 345, 243] ms; prod busy 0.93 of run; size curve 500 ch 111 ms, 2000 ch 156 ms, 8000 ch 567 ms; ~47-token request 20.2 ms median (min 18.3); max |diff| vs baseline 0.0000 (180 values); c4 p50/p90/p99/max 1125/1215/1253/1265 ms; c8 p50/p90/p99/max 2250/3487/3997/4096 ms |
| 2026-12-25 11:35:00 AM ET | probe-reg1 | `./probe_bench1 reg 2 8192 1000` | 2.635448987 s wall (container start to exit) | rc=0 |
| 2026-12-25 11:36:10 AM ET | probe-reg2 | `./probe_bench2 reg 1 8192 8000` | 4.250425295 s wall (container start to exit) | rc=0 |
| 2026-12-25 11:37:07 AM ET | probe-reg1b | `./probe_bench1 reg 1 8192 8000` | 5.056565499 s wall (container start to exit) | rc=0 |
| 2026-12-25 11:38:08 AM ET | probe-gemm1 | `./probe_bench1 gemm 1 0.6` | 3.912987681 s wall (container start to exit) | rc=0 |
| 2026-12-25 11:39:13 AM ET | probe-gemm4 | `./probe_bench4 gemm 1 0.6` | 4.257036205 s wall (container start to exit) | rc=0 |
| 2026-12-25 11:40:17 AM ET | probe-reg4 | `./probe_bench4 reg 1 8192 4000` | 5.266437854 s wall (container start to exit) | rc=0 |
| 2026-12-25 11:34 AM ET | `-b 4096 -ub 4096 -np 2 -c 16384 -kvu` | 281.9 / 397.2 ms | 1058 ms (10000 ch, 3348 tok) | [2113, 750, 721, 701, 634] (median 721) ms | 2.94 | 3.61 / 2.98 | 3108 MiB idle, 3191 peak (card min free 901) | load 161.4s; CPU 0.0 cores idle, 6.1 cores avg during run; card 69 W avg, clock avg 1933 MHz, throttled 80% of samples, pkg max 64 C; cancel test: client gave up at 300 ms; shorts sent right after: [858, 280, 322, 287] ms; prod busy 1.0 of run; size curve 500 ch 203 ms, 2000 ch 274 ms, 8000 ch 697 ms; ~47-token request 51.4 ms median (min 20.7); max |diff| vs baseline 0.0000 (180 values); c4 p50/p90/p99/max 825/907/5968/21048 ms; c8 p50/p90/p99/max 2021/3637/10788/22156 ms |
| 2026-12-25 11:40 AM ET | `-b 2048 -ub 2048 -np 8 -c 16384 -kvu` | 267.8 / 333.1 ms | 39 ms (10000 ch, None tok) | [252, 183, 175, 170, 140] (median 175) ms | 3.53 | - / - | 2654 MiB idle, 2705 peak (card min free 1387) | confirming run for small -ub: no chunking, the long request is rejected; load 151.3s; CPU 0.0 cores idle, 9.7 cores avg during run; prod busy 0.65 of run; max |diff| vs baseline 0.0000 (152 values); 1 request errors |
| 2026-12-25 11:45 AM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu; env GGML_SYCL_XMX_MAX_COLS=512` | 218.9 / 860.0 ms | 848 ms (10000 ch, 3358 tok) | [736, 657, 530, 453, 233] (median 530) ms | 2.85 | - / 3.75 | 3108 MiB idle, 3192 peak (card min free 901) | load 156.1s; CPU 0.0 cores idle, 8.9 cores avg during run; card 54 W avg, clock avg 1983 MHz, throttled 100% of samples, pkg max 62 C; cancel test: client gave up at 314 ms; shorts sent right after: [617, 178, 208, 189] ms; prod busy 0.73 of run; size curve 500 ch 118 ms, 2000 ch 438 ms, 8000 ch 548 ms; ~47-token request 18.9 ms median (min 18.4); max |diff| vs baseline 0.0118 (180 values); c8 p50/p90/p99/max 511/1472/21885/22140 ms |
| 2026-12-25 11:50 AM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu; env GGML_SYCL_XMX_MAX_COLS=2048` | 701.1 / 837.4 ms | 928 ms (10000 ch, 3365 tok) | [4012, 4910, 5172, 5685, 5881] (median 5172) ms | 1.55 | - / 3.15 | 3137 MiB idle, 3195 peak (card min free 893) | load 152.8s; CPU 0.0 cores idle, 6.5 cores avg during run; card 66 W avg, clock avg 2106 MHz, throttled 60% of samples, pkg max 64 C; cancel test: client gave up at 301 ms; shorts sent right after: [1288, 738, 774, 814] ms; prod busy 0.89 of run; size curve 500 ch 359 ms, 2000 ch 676 ms, 8000 ch 743 ms; ~47-token request 155.8 ms median (min 41.9); max |diff| vs baseline 0.0169 (180 values); c8 p50/p90/p99/max 456/1527/21498/21620 ms |
| 2026-12-25 11:56 AM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu; env GGML_SYCL_XMX_MAX_COLS=16384` | 217.2 / 556.4 ms | 2603 ms (10000 ch, 3331 tok) | [3009, 3616, 3958, 4444, 4725] (median 3958) ms | 2.92 | - / 1.55 | 3108 MiB idle, 3119 peak (card min free 969) | load 152.8s; CPU 0.0 cores idle, 5.5 cores avg during run; card 68 W avg, clock avg 2090 MHz, throttled 60% of samples, pkg max 64 C; cancel test: client gave up at 300 ms; shorts sent right after: [3248, 715, 761, 767] ms; prod busy 0.9 of run; short min/p10 148.4/176.8 ms (least-contended); size minima 500 ch 101 ms, 2000 ch 405 ms, 8000 ch 2078 ms; size curve 500 ch 104 ms, 2000 ch 753 ms, 8000 ch 2256 ms; ~47-token request 18.7 ms median (min 18.1); max |diff| vs baseline 0.0169 (180 values); c8 p50/p90/p99/max 1400/20856/23183/23906 ms |
| 2026-12-25 12:02 PM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu; env GGML_SYCL_ENABLE_DNN=0` | 270.0 / 383.4 ms | 818 ms (10000 ch, 3315 tok) | [731, 619, 457, 314, 156] (median 457) ms | 3.29 | - / - | 3108 MiB idle, 3157 peak (card min free 931) | load 156.9s; CPU 0.0 cores idle, 7.6 cores avg during run; card 69 W avg, clock avg 916 MHz, throttled 50% of samples, pkg max 60 C; cancel test: client gave up at 301 ms; shorts sent right after: [1518, 854, 618, 262] ms; prod busy 1.0 of run; short min/p10 161.6/190.9 ms (least-contended); size minima 500 ch 181 ms, 2000 ch 259 ms, 8000 ch 649 ms; size curve 500 ch 183 ms, 2000 ch 278 ms, 8000 ch 685 ms; ~47-token request 55.7 ms median (min 29.0); max |diff| vs baseline 0.0013 (180 values) |
| 2026-12-25 12:06 PM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu; env KMP_BLOCKTIME=0` | 198.5 / 293.8 ms | 893 ms (10000 ch, 3295 tok) | [878, 878, 836, 792, 771] (median 836) ms | 4.52 | - / 3.59 | 3108 MiB idle, 3193 peak (card min free 895) | load 152.1s; CPU 0.0 cores idle, 0.7 cores avg during run; card 70 W avg, clock avg 1972 MHz, throttled 66% of samples, pkg max 61 C; cancel test: client gave up at 303 ms; shorts sent right after: [912, 255, 285, 291] ms; prod busy 0.88 of run; short min/p10 119.9/134.7 ms (least-contended); size minima 500 ch 179 ms, 2000 ch 261 ms, 8000 ch 696 ms; size curve 500 ch 180 ms, 2000 ch 277 ms, 8000 ch 698 ms; ~47-token request 53.3 ms median (min 37.7); max |diff| vs baseline 0.0000 (180 values); c8 p50/p90/p99/max 556/649/21763/21993 ms |
| 2026-12-25 12:11 PM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu; env OMP_WAIT_POLICY=passive` | 275.3 / 466.2 ms | 1663 ms (10000 ch, 3303 tok) | [2257, 2893, 2812, 2676, 2526] (median 2676) ms | 3.08 | - / 3.19 | 3108 MiB idle, 3193 peak (card min free 895) | load 153.0s; CPU 0.0 cores idle, 8.9 cores avg during run; card 67 W avg, clock avg 1972 MHz, throttled 100% of samples, pkg max 62 C; cancel test: client gave up at 300 ms; shorts sent right after: [651, 155, 176, 165] ms; prod busy 1.0 of run; short min/p10 142.3/226.8 ms (least-contended); size minima 500 ch 200 ms, 2000 ch 273 ms, 8000 ch 512 ms; size curve 500 ch 219 ms, 2000 ch 277 ms, 8000 ch 548 ms; ~47-token request 51.8 ms median (min 33.6); max |diff| vs baseline 0.0000 (180 values); c8 p50/p90/p99/max 531/1756/22433/22549 ms |
| 2026-12-25 12:16 PM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu -t 2` | 268.2 / 748.5 ms | 878 ms (10000 ch, 3318 tok) | [847, 839, 807, 768, 730] (median 807) ms | 2.92 | - / 3.52 | 3108 MiB idle, 3193 peak (card min free 895) | load 151.8s; CPU 0.0 cores idle, 1.1 cores avg during run; card 68 W avg, clock avg 1995 MHz, throttled 75% of samples, pkg max 63 C; cancel test: client gave up at 300 ms; shorts sent right after: [906, 276, 289, 274] ms; prod busy 1.0 of run; short min/p10 134.6/161.6 ms (least-contended); size minima 500 ch 202 ms, 2000 ch 265 ms, 8000 ch 706 ms; size curve 500 ch 207 ms, 2000 ch 281 ms, 8000 ch 745 ms; ~47-token request 54.3 ms median (min 37.2); max |diff| vs baseline 0.0000 (180 values); c8 p50/p90/p99/max 546/1314/21695/21892 ms |
| 2026-12-25 12:22 PM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu; env GGML_SYCL_MKL_FA_DIAG=1` | - | 1005 ms (10000 ch, 3332 tok) | [994, 981, 864, 721, 572] (median 864) ms | - | - / - | 3108 MiB idle, 3137 peak (card min free 951) | logs which attention kernel runs; load 155.0s; CPU 0.0 cores idle, 5.4 cores avg during run; prod busy 1.0 of run; size minima 500 ch 163 ms, 2000 ch 277 ms, 8000 ch 690 ms; size curve 500 ch 239 ms, 2000 ch 287 ms, 8000 ch 723 ms |
| 2026-12-25 12:26 PM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu; env GGML_SYCL_FA_ONEDNN=0` | 343.3 / 404.1 ms | 1108 ms (10000 ch, 3328 tok) | [1153, 1247, 1245, 1247, 1285] (median 1247) ms | 2.82 | - / - | 3141 MiB idle, 3322 peak (card min free 766) | load 151.8s; CPU 0.0 cores idle, 8.0 cores avg during run; card 70 W avg, clock avg 1892 MHz, throttled 100% of samples, pkg max 61 C; cancel test: client gave up at 300 ms; shorts sent right after: [1079, 324, 323, 361] ms; prod busy 1.0 of run; short min/p10 249.0/286.1 ms (least-contended); size minima 500 ch 204 ms, 2000 ch 299 ms, 8000 ch 799 ms; size curve 500 ch 214 ms, 2000 ch 326 ms, 8000 ch 826 ms; ~47-token request 55.4 ms median (min 22.9); max |diff| vs baseline 0.0026 (180 values) |
| 2026-12-25 12:30 PM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu; env GGML_SYCL_ENABLE_MKL_FA=0` | 219.0 / 855.4 ms | 992 ms (10000 ch, 3332 tok) | [959, 935, 891, 860, 816] (median 891) ms | 2.71 | - / - | 3108 MiB idle, 3159 peak (card min free 929) | load 158.1s; CPU 0.0 cores idle, 8.6 cores avg during run; card 68 W avg, clock avg 1741 MHz, throttled 100% of samples, pkg max 41 C; cancel test: client gave up at 300 ms; shorts sent right after: [879, 273, 315, 293] ms; prod busy 0.96 of run; short min/p10 138.2/158.3 ms (least-contended); size minima 500 ch 190 ms, 2000 ch 256 ms, 8000 ch 686 ms; size curve 500 ch 230 ms, 2000 ch 257 ms, 8000 ch 705 ms; ~47-token request 57.1 ms median (min 33.3); max |diff| vs baseline 0.0000 (180 values) |
| 2026-12-25 12:34 PM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu; image server-intel-new` | 165.3 / 203.3 ms | 1016 ms (10000 ch, 3336 tok) | [1601, 2231, 2438, 2317, 2160] (median 2231) ms | 5.67 | - / 3.39 | 2906 MiB idle, 2993 peak (card min free 1096) | newer stock image, build 13709; load 163.4s; CPU 0.0 cores idle, 9.3 cores avg during run; card 61 W avg, clock avg 1120 MHz, throttled 60% of samples, pkg max 60 C; cancel test: client gave up at 300 ms; shorts sent right after: [884, 863, 873, 605] ms; prod busy 0.86 of run; short min/p10 132.3/141.1 ms (least-contended); size minima 500 ch 100 ms, 2000 ch 160 ms, 8000 ch 511 ms; size curve 500 ch 104 ms, 2000 ch 169 ms, 8000 ch 694 ms; ~47-token request 19.0 ms median (min 18.7); max |diff| vs baseline 0.0000 (180 values); c8 p50/p90/p99/max 568/1311/21888/22092 ms |
| 2026-12-25 12:39 PM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu --no-mmproj` | 276.9 / 352.9 ms | - | - | 2.9 | - / - | 2544 MiB idle, 2616 peak (card min free 1472) | load 157.2s; CPU 0.0 cores idle, 3.8 cores avg during run; prod busy 1.0 of run; short min/p10 213.0/235.0 ms (least-contended); max |diff| vs baseline 0.0000 (180 values) |
| 2026-12-25 12:44 PM ET | `-b 4096 -ub 4096 -np 8 -c 131072 -kvu` | - | - | - | - | - / - | 3108 MiB idle, 3108 peak (card min free 980) | does -c change memory? (production uses -c 131072); load 161.5s; CPU 0.0 cores idle, 0.8 cores avg during run; prod busy 1.0 of run; ~47-token request 19.8 ms median (min 19.0) |
| 2026-12-25 12:48 PM ET | `-b 4096 -ub 4096 -np 1 -c 16384 -kvu; env GGML_SCHED_DEBUG=2` | 297.2 / 338.4 ms | - | - | 3.32 | - / - | 3108 MiB idle, 3149 peak (card min free 939) | backend assignment check; load 177.2s; CPU 0.0 cores idle, 7.1 cores avg during run; prod busy 1.0 of run; short min/p10 239.2/253.9 ms (least-contended); ~47-token request 52.6 ms median (min 22.3) |
| 2026-12-25 12:52 PM ET | `-b 4096 -ub 4096 -np 8 -c 16384 -kvu` | 162.0 / 227.2 ms | 755 ms (10000 ch, 3343 tok) | [645, 566, 411, 269, 155] (median 411) ms | 5.46 | 3.41 / 3.08 | 3108 MiB idle, 3199 peak (card min free 889) | third run of the test baseline (with least-contended minima); load 163.3s; CPU 0.0 cores idle, 9.4 cores avg during run; card 55 W avg, clock avg 1522 MHz, throttled 100% of samples, pkg max 62 C; cancel test: client gave up at 300 ms; shorts sent right after: [591, 172, 181, 160] ms; prod busy 0.64 of run; short min/p10 124.0/138.7 ms (least-contended); size minima 500 ch 104 ms, 2000 ch 150 ms, 8000 ch 492 ms; size curve 500 ch 121 ms, 2000 ch 152 ms, 8000 ch 504 ms; ~47-token request 19.6 ms median (min 18.2); max |diff| vs baseline 0.0000 (180 values); c4 p50/p90/p99/max 565/633/21995/22317 ms; c8 p50/p90/p99/max 545/1816/22759/23360 ms |
| 2026-12-25 12:58 PM ET | `-b 4096 -ub 4096 -np 1 --no-mmproj; env KMP_BLOCKTIME=0` | 159.5 / 193.5 ms | 702 ms (10000 ch, 3338 tok) | [587, 471, 305, 163, 149] (median 305) ms | 4.89 | 6.27 / 3.53 | 2544 MiB idle, 2633 peak (card min free 1456) | COMBINED: -np 1 + KMP_BLOCKTIME=0 + --no-mmproj, -kvu dropped, default -c; load 161.5s; CPU 0.0 cores idle, 0.7 cores avg during run; card 49 W avg, clock avg 1116 MHz, throttled 57% of samples, pkg max 59 C; cancel test: client gave up at 300 ms; shorts sent right after: [545, 148, 193, 154] ms; prod busy 0.32 of run; short min/p10 121.0/133.5 ms (least-contended); size minima 500 ch 98 ms, 2000 ch 147 ms, 8000 ch 502 ms; size curve 500 ch 98 ms, 2000 ch 150 ms, 8000 ch 509 ms; ~47-token request 18.6 ms median (min 18.0); same state, 8 questions: the usual 2 requests [311, 308, 310, 382, 317] ms, 1 merged request [213, 205, 210, 208, 211] ms, 1 request per question [982, 928, 1136, 988, 999] ms; max |diff| vs baseline 0.0000 (180 values); c4 p50/p90/p99/max 629/676/700/875 ms; c8 p50/p90/p99/max 2263/2365/2424/2429 ms |
| 2026-12-25 01:04 PM ET | `-b 4096 -ub 4096 -np 1 -lv 5; env GGML_SCHED_DEBUG=2` | - | - | - | - | - / - | 3108 MiB idle, 3108 peak (card min free 980) | backend assignment check with -lv 5; load 158.1s; CPU 0.0 cores idle, 0.9 cores avg during run; prod busy 0.86 of run; ~47-token request 57.1 ms median (min 36.0) |
| 2026-12-25 01:08 PM ET | SUMMARY | | | | | | | Scheduler debug (-lv 5): one GPU split per request; only the 4 input-embedding nodes (GET_ROWS x2, DUP, SET_ROWS on token_embd) run on CPU. Memory by `-ub` (with mmproj, build 13559): 2048 = 2,654 MiB, 4096 = 3,108, 8192 = 3,724, 16384 = 5,632 (production); `--no-mmproj` saves 564 MiB; `-c` changes nothing; build 13709 uses ~200 MiB less. Best config found: `-np 1` + env `KMP_BLOCKTIME=0` + `--no-mmproj` (row 12:58 PM). Not recommended: any `GGML_SYCL_XMX_MAX_COLS` above 80 (slower, answers move up to 0.017), `GGML_SYCL_FA_ONEDNN=0` (slower), `-np 2` (still starves), `-ub` below the largest prompt (requests rejected). |


## gds CPU backend, d1-2B w8a8 (2026-12-25 10:50 PM EST)

EPYC 7532, `--backend cpu --backend-opt threads=16`, AVX2 int8 kernel, stage level, one request at a time. The host was
shared throughout (load average 30-45 on 60 logical CPUs from other jobs), so these are floor figures, not a quiet-box rate.

| Requests | Tokens | Device time | Tokens/s | Requests/s |
|---|---|---|---|---|
| dev set, 36 requests (mean 822 tokens) | 29,607 | 116.9 s | 253 | 0.31 |
| eval sample, 119 requests spread over every purpose | 164,502 | 965.0 s | 170 | 0.12 |
| of those: 40 requests up to 512 tokens | | | 247 | median 1.5 s each |
| of those: 65 requests of 513-2,000 tokens | | | 237 | median 3.0 s each |
| of those: 9 requests over 6,000 tokens | | | 132 | median 60 s each |

Earlier, 28 threads with the first build (before the attention rewrite), host less loaded at the start: all 639 eval
requests, 894,837 tokens in 3,523 s = 254 tokens/s; short requests ran at about 400 tokens/s.
For comparison, on record: llama.cpp on this CPU answered about 1 request/s (rejected as too slow for production);
the Python simulation takes a median 7.6 s per request.


## laya, d1-3B, d1-Omni-2B, w8a8, six backend and card pairs (2026-12-27, 7:46 to 8:35 AM EST)

`gds check --requests`, one request at a time, default options, held-out real requests; seconds are device time. B70: beside
the production decider, whose load at the time was not recorded. Cards at their usual power caps.

| Run | laya, 175 requests, 219,979 tokens | d1-Omni-2B, 86 requests, 219,871 tokens | d1-3B, 85 requests, 219,772 tokens |
|---|---|---|---|
| Arc Pro B70, SYCL | 9.6 s, 22,914 tokens/s | 17.3 s, 12,709 tokens/s | 16.5 s, 13,320 tokens/s |
| Arc Pro B70, Vulkan | 9.6 s, 22,914 tokens/s | 25.4 s, 8,656 tokens/s | 38.3 s, 5,738 tokens/s |
| R9700, HIP | 5.9 s, 37,285 tokens/s | 7.5 s, 29,316 tokens/s | 10.9 s, 20,163 tokens/s |
| R9700, Vulkan | 8.4 s, 26,188 tokens/s | 17.3 s, 12,709 tokens/s | 25.3 s, 8,687 tokens/s |
| RTX 4090, CUDA | 8.2 s, 26,827 tokens/s | 8.8 s, 24,985 tokens/s | 13.1 s, 16,776 tokens/s |
| RTX 4090, Vulkan | 9.1 s, 24,174 tokens/s | 24.7 s, 8,902 tokens/s | 36.2 s, 6,071 tokens/s |
| CPU, 16 threads, host busy | 694 s, 317 tokens/s | 1,520 s, 145 tokens/s | 1,748 s, 126 tokens/s |

## d3-mini, w8a8, six backend and card pairs (2026-12-27, 7:15 to 7:38 PM EST)

`gds check --requests`, one request at a time, default options, 60 held-out real requests, 219,654 tokens; seconds are device time.
B70: beside the production decider. Cards at their usual power caps.

| Run | d3-mini |
|---|---|
| Arc Pro B70, SYCL | 40.7 s, 5,397 tokens/s |
| Arc Pro B70, Vulkan | 76.9 s, 2,856 tokens/s |
| R9700, HIP | 30.6 s, 7,178 tokens/s |
| R9700, Vulkan | 78.3 s, 2,805 tokens/s |
| RTX 4090, CUDA | 25.1 s, 8,751 tokens/s |
| RTX 4090, Vulkan | 69.3 s, 3,170 tokens/s |
| CPU, 16 threads, host busy | 3,650 s, 60 tokens/s |

## The models calibrated on 2026-12-28, w8a8, six backend and card pairs (early morning EST)

`gds check --requests`, one request at a time, default options, held-out real requests; tokens a second of device time. B70: beside
the production decider. Cards at their usual power caps; throttling was not watched for. CPU: 12 threads, host busy, the first two on the
whole set, the others on a sample of about 60 answers.

| Model | Tokens | Arc Pro B70, SYCL | Arc Pro B70, Vulkan | R9700, HIP | R9700, Vulkan | RTX 4090, CUDA | RTX 4090, Vulkan | CPU |
|---|---|---|---|---|---|---|---|---|
| laya-multilingual | 219,834 | 47,790 | 42,276 | 78,512 | 53,618 | 70,914 | 44,864 | 933 |
| laya-typed-decisions | 219,797 | 26,482 | 23,137 | 45,791 | 29,702 | 42,269 | 25,264 | 369 |
| d3-edge | 219,654 | 24,138 | 18,304 | 36,609 | 16,271 | 53,574 | 19,969 | 670 |
| d3-lite | 219,654 | 14,644 | 7,522 | 15,469 | 6,367 | 23,619 | 8,416 | 341 |
| d3-nano | 219,654 | 11,561 | 5,780 | 12,410 | 5,267 | 18,774 | 6,423 | 194 |
| gavel-1-nano | 219,654 | 11,561 | 5,765 | 12,480 | 5,242 | 18,774 | 6,460 | 189 |
| pplx v1.3 | 219,746 | 5,347 | 2,843 | 7,158 | 2,799 | 9,006 | 3,185 | 74 |
| gavel-1-flash | 219,746 | 5,295 | 2,854 | 7,205 | 2,799 | 8,861 | 3,162 | 81 |
| pplx v1.2 | 219,863 | 3,804 | 2,516 | 6,602 | 2,636 | 8,266 | 2,790 | 59 |
| THX-02 | 219,863 | 3,804 | 2,516 | 6,563 | 2,633 | 8,173 | 2,794 | 58 |
| Nemotron-3.5-Decision-8B | 159,866 | 3,938 | 2,034 | 7,649 | 2,386 | 6,056 | 2,230 | 46 |
