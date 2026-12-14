| model (loop passes) | eval140 | eval140 d5 | eval_ext600 | CyberMetric-500 | CTI-MCQ-250 | CVE2CWE-100 | ms/token | prefill ms |
|---|---|---|---|---|---|---|---|---|
| a_noloop/n1 | 69.3 (81.8) | 64.3 | 67.5 (81.3) | 79.6 (79.3) | 72.4 (72.3) | 60.0 (58.1) | 52.4 | 69.2 |
| b_loop2/n1 | 65.7 (80.4) | 64.3 | 69.5 (84.3) | 79.4 (79.1) | 74.4 (74.3) | 57.0 (52.7) | 53.06 | 69.9 |
| b_loop2/n2 | 65.7 (80.4) | 64.3 | 69.3 (84.2) | 79.4 (79.1) | 73.2 (73.1) | 57.0 (52.7) | 71.01 | 93.1 |
| base/n1 | 5.7 (18.7) | 7.1 | 4.0 (17.2) | 73.0 (73.4) | 36.4 (36.5) | 0.0 (0.0) | 29.18 | 44.8 |
| c_loop3/n1 | 67.1 (81.2) | 64.3 | 70.7 (84.2) | 80.0 (79.7) | 72.8 (72.7) | 57.0 (55.4) | 53.04 | 69.8 |
| c_loop3/n2 | 67.9 (81.9) | 64.3 | 70.3 (84.0) | 80.4 (80.1) | 72.4 (72.3) | 57.0 (55.4) | 70.63 | 92.2 |
| c_loop3/n3 | 67.9 (82.1) | 64.3 | 70.5 (84.2) | 80.4 (80.1) | 72.4 (72.3) | 57.0 (55.4) | 88.17 | 115.3 |

Synthetic cells: exact-match % (partial-credit %). Benchmarks: accuracy % (accuracy on the clean subset:
items whose question has train 5-gram overlap < 0.5, see overlap.py; 815/850 items).

Paired exact McNemar vs the unlooped twin (only_loop / only_twin, p):

- b_loop2/n1 vs a_noloop/n1: eval140: 5/10 p=0.302; eval_ext600: 33/21 p=0.134; CyberMetric-500: 19/20 p=1; CTI-MCQ-250: 11/6 p=0.332; CVE2CWE-100: 3/6 p=0.508
- b_loop2/n2 vs a_noloop/n1: eval140: 5/10 p=0.302; eval_ext600: 33/22 p=0.177; CyberMetric-500: 19/20 p=1; CTI-MCQ-250: 10/8 p=0.815; CVE2CWE-100: 3/6 p=0.508
- c_loop3/n1 vs a_noloop/n1: eval140: 4/7 p=0.549; eval_ext600: 34/15 p=0.0094; CyberMetric-500: 15/13 p=0.851; CTI-MCQ-250: 8/7 p=1; CVE2CWE-100: 1/4 p=0.375
- c_loop3/n2 vs a_noloop/n1: eval140: 5/7 p=0.774; eval_ext600: 32/15 p=0.0186; CyberMetric-500: 17/13 p=0.585; CTI-MCQ-250: 6/6 p=1; CVE2CWE-100: 1/4 p=0.375
- c_loop3/n3 vs a_noloop/n1: eval140: 5/7 p=0.774; eval_ext600: 32/14 p=0.0114; CyberMetric-500: 17/13 p=0.585; CTI-MCQ-250: 6/6 p=1; CVE2CWE-100: 1/4 p=0.375
