# Front-matter length survey (measurement only)

Measured 2026-12-10 with pymupdf (scripts in the session scratchpad, not in the repo). Our paper was measured on a snapshot of `paper-acl/main.pdf` taken 13:48 (md5 c24083e6...; the file was being rebuilt by someone else during the task, so earlier readings differed slightly).

## Method
- Position of a heading = page + fraction. Two-column: (column + y fraction)/2 within the page body extent; single-column: y fraction. Lengths are differences of positions, in pages (so a two-column column counts half a page). Words are body-text words of lines between two heading positions (headings, margin line numbers and page numbers excluded). Figures and tables are not subtracted: their captions and inner text words are included, and their space is included in the page length.
- Main text = top of page 1 (title, abstract included) to the next heading after the Conclusion (Limitations/References/Acknowledgments). If that gap exceeded 0.6 page (undetected appendix material), the end was capped at conclusion start + 0.5 page: 2505.22618, 2505.24857, 2509.26328, 2511.08923, 2610.05125.
- Intro = section titled Introduction. Bg+RW = sections titled Background/Preliminar*/Related Work that start BEFORE the first results section (RW after results shown in its own column, not summed). Setup+Method = all other numbered sections between Intro and the first results section (includes "Experimental Setup", Method, theory sections).
- First results section = first section after Intro whose title matches experiment/evaluation/result/empirical/RQ (not setup/design/details/implementation/theoretical). Manual overrides: 2611.20693 (sec 4), 2609.34509 (sec 4, empirical analysis; ambiguous), 2610.25835 (sec 3).
- Group A = two-column and 11 pt body (A4 ACL geometry; ours, with line numbers, is review-version). Venue text could not be read from the PDFs, so "ACL-style" is inferred from geometry, not confirmed. B = other two-column (Letter, 10 pt). C = single-column (ICLR/NeurIPS-like).
- Sample: 47 papers + ours (A 13, B 4, C 30), chosen from the 85 local PDFs: dLLM decoding/planner/unmasking/parallel-decoding/sampling empirical or method papers. Excluded: AR speculative decoding, pure theory, serving/systems, surveys/tutorials, model/tech reports, pure training or RL papers. Not in the folder: Xu and Cai (subword boundary conflicts) and Kim et al. (train for the worst, plan for the best); not measured.
- Included from the requested list: Makarov (2611.20693), Hou and Kwok (2607.24306), Fayyaz (2610.25835), Lee and Choi (2610.16516), ParallelBench (2510.04767), Ni et al. (2609.34509), Fast-dLLM (2505.22618), Fast-dLLM v2 (2509.26328).
- Hand verification: raw heading coordinates compared with the detected positions for 2611.20693, 2608.22646, 2607.24306, 2610.31576 and ours (all matched within 0.03 page). Failures: 2610.25835 (affiliation numbers hijacked the numbering; headings set by hand from the page coordinates) and 2610.22099 (no Conclusion: its section 6 Discussion was used as the end). Dropped for failed detection: none after fixes; 2607.08930, 2608.23807 (no headings found) were excluded in the sample step.

## 1. Per paper (pg = pages, w = words, % = share of main text by pages)
| id | grp | main pg | Intro pg / w / % | Bg+RW (before results) pg / w / % | RW after results (pg) | Setup+Method pg / w / % | results start pg | % before |
|---|---|---|---|---|---|---|---|---|
| 2607.24306 | A | 8.4 | 0.8 / 495 / 10 | 0.7 / 525 / 9 | - | 3.5 / 2335 / 42 | 5.3 | 64 |
| 2607.27386 | A | 8.3 | 1.0 / 503 / 12 | 0.5 / 354 / 6 | - | 1.9 / 1160 / 23 | 3.8 | 46 |
| 2608.22274 | A | 8.2 | 1.6 / 1058 / 19 | 0.8 / 573 / 10 | - | 1.9 / 1260 / 23 | 4.5 | 55 |
| 2608.22646 | A | 8.0 | 0.7 / 436 / 9 | 1.3 / 830 / 17 | - | 3.7 / 2152 / 46 | 6.1 | 76 |
| 2608.26574 | A | 8.1 | 1.8 / 1119 / 22 | 0.6 / 403 / 7 | - | 2.6 / 1835 / 33 | 5.3 | 66 |
| 2610.08833 | A | 9.0 | 1.0 / 571 / 11 | 0.5 / 370 / 6 | - | 2.3 / 1496 / 25 | 4.2 | 47 |
| 2610.16516 | A | 8.0 | 1.2 / 832 / 15 | 0.6 / 425 / 7 | 0.5 | 1.6 / 1225 / 20 | 3.7 | 47 |
| 2610.17917 | A | 8.0 | 0.9 / 564 / 12 | 1.5 / 888 / 19 | - | 1.5 / 1022 / 19 | 4.3 | 54 |
| 2610.24795 | A | 8.0 | 0.7 / 544 / 9 | 0.0 / 0 / 0 | 0.6 | 2.3 / 1731 / 29 | 3.7 | 47 |
| 2610.25835 | A | 8.0 | 0.9 / 552 / 12 | 0.0 / 0 / 0 | 0.5 | 0.8 / 573 / 10 | 2.2 | 27 |
| 2610.26040 | A | 8.0 | 1.1 / 544 / 13 | 0.6 / 405 / 7 | - | 1.7 / 1010 / 21 | 3.7 | 46 |
| 2610.31576 | A | 8.0 | 1.2 / 838 / 15 | 0.5 / 338 / 6 | - | 3.6 / 2353 / 45 | 5.7 | 72 |
| 2611.20693 | A | 7.8 | 1.5 / 1059 / 19 | 0.9 / 590 / 11 | 0.6 | 0.7 / 576 / 8 | 3.4 | 44 |
| main | A | 8.0 | 1.2 / 839 / 15 | 0.9 / 761 / 11 | - | 1.4 / 941 / 17 | 3.8 | 47 |
| 2506.19037 | B | 9.1 | 1.3 / 859 / 15 | 0.7 / 588 / 8 | - | 4.4 / 3593 / 48 | 6.8 | 74 |
| 2603.00045 | B | 9.1 | 1.3 / 1012 / 14 | 0.5 / 450 / 6 | 0.5 | 3.3 / 2543 / 36 | 5.7 | 62 |
| 2603.12996 | B | 8.4 | 1.1 / 1068 / 13 | 1.3 / 1177 / 15 | - | 3.1 / 2487 / 37 | 5.8 | 69 |
| 2610.19855 | B | 4.6 | 0.4 / 281 / 9 | 0.4 / 265 / 8 | - | 0.8 / 469 / 18 | 2.4 | 53 |
| 2502.03540 | C | 10.8 | 1.1 / 665 / 10 | 1.2 / 854 / 11 | 0.4 | 3.5 / 2560 / 32 | 6.4 | 59 |
| 2503.00307 | C | 9.0 | 1.2 / 711 / 13 | 0.7 / 478 / 7 | 0.4 | 3.2 / 1781 / 35 | 5.6 | 62 |
| 2505.22618 | C | 11.0 | 1.5 / 874 / 14 | 1.5 / 856 / 13 | 0.8 | 2.9 / 1677 / 27 | 6.4 | 59 |
| 2505.24857 | C | 9.6 | 1.0 / 692 / 10 | 0.8 / 463 / 8 | 0.7 | 3.3 / 1794 / 34 | 5.6 | 58 |
| 2506.00413 | C | 9.3 | 1.5 / 754 / 16 | 1.4 / 746 / 16 | 0.3 | 2.9 / 1633 / 31 | 6.5 | 70 |
| 2508.09192 | C | 9.8 | 1.7 / 803 / 17 | 1.7 / 1199 / 17 | - | 1.7 / 1030 / 17 | 5.9 | 61 |
| 2508.19982 | C | 10.0 | 0.9 / 549 / 9 | 3.0 / 1863 / 30 | - | 2.2 / 1112 / 22 | 6.8 | 68 |
| 2509.22738 | C | 9.0 | 1.7 / 1056 / 19 | 0.3 / 172 / 3 | - | 3.2 / 2020 / 36 | 5.9 | 65 |
| 2509.25188 | C | 9.0 | 1.5 / 928 / 17 | 0.7 / 449 / 8 | - | 3.9 / 2011 / 43 | 6.7 | 74 |
| 2509.26328 | C | 8.4 | 1.4 / 879 / 17 | 0.9 / 668 / 11 | - | 2.4 / 1250 / 29 | 5.2 | 62 |
| 2510.04767 | C | 9.7 | 1.3 / 899 / 13 | 1.2 / 823 / 13 | - | 3.0 / 1994 / 31 | 6.2 | 64 |
| 2510.05725 | C | 9.7 | 1.0 / 754 / 11 | 1.7 / 1181 / 17 | - | 4.2 / 2335 / 43 | 7.4 | 76 |
| 2510.18480 | C | 15.0 | 1.3 / 708 / 9 | 1.5 / 794 / 10 | - | 2.8 / 1449 / 19 | 6.2 | 42 |
| 2511.05563 | C | 9.5 | 1.3 / 761 / 13 | 0.6 / 433 / 6 | 0.5 | 3.2 / 1843 / 34 | 5.7 | 60 |
| 2511.08923 | C | 12.5 | 2.0 / 1171 / 16 | 1.4 / 944 / 11 | - | 3.2 / 2139 / 26 | 7.0 | 56 |
| 2512.09106 | C | 12.1 | 0.9 / 687 / 8 | 1.4 / 831 / 11 | 1.2 | 2.7 / 1738 / 22 | 5.6 | 46 |
| 2607.28166 | C | 9.2 | 1.0 / 658 / 10 | 1.3 / 908 / 14 | - | 2.7 / 1670 / 30 | 5.7 | 62 |
| 2608.05687 | C | 8.6 | 1.2 / 554 / 14 | 0.5 / 322 / 6 | - | 1.7 / 901 / 20 | 4.0 | 47 |
| 2608.11742 | C | 9.4 | 1.3 / 914 / 14 | 1.4 / 778 / 15 | - | 1.8 / 1140 / 19 | 5.2 | 55 |
| 2609.26249 | C | 9.1 | 0.5 / 290 / 5 | 0.0 / 0 / 0 | - | 5.7 / 3603 / 62 | 6.9 | 75 |
| 2609.33355 | C | 9.1 | 0.8 / 540 / 9 | 0.6 / 413 / 6 | - | 3.7 / 1875 / 40 | 5.6 | 61 |
| 2609.34509 | C | 9.3 | 1.2 / 854 / 13 | 1.0 / 637 / 11 | - | 0.9 / 563 / 9 | 3.7 | 40 |
| 2609.36452 | C | 9.0 | 1.7 / 1101 / 19 | 0.0 / 0 / 0 | 0.5 | 3.1 / 1801 / 35 | 5.4 | 60 |
| 2610.00499 | C | 9.4 | 1.7 / 1240 / 18 | 0.3 / 238 / 4 | 0.2 | 3.7 / 2523 / 39 | 6.3 | 67 |
| 2610.05125 | C | 9.3 | 1.1 / 798 / 12 | 2.1 / 1219 / 22 | - | 2.9 / 1686 / 31 | 6.7 | 72 |
| 2610.19510 | C | 10.6 | 1.8 / 875 / 17 | 1.3 / 753 / 13 | 0.6 | 1.6 / 1044 / 15 | 5.3 | 50 |
| 2610.22099 | C | 9.1 | 0.9 / 532 / 10 | 1.2 / 632 / 14 | 0.9 | 2.0 / 1190 / 22 | 4.6 | 51 |
| 2610.30744 | C | 9.1 | 1.5 / 749 / 16 | 1.1 / 730 / 12 | - | 3.1 / 1862 / 34 | 6.2 | 68 |
| 2610.31120 | C | 9.3 | 1.1 / 544 / 12 | 0.8 / 424 / 8 | - | 3.1 / 1711 / 33 | 5.5 | 59 |
| 2610.35804 | C | 9.3 | 1.5 / 1068 / 16 | 1.3 / 784 / 15 | - | 2.7 / 1542 / 29 | 6.0 | 65 |

## 2. Group statistics (mean / median / range)
| Measure | A: ACL-style n=13 (ours excluded) | B: other two-col n=4 | C: single-col n=30 | B+C n=34 |
|---|---|---|---|---|
| Main text, pages | 8.1 / 8.0 / 7.8-9.0 | 7.8 / 8.7 / 4.6-9.1 | 9.8 / 9.3 / 8.4-15.0 | 9.6 / 9.3 / 4.6-15.0 |
| Intro, pages | 1.1 / 1.0 / 0.7-1.8 | 1.0 / 1.2 / 0.4-1.3 | 1.3 / 1.3 / 0.5-2.0 | 1.3 / 1.3 / 0.4-2.0 |
| Intro, words | 701 / 564 / 436-1119 | 805 / 936 / 281-1068 | 787 / 758 / 290-1240 | 789 / 780 / 281-1240 |
| Intro, share % | 13.7 / 11.8 / 8.7-22.1 | 12.8 / 13.7 / 9.1-14.5 | 13.2 / 13.3 / 5.2-19.1 | 13.1 / 13.4 / 5.2-19.1 |
| Bg+RW before results, pages | 0.7 / 0.6 / 0.0-1.5 | 0.7 / 0.6 / 0.4-1.3 | 1.1 / 1.2 / 0.0-3.0 | 1.0 / 1.1 / 0.0-3.0 |
| Bg+RW before results, words | 439 / 405 / 0-888 | 620 / 519 / 265-1177 | 686 / 738 / 0-1863 | 679 / 699 / 0-1863 |
| Bg+RW before results, share % | 8.1 / 7.4 / 0.0-18.8 | 9.2 / 7.7 / 6.0-15.4 | 11.0 / 11.1 / 0.0-30.1 | 10.8 / 10.9 / 0.0-30.1 |
| Setup+Method, pages | 2.2 / 1.9 / 0.7-3.7 | 2.9 / 3.2 / 0.8-4.4 | 2.9 / 3.0 / 0.9-5.7 | 2.9 / 3.0 / 0.8-5.7 |
| Setup+Method, words | 1441 / 1260 / 573-2353 | 2273 / 2515 / 469-3593 | 1716 / 1725 / 563-3603 | 1781 / 1760 / 469-3603 |
| Setup+Method, share % | 26.4 / 23.0 / 8.4-46.0 | 34.9 / 36.4 / 18.4-48.3 | 30.0 / 30.8 / 9.5-62.5 | 30.6 / 31.3 / 9.5-62.5 |
| Results start, page | 4.3 / 4.2 / 2.2-6.1 | 5.2 / 5.8 / 2.4-6.8 | 5.9 / 5.9 / 3.7-7.4 | 5.8 / 5.9 / 2.4-7.4 |
| Main text before results, % | 53.0 / 47.0 / 27.0-75.8 | 64.8 / 66.0 / 52.6-74.5 | 60.5 / 60.9 / 39.8-76.2 | 61.0 / 61.5 / 39.8-76.2 |

Related Work placement (papers with a RW section): A 8 before results, 4 after (1 has no RW section); B 2 before, 1 after (1 none); C 16 before, 11 after (3 none). Counting Bg+RW wherever it sits: A median 0.6 pg, B+C median 1.3 pg.

## 3. Our paper (`main.pdf` snapshot, main text 8.0 pages, 5954 words)
- Section 1 Introduction: 1.2 pg, 839 w, 15%.
- Section 2 Background and Related Work (one section, before results): 0.9 pg, 761 w, 11%.
- Section 3 Experimental Setup: 1.4 pg, 941 w, 17%. We have no separate Method section; method-like material sits inside the RQ sections and is not counted here.
- First results: Section 4 (RQ1), starts at page 3.8; 47% of the main text precedes it.

## 4. Comparison
Against A (n=13, count of A papers with a larger value in brackets): Intro is within the range, above the median in pages 1.2 vs 1.0 (4 larger), words 839 vs 564 (3 larger), share 15% vs 11.8% (4 larger). Bg+RW is within the range and above the median: 0.9 pg vs 0.6 (3 larger), 761 w vs 405 (2 larger; maximum 888), share 11% vs 7.4% (3 larger). Setup is within the range and below the median: 1.4 pg vs 1.9 (11 larger), 941 w vs 1260 (11 larger), 17% vs 23% (11 larger). Results start at 3.8 pg vs median 4.2 (8 larger), share 47% vs median 47% (6 larger): at the median.
Against B+C by share (n=34): Intro 15% vs 13.4% median (11 larger); Bg+RW 11% vs 10.9% median (16 larger); Setup 17% vs 31.3% median (32 larger); results start share 47% vs 61.5% median (30 larger), so results start earlier than most of the rest.
Net reading: the Intro and Bg+RW are in the upper half of the ACL-style group but inside its range; Setup is short and results start at the group median. The later results start of B and C comes mostly from longer Method sections, not longer front matter.

## Limits
- Group A is inferred from geometry and not verified as ACL venues; n=13, and most are arXiv versions that may exceed the 8-page limit slightly (main text 7.8-9.0 pg).
- Method papers have a Method section that analysis papers like ours lack; our "Setup" is not comparable to their Method.
- Related Work after the results (about a third of papers) is excluded from the before-results sum, so those papers' Bg+RW is understated there; sums including it are in section 2.
- Share uses the whole main text including title and abstract on page 1; two-column page fractions are approximate (a heading's y position inside a column), about 0.03 page.
- 2609.34509 and 2610.31576 (a "revisiting" analysis section before Experiments) have ambiguous results starts. A different cut changes only those rows.
- Figures and tables are included in section lengths; papers with big figures in the front matter look longer in pages than in words.
