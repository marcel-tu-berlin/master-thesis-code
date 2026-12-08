# Paired cross-family results by evaluation target

[Return to the findings and success matrices](cross_family_transfer_one_seed_findings.md).

Each target uses the same 200 questions for every policy. A source row names the training family. In a contrast, subtract the second policy from the first. E0 is the untrained model. Specialist means the target-trained model in the same arm as the transferred model.

Success differences are in percentage points on all 200 questions. Joint gives the number both policies solved out of 200. Token columns show the median within-question difference and the median within-question percentage change relative to the second policy, each on those joint successes. Brackets give unadjusted 95% paired bootstrap intervals (20,000 draws, RNG seed 0). A single joint success yields a point interval, which reflects the single observation. When many paired token differences coincide, the bootstrap interval can also collapse to a point with several joint successes. Zero joint successes give no estimate. The same calculations apply to the separately labeled scoring sensitivities.

## Tables target

### Native success and stops

Each stop column gives an episode count. Environment completion includes both successful and unsuccessful terminal outcomes.

| Training family | Arm | Native / 200 | Environment done | No tool call | Generation cap | Turn limit |
| --- | --- | --- | --- | --- | --- | --- |
| Base | E0 | 69 | 97 | 12 | 91 | 0 |
| Tables | E1 | 197 | 199 | 0 | 1 | 0 |
| Tables | E2 | 192 | 200 | 0 | 0 | 0 |
| Tables | Placebo | 191 | 195 | 0 | 5 | 0 |
| Inbox | E1 | 116 | 137 | 6 | 57 | 0 |
| Inbox | E2 | 2 | 92 | 27 | 6 | 75 |
| Inbox | Placebo | 79 | 104 | 0 | 96 | 0 |
| Checkboxes | E1 | 28 | 75 | 6 | 119 | 0 |
| Checkboxes | E2 | 11 | 156 | 28 | 13 | 3 |
| Checkboxes | Placebo | 39 | 77 | 7 | 116 | 0 |
| Tic-tac-toe | E1 | 66 | 130 | 0 | 69 | 1 |
| Tic-tac-toe | E2 | 37 | 45 | 2 | 153 | 0 |
| Tic-tac-toe | Placebo | 25 | 27 | 0 | 173 | 0 |
| Tabs | E1 | 21 | 187 | 0 | 13 | 0 |
| Tabs | E2 | 50 | 103 | 45 | 52 | 0 |
| Tabs | Placebo | 90 | 145 | 46 | 8 | 1 |

### Native paired comparisons

| Training family | Contrast | Success, pp [95%] | Joint / 200 | Assistant tokens [95%] | Token change, % [95%] |
| --- | --- | --- | --- | --- | --- |
| Tables | E2 minus E1 | -2.5 [-5, 0] | 191 | -1566 [-1709, -1463] | -92 [-92.4, -91.4] |
| Tables | E2 minus Placebo | 0.5 [-2.5, 3.5] | 187 | -1192 [-1273, -1102] | -89.3 [-90.2, -88.8] |
| Tables | Placebo minus E1 | -3 [-6, 0] | 189 | -379 [-506, -199] | -22.4 [-28.6, -12.4] |
| Tables | E1 minus E0 | 64 [57, 71] | 68 | -244.5 [-354.5, 41] | -12 [-19.1, 2.9] |
| Tables | E2 minus E0 | 61.5 [54.5, 68.5] | 68 | -1627 [-2105.5, -1296] | -92.9 [-94.2, -91.3] |
| Tables | Placebo minus E0 | 61 [54, 68] | 68 | -486.5 [-961, -267] | -28.4 [-41.7, -14.6] |
| Inbox | E2 minus E1 | -57 [-64, -50] | 2 | -491.5 [-591, -392] | -31.4 [-32, -30.7] |
| Inbox | E2 minus Placebo | -38.5 [-45.5, -31.5] | 2 | 509 [215, 803] | 93.1 [34.8, 151.5] |
| Inbox | Placebo minus E1 | -18.5 [-27, -10] | 56 | -437.5 [-788.5, -277.5] | -36.3 [-48.2, -13.6] |
| Inbox | E1 minus E0 | 23.5 [14, 33] | 42 | 325.5 [-205.5, 682] | 21 [-9.6, 58.5] |
| Inbox | E1 minus specialist | -40.5 [-47.5, -33.5] | 116 | 225 [103, 453] | 15.1 [5.7, 28] |
| Inbox | E2 minus E0 | -33.5 [-40, -27] | 1 | 126 [126, 126] | 17.8 [17.8, 17.8] |
| Inbox | E2 minus specialist | -95 [-98, -92] | 2 | 971.5 [689, 1254] | 1032.9 [478.5, 1587.3] |
| Inbox | Placebo minus E0 | 5 [-4, 14] | 34 | -391.5 [-708, -88] | -30.1 [-39.6, -11.4] |
| Inbox | Placebo minus specialist | -56 [-63, -49] | 79 | -215 [-414, 207] | -20 [-30.1, 11.8] |
| Checkboxes | E2 minus E1 | -8.5 [-13.5, -3.5] | 5 | -803 [-973, -220] | -36 [-61.6, -16.9] |
| Checkboxes | E2 minus Placebo | -14 [-19.5, -8.5] | 7 | -1760 [-2392, -707] | -68.6 [-80.3, -46.5] |
| Checkboxes | Placebo minus E1 | 5.5 [-1.5, 12.5] | 8 | -66.5 [-747, 787] | -2.3 [-62.4, 43.7] |
| Checkboxes | E1 minus E0 | -20.5 [-28, -13] | 15 | 338 [-598, 947] | 24.5 [-19.3, 183.6] |
| Checkboxes | E1 minus specialist | -84.5 [-89.5, -79.5] | 28 | 369.5 [19, 1183.5] | 20.6 [1.3, 65] |
| Checkboxes | E2 minus E0 | -29 [-36.5, -22] | 4 | -382.5 [-916, 621] | -17.3 [-60.2, 135.6] |
| Checkboxes | E2 minus specialist | -90.5 [-94.5, -86] | 11 | 565 [408, 655] | 374.3 [289.4, 433.8] |
| Checkboxes | Placebo minus E0 | -15 [-23, -7] | 19 | 388 [-81, 857] | 26.7 [-6.2, 84.7] |
| Checkboxes | Placebo minus specialist | -76 [-82, -70] | 39 | 354 [-10, 809] | 21.8 [-0.8, 70.9] |
| Tic-tac-toe | E2 minus E1 | -14.5 [-22.5, -6.5] | 18 | -178.5 [-371, 581] | -13.6 [-22.3, 40.1] |
| Tic-tac-toe | E2 minus Placebo | 6 [-1, 13] | 6 | -1214.5 [-2218, 128.5] | -47.8 [-74.1, 8.5] |
| Tic-tac-toe | Placebo minus E1 | -20.5 [-28, -13] | 12 | 1572 [694.5, 1941] | 113.3 [44.9, 220.2] |
| Tic-tac-toe | E1 minus E0 | -1.5 [-10, 7] | 28 | -154.5 [-656.5, 105] | -12.7 [-22.7, 7.4] |
| Tic-tac-toe | E1 minus specialist | -65.5 [-72, -59] | 66 | -111.5 [-430, 241] | -6.8 [-21.6, 16.7] |
| Tic-tac-toe | E2 minus E0 | -16 [-24, -8] | 16 | 39.5 [-685.5, 491] | 2.7 [-44.8, 56.6] |
| Tic-tac-toe | E2 minus specialist | -77.5 [-83, -71.5] | 36 | 1354 [1031, 1671.5] | 1081.5 [723.3, 1325.6] |
| Tic-tac-toe | Placebo minus E0 | -22 [-29.5, -14.5] | 13 | 1509 [662, 2022] | 89.3 [32.4, 168.8] |
| Tic-tac-toe | Placebo minus specialist | -83 [-88, -77.5] | 25 | 1863 [1353, 2323] | 138.6 [86.4, 230.2] |
| Tabs | E2 minus E1 | 14.5 [7.5, 21.5] | 8 | -341 [-943, 64] | -18.7 [-41.6, 6.3] |
| Tabs | E2 minus Placebo | -20 [-28.5, -11.5] | 29 | 1038 [845, 1206] | 164.7 [121.7, 196.5] |
| Tabs | Placebo minus E1 | 34.5 [27, 42] | 15 | -1240 [-1462, -843] | -73.3 [-76, -54.2] |
| Tabs | E1 minus E0 | -24 [-31.5, -17] | 12 | -53.5 [-1387.5, 1218] | -4.1 [-42.8, 122.4] |
| Tabs | E1 minus specialist | -88 [-92.5, -83] | 20 | 312 [60, 540] | 21.7 [3.6, 36.5] |
| Tabs | E2 minus E0 | -9.5 [-18, -0.5] | 19 | -93 [-1320, 700] | -7.3 [-43.8, 63.8] |
| Tabs | E2 minus specialist | -71 [-77, -64.5] | 50 | 1612.5 [1388.5, 1752] | 1132.2 [998.8, 1308] |
| Tabs | Placebo minus E0 | 10.5 [1, 20] | 33 | -914 [-1414, -564] | -65.8 [-69.3, -48.9] |
| Tabs | Placebo minus specialist | -50.5 [-58, -42.5] | 85 | -629 [-848, -494] | -50.4 [-58.9, -40.8] |

## Inbox target

### Native success and stops

Each stop column gives an episode count. Environment completion includes both successful and unsuccessful terminal outcomes.

| Training family | Arm | Native / 200 | Environment done | No tool call | Generation cap | Turn limit |
| --- | --- | --- | --- | --- | --- | --- |
| Base | E0 | 113 | 134 | 8 | 58 | 0 |
| Tables | E1 | 85 | 90 | 1 | 109 | 0 |
| Tables | E2 | 98 | 140 | 16 | 44 | 0 |
| Tables | Placebo | 101 | 138 | 2 | 60 | 0 |
| Inbox | E1 | 199 | 199 | 0 | 1 | 0 |
| Inbox | E2 | 168 | 170 | 21 | 1 | 8 |
| Inbox | Placebo | 189 | 189 | 1 | 10 | 0 |
| Checkboxes | E1 | 104 | 124 | 0 | 76 | 0 |
| Checkboxes | E2 | 90 | 91 | 54 | 55 | 0 |
| Checkboxes | Placebo | 87 | 101 | 4 | 95 | 0 |
| Tic-tac-toe | E1 | 90 | 95 | 39 | 66 | 0 |
| Tic-tac-toe | E2 | 113 | 142 | 2 | 56 | 0 |
| Tic-tac-toe | Placebo | 59 | 59 | 1 | 140 | 0 |
| Tabs | E1 | 125 | 145 | 3 | 52 | 0 |
| Tabs | E2 | 145 | 170 | 9 | 21 | 0 |
| Tabs | Placebo | 95 | 117 | 47 | 36 | 0 |

### Native paired comparisons

| Training family | Contrast | Success, pp [95%] | Joint / 200 | Assistant tokens [95%] | Token change, % [95%] |
| --- | --- | --- | --- | --- | --- |
| Tables | E2 minus E1 | 6.5 [1, 12] | 75 | -1598 [-1864, -1260] | -84.4 [-88.6, -82.1] |
| Tables | E2 minus Placebo | -1.5 [-9, 6] | 69 | -674 [-949, -596] | -76.9 [-79, -71] |
| Tables | Placebo minus E1 | 8 [0, 16.5] | 57 | -733 [-1090, -573] | -50.5 [-57.1, -36] |
| Tables | E1 minus E0 | -14 [-20.5, -7.5] | 76 | 395.5 [-8, 664] | 21.7 [-0.2, 51.1] |
| Tables | E1 minus specialist | -57 [-64, -50] | 85 | 635 [307, 892] | 56.6 [31.3, 81.3] |
| Tables | E2 minus E0 | -7.5 [-14, -1.5] | 84 | -1072 [-1200, -992.5] | -82.5 [-83.9, -78.4] |
| Tables | E2 minus specialist | -35 [-42, -28] | 96 | 10 [-3, 17] | 4.4 [-1.5, 9.6] |
| Tables | Placebo minus E0 | -6 [-14, 2] | 71 | -430 [-610, -1] | -23.5 [-37.1, -0] |
| Tables | Placebo minus specialist | -44 [-51, -36.5] | 98 | 651.5 [480, 785.5] | 120.3 [91.3, 196.6] |
| Inbox | E2 minus E1 | -15.5 [-20.5, -10.5] | 168 | -1029 [-1093, -937.5] | -74.4 [-76.7, -72.7] |
| Inbox | E2 minus Placebo | -10.5 [-16, -5] | 162 | -220 [-392, -123] | -44.2 [-52.2, -37.2] |
| Inbox | Placebo minus E1 | -5 [-8, -2] | 189 | -487 [-561, -400] | -45.1 [-54.9, -36.6] |
| Inbox | E1 minus E0 | 43 [36, 50] | 113 | -358 [-498, -152] | -23 [-31, -11.4] |
| Inbox | E2 minus E0 | 27.5 [20.5, 34.5] | 107 | -1187 [-1406, -1075] | -83.9 [-85.6, -81.5] |
| Inbox | Placebo minus E0 | 38 [31, 45] | 111 | -938 [-1011, -804] | -68.2 [-74.5, -54.2] |
| Checkboxes | E2 minus E1 | -7 [-12, -2] | 83 | -1152 [-1287, -1055] | -80.1 [-81.9, -77.5] |
| Checkboxes | E2 minus Placebo | 1.5 [-5, 8] | 67 | -1375 [-1452, -1162] | -83.1 [-84.8, -80.4] |
| Checkboxes | Placebo minus E1 | -8.5 [-15.5, -2] | 71 | 118 [-99, 240] | 7.7 [-6.5, 15.1] |
| Checkboxes | E1 minus E0 | -4.5 [-10.5, 1.5] | 88 | 302.5 [71, 377] | 21.2 [7.2, 32.5] |
| Checkboxes | E1 minus specialist | -47.5 [-54.5, -40.5] | 104 | 604 [434, 681] | 56.8 [39.4, 67.4] |
| Checkboxes | E2 minus E0 | -11.5 [-17.5, -5.5] | 82 | -986 [-1067.5, -917.5] | -78.6 [-80.8, -76.8] |
| Checkboxes | E2 minus specialist | -39 [-46, -32.5] | 90 | 80 [63, 94.5] | 39.2 [30.6, 47.6] |
| Checkboxes | Placebo minus E0 | -13 [-20.5, -5.5] | 68 | 393.5 [93, 633] | 29.7 [6.5, 58.9] |
| Checkboxes | Placebo minus specialist | -51 [-58, -43.5] | 85 | 1180 [1071, 1329] | 401 [297.5, 451] |
| Tic-tac-toe | E2 minus E1 | 11.5 [5.5, 17.5] | 82 | 758 [613.5, 882] | 191.8 [125.9, 230.6] |
| Tic-tac-toe | E2 minus Placebo | 27 [20, 34] | 53 | -684 [-1033, -521] | -34.5 [-44.9, -28.6] |
| Tic-tac-toe | Placebo minus E1 | -15.5 [-21.5, -10] | 55 | 1510 [1364, 1812] | 378.4 [240.7, 481.8] |
| Tic-tac-toe | E1 minus E0 | -11.5 [-17.5, -5.5] | 82 | -756.5 [-918, -614.5] | -63 [-69.7, -55.5] |
| Tic-tac-toe | E1 minus specialist | -54.5 [-61.5, -47.5] | 90 | -439 [-533.5, -344.5] | -50.7 [-57.3, -42.2] |
| Tic-tac-toe | E2 minus E0 | 0 [-7, 7] | 86 | -27.5 [-269.5, 75.5] | -1.8 [-14.9, 7.5] |
| Tic-tac-toe | E2 minus specialist | -27.5 [-34.5, -20.5] | 106 | 1068.5 [986, 1182.5] | 482 [435.3, 534.5] |
| Tic-tac-toe | Placebo minus E0 | -27 [-33.5, -20.5] | 55 | 865 [735, 1072] | 70.1 [52.6, 88.1] |
| Tic-tac-toe | Placebo minus specialist | -65 [-71.5, -58.5] | 59 | 1851 [1525, 1976] | 660.2 [545.7, 742.5] |
| Tabs | E2 minus E1 | 10 [3, 17] | 110 | 460.5 [339, 666.5] | 120.2 [90.6, 168] |
| Tabs | E2 minus Placebo | 25 [18, 32.5] | 87 | 684 [514, 895] | 266.9 [214.4, 358.7] |
| Tabs | Placebo minus E1 | -15 [-22, -8] | 83 | -74 [-104, -33] | -23.8 [-30.1, -15.6] |
| Tabs | E1 minus E0 | 6 [-0.5, 13] | 95 | -896 [-969, -716] | -68.1 [-75.2, -63.3] |
| Tabs | E1 minus specialist | -37 [-43.5, -30.5] | 125 | -478 [-590, -372] | -58.8 [-64, -47.8] |
| Tabs | E2 minus E0 | 16 [9, 23] | 101 | -279 [-596, -59] | -22.6 [-37.4, -7.2] |
| Tabs | E2 minus specialist | -11.5 [-18, -5.5] | 135 | 905 [797, 982] | 301.5 [270.3, 357.6] |
| Tabs | Placebo minus E0 | -9 [-15.5, -3] | 83 | -958 [-1094, -767] | -78.2 [-83.3, -70.7] |
| Tabs | Placebo minus specialist | -47 [-54, -40] | 94 | -29 [-66, -12.5] | -10.7 [-18.3, -5.1] |

## Checkboxes target

### Native success and stops

Each stop column gives an episode count. Environment completion includes both successful and unsuccessful terminal outcomes.

| Training family | Arm | Native / 200 | Environment done | No tool call | Generation cap | Turn limit |
| --- | --- | --- | --- | --- | --- | --- |
| Base | E0 | 127 | 186 | 1 | 13 | 0 |
| Tables | E1 | 142 | 178 | 0 | 22 | 0 |
| Tables | E2 | 117 | 180 | 0 | 11 | 9 |
| Tables | Placebo | 149 | 182 | 1 | 17 | 0 |
| Inbox | E1 | 107 | 194 | 0 | 6 | 0 |
| Inbox | E2 | 95 | 140 | 24 | 14 | 22 |
| Inbox | Placebo | 113 | 167 | 0 | 33 | 0 |
| Checkboxes | E1 | 193 | 199 | 0 | 1 | 0 |
| Checkboxes | E2 | 184 | 199 | 0 | 1 | 0 |
| Checkboxes | Placebo | 186 | 199 | 0 | 1 | 0 |
| Tic-tac-toe | E1 | 73 | 170 | 3 | 25 | 2 |
| Tic-tac-toe | E2 | 143 | 158 | 0 | 42 | 0 |
| Tic-tac-toe | Placebo | 126 | 180 | 1 | 19 | 0 |
| Tabs | E1 | 85 | 191 | 1 | 8 | 0 |
| Tabs | E2 | 142 | 187 | 5 | 8 | 0 |
| Tabs | Placebo | 63 | 178 | 8 | 13 | 1 |

### Native paired comparisons

| Training family | Contrast | Success, pp [95%] | Joint / 200 | Assistant tokens [95%] | Token change, % [95%] |
| --- | --- | --- | --- | --- | --- |
| Tables | E2 minus E1 | -12.5 [-21, -3.5] | 88 | -2129.5 [-2369.5, -1854.5] | -90.4 [-90.9, -89.2] |
| Tables | E2 minus Placebo | -16 [-24.5, -7] | 91 | -1586 [-1836, -1284] | -86.8 [-88.2, -85.4] |
| Tables | Placebo minus E1 | 3.5 [-5, 12] | 107 | -460 [-677, -222] | -23.9 [-30.5, -16.4] |
| Tables | E1 minus E0 | 7.5 [-0.5, 16] | 99 | 1027 [886, 1250] | 90.8 [70.7, 107] |
| Tables | E1 minus specialist | -25.5 [-32, -19] | 138 | 1306.5 [1163, 1489] | 124.5 [109.3, 136] |
| Tables | E2 minus E0 | -5 [-14.5, 4.5] | 75 | -966 [-1056, -828] | -79.9 [-82.7, -78.2] |
| Tables | E2 minus specialist | -33.5 [-41.5, -25.5] | 106 | -371 [-490, -270.5] | -61.6 [-69.7, -54.7] |
| Tables | Placebo minus E0 | 11 [2.5, 19.5] | 100 | 552.5 [310, 758] | 45.5 [29.3, 58.9] |
| Tables | Placebo minus specialist | -18.5 [-25.5, -11.5] | 139 | 805 [646, 980] | 112.9 [86.6, 136.6] |
| Inbox | E2 minus E1 | -6 [-14.5, 2.5] | 62 | -1019.5 [-1167, -727] | -70.7 [-75.1, -64.6] |
| Inbox | E2 minus Placebo | -9 [-18.5, 0] | 58 | -412 [-599, -238] | -53 [-58.3, -43.9] |
| Inbox | Placebo minus E1 | 3 [-5, 11.5] | 75 | -500 [-685, -301] | -43.3 [-54.1, -29.9] |
| Inbox | E1 minus E0 | -10 [-19, -1] | 76 | 330 [48, 529] | 32.3 [3.7, 50.9] |
| Inbox | E1 minus specialist | -43 [-50.5, -35.5] | 101 | 370 [273, 620] | 43.3 [26.1, 63.7] |
| Inbox | E2 minus E0 | -16 [-24.5, -7.5] | 70 | -700.5 [-843.5, -510.5] | -58.6 [-64.7, -51.3] |
| Inbox | E2 minus specialist | -44.5 [-52, -37] | 90 | -70 [-144, -7] | -19.4 [-26.5, -2] |
| Inbox | Placebo minus E0 | -7 [-15.5, 2] | 80 | -75 [-250, 40] | -8.4 [-28.4, 6.5] |
| Inbox | Placebo minus specialist | -36.5 [-44.5, -28.5] | 103 | 161 [99, 266] | 32.1 [13.2, 55.8] |
| Checkboxes | E2 minus E1 | -4.5 [-9, 0] | 177 | -351 [-401, -294] | -39.7 [-46.4, -32.6] |
| Checkboxes | E2 minus Placebo | -1 [-6, 4] | 172 | -166.5 [-270.5, -76] | -25.5 [-32.8, -15.2] |
| Checkboxes | Placebo minus E1 | -3.5 [-8, 1] | 179 | -173 [-251, -128] | -22.4 [-28.2, -14] |
| Checkboxes | E1 minus E0 | 33 [26, 40] | 123 | -197 [-256, -72] | -15.2 [-21.3, -6.2] |
| Checkboxes | E2 minus E0 | 28.5 [21, 36] | 117 | -442 [-569, -351] | -50.2 [-53.1, -40.2] |
| Checkboxes | Placebo minus E0 | 29.5 [22.5, 36.5] | 121 | -295 [-410, -211] | -29.9 [-38.7, -26.3] |
| Tic-tac-toe | E2 minus E1 | 35 [26.5, 43.5] | 58 | 392.5 [269.5, 625] | 69.1 [47.6, 92.7] |
| Tic-tac-toe | E2 minus Placebo | 8.5 [-0.5, 17.5] | 92 | -371.5 [-668.5, -209] | -19.8 [-31.7, -9.3] |
| Tic-tac-toe | Placebo minus E1 | 26.5 [16.5, 36.5] | 41 | 1170 [950, 1468] | 164 [114.1, 210.2] |
| Tic-tac-toe | E1 minus E0 | -27 [-35.5, -18] | 52 | -114.5 [-331, -30.5] | -16.8 [-34.2, -3.2] |
| Tic-tac-toe | E1 minus specialist | -60 [-67, -52.5] | 69 | -68 [-233, 66] | -9.2 [-26, 10.3] |
| Tic-tac-toe | E2 minus E0 | 8 [-1, 17] | 94 | 204.5 [75, 410] | 22.8 [5.7, 44.3] |
| Tic-tac-toe | E2 minus specialist | -20.5 [-27, -14] | 137 | 747 [615, 922] | 165.4 [124, 195.5] |
| Tic-tac-toe | Placebo minus E0 | -0.5 [-9.5, 8.5] | 82 | 985 [691, 1191] | 75.6 [56.3, 93] |
| Tic-tac-toe | Placebo minus specialist | -30 [-37.5, -22.5] | 118 | 1253 [982, 1486] | 121.5 [92.8, 163.4] |
| Tabs | E2 minus E1 | 28.5 [20.5, 36.5] | 72 | 143 [35.5, 256.5] | 25.8 [5.8, 39.2] |
| Tabs | E2 minus Placebo | 39.5 [31.5, 47.5] | 55 | 366 [198, 490] | 119.4 [79.5, 182.9] |
| Tabs | Placebo minus E1 | -11 [-17.5, -5] | 52 | -238.5 [-334, -127.5] | -40.1 [-53.4, -30.4] |
| Tabs | E1 minus E0 | -21 [-29, -12.5] | 66 | -194.5 [-297.5, -150] | -24.8 [-33.4, -17.1] |
| Tabs | E1 minus specialist | -54 [-61.5, -46.5] | 81 | -111 [-215, 59] | -18.1 [-32.4, 5.7] |
| Tabs | E2 minus E0 | 7.5 [-1.5, 16.5] | 91 | -71 [-285, 24] | -6.9 [-25.1, 1.9] |
| Tabs | E2 minus specialist | -21 [-28, -14.5] | 135 | 317 [235, 406] | 63.6 [41.8, 83.8] |
| Tabs | Placebo minus E0 | -32 [-40, -24] | 50 | -514.5 [-715, -314.5] | -62.4 [-70.3, -54.9] |
| Tabs | Placebo minus specialist | -61.5 [-68.5, -54.5] | 60 | -88.5 [-213, -8] | -24.6 [-42, -3.2] |

### Exact checkbox goal

Exact completion requires all and only the requested boxes on submission.

| Training family | Arm | Native / 200 | Exact / 200 |
| --- | --- | --- | --- |
| Base | E0 | 127 | 47 |
| Tables | E1 | 142 | 70 |
| Tables | E2 | 117 | 25 |
| Tables | Placebo | 149 | 60 |
| Inbox | E1 | 107 | 55 |
| Inbox | E2 | 95 | 34 |
| Inbox | Placebo | 113 | 50 |
| Checkboxes | E1 | 193 | 134 |
| Checkboxes | E2 | 184 | 96 |
| Checkboxes | Placebo | 186 | 142 |
| Tic-tac-toe | E1 | 73 | 25 |
| Tic-tac-toe | E2 | 143 | 61 |
| Tic-tac-toe | Placebo | 126 | 28 |
| Tabs | E1 | 85 | 13 |
| Tabs | E2 | 142 | 60 |
| Tabs | Placebo | 63 | 4 |

### Paired comparisons under the stricter scoring rule

| Training family | Contrast | Success, pp [95%] | Joint / 200 | Assistant tokens [95%] | Token change, % [95%] |
| --- | --- | --- | --- | --- | --- |
| Tables | E2 minus E1 | -22.5 [-30.5, -14.5] | 10 | -1159 [-1555.5, -865] | -87.5 [-91.4, -85.9] |
| Tables | E2 minus Placebo | -17.5 [-24.5, -10.5] | 12 | -749 [-1194.5, -572] | -84.2 [-88.2, -82.5] |
| Tables | Placebo minus E1 | -5 [-13.5, 3.5] | 28 | -270.5 [-722, -142] | -23.2 [-34.7, -8.2] |
| Tables | E1 minus E0 | 11.5 [3.5, 19.5] | 24 | 1102.5 [552, 1627] | 102.8 [75.9, 159.6] |
| Tables | E1 minus specialist | -32 [-40.5, -23.5] | 56 | 1024.5 [707.5, 1345.5] | 121 [90.8, 139.2] |
| Tables | E2 minus E0 | -11 [-18.5, -3.5] | 5 | -489 [-714, -325] | -75.8 [-85.3, -63.7] |
| Tables | E2 minus specialist | -35.5 [-43.5, -27.5] | 16 | -121 [-304.3, -83] | -48.2 [-60.4, -40.3] |
| Tables | Placebo minus E0 | 6.5 [-1.5, 14.5] | 19 | 301 [88, 556] | 37.6 [8.1, 77.3] |
| Tables | Placebo minus specialist | -41 [-49, -33] | 50 | 771 [552, 985] | 167.2 [117.4, 221.6] |
| Inbox | E2 minus E1 | -10.5 [-18, -3] | 16 | -928 [-1167, -601] | -71.1 [-79.1, -64.5] |
| Inbox | E2 minus Placebo | -8 [-15, -1] | 15 | -210 [-688, -85] | -49.1 [-57.4, -29.8] |
| Inbox | Placebo minus E1 | -2.5 [-10, 5] | 22 | -535.5 [-990, -51] | -46.1 [-59.8, -3.8] |
| Inbox | E1 minus E0 | 4 [-4, 12] | 17 | 519 [80, 929] | 87.8 [10.4, 138.8] |
| Inbox | E1 minus specialist | -39.5 [-47, -31.5] | 47 | 542 [210, 684] | 58 [21.2, 85.5] |
| Inbox | E2 minus E0 | -6.5 [-13.5, 0.5] | 14 | -366 [-525, -180.5] | -42.7 [-63.7, -37.2] |
| Inbox | E2 minus specialist | -31 [-39, -23] | 22 | -72.5 [-256, -21] | -22.8 [-48.3, -6.4] |
| Inbox | Placebo minus E0 | 1.5 [-6.5, 9.5] | 16 | -24 [-254, 187] | -2.9 [-22.1, 28] |
| Inbox | Placebo minus specialist | -46 [-54, -38] | 41 | 260 [153, 394] | 47.1 [18.8, 100.4] |
| Checkboxes | E2 minus E1 | -19 [-27, -11] | 77 | -401 [-470, -348] | -52.7 [-57.7, -45.4] |
| Checkboxes | E2 minus Placebo | -23 [-31, -15] | 82 | -165.5 [-271, -76] | -29.1 [-44.4, -19.1] |
| Checkboxes | Placebo minus E1 | 4 [-3.5, 12] | 108 | -236 [-321, -162] | -27.9 [-35.8, -20.2] |
| Checkboxes | E1 minus E0 | 43.5 [35, 51.5] | 37 | 6 [-224, 49] | 0.4 [-21.4, 8.4] |
| Checkboxes | E2 minus E0 | 24.5 [16.5, 32.5] | 31 | -422 [-629, -339] | -53.9 [-67.8, -50.6] |
| Checkboxes | Placebo minus E0 | 47.5 [39.5, 55] | 41 | -263 [-376, -144] | -35.7 [-40.2, -24] |
| Tic-tac-toe | E2 minus E1 | 18 [11, 25] | 14 | 382.5 [-68, 606] | 65.5 [-2.7, 112.2] |
| Tic-tac-toe | E2 minus Placebo | 16.5 [9, 24] | 13 | -628 [-1131, -78] | -43.3 [-62.2, -3.9] |
| Tic-tac-toe | Placebo minus E1 | 1.5 [-5, 8] | 5 | 950 [812, 2708] | 157.7 [97.4, 564.2] |
| Tic-tac-toe | E1 minus E0 | -11 [-17.5, -4.5] | 13 | -48 [-87, 111] | -8.7 [-16.3, 15.4] |
| Tic-tac-toe | E1 minus specialist | -54.5 [-62, -47] | 21 | -55 [-233, 109] | -9.2 [-22.9, 19.1] |
| Tic-tac-toe | E2 minus E0 | 7 [-0.5, 14.5] | 25 | 160 [-46, 407] | 24.6 [-5.4, 65.6] |
| Tic-tac-toe | E2 minus specialist | -17.5 [-25, -10] | 47 | 530 [389, 827] | 195.5 [156.5, 244.1] |
| Tic-tac-toe | Placebo minus E0 | -9.5 [-17, -2] | 6 | 1596 [1110.5, 1871] | 175.1 [110.7, 237.8] |
| Tic-tac-toe | Placebo minus specialist | -57 [-64, -50] | 27 | 1486 [1037, 1688] | 217.3 [121.6, 324.2] |
| Tabs | E2 minus E1 | 23.5 [16.5, 30.5] | 5 | -150 [-781, 463] | -22.3 [-64.3, 55] |
| Tabs | E2 minus Placebo | 28 [21.5, 35] | 1 | -507 [-507, -507] | -43.7 [-43.7, -43.7] |
| Tabs | Placebo minus E1 | -4.5 [-8.5, -1] | 1 | -878 [-878, -878] | -74.7 [-74.7, -74.7] |
| Tabs | E1 minus E0 | -17 [-23.5, -10.5] | 6 | 120 [-462.5, 512] | 11.7 [-42.6, 66.4] |
| Tabs | E1 minus specialist | -60.5 [-67.5, -53] | 10 | -268.5 [-908, 206] | -29.2 [-58.3, 31.4] |
| Tabs | E2 minus E0 | 6.5 [-2, 15] | 17 | -39 [-301, 99] | -6.7 [-46.2, 16.5] |
| Tabs | E2 minus specialist | -18 [-26, -10] | 42 | 266.5 [116.5, 426] | 85.9 [44.4, 143] |
| Tabs | Placebo minus E0 | -21.5 [-27.5, -15.5] | 3 | 307 [-539, 606] | 76.9 [-64.5, 109.4] |
| Tabs | Placebo minus specialist | -69 [-75.5, -62.5] | 4 | 171 [-351, 951] | 80.7 [-54.2, 455] |

## Tic-tac-toe target

### Native success and stops

Each stop column gives an episode count. Environment completion includes both successful and unsuccessful terminal outcomes.

| Training family | Arm | Native / 200 | Environment done | No tool call | Generation cap | Turn limit |
| --- | --- | --- | --- | --- | --- | --- |
| Base | E0 | 5 | 29 | 2 | 169 | 0 |
| Tables | E1 | 10 | 44 | 0 | 156 | 0 |
| Tables | E2 | 4 | 69 | 108 | 21 | 2 |
| Tables | Placebo | 27 | 107 | 0 | 93 | 0 |
| Inbox | E1 | 6 | 23 | 0 | 177 | 0 |
| Inbox | E2 | 44 | 103 | 12 | 32 | 53 |
| Inbox | Placebo | 8 | 13 | 8 | 179 | 0 |
| Checkboxes | E1 | 43 | 77 | 5 | 118 | 0 |
| Checkboxes | E2 | 1 | 25 | 142 | 33 | 0 |
| Checkboxes | Placebo | 39 | 71 | 52 | 77 | 0 |
| Tic-tac-toe | E1 | 5 | 37 | 0 | 163 | 0 |
| Tic-tac-toe | E2 | 58 | 176 | 1 | 7 | 16 |
| Tic-tac-toe | Placebo | 70 | 200 | 0 | 0 | 0 |
| Tabs | E1 | 0 | 35 | 1 | 164 | 0 |
| Tabs | E2 | 45 | 119 | 67 | 14 | 0 |
| Tabs | Placebo | 37 | 68 | 19 | 113 | 0 |

### Native paired comparisons

| Training family | Contrast | Success, pp [95%] | Joint / 200 | Assistant tokens [95%] | Token change, % [95%] |
| --- | --- | --- | --- | --- | --- |
| Tables | E2 minus E1 | -3 [-6, 0] | 2 | -2455.5 [-2764, -2147] | -89.9 [-91, -88.8] |
| Tables | E2 minus Placebo | -11.5 [-16, -7.5] | 4 | -1463.5 [-1490, -656] | -80.8 [-84.5, -55.2] |
| Tables | Placebo minus E1 | 8.5 [3, 14] | 2 | -992 [-1284, -700] | -35.6 [-42.3, -28.9] |
| Tables | E1 minus E0 | 2.5 [-1, 6] | 1 | 1472 [1472, 1472] | 94.1 [94.1, 94.1] |
| Tables | E1 minus specialist | 2.5 [-1, 6.5] | 0 | unavailable | unavailable |
| Tables | E2 minus E0 | -0.5 [-3, 2] | 1 | -1292 [-1292, -1292] | -82.6 [-82.6, -82.6] |
| Tables | E2 minus specialist | -27 [-33.5, -21] | 4 | -474.5 [-614, -330] | -56.8 [-69.3, -38.2] |
| Tables | Placebo minus E0 | 11 [6, 16] | 1 | 188 [188, 188] | 12 [12, 12] |
| Tables | Placebo minus specialist | -21.5 [-28.5, -14.5] | 18 | -754 [-754, -348.5] | -31.3 [-31.3, -13.9] |
| Inbox | E2 minus E1 | 19 [13.5, 24.5] | 6 | -1475 [-1843.5, -1221] | -67.7 [-72.5, -60.7] |
| Inbox | E2 minus Placebo | 18 [12, 24.5] | 2 | -2438.5 [-2761, -2116] | -83.1 [-87, -79.2] |
| Inbox | Placebo minus E1 | 1 [-2.5, 4.5] | 1 | 984 [984, 984] | 58.3 [58.3, 58.3] |
| Inbox | E1 minus E0 | 0.5 [-2, 3] | 2 | 63.5 [-284, 411] | 4.9 [-10.8, 20.6] |
| Inbox | E1 minus specialist | 0.5 [-2, 3] | 2 | 212.5 [-244, 669] | 10.4 [-12.6, 33.4] |
| Inbox | E2 minus E0 | 19.5 [13.5, 25.5] | 2 | -1580.5 [-1887, -1274] | -67.8 [-71.8, -63.8] |
| Inbox | E2 minus specialist | -7 [-12, -2.5] | 39 | -288 [-394, -209] | -39.5 [-51.6, -30.2] |
| Inbox | Placebo minus E0 | 1.5 [-2, 5] | 0 | unavailable | unavailable |
| Inbox | Placebo minus specialist | -31 [-37.5, -24.5] | 8 | -839 [-875, 761] | -34.8 [-36.3, 31.6] |
| Checkboxes | E2 minus E1 | -21 [-27, -15.5] | 0 | unavailable | unavailable |
| Checkboxes | E2 minus Placebo | -19 [-25, -13.5] | 0 | unavailable | unavailable |
| Checkboxes | Placebo minus E1 | -2 [-4, -0.5] | 39 | -1614 [-1614, -1614] | -55.2 [-55.2, -55.2] |
| Checkboxes | E1 minus E0 | 19 [13.5, 25] | 3 | -45 [-247, 607] | -2.9 [-8.4, 30.4] |
| Checkboxes | E1 minus specialist | 19 [13.5, 24.5] | 4 | 1347 [472, 1432] | 85.4 [24.4, 96] |
| Checkboxes | E2 minus E0 | -2 [-4.5, 0] | 0 | unavailable | unavailable |
| Checkboxes | E2 minus specialist | -28.5 [-35, -22] | 0 | unavailable | unavailable |
| Checkboxes | Placebo minus E0 | 17 [11, 23] | 1 | -1229 [-1229, -1229] | -41.9 [-41.9, -41.9] |
| Checkboxes | Placebo minus specialist | -15.5 [-21, -10.5] | 39 | -1102 [-1102, -1102] | -45.7 [-45.7, -45.7] |
| Tic-tac-toe | E2 minus E1 | 26.5 [20.5, 32.5] | 5 | -904 [-1315, -809] | -57 [-65.6, -54.2] |
| Tic-tac-toe | E2 minus Placebo | -6 [-9.5, -2.5] | 57 | -1675 [-1729, -1604] | -69.4 [-71.7, -66.5] |
| Tic-tac-toe | Placebo minus E1 | 32.5 [26, 39] | 5 | 825 [-318, 920] | 52 [-16.2, 61.7] |
| Tic-tac-toe | E1 minus E0 | 0 [-3, 3] | 0 | unavailable | unavailable |
| Tic-tac-toe | E2 minus E0 | 26.5 [20.5, 33] | 5 | -1328 [-2250, -704] | -53.3 [-76.7, -45] |
| Tic-tac-toe | Placebo minus E0 | 32.5 [26, 39] | 5 | -943 [-1474, 98] | -35.9 [-50.2, 6.3] |
| Tabs | E2 minus E1 | 22.5 [17, 28.5] | 0 | unavailable | unavailable |
| Tabs | E2 minus Placebo | 4 [-0.5, 8.5] | 30 | -211 [-454, 82.5] | -13.2 [-26.9, 7.2] |
| Tabs | Placebo minus E1 | 18.5 [13.5, 24] | 0 | unavailable | unavailable |
| Tabs | E1 minus E0 | -2.5 [-5, -0.5] | 0 | unavailable | unavailable |
| Tabs | E1 minus specialist | -2.5 [-5, -0.5] | 0 | unavailable | unavailable |
| Tabs | E2 minus E0 | 20 [14.5, 26] | 4 | -691 [-1498, -316] | -28.8 [-51.1, -20.2] |
| Tabs | E2 minus specialist | -6.5 [-10, -3.5] | 45 | 494 [485, 591] | 73.7 [71.4, 82.9] |
| Tabs | Placebo minus E0 | 16 [10, 22] | 0 | unavailable | unavailable |
| Tabs | Placebo minus specialist | -16.5 [-22.5, -11] | 33 | -844 [-1299, -614] | -35 [-53.9, -25.5] |

### Tic-tac-toe board outcomes and saved-prefix wins

Native win, draw, loss and unfinished sum to 200. Saved-prefix wins credit successes that survive the stricter 4,096-token saved-prefix cutoff including tool feedback.

| Training family | Arm | Native wins | Saved-prefix wins | Native draws | Native losses | Native unfinished |
| --- | --- | --- | --- | --- | --- | --- |
| Base | E0 | 5 | 5 | 0 | 24 | 171 |
| Tables | E1 | 10 | 10 | 1 | 33 | 156 |
| Tables | E2 | 4 | 4 | 0 | 65 | 131 |
| Tables | Placebo | 27 | 27 | 0 | 80 | 93 |
| Inbox | E1 | 6 | 6 | 1 | 16 | 177 |
| Inbox | E2 | 44 | 44 | 5 | 54 | 97 |
| Inbox | Placebo | 8 | 8 | 0 | 5 | 187 |
| Checkboxes | E1 | 43 | 43 | 0 | 34 | 123 |
| Checkboxes | E2 | 1 | 1 | 0 | 24 | 175 |
| Checkboxes | Placebo | 39 | 39 | 0 | 32 | 129 |
| Tic-tac-toe | E1 | 5 | 5 | 1 | 31 | 163 |
| Tic-tac-toe | E2 | 58 | 58 | 4 | 114 | 24 |
| Tic-tac-toe | Placebo | 70 | 53 | 9 | 121 | 0 |
| Tabs | E1 | 0 | 0 | 0 | 35 | 165 |
| Tabs | E2 | 45 | 45 | 4 | 70 | 81 |
| Tabs | Placebo | 37 | 37 | 1 | 30 | 132 |

### Paired comparisons under the stricter scoring rule

| Training family | Contrast | Success, pp [95%] | Joint / 200 | Assistant tokens [95%] | Token change, % [95%] |
| --- | --- | --- | --- | --- | --- |
| Tables | E2 minus E1 | -3 [-6, 0] | 2 | -2455.5 [-2764, -2147] | -89.9 [-91, -88.8] |
| Tables | E2 minus Placebo | -11.5 [-16, -7.5] | 4 | -1463.5 [-1490, -656] | -80.8 [-84.5, -55.2] |
| Tables | Placebo minus E1 | 8.5 [3, 14] | 2 | -992 [-1284, -700] | -35.6 [-42.3, -28.9] |
| Tables | E1 minus E0 | 2.5 [-1, 6] | 1 | 1472 [1472, 1472] | 94.1 [94.1, 94.1] |
| Tables | E1 minus specialist | 2.5 [-1, 6.5] | 0 | unavailable | unavailable |
| Tables | E2 minus E0 | -0.5 [-3, 2] | 1 | -1292 [-1292, -1292] | -82.6 [-82.6, -82.6] |
| Tables | E2 minus specialist | -27 [-33.5, -21] | 4 | -474.5 [-614, -330] | -56.8 [-69.3, -38.2] |
| Tables | Placebo minus E0 | 11 [6, 16] | 1 | 188 [188, 188] | 12 [12, 12] |
| Tables | Placebo minus specialist | -13 [-19.5, -6.5] | 15 | -754 [-754, 90] | -31.3 [-31.3, 5.4] |
| Inbox | E2 minus E1 | 19 [13.5, 24.5] | 6 | -1475 [-1843.5, -1221] | -67.7 [-72.5, -60.7] |
| Inbox | E2 minus Placebo | 18 [12, 24.5] | 2 | -2438.5 [-2761, -2116] | -83.1 [-87, -79.2] |
| Inbox | Placebo minus E1 | 1 [-2.5, 4.5] | 1 | 984 [984, 984] | 58.3 [58.3, 58.3] |
| Inbox | E1 minus E0 | 0.5 [-2, 3] | 2 | 63.5 [-284, 411] | 4.9 [-10.8, 20.6] |
| Inbox | E1 minus specialist | 0.5 [-2, 3] | 2 | 212.5 [-244, 669] | 10.4 [-12.6, 33.4] |
| Inbox | E2 minus E0 | 19.5 [13.5, 25.5] | 2 | -1580.5 [-1887, -1274] | -67.8 [-71.8, -63.8] |
| Inbox | E2 minus specialist | -7 [-12, -2.5] | 39 | -288 [-394, -209] | -39.5 [-51.6, -30.2] |
| Inbox | Placebo minus E0 | 1.5 [-2, 5] | 0 | unavailable | unavailable |
| Inbox | Placebo minus specialist | -22.5 [-28.5, -17] | 8 | -839 [-875, 761] | -34.8 [-36.3, 31.6] |
| Checkboxes | E2 minus E1 | -21 [-27, -15.5] | 0 | unavailable | unavailable |
| Checkboxes | E2 minus Placebo | -19 [-25, -13.5] | 0 | unavailable | unavailable |
| Checkboxes | Placebo minus E1 | -2 [-4, -0.5] | 39 | -1614 [-1614, -1614] | -55.2 [-55.2, -55.2] |
| Checkboxes | E1 minus E0 | 19 [13.5, 25] | 3 | -45 [-247, 607] | -2.9 [-8.4, 30.4] |
| Checkboxes | E1 minus specialist | 19 [13.5, 24.5] | 4 | 1347 [472, 1432] | 85.4 [24.4, 96] |
| Checkboxes | E2 minus E0 | -2 [-4.5, 0] | 0 | unavailable | unavailable |
| Checkboxes | E2 minus specialist | -28.5 [-35, -22] | 0 | unavailable | unavailable |
| Checkboxes | Placebo minus E0 | 17 [11, 23] | 1 | -1229 [-1229, -1229] | -41.9 [-41.9, -41.9] |
| Checkboxes | Placebo minus specialist | -7 [-11, -3.5] | 39 | -1102 [-1102, -1102] | -45.7 [-45.7, -45.7] |
| Tic-tac-toe | E2 minus E1 | 26.5 [20.5, 32.5] | 5 | -904 [-1315, -809] | -57 [-65.6, -54.2] |
| Tic-tac-toe | E2 minus Placebo | 2.5 [0.5, 5] | 53 | -1675 [-1733, -1604] | -69.4 [-71.8, -66.5] |
| Tic-tac-toe | Placebo minus E1 | 24 [18, 30] | 5 | 825 [-318, 920] | 52 [-16.2, 61.7] |
| Tic-tac-toe | E1 minus E0 | 0 [-3, 3] | 0 | unavailable | unavailable |
| Tic-tac-toe | E2 minus E0 | 26.5 [20.5, 33] | 5 | -1328 [-2250, -704] | -53.3 [-76.7, -45] |
| Tic-tac-toe | Placebo minus E0 | 24 [18, 30] | 5 | -943 [-1474, 98] | -35.9 [-50.2, 6.3] |
| Tabs | E2 minus E1 | 22.5 [17, 28.5] | 0 | unavailable | unavailable |
| Tabs | E2 minus Placebo | 4 [-0.5, 8.5] | 30 | -211 [-454, 82.5] | -13.2 [-26.9, 7.2] |
| Tabs | Placebo minus E1 | 18.5 [13.5, 24] | 0 | unavailable | unavailable |
| Tabs | E1 minus E0 | -2.5 [-5, -0.5] | 0 | unavailable | unavailable |
| Tabs | E1 minus specialist | -2.5 [-5, -0.5] | 0 | unavailable | unavailable |
| Tabs | E2 minus E0 | 20 [14.5, 26] | 4 | -691 [-1498, -316] | -28.8 [-51.1, -20.2] |
| Tabs | E2 minus specialist | -6.5 [-10, -3.5] | 45 | 494 [485, 591] | 73.7 [71.4, 82.9] |
| Tabs | Placebo minus E0 | 16 [10, 22] | 0 | unavailable | unavailable |
| Tabs | Placebo minus specialist | -8 [-13, -3] | 32 | -918 [-1299, -614] | -38.1 [-53.9, -25.5] |

## Tabs target

### Native success and stops

Each stop column gives an episode count. Environment completion includes both successful and unsuccessful terminal outcomes.

| Training family | Arm | Native / 200 | Environment done | No tool call | Generation cap | Turn limit |
| --- | --- | --- | --- | --- | --- | --- |
| Base | E0 | 52 | 92 | 17 | 91 | 0 |
| Tables | E1 | 52 | 59 | 0 | 141 | 0 |
| Tables | E2 | 53 | 169 | 16 | 15 | 0 |
| Tables | Placebo | 89 | 111 | 0 | 89 | 0 |
| Inbox | E1 | 72 | 126 | 0 | 74 | 0 |
| Inbox | E2 | 105 | 194 | 3 | 3 | 0 |
| Inbox | Placebo | 50 | 95 | 4 | 101 | 0 |
| Checkboxes | E1 | 42 | 81 | 9 | 110 | 0 |
| Checkboxes | E2 | 50 | 115 | 39 | 46 | 0 |
| Checkboxes | Placebo | 33 | 76 | 4 | 120 | 0 |
| Tic-tac-toe | E1 | 49 | 58 | 14 | 128 | 0 |
| Tic-tac-toe | E2 | 64 | 110 | 0 | 90 | 0 |
| Tic-tac-toe | Placebo | 35 | 46 | 1 | 153 | 0 |
| Tabs | E1 | 180 | 191 | 4 | 5 | 0 |
| Tabs | E2 | 181 | 190 | 5 | 5 | 0 |
| Tabs | Placebo | 164 | 191 | 2 | 7 | 0 |

### Native paired comparisons

| Training family | Contrast | Success, pp [95%] | Joint / 200 | Assistant tokens [95%] | Token change, % [95%] |
| --- | --- | --- | --- | --- | --- |
| Tables | E2 minus E1 | 0.5 [-5.5, 6.5] | 33 | -1139 [-1327, -1085] | -86.5 [-88.8, -83.3] |
| Tables | E2 minus Placebo | -18 [-25, -10.5] | 41 | -785 [-895, -730] | -79.3 [-82.3, -74.7] |
| Tables | Placebo minus E1 | 18.5 [11.5, 25.5] | 41 | -355 [-488, -225] | -29.2 [-34.7, -16.8] |
| Tables | E1 minus E0 | 0 [-6, 6] | 34 | 628.5 [538, 798] | 88.3 [78.3, 120.6] |
| Tables | E1 minus specialist | -64 [-70.5, -57.5] | 52 | 1136 [980.5, 1248.5] | 378.8 [327.9, 420.5] |
| Tables | E2 minus E0 | 0.5 [-6.5, 7.5] | 28 | -480 [-634.5, -359] | -74.1 [-78.2, -65.6] |
| Tables | E2 minus specialist | -64 [-71, -57] | 50 | -347.5 [-600, -305.5] | -63.9 [-67, -60.6] |
| Tables | Placebo minus E0 | 18.5 [11.5, 25.5] | 41 | 111 [-36, 304] | 9.1 [-2.6, 32.3] |
| Tables | Placebo minus specialist | -37.5 [-45.5, -30] | 82 | 808.5 [724.5, 873.5] | 236.9 [142, 291.2] |
| Inbox | E2 minus E1 | 16.5 [8.5, 24] | 55 | -1488 [-1648, -1129] | -82.6 [-86.3, -79.9] |
| Inbox | E2 minus Placebo | 27.5 [19.5, 35] | 39 | -123 [-305, -73] | -32.9 [-56.6, -26.1] |
| Inbox | Placebo minus E1 | -11 [-18, -4] | 35 | -979 [-1280, -636] | -73.3 [-79, -52.4] |
| Inbox | E1 minus E0 | 10 [3, 17] | 36 | 645 [463, 788] | 90 [35.2, 163.5] |
| Inbox | E1 minus specialist | -54 [-61, -46.5] | 69 | 1112 [1040, 1358] | 318.8 [209.2, 379.2] |
| Inbox | E2 minus E0 | 26.5 [18.5, 34.5] | 38 | -468 [-674.5, -395.5] | -66.7 [-70.1, -60.8] |
| Inbox | E2 minus specialist | -38 [-46, -30] | 95 | -735 [-911, -498] | -65 [-67.6, -61.5] |
| Inbox | Placebo minus E0 | -1 [-7, 5] | 32 | -325 [-457, -167] | -46.4 [-57.3, -30.3] |
| Inbox | Placebo minus specialist | -57 [-64, -50] | 49 | 222 [101, 454] | 110.1 [48.9, 161.1] |
| Checkboxes | E2 minus E1 | 4 [-2, 10] | 27 | -504 [-583, -434] | -67.5 [-71.8, -63.5] |
| Checkboxes | E2 minus Placebo | 8.5 [1.5, 15.5] | 16 | -427.5 [-718, -325] | -66.9 [-76.6, -54.8] |
| Checkboxes | Placebo minus E1 | -4.5 [-10.5, 1.5] | 20 | -31 [-230, 77.5] | -4.9 [-29.3, 14.3] |
| Checkboxes | E1 minus E0 | -5 [-11.5, 1.5] | 26 | 11 [-140, 203] | -1.3 [-21.2, 37.8] |
| Checkboxes | E1 minus specialist | -69 [-75.5, -62] | 40 | 502.5 [354.5, 568.5] | 150.5 [108.6, 177.6] |
| Checkboxes | E2 minus E0 | -1 [-7.5, 5.5] | 28 | -434.5 [-730, -291.5] | -65.6 [-76.2, -52.1] |
| Checkboxes | E2 minus specialist | -65.5 [-72.5, -58] | 45 | -153 [-201, -109] | -36.1 [-45.2, -29.6] |
| Checkboxes | Placebo minus E0 | -9.5 [-16, -3] | 21 | 27 [-99, 390] | 5.1 [-11.5, 63.9] |
| Checkboxes | Placebo minus specialist | -65.5 [-72.5, -58.5] | 29 | 550 [375, 663] | 215.6 [149.4, 253.5] |
| Tic-tac-toe | E2 minus E1 | 7.5 [2.5, 12.5] | 43 | 122 [18, 458] | 27.8 [3.6, 52.9] |
| Tic-tac-toe | E2 minus Placebo | 14.5 [9.5, 20] | 33 | -1273 [-1518, -995] | -59.1 [-69.6, -46.9] |
| Tic-tac-toe | Placebo minus E1 | -7 [-12, -2.5] | 30 | 1161 [857, 1528] | 132.8 [93.8, 302.5] |
| Tic-tac-toe | E1 minus E0 | -1.5 [-7.5, 4.5] | 31 | -43 [-270, 102] | -5.8 [-34.7, 29.7] |
| Tic-tac-toe | E1 minus specialist | -65.5 [-72, -58.5] | 48 | 289.5 [217, 538] | 92.7 [54.1, 164.5] |
| Tic-tac-toe | E2 minus E0 | 6 [0, 12] | 40 | -49 [-212, 160] | -10.2 [-27.7, 29.5] |
| Tic-tac-toe | E2 minus specialist | -58.5 [-66, -50.5] | 57 | 314 [122, 538] | 49 [28, 79.8] |
| Tic-tac-toe | Placebo minus E0 | -8.5 [-14, -3] | 27 | 1421 [1068, 1973] | 184.8 [152.2, 314.2] |
| Tic-tac-toe | Placebo minus specialist | -64.5 [-71, -57.5] | 34 | 1909 [1545, 2239] | 909.1 [701.9, 1119.5] |
| Tabs | E2 minus E1 | 0.5 [-5, 6] | 164 | 291.5 [234, 347.5] | 41.9 [32.4, 51.3] |
| Tabs | E2 minus Placebo | 8.5 [2.5, 14.5] | 152 | 389.5 [280, 464.5] | 75.4 [58.5, 92.7] |
| Tabs | Placebo minus E1 | -8 [-13.5, -2.5] | 154 | -90.5 [-120.5, -54.5] | -16 [-23.9, -9.8] |
| Tabs | E1 minus E0 | 64 [57, 70.5] | 51 | -406 [-628, -335] | -51.1 [-59.5, -44.9] |
| Tabs | E2 minus E0 | 64.5 [57.5, 71.5] | 49 | -209 [-491, -86] | -30.7 [-38.1, -10.7] |
| Tabs | Placebo minus E0 | 56 [48.5, 63.5] | 48 | -534 [-629.5, -454] | -65.6 [-71.2, -61.5] |
