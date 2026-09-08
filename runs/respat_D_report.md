# D — re-spatialisation decomposition, n=40 scenes, k counts {'2': 21, '3': 19}

## edit = identity

| arm | all | k=2 | k=3 |
|---|---|---|---|
| `model_si` |   3.47 |   3.36 |   3.49 |
| `model_si_truetraj` |  10.24 |  11.69 |   8.02 |
| `truestems_modeltraj` |   4.23 |   4.11 |   4.60 |
| `model_si_classictraj` |   5.65 |   5.68 |   5.11 |
| `model_si_classictraj_oassoc` |   5.69 |   5.89 |   5.11 |
| `truestems_classictraj` |   8.92 |  11.36 |   7.68 |
| `classic_si` |   5.42 |   6.74 |   4.79 |
| `beam_si` |   9.71 |  10.54 |   8.91 |

| paired median diff [95% CI], scenes | all | k=2 | k=3 |
|---|---|---|---|
| fix trajectory (stem error alone remains) (`model_si_truetraj` − `model_si`) |  +6.82 [+4.42, +8.35] |  +8.20 [+6.93, +9.26] |  +3.96 [+3.35, +6.71] |
| fix stems (trajectory error alone remains) (`truestems_modeltraj` − `model_si`) |  +0.42 [+0.22, +0.74] |  +0.43 [+0.26, +0.74] |  +0.36 [+0.16, +1.12] |
| hybrid: classical trajectory under model stems (`model_si_classictraj` − `model_si`) |  +1.34 [-0.11, +3.84] |  +2.32 [-0.22, +6.55] |  +0.48 [-0.43, +2.79] |
| hybrid vs pure classical system (`model_si_classictraj` − `classic_si`) |  +0.01 [-0.92, +0.83] |  -0.16 [-1.81, +0.67] |  +0.08 [-0.73, +1.15] |
| POST-HOC: oracle pairing minus direction pairing (`model_si_classictraj_oassoc` − `model_si_classictraj`) |  +0.00 [+0.00, +0.00] |  +0.00 [+0.00, +0.00] |  +0.00 [+0.00, +0.00] |
| model stems vs beam stems, both on the true path (`model_si_truetraj` − `beam_si`) |  +1.43 [+0.53, +2.16] |  +1.82 [+0.54, +2.18] |  +1.01 [+0.10, +3.50] |

## edit = swap

| arm | all | k=2 | k=3 |
|---|---|---|---|
| `model_si` |   3.15 |   3.11 |   3.19 |
| `model_si_truetraj` |   9.62 |  11.69 |   6.90 |
| `truestems_modeltraj` |   4.12 |   4.57 |   4.11 |
| `model_si_classictraj` |   4.21 |   5.12 |   3.19 |
| `model_si_classictraj_oassoc` |   4.21 |   5.52 |   3.68 |
| `truestems_classictraj` |   5.24 |   6.97 |   4.38 |
| `classic_si` |   3.24 |   3.49 |   2.77 |
| `beam_si` |   8.81 |  10.54 |   6.08 |

| paired median diff [95% CI], scenes | all | k=2 | k=3 |
|---|---|---|---|
| fix trajectory (stem error alone remains) (`model_si_truetraj` − `model_si`) |  +6.47 [+4.54, +8.06] |  +7.55 [+6.40, +8.69] |  +4.47 [+3.17, +6.53] |
| fix stems (trajectory error alone remains) (`truestems_modeltraj` − `model_si`) |  +0.64 [+0.40, +0.97] |  +0.47 [+0.34, +0.76] |  +1.04 [+0.35, +1.44] |
| hybrid: classical trajectory under model stems (`model_si_classictraj` − `model_si`) |  +0.78 [-0.53, +2.47] |  +1.02 [-2.05, +5.31] |  +0.55 [-0.74, +2.54] |
| hybrid vs pure classical system (`model_si_classictraj` − `classic_si`) |  +0.66 [+0.20, +1.16] |  +0.57 [+0.20, +2.03] |  +0.90 [+0.06, +1.18] |
| POST-HOC: oracle pairing minus direction pairing (`model_si_classictraj_oassoc` − `model_si_classictraj`) |  +0.00 [+0.00, +0.00] |  +0.00 [+0.00, +0.00] |  +0.00 [+0.00, +0.00] |
| model stems vs beam stems, both on the true path (`model_si_truetraj` − `beam_si`) |  +1.35 [+0.62, +2.16] |  +1.82 [+0.54, +2.18] |  +1.25 [+0.23, +3.50] |

## edit = orbit

| arm | all | k=2 | k=3 |
|---|---|---|---|
| `model_si` |   5.39 |   5.44 |   4.88 |
| `model_si_truetraj` |   8.70 |  11.95 |   7.13 |
| `truestems_modeltraj` |   7.63 |   8.93 |   6.58 |
| `model_si_classictraj` |   6.18 |   7.36 |   6.12 |
| `model_si_classictraj_oassoc` |   6.81 |   8.31 |   6.12 |
| `truestems_classictraj` |  13.90 |  20.67 |   8.73 |
| `classic_si` |   5.37 |   5.83 |   4.76 |
| `beam_si` |   8.41 |  10.67 |   7.32 |

| paired median diff [95% CI], scenes | all | k=2 | k=3 |
|---|---|---|---|
| fix trajectory (stem error alone remains) (`model_si_truetraj` − `model_si`) |  +3.44 [+2.61, +5.38] |  +4.89 [+2.10, +7.87] |  +2.89 [+2.16, +3.62] |
| fix stems (trajectory error alone remains) (`truestems_modeltraj` − `model_si`) |  +1.47 [+0.63, +2.00] |  +1.14 [+0.44, +3.51] |  +1.55 [+0.62, +2.04] |
| hybrid: classical trajectory under model stems (`model_si_classictraj` − `model_si`) |  +0.69 [-0.24, +2.14] |  +1.42 [-0.41, +4.58] |  +0.31 [-1.29, +2.34] |
| hybrid vs pure classical system (`model_si_classictraj` − `classic_si`) |  +0.79 [-0.14, +1.72] |  +0.57 [-0.60, +1.89] |  +0.93 [-0.47, +1.79] |
| POST-HOC: oracle pairing minus direction pairing (`model_si_classictraj_oassoc` − `model_si_classictraj`) |  +0.00 [+0.00, +0.00] |  +0.00 [+0.00, +0.00] |  +0.00 [+0.00, +0.00] |
| model stems vs beam stems, both on the true path (`model_si_truetraj` − `beam_si`) |  +1.28 [+0.63, +2.25] |  +1.90 [+0.55, +2.25] |  +0.97 [+0.34, +3.64] |

