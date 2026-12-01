# Pseudo-mask XAI summary

Exploratory analysis only. Masks were generated with CLAHE + Otsu; they are not ground-truth lung annotations.

## Inside-lung energy fraction by predicted class

| Predicted class | mean | std | count |
|---|---|---|---|
| Normal | 0.7773 | 0.1517 | 5 |
| Bacterial | 0.6526 | 0.143 | 2 |
| Viral | 0.5537 | 0.0759 | 2 |

## Inside-lung energy fraction by correctness

| Correct prediction | mean | std | count |
|---|---|---|---|
| False | 0.7412 | 0.1195 | 3 |
| True | 0.6793 | 0.1785 | 6 |
