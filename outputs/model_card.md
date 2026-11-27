# Ticket priority model card

Data: Locally generated synthetic tickets (not instructor-provided). Rows: 600; train 448, test 152. Seed 42. Stratified group split and five-fold grouped CV prevent repeated normalized descriptions crossing folds. TF-IDF fitted only on training folds.

CV macro F1: 0.7967 +/- 0.0520.

```
              precision    recall  f1-score   support

        high       0.76      0.91      0.83        35
         low       0.89      0.78      0.83        74
      medium       0.71      0.74      0.73        43

    accuracy                           0.80       152
   macro avg       0.79      0.81      0.80       152
weighted avg       0.81      0.80      0.80       152

```

Error analysis: 20 actual mistakes exported; observations require human review. Synthetic descriptions deliberately include ambiguity and label noise. Results do not establish production accuracy. Intended for training baseline, not automatic critical ticket routing. High-priority errors need human review. Use same test set for Day 11 comparison.
