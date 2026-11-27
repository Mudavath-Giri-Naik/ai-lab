# Day 10 practical exercises
Extract into E:\ai-lab\day10 (or a separate folder). From E:\ai-lab run:

    uv add numpy pandas scikit-learn matplotlib joblib
    uv run python day10/day10.py metrics
    uv run python day10/day10.py tickets

No API key needed. If your instructor supplies the ticket CSV, use:

    uv run python day10/day10.py tickets --tickets "E:\path\tickets.csv"

CSV must have text and priority columns. Map column names explicitly if needed. Default data is locally generated synthetic data, not the instructor dataset. Outputs are written beside the script in outputs/. The 20 error rows are real misclassifications from the run; review the observations against the actual descriptions. If fewer than 20 errors exist with instructor data, report the actual number without inventing errors. Keep ticket_test_set.csv for Day 11. Only load trusted joblib models.

Screenshots: metrics terminal; overfitting.png; evaluation_curves.png; tickets terminal; error_analysis.csv and model card may be submitted as files instead of extra screenshots. Reference results are included as a text log; rerun locally and update the report if results differ.
