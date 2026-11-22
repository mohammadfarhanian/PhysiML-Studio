# Scientific charter — PhysiML Studio

## Falsifiable question

Do simple, physically motivated concrete composition ratios improve supervised MPa
prediction relative to raw-ingredient models on unseen **exact formulations**?

## Domain and observation unit

Use Yeh, I.-C. (1998), UCI Concrete Compressive Strength dataset (DOI:
10.24432/C5PK67). Seven ingredient masses are in kg/m³ of mixture,
curing age in days; observed concrete compressive strength is MPa.
The metadata claims 1,030 measured rows and no missing values; `prepare.py`
verifies the actual workbook rather than assuming it.

## Hypothesis and protocol

- Original seven ingredient amounts define the formulation group, *excluding age*.
- No fit, calibration or holdout formulation-group overlap.
- GroupKFold development MAE chooses one model/feature combination.
- Compare mean/ridge/forest/CatBoost; raw versus raw-plus ratios on identical folds.
- Calibrate a 90% nominal interval from **maximum** residual per independent
  calibration formulation (one score per group); fit-only data define feature bounds.
- Evaluate the locked test groups once; random-row reference is a separate experiment.
- Report negative ratio-ablation results as results, not failures.

## Strictly prohibited claims

Not first-principles physics, not a PINN, not proof that descriptors capture causal
mechanisms, not validated under all design conditions, not a specification for
mixing physical concrete, **not structural safety/certification**. A range flag is
not safety evaluation. Exchangeability assumptions may fail under formulation shift.

## Reviewer note

Exact source numeric equality is not verified common-batch identity. If exact
repeat counts are very low, do not infer no leakage or a meaningful new-formula
experiment from a random split. Request an explicit owner scope decision.
