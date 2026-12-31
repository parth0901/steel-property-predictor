# Steel Property Predictor

A Streamlit app that estimates a steel's tensile strength, yield strength, elongation and hardness from its chemical composition, and shows how confident it is.

> A learning project for first estimates. Not for real engineering decisions.

## Run it

Use Python 3.13:

```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Results

Average error on 261 test alloys the final models were not trained on:

| Property | Model | Guessing the mean | R² |
|---|---|---|---|
| Tensile strength | 48 MPa | 151 MPa | 0.87 |
| Yield strength | 48 MPa | 149 MPa | 0.87 |
| Elongation | 3.5 points | 8.4 points | 0.76 |
| Brinell hardness | 18 | 48 | 0.82 |

**These scores are a little flattering.** This split was the easiest of five, and about a third of the test alloys have a near-twin in the training data. For a truly new steel, expect an average strength error of about **60 MPa**. The test was also not perfectly blind: a quick trial model and some data checks used all the alloys before the test set was locked.

## How it was built

1. **Cleaned** 1,392 rows into 1,308 alloys with 30 elements, corrected the strength units and left out columns that would leak the answer.
2. **Split** the data so that alloys with the same composition never appear in both training and test.
3. **Compared** ridge regression, random forest, gradient boosting, extra trees and a small neural network with grouped cross-validation. Extra trees had the lowest error for all four properties.
4. **Tested** once on the held-out alloys, then on 312 high-strength steels from the public [Matbench](https://matbench.materialsproject.org/) `matbench_steels` dataset.
5. **Added confidence levels** based on how much the 200 trees disagree.

## Limits

- **It fails on ultra-high-strength steels.** On the 312 Matbench steels it predicted about half the real yield strength (average error 726 MPa).
- **Heat treatment is mostly missing from the data**, although it can double a steel's strength.

## Data

The alloy table used for training is not included, because permission to share it has not been confirmed.

## Files

| File | Purpose |
|---|---|
| `app.py` | The app |
| `steel_tools.py` | Prediction and warning functions |
| `models/` | Trained models, confidence limits and scores |
