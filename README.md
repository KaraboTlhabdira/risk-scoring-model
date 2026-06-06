 Life Insurance Risk Scoring Model

A machine learning model that classifies insurance applicants into Low, Medium, or High risk tiers based on demographic and health profile data — built
business context in mind.

Business Problem

Insurance companies need to accurately classify applicants to set fair premiums and reduce adverse selection. This model automates risk tiering using
logistic regression on key health and lifestyle indicators.

Features Used

|Feature        |Type      |Description               |
|---------------|----------|--------------------------|
|Age            |Continuous|Applicant age (22–64)     |
|BMI            |Continuous|Body Mass Index           |
|Smoker         |Binary    |Current smoker (Yes/No)   |
|Chronic Illness|Binary    |Existing chronic condition|
|Family History |Binary    |Family history of illness |
|Exercise       |Binary    |Regular physical activity |

What the Script Does

1. Generates a realistic 500-applicant dataset
2. Assigns risk tiers using actuarial-style weighting
3. Preprocesses — scales continuous variables, encodes categories
4. Trains a multinomial logistic regression classifier (80/20 split)
5. Evaluates — classification report, confusion matrix
6. Scores a sample new applicant with probability breakdown
7. Produces 4 diagnostic visualisations
8. Provides business recommendations tied to the business context

Results

|Metric          |Score|
|Overall Accuracy|87%  |
|Low Risk F1     |0.92 |
|Medium Risk F1  |0.75 |
|High Risk F1    |0.67 |

Key Findings

- Smoking is the strongest predictor of high risk (coefficient: 2.12)
- Chronic illness is the second strongest risk driver
- Exercise is a significant protective factor — supports the basis
- Medium risk is the hardest tier to classify — additional health data would improve precision

How to Run


"pip install -r requirements.txt
python risk_scoring.py"

Output

- Console: EDA, model report, sample applicant scoring, recommendations
- File: "risk_scoring_analysis.png" — 4-panel visualisation

Tools

Python · scikit-learn · pandas · numpy · matplotlib · seaborn

## Author

**Karabo Tlhabadira** – BSc Mathematical and Computer
