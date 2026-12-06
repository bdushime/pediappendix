# PediAppendix: Surgical Decision Support in Pediatric Appendicitis

**Student:** Dushime Beni Egide · **ID:** begide · **Course:** 04-638 A Programming for Data Analytics

**Deployed app (web form for testers):** https://pediappendix.onrender.com · API docs: https://pediappendix.onrender.com/docs · code: https://github.com/bdushime/pediappendix


## Outside help and sources

- **People / forums:** None.
- **AI tool:** Claude.
- **Dataset:** Marcinkevics, R., et al. (2023). *Regensburg Pediatric Appendicitis Dataset* (v1.01). Zenodo. https://doi.org/10.5281/zenodo.7669442 – via UCI Machine Learning Repository #938.
- **Documentation:** scikit-learn user guide (Pipeline, ColumnTransformer, GridSearchCV, SimpleImputer), FastAPI and Pydantic documentation, pytest documentation.
- **Course materials:** 04-638 A lecture notes and the final-project brief.

---

## 1. Problem and dataset

**Analytical question.** Can the information recorded when a child first arrives at the hospital with abdominal pain (history, examination, blood tests, urine tests and ultrasound) predict whether the child will need **surgery** or can be treated **conservatively**? The answer is meant for the **emergency team**, to decide early which children need surgery and which can be treated with medicine and observation.

| Item | Value |
|---|---|
| Project type | Classification (binary) |
| Dataset | Regensburg Pediatric Appendicitis Dataset v1.01 – [UCI #938](https://archive.ics.uci.edu/dataset/938/regensburg+pediatric+appendicitis) |
| Citation | Marcinkevics, R., et al. (2023). *Regensburg Pediatric Appendicitis Dataset* (v1.01). Zenodo. https://doi.org/10.5281/zenodo.7669442 |
| Licence | CC BY-NC 4.0 (non-commercial use with attribution – coursework is allowed) |
| Size | 782 rows × 58 columns, 2016–2021, Children's Hospital St. Hedwig, Regensburg, Germany |
| One row | One child (0–18 years) admitted with abdominal pain |
| Target | `surgery_needed` = 1 if `Management` is primary surgical, secondary surgical or simultaneous appendectomy, 0 if conservative. One child with no label is removed → 781 children: **298 Surgery (38%) / 483 Conservative (62%)** |

**Success criterion (set in the proposal, before any results):** on the untouched test set, the model's surgery-class F1 is **above the Alvarado ≥ 7 rule** AND surgery **recall ≥ 80%**.

---

## 2. Installation

Tested with **Python 3.14.7** (any Python ≥ 3.10 should work).

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Mac / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Data.** The CSV is included at `data/raw/pediatric_appendicitis.csv` (the CC BY-NC 4.0 licence allows sharing with credit – see the citation above). If it is missing, download it from the UCI link above and save it at exactly that path.

---

## 3. How to run

All commands are run from the project folder.

| Task | Command | Produces |
|---|---|---|
| Train, tune, test once and save | `python run.py` | Prints the CV table, test scores, **confusion matrices** (model and Alvarado rule) and bootstrap intervals; saves `models/final_model.joblib` (pipeline + metadata), `data/processed/cv_results.csv`, `test_results.csv`, `bootstrap_ci.csv` (≈ 50 seconds) |
| EDA and other notebooks | `jupyter notebook notebooks/` then open `2_eda.ipynb` → *Run All* | Charts with written interpretations. Run `1_data_preparation.ipynb` first (it creates `data/clean/train_unfilled.csv` and `test_unfilled.csv`); notebooks 3–5 then reproduce the `run.py` results |
| Start the API | `python -m uvicorn app.main:app --reload` | http://127.0.0.1:8000 – interactive docs at http://127.0.0.1:8000/docs |
| Run the tests | `python -m pytest -v` | 14 tests (saved output: `docs/pytest_output.txt`) |

`run.py` must be run before the API or the tests, because both load `models/final_model.joblib`.

---

## 4. API usage

**Live version:** https://pediappendix.onrender.com (Render, free plan; after 15 idle minutes the first request can take about 50 seconds). The hosted model is trained on the server by `python run.py` during the build (`render.yaml`), so it is the same pipeline with the same scores.

**Four ways to test**. They all use the same `/predict` endpoint, validation and model:

| Way | How | Typing needed |
|---|---|---|
| **Web form** | Open https://pediappendix.onrender.com, click an example (*Likely surgery*, *Likely conservative*, *Only a few values*, *Invalid input*), then **Predict**. The result shows the decision, the surgery probability against the 0.55 threshold, and validation errors highlighted on the form | None (examples fill the form; any field can stay "unknown") |
| **Interactive docs** | https://pediappendix.onrender.com/docs, then **POST /predict → Try it out**, paste a file from `docs/api_examples/`, then **Execute** | Paste once |
| **curl** | See the example below; it reads the saved JSON files | None |
| **Automated tests** | `python -m pytest -v` (local) | None (14 tests) |

| Endpoint | Method | Returns |
|---|---|---|
| `/` | GET | Web form for testers (`app/static/index.html`); sends the form to `/predict` and shows the result |
| `/api` | GET | Short description of the API |
| `/health` | GET | `status: ok`, model name, version and training date (HTTP 503 if the model is not loaded) |
| `/model-info` | GET | *(extension)* Full model metadata: threshold, best parameters, CV and test scores, feature list |
| `/predict` | POST | `prediction` (surgery / conservative), `surgery_probability`, `threshold`, number of missing fields, model version |

The model is loaded **once** when the server starts, not on each request.

**Input fields for `/predict`** (JSON). Every field is optional because in real life some tests are not done; a missing field is filled by the pipeline's median imputer. Unknown field names are rejected.

| Field | Type | Valid values |
|---|---|---|
| `Age` | number | 0 – 18.99 years |
| `Sex` | text | `male`, `female` |
| `Height` / `Weight` / `BMI` | number | 40–220 cm / 2–200 kg / 10–60 |
| `Body_Temperature` | number | 30 – 43 °C |
| `Alvarado_Score`, `Paedriatic_Appendicitis_Score` | integer | 0 – 10 |
| `Appendix_Diameter` | number | 1 – 30 mm |
| `WBC_Count` | number | 0 – 100 (×10⁹/L) |
| `Neutrophil_Percentage` | number | 0 – 100 |
| `RBC_Count` / `Hemoglobin` / `RDW` | number | 1–8 / 3–25 / 5–30 |
| `Thrombocyte_Count` | number | 10 – 2000 |
| `CRP` | number | 0 – 500 mg/L |
| `Ketones_in_Urine`, `RBC_in_Urine`, `WBC_in_Urine` | text | `no`, `+`, `++`, `+++` |
| `Peritonitis` | text | `no`, `local`, `generalized` |
| `Stool` | text | `normal`, `constipation`, `diarrhea`, `constipation, diarrhea` |
| `Appendix_on_US`, `Migratory_Pain`, `Lower_Right_Abd_Pain`, `Contralateral_Rebound_Tenderness`, `Coughing_Pain`, `Nausea`, `Loss_of_Appetite`, `Neutrophilia`, `Dysuria`, `Psoas_Sign`, `Ipsilateral_Rebound_Tenderness`, `US_Performed`, `Free_Fluids` | text | `yes`, `no` |

**Recorded requests** (real responses, full log in `docs/api_requests.md`, request files in `docs/api_examples/`):

**1. Child with strong signs** (CRP 95, WBC 18.2, appendix 10.5 mm, local peritonitis, Alvarado 9):
```json
{"prediction":"surgery","surgery_probability":0.994,"threshold":0.55,"fields_missing":10,"model":"Logistic Regression v1.0.0","note":"Decision support only; the surgeon makes the final decision."}
```

**2. Child with mild signs** (CRP 2, WBC 7.1, appendix not seen, no peritonitis, Alvarado 3):
```json
{"prediction":"conservative","surgery_probability":0.053,"threshold":0.55,"fields_missing":10,"model":"Logistic Regression v1.0.0","note":"Decision support only; the surgeon makes the final decision."}
```

**3. Only 9 fields known** (no ultrasound, no urine tests):
```json
{"prediction":"conservative","surgery_probability":0.44,"threshold":0.55,"fields_missing":25,"model":"Logistic Regression v1.0.0","note":"Decision support only; the surgeon makes the final decision."}
```

**4. Invalid input** – `{"Age": 25, "Body_Temperature": 55, "Nausea": "maybe"}` → **HTTP 422**, every problem named:
```json
{"detail":[
 {"type":"less_than_equal","loc":["body","Age"],"msg":"Input should be less than or equal to 18.99","input":25},
 {"type":"less_than_equal","loc":["body","Body_Temperature"],"msg":"Input should be less than or equal to 43","input":55},
 {"type":"literal_error","loc":["body","Nausea"],"msg":"Input should be 'yes' or 'no'","input":"maybe"}]}
```

Example with curl against the live version, run from the project folder (on Windows PowerShell type `curl.exe`, because plain `curl` is a different command there; for a local server use `http://127.0.0.1:8000` instead):
```bash
curl.exe https://pediappendix.onrender.com/health
curl.exe -X POST https://pediappendix.onrender.com/predict -H "Content-Type: application/json" -d "@docs/api_examples/1_likely_surgery.json"
curl.exe -i -X POST https://pediappendix.onrender.com/predict -H "Content-Type: application/json" -d "@docs/api_examples/4_invalid.json"   # expect HTTP 422
```

---

## 5. Project structure

```
FinalProject_begide/
├── data/
│   ├── raw/pediatric_appendicitis.csv   original data (never modified)
│   ├── clean/                           cleaned but UNFILLED train/test sets from notebook 1 (used by notebooks 2–5)
│   └── processed/                       results written by run.py (CV, test, bootstrap, run log)
├── notebooks/                           1 data preparation · 2 EDA · 3 models · 4 evaluation · 5 interpretation
├── src/
│   ├── data_loader.py                   reads the CSV (core Python and pandas)
│   ├── validator.py                     counts data-quality problems with core Python
│   ├── preprocessing.py                 target, leakage removal, rule-based cleaning
│   ├── models.py                        the four candidate pipelines and their grids
│   ├── evaluation.py                    scores, threshold, Alvarado baseline, bootstrap
│   └── pipeline.py                      runs everything in order and saves the model
├── models/final_model.joblib            saved pipeline + metadata (created by run.py)
├── app/main.py                          FastAPI application
├── app/static/index.html                web form served at /
├── tests/test_pipeline.py               14 pytest tests
├── docs/                                API requests/responses, pytest output
├── run.py                               one command: train, tune, test once, save
└── requirements.txt
```

**Classes and responsibilities**

| Class (module) | Responsibility |
|---|---|
| `DataLoader` (data_loader) | Reads the raw file: `read_rows()` with `open()` + `csv` (list of dicts), `read_dataframe()` with pandas. Clear error if the file is missing. |
| `Check` → `RangeCheck`, `CategoryCheck`, `InfantHeightCheck` (validator) | One data-quality rule each, all with the same `run(row)` method (inheritance + polymorphism). |
| `DataValidator` (validator) | Loops over all checks and counts missing values, out-of-range values, unknown categories, inconsistencies and duplicates. |
| `Preprocessor` (preprocessing) | Builds the target, drops the unlabeled child and the leakage columns, keeps the 34 raw features. |
| `ClinicalCleaner` (preprocessing) | sklearn transformer: impossible values → missing, text → numbers, missing-diameter flag. First step of the saved pipeline, so the API cleans new input exactly like training data. |
| `ModelFactory` (models) | Builds the four pipelines (cleaner → median imputer → [scaler] → model) and their search grids. |
| `Evaluator` (evaluation) | Scores, threshold choice, Alvarado baseline and bootstrap confidence intervals. |
| `PediAppendixProject` (pipeline) | **Composition**: owns one of each class above and runs load → validate → split → tune → test once → save. |

**Class diagram**

```
                    PediAppendixProject
   ┌──────────┬──────────┼──────────────┬──────────────┐
   ▼          ▼          ▼              ▼              ▼
DataLoader DataValidator Preprocessor  ModelFactory   Evaluator
              │ uses list of               │ builds Pipeline:
              ▼                            ▼
            Check (base)          ClinicalCleaner → SimpleImputer → StandardScaler → model
   ┌──────────┼───────────────┐
RangeCheck CategoryCheck InfantHeightCheck
```

Why it is maintainable: each class has one job and can be tested alone (the tests do this); a new data rule is one new `Check` line; a new model is one new entry in `ModelFactory`; private attributes (`_path`, `_checks`, `_features`) are only reached through methods or read-only properties.

**Data-structure choices (core Python, `validator.py`)**

- **Set** for `REQUIRED_COLUMNS` and the allowed values (`{"yes", "no"}`): "is this value allowed?" is an instant lookup, and `REQUIRED_COLUMNS - set(columns)` lists every missing column in one step. A set is also used to find duplicate rows.
- **Tuple** for each `(low, high)` medical range in `VALID_RANGES`, and for each row fingerprint: a medical limit must never change while the program runs, and a tuple cannot be modified by accident. Tuples are also hashable, so a row fingerprint can go into the duplicate-detection set.
- **Dict** for the problem counts (`counts["out_of_range"]`) and for column → range / column → allowed values: each value is found by a readable name instead of a position.
- **List** for `bad_cells`: keeps the problems in file order so the report can show the line number of each one.

**Data-quality record**

| Issue | Evidence | Decision | Reason | Rejected alternative |
|---|---|---|---|---|
| Missing target | 1 child without `Management` | Remove the row | Cannot learn or test without a label | Guess the label |
| Leakage columns | `Severity`: every complicated case had surgery; `Length_of_Stay` known only after treatment | Drop `Management`, `Severity`, `Diagnosis`, `Length_of_Stay`, `Diagnosis_Presumptive`, `US_Number` | Not known when the decision is made (`US_Number` is an ID) | Keep them (unrealistically perfect model) |
| Near-empty columns | 18 columns > 50% missing (e.g. `Abscess_Location` 98%) | Drop | Filling more than half of a column invents data | Fill them all |
| No complete row | 0 of 782 rows are complete | Median imputation **inside the pipeline** | Keeps all children; median is robust to skew (CRP mean 32 vs median 7) | Drop incomplete rows (loses every child) |
| Appendix not seen on ultrasound | `Appendix_Diameter` 36% missing | Median fill + `Appendix_Diameter_missing` flag | The missing value itself carries information | Fill without a flag |
| Impossible values | Temperature 26.9 °C; 2 BMIs < 10; 3 children < 1 year but > 100 cm; RBC 14, hemoglobin 36, RDW up to 86.9 (11 values) | Set to missing, then impute | Measurement or typing errors | Keep (distorts the model) or drop the rows |
| Text categories | yes/no, urine `no/+/++/+++`, peritonitis `no/local/generalized`, stool | yes/no → 1/0; ordered levels → 0–3; stool → two 0/1 columns | Keep the natural order where it exists | Label-encode stool (invents an order) |

**Leakage risk prevented by the pipeline.** In the first notebook version the medians were computed once on the whole training set before cross-validation, so each validation fold had already influenced the values used to fill it. Now notebook 1 saves the data unfilled (`data/clean/train_unfilled.csv`, `test_unfilled.csv`), and in both the notebooks and `run.py`, `SimpleImputer` (and `StandardScaler`) are steps inside the Pipeline, so `GridSearchCV` re-learns them on the 4 training folds only. Notebooks 3–5 therefore show exactly the same numbers as `run.py`, this README and the report. The test set never influences any fitted value.

---

## 6. Results summary

All numbers come from `python run.py` (see `data/processed/run_output.txt`). Notebooks 3–5 use the same unfilled data with the imputer inside the pipeline, so they show exactly the same numbers.

**Setup.** 80/20 stratified split (`random_state=42`): 624 training / 157 test children. Every model is tuned with `GridSearchCV` (5-fold stratified CV, scored by surgery F1) on the training set only.

**Candidate models.** The proposal planned Decision Tree, kNN and Random Forest; **Logistic Regression** was added as a simple, interpretable linear model.

| Model | Why it was tried | Search space | Selected parameters |
|---|---|---|---|
| Logistic Regression | Linear, fast, coefficients show the direction of each sign – easy to explain to doctors | `C` ∈ {0.01, 0.1, 1, 10}, `class_weight` ∈ {None, balanced} | `C=0.1`, `class_weight=balanced` |
| kNN | No shape assumptions; "children like this one" | `n_neighbors` ∈ {3, 5, 9, 15, 21, 31}, `weights` ∈ {uniform, distance} | `n_neighbors=5`, `uniform` |
| Decision Tree | Readable if-then rules, handles interactions | `max_depth` ∈ {2, 3, 4, 5, 7, None}, `min_samples_leaf` ∈ {1, 5, 10, 20}, `class_weight` ∈ {None, balanced} | `max_depth=5`, `min_samples_leaf=1`, `None` |
| Random Forest | Many trees averaged – more stable than one tree | `max_depth` ∈ {3, 5, 8, None}, `min_samples_leaf` ∈ {1, 3, 5}, `class_weight` ∈ {None, balanced}, 200 trees | `max_depth=None`, `min_samples_leaf=1`, `None` |

**Cross-validation results (training set, mean ± std over 5 folds)**

| Model | Surgery F1 | Surgery recall | ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | **0.798 ± 0.043** | **0.824 ± 0.028** | **0.912 ± 0.030** |
| Random Forest | 0.803 ± 0.024 | 0.760 ± 0.031 | 0.904 ± 0.014 |
| Decision Tree | 0.758 ± 0.043 | 0.714 ± 0.055 | 0.824 ± 0.047 |
| kNN | 0.700 ± 0.034 | 0.643 ± 0.032 | 0.829 ± 0.030 |
| Alvarado ≥ 7 rule (baseline, whole training set, notebook 3) | 0.587 | 0.597 | 0.682 |

**Chosen model: Logistic Regression.** The selection rule mirrors the success criterion: *highest CV F1 among models with CV recall ≥ 80%*. Only Logistic Regression reaches 80% recall in CV. Random Forest's F1 is 0.005 higher, which is far smaller than the fold-to-fold spread (± 0.02–0.04), while its recall is 6 points lower – and a missed surgery is the costly error. Logistic Regression is also easier to explain to clinicians. The decision threshold (**0.55**) was chosen from out-of-fold training predictions: the best F1 among thresholds with recall ≥ 80%.

**Final test-set result (used once, 157 children, 60 surgery)**

| | Surgery F1 | Recall | Precision | Accuracy | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.759** | **0.733** | 0.786 | 0.822 | 0.892 |
| Alvarado ≥ 7 rule | 0.595 | 0.600 | 0.590 | 0.688 | 0.694 |

95% bootstrap intervals (2000 resamples of the test set): model F1 0.667–0.842 · recall 0.625–0.844 · F1 gain over Alvarado **+0.060 to +0.273**.

**Success criterion: partly met.**
-  F1 above the Alvarado rule (0.759 vs 0.595); the whole confidence interval of the gain is above zero.
-  Recall 0.733 < 0.80: the model caught 44 of the 60 surgery children and missed 16 (confusion matrix printed by `run.py`: 85 correct conservative, 12 false alarms, 16 missed surgeries, 44 caught surgeries). The 80% target lies inside the 95% interval, so the test set is too small to say whether the true recall is above or below 80%. The threshold was **not** changed after seeing the test result, because that would make the test result optimistic.

Most important features (permutation importance and coefficients, notebook 5): **Peritonitis**, **Appendix_Diameter**, **CRP**.

---

## 7. Limitations

- **One hospital.** All data comes from one German children's hospital (2016–2021). Patients, equipment and practice differ elsewhere; the model must be validated on local data before use anywhere else, including Rwanda.
- **Small and incomplete data.** 781 labeled children, no complete row, and `Appendix_Diameter` missing for 36%. With only 60 surgery children in the test set, one child changes recall by 1.7 points – hence the wide confidence intervals.
- **Leakage columns removed.** `Diagnosis`, `Severity`, `Length_of_Stay`, `Diagnosis_Presumptive` (plus `Management`, the source of the target, and the ID `US_Number`) are only known after the decision, so they cannot be used.
- **Recall target not reached.** About 1 in 4 surgery children was predicted as conservative on the test set. A missed surgery can lead to perforation, so the model is **decision support only** – it must not replace a clinician's judgement.
- **The label is a decision, not the disease.** `surgery_needed` records what the surgeons decided at this hospital, so the model learns their practice, including any of its errors.
- **Overlapping features.** Several features repeat information (e.g. `Appendix_on_US` vs the missing-diameter flag, 0.97; Alvarado vs Paediatric Appendicitis Score, 0.84). Regularisation handles this, but individual coefficients should not be read as independent causal effects.
- **Missing values filled with the median** may not represent a child who was not tested because a doctor judged the test unnecessary.

---

## Extension: Model metadata and version information

When `run.py` saves the model, it also saves a metadata dictionary inside `models/final_model.joblib` (model name, version, training date and time, decision threshold, best parameters, CV F1/recall, test F1/recall, number of training rows, and the raw and model feature lists). The API returns it so a user can always see which model answered.

How to run it:

```bash
python run.py                      # trains and saves model + metadata
python -m uvicorn app.main:app --reload      # start the API
curl http://127.0.0.1:8000/health      # status + model name, version, training date
curl http://127.0.0.1:8000/model-info  # full metadata
```

Example `/health` response:
```json
{"status":"ok","model":"Logistic Regression","version":"1.0.0","trained_at":"2026-12-06T14:09:11"}
```

Every `/predict` response also names the model version that produced it (`"model": "Logistic Regression v1.0.0"`). To release a new model, change `MODEL_VERSION` in `src/pipeline.py` and run `python run.py` again.

---

## 8. AI Use Statement

- **Notebooks 1–5 , src , tests:** i used claude to test and structure my codes  and also explanations with anogies , also comment my codes
- **EDA interpretations :**  Claude reviewed my interpretations   for factual accuracy against the outputs and consistency with the final model, and I applied its corrections where it corrected me
- **This README:** helped me with structuring the readme and report and class diagram and also commenting and vocabulary and structuring tables and some references.

- **Styling index.html:** helped me style index.html so the people testing it can test easily on a ui
- **Overall:** I used it reviewing, debugging and structurring also and learanig as it explained to me each decision and the consequences to my project




