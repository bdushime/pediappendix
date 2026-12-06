# API requests and responses (recorded 2026-12-06 14:09)

## GET /
```json
{"message":"PediAppendix API. POST a child's admission data to /predict. Docs: /docs"}
```

## GET /health
```json
{"status":"ok","model":"Logistic Regression","version":"1.0.0","trained_at":"2026-12-06T14:09:11"}
```

## POST /predict  (1_likely_surgery.json)
Request:
```json
{"Age": 10.5, "Sex": "male", "Height": 142, "Weight": 35, "BMI": 17.4, "Body_Temperature": 38.6,
 "Alvarado_Score": 9, "Paedriatic_Appendicitis_Score": 8, "Appendix_on_US": "yes", "Appendix_Diameter": 10.5,
 "Migratory_Pain": "yes", "Lower_Right_Abd_Pain": "yes", "Contralateral_Rebound_Tenderness": "yes",
 "Coughing_Pain": "yes", "Nausea": "yes", "Loss_of_Appetite": "yes", "WBC_Count": 18.2,
 "Neutrophil_Percentage": 86, "Neutrophilia": "yes", "CRP": 95, "Peritonitis": "local", "Free_Fluids": "yes",
 "Stool": "normal", "US_Performed": "yes"}
```
Response:
```
{"prediction":"surgery","surgery_probability":0.994,"threshold":0.55,"fields_missing":10,"model":"Logistic Regression v1.0.0","note":"Decision support only; the surgeon makes the final decision."}
HTTP 200
```

## POST /predict  (2_likely_conservative.json)
Request:
```json
{"Age": 8.2, "Sex": "female", "Height": 128, "Weight": 26, "BMI": 15.9, "Body_Temperature": 37.0,
 "Alvarado_Score": 3, "Paedriatic_Appendicitis_Score": 2, "Appendix_on_US": "no",
 "Migratory_Pain": "no", "Lower_Right_Abd_Pain": "yes", "Contralateral_Rebound_Tenderness": "no",
 "Coughing_Pain": "no", "Nausea": "no", "Loss_of_Appetite": "no", "WBC_Count": 7.1,
 "Neutrophil_Percentage": 55, "Neutrophilia": "no", "CRP": 2, "Peritonitis": "no", "Free_Fluids": "no",
 "Stool": "constipation", "US_Performed": "yes", "Ketones_in_Urine": "no"}
```
Response:
```
{"prediction":"conservative","surgery_probability":0.053,"threshold":0.55,"fields_missing":10,"model":"Logistic Regression v1.0.0","note":"Decision support only; the surgeon makes the final decision."}
HTTP 200
```

## POST /predict  (3_partial_data.json)
Request:
```json
{"Age": 13.0, "Sex": "male", "Body_Temperature": 37.8, "WBC_Count": 14.5, "CRP": 30,
 "Lower_Right_Abd_Pain": "yes", "Nausea": "yes", "Peritonitis": "no", "Alvarado_Score": 6}
```
Response:
```
{"prediction":"conservative","surgery_probability":0.44,"threshold":0.55,"fields_missing":25,"model":"Logistic Regression v1.0.0","note":"Decision support only; the surgeon makes the final decision."}
HTTP 200
```

## POST /predict  (4_invalid.json)
Request:
```json
{"Age": 25, "Body_Temperature": 55, "Nausea": "maybe"}
```
Response:
```
{"detail":[{"type":"less_than_equal","loc":["body","Age"],"msg":"Input should be less than or equal to 18.99","input":25,"ctx":{"le":18.99}},{"type":"less_than_equal","loc":["body","Body_Temperature"],"msg":"Input should be less than or equal to 43","input":55,"ctx":{"le":43.0}},{"type":"literal_error","loc":["body","Nausea"],"msg":"Input should be 'yes' or 'no'","input":"maybe","ctx":{"expected":"'yes' or 'no'"}}]}
HTTP 422
```

