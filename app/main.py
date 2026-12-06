"""PediAppendix API.

Start:  python -m uvicorn app.main:app --reload
        then open http://127.0.0.1:8000 (web form) or http://127.0.0.1:8000/docs (API docs)

The model is loaded ONCE when the server starts (lifespan), not on every request.
Every field is optional because in real life some tests are not done; the pipeline's
imputer fills what is missing. Values outside medical ranges are rejected with HTTP 422.
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = "models/final_model.joblib"
PAGE = Path(__file__).parent / "static" / "index.html"   # the web form for testers
state = {}  # holds the loaded model while the server runs

YesNo = Optional[Literal["yes", "no"]]
Urine = Optional[Literal["no", "+", "++", "+++"]]


@asynccontextmanager
async def lifespan(app):
    bundle = joblib.load(MODEL_PATH)          # hired once in the morning
    state["pipeline"] = bundle["pipeline"]
    state["metadata"] = bundle["metadata"]
    yield
    state.clear()


app = FastAPI(title="PediAppendix API",
              description="Predicts whether a child with abdominal pain will need surgery.",
              version="1.0.0", lifespan=lifespan)


class Patient(BaseModel):
    """One child at admission. Same raw columns (and text values) as the original data."""
    model_config = ConfigDict(extra="forbid")  # a misspelled field name is an error, not ignored

    Age: Optional[float] = Field(None, ge=0, le=18.99, description="years")
    Sex: Optional[Literal["male", "female"]] = None
    Height: Optional[float] = Field(None, ge=40, le=220, description="cm")
    Weight: Optional[float] = Field(None, ge=2, le=200, description="kg")
    BMI: Optional[float] = Field(None, ge=10, le=60)
    Body_Temperature: Optional[float] = Field(None, ge=30, le=43, description="degrees C")
    Alvarado_Score: Optional[int] = Field(None, ge=0, le=10)
    Paedriatic_Appendicitis_Score: Optional[int] = Field(None, ge=0, le=10)
    Appendix_on_US: YesNo = None
    Appendix_Diameter: Optional[float] = Field(None, ge=1, le=30, description="mm")
    Migratory_Pain: YesNo = None
    Lower_Right_Abd_Pain: YesNo = None
    Contralateral_Rebound_Tenderness: YesNo = None
    Coughing_Pain: YesNo = None
    Nausea: YesNo = None
    Loss_of_Appetite: YesNo = None
    WBC_Count: Optional[float] = Field(None, ge=0, le=100, description="x10^9/L")
    Neutrophil_Percentage: Optional[float] = Field(None, ge=0, le=100)
    Neutrophilia: YesNo = None
    RBC_Count: Optional[float] = Field(None, ge=1, le=8)
    Hemoglobin: Optional[float] = Field(None, ge=3, le=25)
    RDW: Optional[float] = Field(None, ge=5, le=30)
    Thrombocyte_Count: Optional[float] = Field(None, ge=10, le=2000)
    CRP: Optional[float] = Field(None, ge=0, le=500, description="mg/L")
    Ketones_in_Urine: Urine = None
    RBC_in_Urine: Urine = None
    WBC_in_Urine: Urine = None
    Dysuria: YesNo = None
    Stool: Optional[Literal["normal", "constipation", "diarrhea", "constipation, diarrhea"]] = None
    Peritonitis: Optional[Literal["no", "local", "generalized"]] = None
    Psoas_Sign: YesNo = None
    Ipsilateral_Rebound_Tenderness: YesNo = None
    US_Performed: YesNo = None
    Free_Fluids: YesNo = None


class Prediction(BaseModel):
    prediction: Literal["surgery", "conservative"]
    surgery_probability: float
    threshold: float
    fields_missing: int
    model: str
    note: str


@app.get("/", include_in_schema=False)
def web_form():
    """A simple web page: a form that sends the child's data to /predict and shows the answer."""
    return FileResponse(PAGE)


@app.get("/api")
def home():
    return {"message": "PediAppendix API. POST a child's admission data to /predict. "
                       "Web form: /  Docs: /docs"}


@app.get("/health")
def health():
    if "pipeline" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    meta = state["metadata"]
    return {"status": "ok", "model": meta["model_name"], "version": meta["version"],
            "trained_at": meta["trained_at"]}


@app.get("/model-info")
def model_info():
    """Extra credit: model metadata and version information saved by run.py."""
    return state["metadata"]


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient):
    record = patient.model_dump()
    row = pd.DataFrame([record])
    proba = float(state["pipeline"].predict_proba(row)[0, 1])
    threshold = state["metadata"]["threshold"]
    return Prediction(
        prediction="surgery" if proba >= threshold else "conservative",
        surgery_probability=round(proba, 3),
        threshold=threshold,
        fields_missing=sum(v is None for v in record.values()),
        model=f"{state['metadata']['model_name']} v{state['metadata']['version']}",
        note="Decision support only; the surgeon makes the final decision.",
    )
