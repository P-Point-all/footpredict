import os
import tempfile
import uuid
import time
import json
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Form, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Dict
from src.data import preprocess_data
from typing import Any, Literal
from src.model import StaticDoublePoisson, DynamicBivariatePoisson, BaseFootballModel

#uvicorn api:app --reload --host 127.0.0.1 --port 8000  

app = FastAPI(title="FootPredict API",description="Game prediction and season simulation API for football using different models.")

# --- MEMORY STORAGE (Demo mode) ---
SESSIONS: Dict[str, dict] = {}
TASKS: Dict[str, dict] = {}
UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "footpredict_sessions")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- MODELS MANAGEMENT ---
ModelType = Literal["static_double", "dynamic_bivariate"]

MODEL_CLASSES: dict[ModelType, type[BaseFootballModel]] = {
    "static_double": StaticDoublePoisson,
    "dynamic_bivariate": DynamicBivariatePoisson,
}

# =====================================================================
# --- HEALTH CHECK ---
# =====================================================================

@app.get("/api/v1/health", tags=["System"])
def health_check() -> dict[str, str]:
    """Lightweight liveness probe for Docker and cloud orchestrators."""
    return {"status": "ok"}

# =====================================================================
# --- SESSION MANAGEMENT ---
# =====================================================================
def get_session_state(session_id: str) -> dict[str, Any]:
    """Retrieve session state or raise 404 if session_id does not exist."""
    if session_id not in SESSIONS:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found. Please upload data first.",
        )
    return SESSIONS[session_id]


def get_session_model(session_id: str, model_type: ModelType) -> BaseFootballModel:
    """Retrieve a specific trained model from the given session."""
    session = get_session_state(session_id)
    models = session.get("models", {})
    if model_type not in models:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_type}' is not trained for session '{session_id}'. Call /train first.",
        )
    return models[model_type]
    
# =====================================================================
# --- PYDANTIC SCHEMES ---
# =====================================================================

class ColumnMappingRequest(BaseModel):
    session_id: str
    selected_cols: list[str]
    
class TrainRequest(BaseModel):
    session_id: str
    model_type: ModelType = "dynamic_bivariate"
    n_is_sim: int = Field(
        default=100,
        ge=10,
        le=1000,
        description="Number of Importance Sampling draws (used only by dynamic_bivariate).",
    )
    xi: float = Field(
            default=0.01,
            ge=0.0,
            le=0.1,
            description="Weight decay coefficient (used only by Double Poisson).",
        )

class TrainResponse(BaseModel):
    session_id: str
    model_type: ModelType
    status: str
    n_teams: int
    teams: list[str]
    params: dict[str, float]

class MatchPredictionRequest(BaseModel):
    session_id: str
    model_type: ModelType
    home_team: str
    away_team: str
    horizon_weeks: int = Field(default=1, ge=1, le=38)
    top_k_scores: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of scores to return based on the highest probability.",
    )

class MatchPredictionResponse(BaseModel):
    session_id: str
    model_type: ModelType
    home_team: str
    away_team: str
    single_sim: str
    outcome_probs: dict[str, float]
    top_scores: dict[str, float]


class SingleSeasonSimulationRequest(BaseModel):
    session_id: str
    model_type: ModelType = "dynamic_bivariate"
    
class SingleSeasonSimulationResponse(BaseModel):
    session_id: str
    model_type: ModelType
    standings: list[dict[str, Any]]
    season_sim: list[dict[str, Any]]
    alpha: dict[str, list[float]] = {}
    beta: dict[str, list[float]] = {}

class MultiSeasonSimulationRequest(BaseModel):
    session_id: str
    model_type: ModelType = "dynamic_bivariate"
    n_simulations: int = Field(default=500, ge=10, le=10000)

class TeamSeasonKPI(BaseModel):
    title_prob: float
    top4_prob: float
    relegation_prob: float
    rank_counts: dict[int, float]


class MultiSeasonSimulationResponse(BaseModel):
    session_id: str
    model_type: ModelType
    n_simulations: int
    kpis: dict[str,TeamSeasonKPI]


class TeamStrengthResponse(BaseModel):
    session_id: str
    model_type: ModelType
    strengths: dict[str, dict[str, float]]  # team -> {"attack": float, "defense": float}


class TeamHistoryResponse(BaseModel):
    session_id: str
    team: str
    weeks: list[int]
    attack_mean: list[float]
    attack_std: list[float]
    defense_mean: list[float]
    defense_std: list[float]

# =====================================================================
# --- ROUTES DATA  ---
# =====================================================================

@app.post("/api/v1/data/upload")
async def upload_data(session_id: str = Form(...), files: List[UploadFile] = File(...)):
    """Save uploaded CSV files into a temporary session folder and return column headers."""
    session_dir = os.path.join(UPLOAD_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)
    
    saved_files: list[str] = []
    columns: list[str] = []
    for file in files:
        file_path = os.path.join(session_dir, file.filename)
        with open(file_path, "wb") as f:
            f.write(await file.read())
        saved_files.append(file_path)
    
    # Reading columns of first file for front mapping
    if saved_files:
        df_temp = pd.read_csv(saved_files[0], nrows=0)
        columns = df_temp.columns.tolist()
        
    SESSIONS[session_id] = {"files": saved_files,"df": None,"models": {}}
    return {"session_id": session_id,"columns": columns, "files_saved": len(saved_files)}

@app.post("/api/v1/data/preprocess")
def preprocess_session_data(payload: ColumnMappingRequest) -> dict[str, Any]:
    """Load, preprocess and store the unified DataFrame in session."""
    session_data = SESSIONS.get(payload.session_id)
    df_train, df_test = preprocess_data(session_data["files"],payload.selected_cols)
    session_data["df_train"] = df_train
    session_data["df_test"] = df_test
    return {"session_id": payload.session_id, "status": "preprocessed","train_matches": len(df_train),"simulation_matches": len(df_test)}

# =====================================================================
# --- POLYMORPHIC TRAINING & PREDICTION ROUTES ---
# =====================================================================

@app.post("/api/v1/model/train")
def train_model(payload: TrainRequest):
    session_data = get_session_state(payload.session_id)
    if not session_data:
        return {"error": "Session introuvable"}
    # Retrieve pre-processed training dataframe
    df_train = session_data["df_train"] 
    
    # Create model instance 
    model_cls = MODEL_CLASSES[payload.model_type]
    model_instance = model_cls()
    
    # Polymorphic fit call
    model_instance.fit(df_train, n_simulations_is=payload.n_is_sim, xi=payload.xi)
    # Store model instance in a model dictionnary to allow fitting differents models architectures with same data
    session_data["models"][payload.model_type] = model_instance
    
    # Clean parameters for JSON serialization (control if params is empty)
    raw_params = getattr(model_instance, "params", None) or {}
    clean_params = {k: float(v) for k, v in raw_params.items()}

    return TrainResponse(
        session_id=payload.session_id,
        model_type=payload.model_type,
        status="trained",
        n_teams=len(model_instance.teams),
        teams=list(model_instance.teams),
        params=clean_params,
    )
    
@app.post("/api/v1/predict/match")
def predict_match(payload: MatchPredictionRequest):
    # Get model
    session_data = get_session_state(payload.session_id)
    model = get_session_model(payload.session_id, payload.model_type)
    # Simple simulation
    res_sim = model.predict(payload.home_team, payload.away_team, horizon_weeks=payload.horizon_weeks)
    sim_string = f"{res_sim[payload.home_team]}-{res_sim[payload.away_team]}"
    # Proba simulation
    res_prob = model.predict_result(payload.home_team, payload.away_team, horizon_weeks=payload.horizon_weeks)
    # Multi-simulation
    res_score = model.predict_proba(payload.home_team, payload.away_team, horizon_weeks=payload.horizon_weeks)
    
    return MatchPredictionResponse(
        session_id=payload.session_id,
        model_type=payload.model_type,
        home_team=payload.home_team,
        away_team=payload.away_team,
        single_sim = sim_string,
        outcome_probs={k: float(v) for k, v in res_prob.items()},
        top_scores={s: float(p) for s, p in list(res_score.items())[:payload.top_k_scores]},
    )

@app.post("/api/v1/simulate/season/single")
def simulate_single_season(payload : SingleSeasonSimulationRequest):
    # Get model and test DataFrame
    session_data = get_session_state(payload.session_id)
    model = get_session_model(payload.session_id,payload.model_type)
    df_test = session_data["df_test"]
    originally_played = df_test["played"].to_numpy(dtype=bool)
    
    # Simulate season
    res_sim = model.predict_season(df_test)
    standings = res_sim["standings"]
    season_sim = res_sim["season_sim"]
    if payload.model_type == "dynamic_bivariate":
        alpha_list, beta_list = res_sim["alpha_list"],res_sim["beta_list"]
    elif payload.model_type == "static_double":
        alpha_list = {t: [float(v)] for t, v in model.alpha.items()}
        beta_list = {t: [float(v)] for t, v in model.beta.items()}
        
    sim_matches_df = season_sim.copy()
    sim_matches_df["is_simulated"] = ~originally_played
    
    standings_clean = json.loads(standings.to_json(orient="records"))
    season_sim_clean = sim_matches_df.where(pd.notnull(sim_matches_df), None).to_dict(orient="records")

    return SingleSeasonSimulationResponse(
        session_id= payload.session_id,
        model_type= payload.model_type,
        standings= standings_clean,
        season_sim= season_sim_clean,
        alpha_list= alpha_list,
        beta_list= beta_list
    )
    
# --- MULTI-SIMULATION LOGIC (ASYNCHRONE) ---
def run_monte_carlo(task_id: str, session_id: str, model_type: ModelType, n_sims: int):
    """Background task to simulate N seasons without API blockage """
    TASKS[task_id] = {"status": "processing", "progress": 0, "result": None}
    # Get model and test DataFrame
    session_data = get_session_state(session_id)
    model = get_session_model(session_id,model_type)
    df_test = session_data["df_test"]

    # List to score ranks
    records = []
    for sim_id in range(n_sims):
        # Simulate season
        res_sim = model.predict_season(df_test)
        standings = res_sim["standings"]
        # Store ranks
        sim_data = standings[['team', 'rank', 'points']].copy()
        sim_data['sim_id'] = sim_id
        records.append(sim_data)
        TASKS[task_id]["progress"] = int(((sim_id + 1) / n_sims) * 100)
        
    #Concatenate all simulation results
    all_sims_df = pd.concat(records, ignore_index=True)
    
    #Rank occurence matrix
    rank_counts = pd.crosstab(
        index=all_sims_df['team'], 
        columns=all_sims_df['rank']
    )
    # Rank probability matrix
    rank_probs = (rank_counts / n_sims * 100).round(1)
    # Title probability
    title_prob = rank_probs[1]

    # UCL qualification probability
    top_4_cols = [c for c in [1, 2, 3, 4] if c in rank_probs.columns]
    top_4_prob = rank_probs[top_4_cols].sum(axis=1)

    # Direct relegation probability
    relegation_cols = [c for c in [17, 18] if c in rank_probs.columns]
    relegation_prob = rank_probs[relegation_cols].sum(axis=1)
    
    # Create a TeamSeasonKPI for each team
    kpis_dict = {}
    for team, row in rank_counts.iterrows():
        team_kpi = TeamSeasonKPI(
            title_prob= title_prob[team],
            top4_prob= top_4_prob[team],
            relegation_prob= relegation_prob[team],
            rank_counts= row.to_dict()
        )
        kpis_dict[team] = team_kpi

    # Store result
    TASKS[task_id]["result"] = MultiSeasonSimulationResponse(
        session_id = session_id,
        model_type = model_type,
        n_simulations = n_sims,
        kpis = kpis_dict
    )
    TASKS[task_id]["status"] = "completed"

@app.post("/api/v1/simulate/season/multi")
def start_multi_simulation(payload: MultiSeasonSimulationRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    background_tasks.add_task(run_monte_carlo, task_id, payload.session_id, payload.model_type,payload.n_simulations)
    return {"task_id": task_id}

@app.get("/api/v1/simulate/status/{task_id}")
def get_simulation_status(task_id: str):
    task = TASKS.get(task_id)
    if not task:
        return {"status": "error", "message": "Task introuvable"}
    return task

# =====================================================================
# --- UTILS POLYMORPHIC ROUTES ---
# =====================================================================

@app.get("/api/v1/model/{session_id}/teams")
def get_teams(session_id: str, model_type: ModelType):
    """Return the list of teams for a given session and a given model type."""
    model = get_session_model(session_id, model_type)
    teams = model.teams
    return {"session_id": session_id, "model_type": model_type, "teams": teams}

@app.get("/api/v1/model/{session_id}/strengths")
def get_team_strengths(
    session_id: str ,
    model_type: ModelType ,
) -> TeamStrengthResponse:
    """Return latest attack, defense for all teams in the session."""
    model = get_session_model(session_id, model_type)
    strengths: dict[str, float] = {}

    for team in model.teams:
        att_raw = model.alpha[team]
        def_raw = model.beta[team]
        att_val = float(att_raw[-1]) if isinstance(att_raw, (list, np.ndarray)) else float(att_raw)
        def_val = float(def_raw[-1]) if isinstance(def_raw, (list, np.ndarray)) else float(def_raw)
        
        strengths[team] = {
            "attack": att_val,
            "defense": def_val,
        }

    return TeamStrengthResponse(
        session_id=session_id,
        model_type=model_type,
        strengths=strengths,
    )

# =====================================================================
#  --- DYNAMIC-MODEL-ONLY ROUTES ---
# =====================================================================

@app.get("/api/v1/teams/history/{team_name}", response_model=TeamHistoryResponse)
def get_team_dynamic_history(
    team_name: str,
    session_id: str ,
) -> TeamHistoryResponse:
    """Return weekly posterior mean and std trajectories for a team (dynamic model only)."""
    model = get_session_model(session_id, "dynamic_bivariate")
    assert isinstance(model, DynamicBivariatePoisson)

    if team_name not in model.teams:
        raise HTTPException(
            status_code=404,
            detail=f"Team '{team_name}' not found. Available teams: {model.teams}",
        )

    T = len(model.alpha[team_name])

    att_mean = model.alpha[team_name]
    def_mean = model.beta[team_name]

    if hasattr(model, "alpha_std") and model.alpha_std is not None:
        att_std = model.alpha_std[team_name]
        def_std = model.beta_std[team_name]
    else:
        att_std = [0.0] * T
        def_std = [0.0] * T

    return TeamHistoryResponse(
        session_id=session_id,
        team=team_name,
        weeks=list(range(1, T + 1)),
        attack_mean=att_mean,
        attack_std=att_std,
        defense_mean=def_mean,
        defense_std=def_std,
    )