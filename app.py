import streamlit as st
import requests
import time
import pandas as pd
import numpy as np
import plotly.express as px
from src.utils import highlight_standing_rows
import os

API_URL = os.getenv("API_URL", "http://localhost:8000/api/v1").rstrip("/")

MODEL_OPTIONS = {
    "dynamic_bivariate": "Dynamic Bivariate Poisson (Koopman & Lit)",
    "static_double": "Static Double Poisson (Dixon & Coles)",
}

st.set_page_config(page_title="FootPredict", page_icon="⚽", layout="wide")

# --- SESSION Initialization ---
if "session_id" not in st.session_state:
    st.session_state.session_id = "sess_" + str(int(time.time()))
if "active_model" not in st.session_state:
    st.session_state.active_model = "dynamic_bivariate"
if "trained_models" not in st.session_state:
    st.session_state.trained_models = []
if "train_model_selector" not in st.session_state:
    st.session_state.train_model_selector = "dynamic_bivariate"
# Apply pending model switch BEFORE the selectbox widget is instantiated
if "pending_active_model" in st.session_state:
    st.session_state.active_model = st.session_state.pop("pending_active_model")
# Initialize a per-model dictionary in session_state
if "trained_params" not in st.session_state:
    st.session_state["trained_params"] = {}
    
@st.cache_data(show_spinner=False)
def fetch_teams_cached(session_id: str, model_type: str) -> list[str] | None:
    """Fetch and cache teams list from API. Returns None if session/model is missing (404)."""
    res = requests.get(
        f"{API_URL}/model/{session_id}/teams",
        params={"model_type": model_type},
        timeout=10,
    )
    if res.status_code == 200:
        return res.json().get("teams", [])
    return None

# ==========================================
# GLOBAL TOP HEADER: STATUS & MODEL SELECTOR
# ==========================================

st.title("⚽ FootPredict - Modelisation & Simulation")

trained_models: list[str] = st.session_state.trained_models

with st.container(border=True):
    col_sel, col_badges = st.columns([2, 3], vertical_alignment="center")

    with col_sel:
        st.selectbox(
            label="Active Model (used across all prediction tabs)",
            options=list(MODEL_OPTIONS.keys()),
            format_func=lambda k: f"{MODEL_OPTIONS[k]} {'✅' if k in trained_models else '⚠️'}",
            key="active_model",
        )

    with col_badges:
        st.markdown("**Session Training Status:**")
        badge_cols = st.columns(len(MODEL_OPTIONS))
        for idx, (m_key, m_label) in enumerate(MODEL_OPTIONS.items()):
            short_name = "Dynamic Bivariate" if m_key == "dynamic_bivariate" else "Static Double"
            if m_key in trained_models:
                badge_cols[idx].success(f"✅ {short_name}: Trained")
            else:
                badge_cols[idx].warning(f"⚠️ {short_name}: Not trained")
                
# Global variables available in every tab
active_model: str = st.session_state.active_model
is_active_model_trained: bool = active_model in trained_models

tab_data, tab_match, tab_saison = st.tabs(["📁 Data & Models", "⚔️ Match Simulation", "🏆 Season Simulation"])

# ==========================================
# ONGLET 1 :  Data & Models
# ==========================================
with tab_data:
    st.header("1. Data Importation")
    st.info("⚠️ Dont forget to include the file of the season you want to simulate (current or fictive season).")
    
    uploaded_files = st.file_uploader("Load your CSV files (Historical + Current season)", type="csv", accept_multiple_files=True)
    
    if uploaded_files:
        if st.button("Upload files"):
            with st.spinner("Upload in progress..."):
                files = [("files", (file.name, file.getvalue(), "text/csv")) for file in uploaded_files]
                res = requests.post(f"{API_URL}/data/upload", data={"session_id": st.session_state.session_id}, files=files)
                if res.status_code == 200:
                    st.session_state.columns = res.json()["columns"]
                    # Reset trained models list when new dataset is uploaded
                    st.session_state.trained_models = []
                    st.session_state.multi_sim_results = None
                    st.success(f"{res.json()['files_saved']} file(s) successfully uploaded!")
    
    if "columns" in st.session_state:
        st.header("2. Model configuration")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Columns mapping")
            cols = st.session_state.columns
            map_date = st.selectbox("Date", cols)
            map_home = st.selectbox("Home Team", cols)
            map_away = st.selectbox("Away Team", cols)
            map_hg = st.selectbox("Home Goals", cols)
            map_ag = st.selectbox("Away goals", cols)
            
        with col2:
            st.subheader("Algorithm parameters")
            train_model_type = st.radio("Model to train:",options=list(MODEL_OPTIONS.keys()),format_func=lambda k: MODEL_OPTIONS[k],key="train_model_selector")
            selected_train_model: str = st.session_state.train_model_selector
            # Importance sampling iterations 
            n_is_sims = 100
            # Weight decay coefficient
            xi = 0
            # Slider for Weight decay for Double Poisson
            if selected_train_model == "static_double":
                xi = st.slider("Weight decay coefficient", min_value=0.0, max_value=0.1, value=0.01, step=0.01,key= "xi_slider",help="Higher values increase regularization strength.")
            
            # Slider for IS iterations and Warning for Bivariate model
            if selected_train_model == "dynamic_bivariate":
                n_is_sims = st.slider("Number of Importance Sampling iterations", min_value=10, max_value=1000, value=100, step=10,key= "n_is_sims_slider",help="More draws increase hyper-parameter accuracy but lengthen training time.")
                st.warning(f"The training should take approximately {60 + n_is_sims*10} seconds.") 
                
            if st.button("🚀 Launch Training", type="primary"):
                selected_cols = [map_date,map_home,  map_away, map_hg, map_ag]
                payload_preprocess = {"session_id": st.session_state.session_id, "selected_cols": selected_cols}
                res_prep = requests.post(f"{API_URL}/data/preprocess", json=payload_preprocess)
                if res_prep.status_code != 200:
                    st.error(f"Preprocessing failed: {res_prep.text}")
                else:
                    payload_train = {"session_id": st.session_state.session_id, "model_type": selected_train_model, "n_is_sim": n_is_sims, "xi": xi}
                
                    with st.spinner(f"Training {MODEL_OPTIONS[train_model_type]} in progress..."):
                        # Request training route
                        res = requests.post(f"{API_URL}/model/train", json=payload_train)
                        if res.status_code == 200:
                            if selected_train_model not in st.session_state.trained_models:
                                st.session_state.trained_models.append(selected_train_model)
                            train_data = res.json()
                            st.session_state["trained_params"][selected_train_model] = train_data.get("params", {})
                            st.session_state.pending_active_model = selected_train_model
                            st.session_state.multi_sim_results = None
                            st.toast(f"{MODEL_OPTIONS[train_model_type]} trained!", icon="✅")
                            st.rerun()
                            
            # 2. Display estimated hyperparameters/parameters once available in session_state:
            current_params = st.session_state["trained_params"].get(active_model)
            if current_params:
                st.subheader("Estimated Model Parameters")

                # Human-readable labels & tooltips for each parameter
                param_meta = {
                    "delta": ("Home Advantage (δ)", "Log-scale boost applied to home team scoring rate."),
                    "xi": ("Weight Decay (ξ)", "Regularization strength for Double Poisson model."),
                    "gamma": ("Goal Correlation (γ / λ₃)", "Shared bivariate Poisson intensity capturing match draw/goal correlation."),
                    "phi_alpha": ("Attack Persistence (φα)", "AR(1) persistence of team attacking strength across matchweeks."),
                    "phi_beta": ("Defense Persistence (φβ)", "AR(1) persistence of team defensive strength across matchweeks."),
                    "sigma_alpha": ("Attack Innovation Std (σα)", "Weekly random walk volatility of attacking strength."),
                    "sigma_beta": ("Defense Innovation Std (σβ)", "Weekly random walk volatility of defensive strength."),
                    "k_alpha": ("Attack Score Sensitivity (Kα)", "Score-driven update weight for attacking strength."),
                    "k_beta": ("Defense Score Sensitivity (Kβ)", "Score-driven update weight for defensive strength."),
                }

                # Filter only parameters present in the current model
                available_keys = [k for k in param_meta if k in current_params]
                # Include any extra parameter not listed in param_meta
                extra_keys = [k for k in current_params if k not in param_meta]
                all_keys = available_keys + extra_keys

                # Display cleanly in rows of up to 3 metric cards
                cols_per_row = 3
                for i in range(0, len(all_keys), cols_per_row):
                    row_keys = all_keys[i : i + cols_per_row]
                    cols = st.columns(len(row_keys))
                    for col, key in zip(cols, row_keys):
                        label, help_text = param_meta.get(key, (key, None))
                        val = current_params[key]
                        col.metric(label=label, value=f"{val:.5f}", help=help_text)
            else:
                st.info("Train the currently selected model to view its estimated parameters.")
# ==========================================
# ONGLET 2 : MATCH SIMULATION
# ==========================================
with tab_match:
    st.header("One-Shot Prediction")
    if not is_active_model_trained:
        st.warning(f"Model '{MODEL_OPTIONS[active_model]}' is not trained yet. Train it in the Data & Models tab or switch to a trained model above.")
    else:
        # Get team names
        teams = fetch_teams_cached(st.session_state.session_id, active_model)
        
        col1, col2 = st.columns(2)
        home_team = col1.selectbox("Home Team", teams, key="home")
        away_team = col2.selectbox("Away Team", teams, key="away")
        
        horizon_weeks = 1  # Default value for static_double
        
        if active_model == "dynamic_bivariate":
            horizon_weeks = st.slider("Forecast horizon (weeks ahead)", min_value=1, max_value=15, value=1)
        
        if home_team == away_team:
            st.error("Players can't play against themselves")
        elif st.button("⚽ Simulate match", type="primary"):
            with st.spinner("Retrieving strengths..."):
                # 1. Coefficients
                res_str = requests.get(f"{API_URL}/model/{st.session_state.session_id}/strengths",params={"model_type": active_model}).json()
                strengths = res_str["strengths"]
                
                c1, c2 = st.columns(2)
                c1.metric(f"Offensive {home_team} (α)", strengths[home_team]["attack"])
                c1.metric(f"Defensive {home_team} (β)", strengths[home_team]["defense"])
                c2.metric(f"Offensive {away_team} (α)", strengths[away_team]["attack"])
                c2.metric(f"Defensive {away_team} (β)", strengths[away_team]["defense"])
            
            with st.spinner("Simulating match..."):
                # 2. Prediction
                match_payload ={"session_id": st.session_state.session_id,"model_type": active_model,"home_team": home_team,"away_team": away_team, "horizon_weeks": horizon_weeks ,"top_k_scores": 5}
                res = requests.post(f"{API_URL}/predict/match",json = match_payload).json()
            
            st.markdown(f"<h1 style='text-align: center; color: #1f77b4;'>Simulated score : {res['single_sim']}</h1>", unsafe_allow_html=True)
            
            st.divider()
            col_chart1, col_chart2 = st.columns(2)
            
            with col_chart1:
                st.subheader("Outcome Probabilities (HDA)")
                df_probs = pd.DataFrame(list(res["outcome_probs"].items()), columns=["Outcome", "Probability"])
                fig1 = px.pie(df_probs, values='Probability', names="Outcome", color="Outcome",
                              color_discrete_map={home_team:"green", "Draw":"gray", away_team:"red"})
                st.plotly_chart(fig1, use_container_width=True)
                
            with col_chart2:
                st.subheader("Top 5 Exact Scores")
                df_scores = pd.DataFrame(list(res["top_scores"].items()), columns=["Score", "Prob (%)"])
                # Keep only 5 most probable scores
                df_scores = df_scores.sort_values(by="Prob (%)", ascending=True)
                fig2 = px.bar(df_scores.sort_values(by="Prob (%)", ascending=True), x="Prob (%)", y="Score", orientation='h', text = "Prob (%)")
                fig2.update_traces(texttemplate='%{text:.2%}%', textposition='outside')
                fig2.update_layout(xaxis_tickformat=".1%",yaxis={'categoryorder': 'total ascending'}, margin=dict(l=10, r=10, t=20, b=20))
                st.plotly_chart(fig2, use_container_width=True)

# ==========================================
# ONGLET 3 : SEASON SIMULATION
# ==========================================
with tab_saison:
    st.header(f"Season simulator — {MODEL_OPTIONS[active_model]}")
    if not is_active_model_trained:
        st.warning(f"Model '{MODEL_OPTIONS[active_model]}' is not trained yet. Train it in the Data & Models tab or switch to a trained model above.")
    else:
        sim_mode = st.radio("Simulation mode", ["Unique Season", "Multi-Simulations (Monte Carlo)"], horizontal=True)
        
        if sim_mode == "Unique Season":
            if st.button("Launch simulation", type="primary"):
                with st.spinner("Simulation of remaining matches..."):
                    payload_single = {"session_id": st.session_state.session_id, "model_type": active_model}
                    res = requests.post(f"{API_URL}/simulate/season/single", json = payload_single)
                    if res.status_code == 200:
                        sim_data = res.json()
                        st.session_state["single_season_sim"] = sim_data
                        st.session_state["selected_matchweek"] = 1 # Default matchweek
                    else:
                        st.error(f"Simulation failed ({res.status_code}): {res.text}")    
                    
            if "single_season_sim" in st.session_state and st.session_state["single_season_sim"]:
                # Restrieve simulation results
                sim_data = st.session_state["single_season_sim"]
                df_matches = pd.DataFrame(sim_data.get("season_sim", []))    
                df_standings = pd.DataFrame(sim_data.get("standings", []))
                
                # Final standings display
                n_teams = len(df_standings)
                styled_table = (
                    df_standings.style
                    .apply(highlight_standing_rows, n_teams=n_teams, axis=1)
                    .format({"points": "{:.0f}", "gd": "{:+d}", "gf": "{:.0f}", "ga": "{:.0f}"}, na_rep="-")
                )
                st.subheader("Simulated Final Standings")
                st.dataframe(styled_table, use_container_width=True, hide_index=True)
                
                if not df_matches.empty and "t" in df_matches.columns:
                    st.divider()
                    st.subheader("Matchweek Results Explorer")

                    # Create a 1-based display matchweek number (1 to 34/38) mapped to internal index `t`
                    unique_t = sorted(df_matches["t"].unique().tolist())
                    t_to_mw = {t_val: idx + 1 for idx, t_val in enumerate(unique_t)}
                    mw_to_t = {idx + 1: t_val for idx, t_val in enumerate(unique_t)}
                    matchweeks = list(mw_to_t.keys())

                    # Ensure session state holds a valid matchweek number (1-based)
                    if "selected_mw_num" not in st.session_state or st.session_state["selected_mw_num"] not in matchweeks:
                        sim_rows = df_matches[df_matches.get("is_simulated", False) == True]
                        first_sim_t = int(sim_rows["t"].min()) if not sim_rows.empty else unique_t[0]
                        st.session_state["selected_mw_num"] = t_to_mw[first_sim_t]

                    # Navigation bar: [Previous button] [Slider] [Next button]
                    col_prev, col_slider, col_next = st.columns([1, 6, 1], vertical_alignment="bottom")

                    with col_prev:
                        if st.button("◀ Prev", use_container_width=True, disabled=(st.session_state["selected_mw_num"] <= matchweeks[0])):
                            st.session_state["selected_mw_num"] -= 1
                            st.rerun()

                    with col_next:
                        if st.button("Next ▶", use_container_width=True, disabled=(st.session_state["selected_mw_num"] >= matchweeks[-1])):
                            st.session_state["selected_mw_num"] += 1
                            st.rerun()

                    with col_slider:
                        selected_mw = st.select_slider(
                            "Select Matchweek",
                            options=matchweeks,
                            key="selected_mw_num",
                            format_func=lambda mw: f"Matchweek {mw}",
                        )
                        
                    # Filter fixtures for the selected matchweek
                    current_t = mw_to_t[selected_mw]
                    week_matches = df_matches[df_matches["t"] == current_t].copy()

                    # Badge indicating whether this matchweek was actually played or simulated
                    is_sim_week = bool(week_matches.get("is_simulated", pd.Series([True])).any())
                    status_badge = "🎲 Simulated Matchweek" if is_sim_week else "✅ Actual Played Matchweek"
                    st.caption(f"**Matchweek {selected_mw}** — {status_badge}")

                    # Format clean scoreboard table
                    display_df = pd.DataFrame({
                        "Home Team": week_matches["home_team"],
                        "Score": week_matches.apply(
                            lambda r: f"{int(r['home_goals'])} - {int(r['away_goals'])}", axis=1
                        ),
                        "Away Team": week_matches["away_team"],
                        "Status": week_matches.get("is_simulated", True).map(
                            lambda sim: "Simulated" if sim else "Played"
                        ),
                    })

                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Home Team": st.column_config.TextColumn("Home Team", width="medium"),
                            "Score": st.column_config.TextColumn("Score", width="small"),
                            "Away Team": st.column_config.TextColumn("Away Team", width="medium"),
                            "Status": st.column_config.TextColumn("Status", width="small"),
                        },
                    )
        else:
            # For later, to store results of simulation in the session data
            if "multi_sim_results" not in st.session_state:
                st.session_state.multi_sim_results = None
            n_sims = st.slider("Number of seasons to simulate", min_value=10, max_value=1000, value=100, step=10)
            
            if active_model == "static_double":
                st.warning(f"⏳ Estimation : {n_sims} simulations should approximately take {int(n_sims * 3)} seconds.") 
            else:
                st.warning(f"⏳ Estimation : {n_sims} simulations should approximately take {int(n_sims * 0.05)} seconds.") 
            
            if st.button("Launch Monte Carlo", type="primary"):
                # 1. Asynchrone request
                payload_multi = {"session_id": st.session_state.session_id, "model_type": active_model,"n_simulations": n_sims}
                res = requests.post(f"{API_URL}/simulate/season/multi", json=payload_multi).json()
                task_id = res["task_id"]
                
                # 2. Polling : Waiting interface with progression bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status = "processing"

                while status != "completed":
                    time.sleep(2) # Vérify API every second
                    poll_res = requests.get(f"{API_URL}/simulate/status/{task_id}").json()
                    status = poll_res["status"]
                    progress = poll_res.get("progress", 0)
                    
                    progress_bar.progress(progress)
                    status_text.text(f"Simulations in progress... {progress}%")
                    
                    if status == "completed":
                        #Persistent save in session data
                        st.session_state.multi_sim_results = poll_res["result"]
                        status_text.success("Simulations terminées !")
                
            # KPIs display
            if st.session_state.multi_sim_results is not None:
                results = st.session_state.multi_sim_results
                # Warn if displayed results were generated with a different model than active_model
                if results.get("model_type") != active_model:
                    st.info(
                        f"Showing cached Monte Carlo results from '{MODEL_OPTIONS[results['model_type']]}'. "
                        f"Click 'Launch Monte Carlo' to re-run with '{MODEL_OPTIONS[active_model]}'."
                    )
                    
                st.divider()
                kpis = results["kpis"]
                st.subheader("Key Performance Indicators (KPIs)")
                teams = list(kpis.keys())
                selected_team = st.selectbox("Show stats for :", teams,key="kpi_team_selector")
                
                # Show KPIs for selected team
                team_stats = kpis[selected_team]
                c1, c2, c3 = st.columns(3)
                c1.metric("🏆 Champion", f"{team_stats['title_prob']} %")
                c2.metric("⭐ Top 4 (LDC)", f"{team_stats['top4_prob']} %")
                c3.metric("🔻 Relegation", f"{team_stats['relegation_prob']} %")
                
                # Histogram of ranks
                st.divider()
                st.subheader(f"📊 Final rank distribution — {selected_team}")
                rank_dict = team_stats["rank_counts"]
                #Dissociation of ranks and counts
                ranks = np.array([int(r) for r in rank_dict.keys()])
                counts = np.array([int(c) for c in rank_dict.values()])
                # Clean reconstruction for quantile computation
                expanded_ranks = np.repeat(ranks, counts)
                q25, q50, q75 = np.percentile(expanded_ranks, [25, 50, 75], method="inverted_cdf")
                
                # Quantiles as KPI
                col_q1, col_q2, col_q3 = st.columns(3)
                col_q1.metric(
                    "Optimistic scenario",
                    f"{q25:.1f}",
                    help="The team finish at this place or better in at least a quarter of the simulations.",
                )
                col_q2.metric(
                    "Realistic scenario",
                    f"{q50:.1f}",
                    help="Median rank over all simulations.",
                )
                col_q3.metric(
                    "Pessimistic scenario",
                    f"{q75:.1f}",
                    help="The team finish at this place or worse in at least a quarter of the simulations.",
                )
                
                # Dataframe for the visualisation
                df_dist = (
                    pd.DataFrame({"Rank": ranks, "Occurrences": counts})
                    .sort_values(by="Rank")
                    .reset_index(drop=True)
                )
                df_dist["Percentage"] = (df_dist["Occurrences"] / counts.sum()) * 100
                # Histogramm
                fig_hist = px.bar(
                    df_dist,
                    x="Rank",
                    y="Occurrences",
                    text=df_dist["Percentage"].apply(
                        lambda x: f"{x:.1f}%" if x > 2 else ""
                    ),  # Show text if prob > 2% 
                    labels={"Rank": "Rank", "Occurrences": "Occurence"},
                    title=f"Repartition of ranks",
                )
                # Vertical lines for quantiles
                fig_hist.add_vline(x=q50,line_width=2,line_dash="dash",line_color="blue",annotation_text="Median",annotation_position="top right")
                fig_hist.add_vline(x=q25,line_width=1.5,line_dash="dot", line_color="green",annotation_text="Q25",annotation_position="top left" )
                fig_hist.add_vline( x=q75, line_width=1.5,line_dash="dot", line_color="red",annotation_text="Q75", annotation_position="top right")

                # Axis adjustment
                min_rank = min(ranks) if len(ranks) > 0 else 1
                max_rank = max(ranks) if len(ranks) > 0 else 18
                fig_hist.update_xaxes(tickmode="linear",tick0=1,dtick=1,range=[min_rank - 0.5, max_rank + 0.5])
                fig_hist.update_traces(textposition="outside")
                fig_hist.update_layout(margin=dict(l=10, r=10, t=40, b=20), height=420)

                st.plotly_chart(fig_hist, use_container_width=True)