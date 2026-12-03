import pandas as pd
import numpy as np
from scipy.optimize import minimize
import scipy.stats as stats
from scipy.special import logsumexp, expit, logit
from collections import Counter
import math
from abc import ABC, abstractmethod
from typing import Any

# Base football model class
class BaseFootballModel(ABC):
    """
    Base class for Football models
    Need to specify the training DataFrame at instantiation to be able to use the dynamic prediction of a season
    """
    
    def __init__(self):
        self.teams = []
        self.team_to_idx = {}
        self.idx_to_team = {}
        self.n_teams = 0
        self.alpha: dict[str, Any] = {}
        self.beta: dict[str, Any] = {}
        self.df_train = None
    
    def _fit_team_indices(self, df: pd.DataFrame):
        """Identify unique team names and generate index mapping. Usefull to manipulate matrices instead of DataFrames
        """
        # Get all team names
        unique_teams = sorted(
            list(set(df["home_team"].unique()) | set(df["away_team"].unique()))
        )
        self.teams = unique_teams
        self.n_teams = len(unique_teams)
        # Create mapping team to index and reverse mapping index to team
        self.team_to_idx = {team: idx for idx, team in enumerate(unique_teams)}
        self.idx_to_team = {idx: team for idx, team in enumerate(unique_teams)}
        
    def _split_matches(self, season: pd.DataFrame):
        """
        Split the matches of the season between Played and Left
        """
        played = season[season["played"] == True].copy()
        left = season[season["played"] == False].copy()
        
        return played, left

    def _compute_standings(self, season: pd.DataFrame):
        """
        Compute standings for a given season
        """
        # Home games
        home = season[
            ["home_team", "home_goals", "away_goals"]
        ].copy().rename(
            columns={
                "home_team": "team",
                "home_goals": "gf",
                "away_goals": "ga",
            }
        )
        home["points"] = (home["gf"] > home["ga"]) * 3 + (
            home["gf"] == home["ga"]
        ) * 1

        # Away games
        away = season[
            ["away_team", "away_goals", "home_goals"]
        ].copy().rename(
            columns={
                "away_team": "team",
                "away_goals": "gf",
                "home_goals": "ga",
            }
        )
        away["points"] = (away["gf"] > away["ga"]) * 3 + (
            away["gf"] == away["ga"]
        ) * 1

        # Aggregation of home and away games
        table = pd.concat([home, away], ignore_index=True)
        standings = (
            table.groupby("team")
            .agg(
                played=("points", "count"),
                points=("points", "sum"),
                gf=("gf", "sum"),
                ga=("ga", "sum"),
            )
            .reset_index()
        )

        # Compute statistics to break a tie
        standings["gd"] = standings["gf"] - standings["ga"]
        standings = standings.sort_values(
            by=["points", "gd", "gf"], ascending=[False, False, False]
        ).reset_index(drop=True)

        # Add rank
        standings["rank"] = standings.index + 1
        # Reorder columns
        standings = standings[
            ["rank", "team", "played", "points", "gf", "ga", "gd"]
        ]

        return standings
        
    @abstractmethod
    def fit(self, df: pd.DataFrame, **kwargs: Any) -> Any:
        pass
    
    @abstractmethod
    def predict(self, home_team: str, away_team: str, **kwargs: Any) -> dict[str, float]:
        pass
        
    @abstractmethod
    def predict_proba(self, home_team: str, away_team: str, **kwargs: Any) -> dict[str, float]:
        pass

    @abstractmethod
    def predict_result(self, home_team: str, away_team: str, **kwargs: Any) -> dict[str, float]:
        pass

    @abstractmethod
    def predict_season(self, season_df: pd.DataFrame, **kwargs: Any) -> Any:
        pass

# Classic Double Poisson model

class StaticDoublePoisson(BaseFootballModel):
    """
    Independant Poisson model for score prediction (one for home team and one for away team)
    """
    
    def __init__(self):
        super().__init__()
        self.params = None
    
    def poisson_pdf(self,x:int, intensity: float):
        return intensity**x * np.exp(-intensity) / math.factorial(x)
        
    def prepare_design_matrix(self, df: pd.DataFrame):
        """
        Build target Y and design matrix X
        
        Each match produces 2 lines of observations:
        - Home scored goals
        - Away scored goals

        """
        if not self.teams:
            self._fit_team_indices(df)
        
        n_matches = len(df)
        n_obs = 2 * n_matches

        # Column structure of X :
        # [0] : intercept / home_advantage
        # [1 : 1 + n_teams] : offensive (alpha)
        # [1 + n_teams : 1 + 2*n_teams] : defensive (beta)
        n_features = 1 + 2 * self.n_teams
        X = np.zeros((n_obs, n_features), dtype=np.float64)
        Y = np.zeros(n_obs, dtype=np.float64)

        # Map teams to index 
        home_indices = df["home_team"].map(self.team_to_idx).to_numpy()
        away_indices = df["away_team"].map(self.team_to_idx).to_numpy()
        home_goals = df["home_goals"].to_numpy()
        away_goals = df["away_goals"].to_numpy()

        for k in range(n_matches):
            i = home_indices[k]
            j = away_indices[k]

            # Rows index in the matrix for k-th match (one for home team and one for away team)
            row_home = 2 * k
            row_away = 2 * k + 1

            # Home 
            Y[row_home] = home_goals[k]
            X[row_home, 0] = 1.0  # Home advantage
            X[row_home, 1 + i] = 1.0
            X[row_home, 1 + self.n_teams + j] = -1.0  # Away team defensive 
            # Away
            Y[row_away] = away_goals[k]
            X[row_away, 0] = 0.0  # No home advantage
            X[row_away, 1 + j] = 1.0  # Away team offensive
            X[row_away, 1 + self.n_teams + i] = -1.0  # Home team defensive


        return X, Y
    
    def _compute_time_weights(self, df: pd.DataFrame, week_col: str = "t") -> np.ndarray:
        """Compute exponential time-decay weights w_i = exp(-xi * (T - t_i))."""
        if self.params["xi"] == 0.0 or week_col not in df.columns:
            return np.ones(len(df), dtype=float)
        t_vals = df[week_col].to_numpy(dtype=float)
        t_max = np.max(t_vals)
        return np.exp(-self.params["xi"] * (t_max - t_vals))
    
    def _negative_log_likelihood(self,params, X, Y, weights):
        """
        Compute Negative Log-Likelihood for a Poisson distribution
        """
        
        log_lambdas = X @ params
        #Avoid overflow problems
        log_lambdas = np.clip(log_lambdas, a_min=-20, a_max=20)
        lambdas = np.exp(log_lambdas)
        nll = np.sum(weights*(lambdas - Y * log_lambdas))
        
        return nll

    def fit(self, df: pd.DataFrame, xi: float = 0.0, **kwargs: Any):
        """
        Parameter Estimation of the model by minimizing the NLL
        """
        # If training DataFrame is not provided, use the one specified at instantiation
        if df is None:
            if self.df_train is None:
                raise ValueError("No training DataFrame provided.")
            df = self.df_train
        elif self.df_train is None:
            self.df_train = df
        
        # Store the weight decay coefficient
        self.params = {"xi": xi}
        
        # Prepare matrices
        X, Y = self.prepare_design_matrix(self.df_train)

        # Initialisation : 0 for all coefficients => lambda = 1 for all teams and all matches
        initial_guess = np.zeros(X.shape[1])
        
        # Add constraint on coefficients to avoid the problem of ranking
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x[1:1 + self.n_teams])}]
        
        # Compute time weights then repeat them for each observation (2 per match)
        time_weights = self._compute_time_weights(self.df_train)
        weights_2n = np.repeat(time_weights, 2)
        
        # Optimizing with SLSQP (ideal for eq constraints)
        result = minimize(
            self._negative_log_likelihood,
            x0=initial_guess,
            args=(X, Y, weights_2n),
            method='SLSQP',
            constraints=constraints,
            options={'disp': False, 'maxiter': 1000}
        )
        
        if result.success:
            # Get optimal coefficients
            opt_coeff = result.x
            
            # Storing home advantage
            self.params["delta"] = float(opt_coeff[0])
            
            # Storing offensive and defensive coefficients in dictionnary with team names as key using mapping
            self.alpha = {team: float(opt_coeff[1 + i]) for i, team in self.idx_to_team.items()}
            self.beta = {team: float(opt_coeff[1 + self.n_teams + i]) for i, team in self.idx_to_team.items()}
        else:
            raise ValueError(f"Optimization failed : {result.message}")

    def predict(self, home_team, away_team, **kwargs: Any) -> dict[str,int]:
        """
        Predict a score for a match between home_team and away_team
        """
        # Get the coefficients for home and away teams
        alpha_h = self.alpha.get(home_team, 0)
        beta_h = self.beta.get(home_team, 0)
        alpha_a = self.alpha.get(away_team, 0)
        beta_a = self.beta.get(away_team, 0)
        
        # Compute lambdas for both teams
        lambda_home = np.exp(self.params["delta"] + alpha_h - beta_a)
        lambda_away = np.exp(alpha_a - beta_h)
        
        #Simulate the scored goals
        home_goals = np.random.poisson(lambda_home,1)[0]
        away_goals = np.random.poisson(lambda_away,1)[0]
        return {
        home_team: home_goals,
        away_team: away_goals
    }
    
    def predict_proba(self, home_team, away_team, **kwargs: Any) -> dict[str,float]:
            """
            Predict the probability of the exact scores for a match between home_team and away_team
            """
            # Get the coefficients for home and away teams
            alpha_h = self.alpha.get(home_team, 0)
            beta_h = self.beta.get(home_team, 0)
            alpha_a = self.alpha.get(away_team, 0)
            beta_a = self.beta.get(away_team, 0)
            
            # Compute lambdas for both teams
            lambda_home = np.exp(self.params["delta"] + alpha_h - beta_a)
            lambda_away = np.exp(alpha_a - beta_h)
            
            # Possible home and away goals
            possible_goals = np.arange(0, 11)
            
            # Compute the theoretical probabilities of each score using the Poisson distribution (as Poisson variables are independant)
            score_prob = dict()
            for h_goal in possible_goals:
                for a_goal in possible_goals:
                    score_prob[f"{h_goal}-{a_goal}"] = self.poisson_pdf(h_goal, lambda_home) * self.poisson_pdf(a_goal, lambda_away)
            
            empirical_results = dict(sorted(score_prob.items(), key=lambda x: x[1], reverse=True))
            return empirical_results
 
    def predict_result(self, home_team, away_team, **kwargs: Any) -> dict[str,float]:
            """
            Predict the probability of each outcome for a match between home_team and away_team
            """
            # Get the coefficients for home and away teams
            alpha_h = self.alpha.get(home_team, 0)
            beta_h = self.beta.get(home_team, 0)
            alpha_a = self.alpha.get(away_team, 0)
            beta_a = self.beta.get(away_team, 0)
            
            # Compute lambdas for both teams
            lambda_home = np.exp(self.params["delta"] + alpha_h - beta_a)
            lambda_away = np.exp(alpha_a - beta_h)
            
            #Simulate the probability of the outcomes using Skellam distribution
            prob_draw = stats.skellam.pmf(0, lambda_home, lambda_away)
            prob_away = stats.skellam.cdf(-1, lambda_home, lambda_away)
            prob_home = 1 - stats.skellam.cdf(0, lambda_home, lambda_away)
            return {
        home_team: round(prob_home, 3),
        "Draw": round(prob_draw, 3),
        away_team: round(prob_away, 3)
    }

    def predict_season(self, season : pd.DataFrame, **kwargs: Any) -> tuple[pd.DataFrame,pd.DataFrame]:
        """
        Predict the ranking for the given season dynamically.
        If dynamic=True, after each week, we update the coefficients by adding the simulated results in the training DataFrame.
        """
        # Get the training DataFrame to be able to update it without forgetting the initial training (based on truth)
        df_train_bis = self.df_train.copy()
        #Split the season
        played, left = self._split_matches(season)
        left = left.copy()
        
        # Group the left matches by week
        weeks_groups = list(left.groupby("t", sort=True))
        total_weeks = len(weeks_groups)
        simulated_weeks = []
        
        for i, (t_week, df_week) in enumerate(weeks_groups):
            df_week = df_week.copy()
                
            # Get coefficients
            alpha_h = df_week["home_team"].map(self.alpha).fillna(0).to_numpy()
            beta_h = df_week["home_team"].map(self.beta).fillna(0).to_numpy()
            alpha_a = df_week["away_team"].map(self.alpha).fillna(0).to_numpy()
            beta_a = df_week["away_team"].map(self.beta).fillna(0).to_numpy()   
                
            # Lambda computation for each match
            l_home = np.exp(self.params["delta"] + alpha_h - beta_a)
            l_away = np.exp(alpha_a - beta_h)
            
            # Simulation
            df_week["home_goals"] = np.random.poisson(l_home)
            df_week["away_goals"] = np.random.poisson(l_away)
            df_week["played"] = True
            
            # Add the simulated week in a list to merge later with the played matches
            simulated_weeks.append(df_week)
            
            # Retraining the model with the new simulated week to update the coefficients for the next week
            df_train_bis = pd.concat([df_train_bis, df_week], ignore_index=True)
            self.fit(df_train_bis)
        
        # Rebuild the DataFrame with all the simulated weeks
        left_sim = pd.concat(simulated_weeks, ignore_index=True)
        # Merge back both played and simulated matches
        season_sim = pd.concat([played,left_sim],ignore_index=True)
        
        # Compute standings
        standings = self._compute_standings(season_sim)
        
        return {"standings": standings, 
                "season_sim" : season_sim}
    
    def predict_season_proba(self, season : pd.DataFrame, n_simu = 100,**kwargs: Any) -> tuple[pd.DataFrame,pd.DataFrame]:
        """
        Predict the ranking probabilities over multiple simulated seasons by simulating them dynamically
        """
        # List to score ranks
        records = []
        
        for sim_id in range (n_simu):
            #Simulate season
            res_simu = self.predict_season(season)
            standings = res_simu["standings"]
            # Store ranks
            sim_data = standings[['team', 'rank']].copy()
            sim_data['sim_id'] = sim_id
            records.append(sim_data)
        
        #Concatenate all simulation results
        all_sims_df = pd.concat(records, ignore_index=True)
        #Rank occurence matrix
        rank_counts = pd.crosstab(
            index=all_sims_df['team'], 
            columns=all_sims_df['rank']
        )
        
        # Compute general statistics
        # Rank probability matrix
        rank_probs = (rank_counts / n_simu * 100).round(1)
        # Title probability
        title_prob = rank_probs[1]

        # UCL qualification probability
        top_4_cols = [c for c in [1, 2, 3, 4] if c in rank_probs.columns]
        top_4_prob = rank_probs[top_4_cols].sum(axis=1)

        # Direct relegation probability
        relegation_cols = [c for c in [17, 18] if c in rank_probs.columns]
        relegation_prob = rank_probs[relegation_cols].sum(axis=1)

        # Recap
        season_recap = pd.DataFrame({
            "Title (%)": title_prob,
            "Top 4 (%)": top_4_prob,
            "Relegation (%)": relegation_prob
        }).sort_values(by="Title (%)", ascending=False)
            
        return {"rank_counts" : rank_counts, 
                "season_recap" : season_recap}

# Dynamic Bivariate Poisson model (cref S.Koopman & R. Lit)
class DynamicBivariatePoisson(BaseFootballModel):
    """
    Implementation of the Koopman & Lit model using Bivariate Poisson distribution and time dependance
    """
    
    def __init__(self):
        super().__init__()
        self.params = None
        
    def bivariate_poisson_pdf(self,
        x: int, y: int, lambda_x: float, lambda_y: float, gamma: float
    ) -> float:
        """Compute probability of a realisation for Bivariate Poisson law, BP(lambda_x, lambda_y, gamma).

        Args
        ----------
        x (int) : Realisation of the first underlying Poisson
        y (int) : Realisation of the second underlying Poisson
        lambda_x (float): Parameter of the first underlying Poisson
        lambda_y : float: Parameter of the second underlying Poisson
        gamma (float): Covariance parameter of the two underlying Poisson distributioon

        Retour
        ------
        float
            Joint probabilty P(X=x, Y=y).
        """
        # Coherence test
        if x < 0 or y < 0:
            return 0.0

        log_base = -(lambda_x + lambda_y + gamma)
        k_max = min(x, y)
        s = 0.0

        for k in range(k_max + 1):
            # Computation in log to prevent numerical memory errors
            log_term = (
                (x - k) * np.log(max(lambda_x, 1e-12))
                + (y - k) * np.log(max(lambda_y, 1e-12))
                + (k * np.log(max(gamma, 1e-12)) if k > 0 else 0.0)
                - math.lgamma(x - k + 1)
                - math.lgamma(y - k + 1)
                - math.lgamma(k + 1)
            )
            if gamma == 0.0 and k > 0:
                continue
            s += np.exp(log_term)

        return float(np.exp(log_base) * s)
    
    def get_intensity_links(self,
        home_idx: np.ndarray | int,
        away_idx: np.ndarray | int,
        delta: float,
        alpha: np.ndarray,
        beta: np.ndarray,
    ) -> tuple[np.ndarray | float, np.ndarray | float]:
        """Retrieve intensity links for a match or an array of matches

        Args:
            -home_idx (int or np.ndarray) : Indices of home team
            -away_idx (int or np.ndarray) : Indices of away team
            -delta (float) Home advantage
            -alpha (np.ndarray of size (N_teams,): Offensive intensity vector 
            -beta (np.ndarray of size (N_teams,): Defensive intensity vector 

        Return:
            -tuple (lambda_x, lambda_y): Goal intensities for the match or the array of matches
        """
        lambda_x = np.exp(delta + alpha[home_idx] - beta[away_idx])
        lambda_y = np.exp(alpha[away_idx] - beta[home_idx])

        return lambda_x, lambda_y
    
    def init_state_space(self,
        n_teams: int,
        phi_alpha: float = 0.98,
        phi_beta: float = 0.98,
        sigma_alpha: float = 0.04,
        sigma_beta: float = 0.04,
    ) -> dict:
        """
        Initialize state space vector z_0 and dynamic matrices of the AR(1) process for N teams.

        Args:
            n_teams (int): Number of teams in the championship
            phi_alpha, phi_beta (float): Autoregressive coefficients (How long a result affect the future performances)
            sigma_alpha, sigma_beta (float) : Standard deviation of weekly innovations (How much a team can under/over perform between weeks)

        Return:
            (dict)
            - 'dim': Dimension of state vector (2 * n_teams)
            - 'z0': Initial state vector 
            - 'P0': Prior covariance matrix
            - 'Phi': Transition matrix of the AR-process 
            - 'Q': Variance-Covariance matrix of noise transitions 
        """
        dim = 2 * n_teams

        # 1. Unconditionnal Expectation (centered in 0)
        z0 = np.zeros(dim, dtype=np.float64)

        # 2. Transition matrices of the AR process
        phi_diag = np.concatenate(
            [np.full(n_teams, phi_alpha), np.full(n_teams, phi_beta)]
        )
        Phi = np.diag(phi_diag)
        
        # 3. Variance-Covariance matrix of noise transitions 
        q_diag = np.concatenate(
            [
                np.full(n_teams, sigma_alpha**2),
                np.full(n_teams, sigma_beta**2),
            ]
        )
        Q = np.diag(q_diag)

        # 4. Prior covariance matrix from Lyapunov equation:
        #P0 = Phi * P0 * Phi^T + Q  =>  P0_ii = Q_ii / (1 - Phi_ii^2)
        p0_diag = q_diag / (1.0 - phi_diag**2)
        P0 = np.diag(p0_diag)

        #Prior covariance matrix, Diffuse initialization with sigma_0 = 0.5 to avoid convergence to 0
        # sigma_0 = 0.5
        # P0 = np.eye(dim, dtype=np.float64) * (sigma_0**2)
        
        return {
            "dim": dim,
            "n_teams": n_teams,
            "z0": z0,
            "P0": P0,
            "Phi": Phi,
            "Q": Q,
            "phi_alpha": phi_alpha,
            "phi_beta": phi_beta,
        }

    def bivariate_poisson_grad_hess(self,
        x: int, y: int, theta_1: float, theta_2: float, gamma: float
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """
        Compute log-density, gradient (2,) and observed information W = -Hessian (2, 2) with respect to theta = (log(lambda_x), log(lambda_y)).
        """
        lx = np.exp(theta_1)
        ly = np.exp(theta_2)

        p00 = max(self.bivariate_poisson_pdf(x, y, lx, ly, gamma), 1e-300)
        log_p = np.log(p00)

        # Shifted evaluations (0 if index is negative)
        p10 = self.bivariate_poisson_pdf(x - 1, y, lx, ly, gamma)
        p01 = self.bivariate_poisson_pdf(x, y - 1, lx, ly, gamma)
        p20 = self.bivariate_poisson_pdf(x - 2, y, lx, ly, gamma)
        p02 = self.bivariate_poisson_pdf(x, y - 2, lx, ly, gamma)
        p11 = self.bivariate_poisson_pdf(x - 1, y - 1, lx, ly, gamma)

        rx = p10 / p00
        ry = p01 / p00

        # Gradient 
        g1 = lx * (rx - 1.0)
        g2 = ly * (ry - 1.0)
        grad = np.array([g1, g2], dtype=np.float64)

        # Hessian opposite
        w11 = -(g1 + (lx**2) * (p20 / p00 - rx**2))
        w22 = -(g2 + (ly**2) * (p02 / p00 - ry**2))
        w12 = -(lx * ly * (p11 / p00 - rx * ry))

        W = np.array([[w11, w12], [w12, w22]], dtype=np.float64)

        # Numerical regularisation to guaranty that W is positive definite
        eigvals, eigvecs = np.linalg.eigh(W)
        eigvals = np.maximum(eigvals, 1e-4)
        W = eigvecs @ np.diag(eigvals) @ eigvecs.T

        return log_p, grad, W
    
    def kalman_filter_smoother(self,
        y_tilde_list: list[np.ndarray],
        H_list: list[np.ndarray],
        Sigma_list: list[np.ndarray],
        state_space: dict,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """
        Execute Kalman filter (forward pass) and RTS Smoother (backward pass) on T weeks.

        Return:
            z_smooth : np.ndarray of shape (T, 2N) : Conditionnal expectation E_g[z_t | Y_tilde]
            log_lik_g : float : Exact log-likelihood log g(Y_tilde; psi)
            P_T : np.ndarray of shape (2N, 2N) : Final filtered covariance matrix at t=T-1
        """
        T = len(y_tilde_list)
        dim = state_space["dim"]
        Phi = state_space["Phi"]
        Q = state_space["Q"]

        z_pred = np.zeros((T, dim))
        P_pred = np.zeros((T, dim, dim))
        z_filt = np.zeros((T, dim))
        P_filt = np.zeros((T, dim, dim))

        log_lik_g = 0.0
        z_curr = state_space["z0"].copy()
        P_curr = state_space["P0"].copy()

        # --- 1. FORWARD PASS : KALMAN FILTER ---
        for t in range(T):
            # Temporal prediction
            if t == 0:
                z_p, P_p = z_curr, P_curr
            else:
                z_p = Phi @ z_curr
                P_p = Phi @ P_curr @ Phi.T + Q

            z_pred[t] = z_p
            P_pred[t] = P_p

            y_t = y_tilde_list[t]
            H_t = H_list[t]
            Sigma_t = Sigma_list[t]
            n_obs = len(y_t)

            # Innovation and innovation's covariance F_t
            v_t = y_t - H_t @ z_p
            F_t = H_t @ P_p @ H_t.T + Sigma_t

            # Cholesky inversion for numerical stability
            L_F = np.linalg.cholesky(F_t)
            F_inv_v = np.linalg.solve(L_F.T, np.linalg.solve(L_F, v_t))
            log_det_F = 2.0 * np.sum(np.log(np.diag(L_F)))

            # Contribution to gaussian log-likelihood
            log_lik_g += -0.5 * (n_obs * np.log(2.0 * np.pi) + log_det_F + v_t @ F_inv_v)

            # Update
            K_t = P_p @ H_t.T @ np.linalg.solve(L_F.T, np.linalg.solve(L_F, np.eye(n_obs)))
            z_curr = z_p + K_t @ v_t
            # Forme de Joseph pour garantir la symétrie et positivité de P_filt
            # Joseph form to garanty symetry and positivity of P_filt
            I_KH = np.eye(dim) - K_t @ H_t
            P_curr = I_KH @ P_p @ I_KH.T + K_t @ Sigma_t @ K_t.T

            z_filt[t] = z_curr
            P_filt[t] = P_curr

        # --- 2. BACKWARD PASS : RAUCH-TUNG-STRIEBEL SMOOTHER (RTS) ---
        z_smooth = np.zeros((T, dim))
        z_smooth[-1] = z_filt[-1]

        for t in range(T - 2, -1, -1):
            # Smoother gain J_t = P_{t|t} * Phi^T * P_{t+1|t}^{-1}
            J_t = np.linalg.solve(P_pred[t + 1], Phi @ P_filt[t]).T
            z_smooth[t] = z_filt[t] + J_t @ (z_smooth[t + 1] - z_pred[t + 1])

        return z_smooth, float(log_lik_g), P_filt[-1]
    
    def evaluate_is_log_likelihood(self,
        weeks_data: list[dict],
        delta: float,
        gamma: float,
        state_space: dict,
        crn_eta: np.ndarray,
        crn_eps: list[np.ndarray],
        n_laplace_iter: int = 10,
        return_full_trajectory: bool = False,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """
        Evaluate approximated marginal log-likelihood by Importance Sampling (CRN)

        Args:
            - weeks_data (list[dict]) :  Week data + selection matrix for each week of the training data
            - delta (float) : Home advantage
            - gamma (float) : Score correlation
            - state_space (dict) : Actual state space
            - crn_eta (np.ndarray like (M, T, 2N) ) : N(0,1) pre-generated samples for state noise
            - crn_eps (list array like (M, 2*K_t) ) : N(0,1) pre-generated samples for mesure noises
            - return_full_trajectory (bool) : If True, return bayesian expectation of the full trajectory E[Z | Y] for each week, else return only the final state E[Z_T | Y]
                
        """
        T = len(weeks_data)
        dim = state_space["dim"]
        M = crn_eta.shape[0]
        z_hat = np.zeros((T, dim))

        # --- 1. LAPLACE APPROXIMATION (CALIBRATION of GAUSSIAN MODEL) ---
        for _ in range(n_laplace_iter):
            y_tilde_list, H_list, Sigma_list, Sigma_chol_list = [], [], [], []

            for t, w in enumerate(weeks_data):
                K_t = len(w["home_goals"])
                H_t = w["H"]
                y_tilde_t = np.zeros(2 * K_t)
                Sigma_t = np.zeros((2 * K_t, 2 * K_t))
                Sigma_chol_t = np.zeros((2 * K_t, 2 * K_t))

                # Current log-intensities for all games of week t
                c_t = np.tile([delta, 0.0], K_t)
                theta_hat_t = c_t + H_t @ z_hat[t]

                for m_idx in range(K_t):
                    idx0 = 2 * m_idx
                    _, grad, W = self.bivariate_poisson_grad_hess(
                        w["home_goals"][m_idx],
                        w["away_goals"][m_idx],
                        theta_hat_t[idx0],
                        theta_hat_t[idx0 + 1],
                        gamma,
                    )
                    W_inv = np.linalg.inv(W)
                    y_tilde_t[idx0 : idx0 + 2] = (
                        theta_hat_t[idx0 : idx0 + 2]
                        - c_t[idx0 : idx0 + 2]
                        + W_inv @ grad
                    )
                    Sigma_t[idx0 : idx0 + 2, idx0 : idx0 + 2] = W_inv
                    Sigma_chol_t[idx0 : idx0 + 2, idx0 : idx0 + 2] = np.linalg.cholesky(W_inv)

                y_tilde_list.append(y_tilde_t)
                H_list.append(H_t)
                Sigma_list.append(Sigma_t)
                Sigma_chol_list.append(Sigma_chol_t)
                
            z_new, log_lik_g, P_T = self.kalman_filter_smoother(
                y_tilde_list, H_list, Sigma_list, state_space
            )
            if np.max(np.abs(z_new - z_hat)) < 1e-4:
                z_hat = z_new
                break
            z_hat = z_new

        # --- 2. MONTE CARLO IMPORTANCE SAMPLING (SIMULATION SMOOTHER) ---
        Phi = state_space["Phi"]
        Q_chol = np.sqrt(np.diag(state_space["Q"]))
        P0_chol = np.sqrt(np.diag(state_space["P0"]))

        log_weights = np.zeros(M)

        all_Z_draws = np.zeros((M, T, dim)) if return_full_trajectory else None
        
        for m in range(M):
            # Generation of synthetical trajectory z+ via the CRN
            z_plus = np.zeros((T, dim))
            z_plus[0] = P0_chol * crn_eta[m, 0]
            for t in range(1, T):
                z_plus[t] = Phi @ z_plus[t - 1] + Q_chol * crn_eta[m, t]

            # Synthetical Pseudo-observations y+ and differences (y_tilde - y+)
            y_diff_list = []
            for t, w in enumerate(weeks_data):
                y_plus_t = H_list[t] @ z_plus[t] + Sigma_chol_list[t] @ crn_eps[t][m]
                y_diff_list.append(y_tilde_list[t] - y_plus_t)

            # Smoothing of the differences -> exact sampling Z^(m) ~ g(Z | Y_tilde)
            z_diff_smooth, _, _ = self.kalman_filter_smoother(
                y_diff_list, H_list, Sigma_list, state_space
            )
            Z_draw = z_plus + z_diff_smooth
            # Store the drawed path
            if return_full_trajectory:
                all_Z_draws[m] = Z_draw
                
            # log-ratio : log p(Y | Z^(m)) - log g(Y_tilde | Z^(m))
            log_p_Y_given_Z = 0.0
            log_g_Ytilde_given_Z = 0.0
            
            for t, w in enumerate(weeks_data):
                K_t = len(w["home_goals"])
                H_t = H_list[t]
                c_t = np.tile([delta, 0.0], K_t)
                theta_t = c_t + H_t @ Z_draw[t]

                # Gaussian log-density of mesure log g(y_tilde_t | z_t^(m))
                resid = y_tilde_list[t] - H_t @ Z_draw[t]
                log_g_Ytilde_given_Z += -0.5 * (
                    resid @ np.linalg.solve(Sigma_list[t], resid)
                )
                # Exact Bivariate Poisson log-density log p(y_t | z_t^(m))
                for m_idx in range(K_t):
                    lx = np.exp(theta_t[2 * m_idx])
                    ly = np.exp(theta_t[2 * m_idx + 1])
                    p_val = max(
                        self.bivariate_poisson_pdf(
                            w["home_goals"][m_idx], w["away_goals"][m_idx], lx, ly, gamma
                        ),
                        1e-300,
                    )
                    log_p_Y_given_Z += np.log(p_val)
                    
            log_weights[m] = log_p_Y_given_Z - log_g_Ytilde_given_Z

        # Final estimator via log-sum-exp to avoid underflow
        log_likelihood = log_lik_g + (logsumexp(log_weights) - np.log(M))
        
        if not return_full_trajectory:
            return float(log_likelihood)

        # --- 3. BAYESIAN EXPECTATION ---
        # Numerically stable normalisation of weights via logsumexp
        log_norm_weights = log_weights - logsumexp(log_weights)
        weights = np.exp(log_norm_weights)  # Somme = 1, forme (M,)

        # Ponderated mean over the M simulations -> shape (T, 2N)
        z_tilde = np.tensordot(weights, all_Z_draws, axes=(0, 0))

        # Standard deviation at each time t -> shape (T, 2N)
        z_var = np.tensordot(weights, (all_Z_draws - z_tilde) ** 2, axes=(0, 0))
        z_std = np.sqrt(z_var)
        
        ESS = 1/sum(weights**2)
        
        print("Max |z_hat|:", np.max(np.abs(z_hat)))
        print("Max |all_Z_draws|:", np.max(np.abs(all_Z_draws)))
        print("Min/Max weights:", np.min(weights), np.max(weights))
        print("Effective Sample Size:", ESS)
        
        return float(log_likelihood), z_tilde, z_std, P_T
    
    def build_weeks_structure(self,df_train: pd.DataFrame ) -> list[dict]:
        """
        Pre-construct week matrices once before optimisation.
        
        Args:
            - df_train (pd.Dataframe) : Training data
        
        Returns:
            - (list[dict]) : Week data + selection matrix for each week of the training data
        """
        weeks_data = []
        for _, df_w in df_train.groupby("t", sort=True):
            h_idx = df_w["home_team"].map(self.team_to_idx).to_numpy()
            a_idx = df_w["away_team"].map(self.team_to_idx).to_numpy()
            hg = df_w["home_goals"].astype(int).to_numpy()
            ag = df_w["away_goals"].astype(int).to_numpy()
            K_t = len(df_w)

            # H_t shape (2*K_t, 2*N)
            H_t = np.zeros((2 * K_t, 2 * self.n_teams), dtype=np.float64)
            for m in range(K_t):
                # Line 2m : log(lambda_x) - delta = alpha[home] - beta[away]
                H_t[2 * m, h_idx[m]] = 1.0
                H_t[2 * m, self.n_teams + a_idx[m]] = -1.0
                # Line 2m+1 : log(lambda_y) = alpha[away] - beta[home]
                H_t[2 * m + 1, a_idx[m]] = 1.0
                H_t[2 * m + 1, self.n_teams + h_idx[m]] = -1.0

            weeks_data.append(
                {
                    "home_idx": h_idx,
                    "away_idx": a_idx,
                    "home_goals": hg,
                    "away_goals": ag,
                    "H": H_t,
                }
            )
        return weeks_data
    
    def fit(self,df : pd.DataFrame, n_simulations_is: int = 20, **kwargs: Any):
        """
        Estimate hyper-parameters by Simulated Maximum Likelihood (BFGS + IS) and fit the best trajectory.
        
        Args:
            - df (pd.Dataframe): Training data
            - n_simulations_is (int) : Number of iterations for Importance Sampling (IS) (M of Monte Carlo)
        """
        
        # If training DataFrame is not provided, use the one specified at instantiation
        if df is None:
            if self.df_train is None:
                raise ValueError("No training DataFrame provided.")
            df = self.df_train
        elif self.df_train is None:
            self.df_train = df
            
        self._fit_team_indices(df)
        weeks_data = self.build_weeks_structure(df)
        T = len(weeks_data)
        dim = 2 * self.n_teams

        # Pregeneration of Common Random Numbers (CRN)
        rng = np.random.default_rng(seed=42)
        crn_eta = rng.standard_normal((n_simulations_is, T, dim))
        crn_eps = [
            rng.standard_normal((n_simulations_is, 2 * len(w["home_goals"])))
            for w in weeks_data
        ]

        # Initial candidate : delta=0.25, gamma=0.10, phi=0.98, sigma=0.04
        psi_init = np.array(
            [0.25, np.log(0.10), logit(0.98), logit(0.98), np.log(0.04), np.log(0.04)]
        )

        def neg_log_lik(psi_raw: np.ndarray) -> float:
            delta = psi_raw[0]
            gamma = np.exp(np.clip(psi_raw[1], -10.0, 2.0))
            phi_a = expit(np.clip(psi_raw[2], -10.0, 10.0))
            phi_b = expit(np.clip(psi_raw[3], -10.0, 10.0))
            sig_a = np.exp(np.clip(psi_raw[4], -8.0, 1.0))
            sig_b = np.exp(np.clip(psi_raw[5], -8.0, 1.0))
    
            ss = self.init_state_space(
                n_teams=self.n_teams,
                phi_alpha=phi_a,
                phi_beta=phi_b,
                sigma_alpha=sig_a,
                sigma_beta=sig_b,
            )
            ll = self.evaluate_is_log_likelihood(
                weeks_data, delta, gamma, ss, crn_eta, crn_eps
            )
            return -ll

        #BFGS Optimisation
        res = minimize(
            neg_log_lik,
            x0=psi_init,
            method="BFGS",
            options={"gtol": 1e-3, "maxiter": 60, "disp": True},
        )

        # Extraction of optimal parameters
        psi_opt = res.x
        params = {
            "delta": float(psi_opt[0]),
            "gamma": float(np.exp(psi_opt[1])),
            "phi_alpha": float(expit(psi_opt[2])),
            "phi_beta": float(expit(psi_opt[3])),
            "sigma_alpha": float(np.exp(psi_opt[4])),
            "sigma_beta": float(np.exp(psi_opt[5])),
        }
        

        ss_opt = self.init_state_space(
            self.n_teams,
            params["phi_alpha"],
            params["phi_beta"],
            params["sigma_alpha"],
            params["sigma_beta"],
        )
        
        #Simulation of final z_T
        M_final = 200
        rng_final = np.random.default_rng(seed=123)
        crn_eta_final = rng_final.standard_normal((M_final, T, dim))
        crn_eps_final = [
            rng_final.standard_normal((M_final, 2 * len(w["home_goals"])))
            for w in weeks_data
        ]
        _, z_tilde, z_std, P_T = self.evaluate_is_log_likelihood(
            weeks_data, params["delta"], params["gamma"], ss_opt, crn_eta_final, crn_eps_final, return_full_trajectory=True)
        
        #Storing optimal parameters
        self.params = params
        
        # Storing home advantage
        self.home_advantage = self.params["delta"]
        
        # Storing offensive and defensive coefficients in dictionnary with team names as key using mapping
        self.alpha = {team: z_tilde[:,i] for i, team in self.idx_to_team.items()}
        self.beta = {team: z_tilde[:,self.n_teams + i] for i, team in self.idx_to_team.items()}
        self.alpha_std = {team: z_std[:,i] for i, team in self.idx_to_team.items()}
        self.beta_std = {team: z_std[:,self.n_teams + i] for i, team in self.idx_to_team.items()}
        
        # Storing error matrix at week T and optimal initial state space
        self.P_T = P_T
        self.ss_opt = ss_opt
        return 0

    def get_projected_lambdas(
        self,
        home_team: str,
        away_team: str,
        horizon_weeks: int = 1,
    ) -> tuple[float, float, float]:
        """Compute expected bivariate Poisson intensities h weeks ahead via AR(1) projection."""
        if horizon_weeks < 1:
            raise ValueError("horizon_weeks must be >= 1.")

        alpha_h = float(self.alpha.get(home_team, [0.0])[-1])
        beta_h = float(self.beta.get(home_team, [0.0])[-1])
        alpha_a = float(self.alpha.get(away_team, [0.0])[-1])
        beta_a = float(self.beta.get(away_team, [0.0])[-1])

        delta = float(self.params["delta"])
        gamma = float(self.params["gamma"])
        phi_a = float(self.params["phi_alpha"])
        phi_b = float(self.params["phi_beta"])
        sig_a = float(self.params["sigma_alpha"])
        sig_b = float(self.params["sigma_beta"])

        # Cumulative AR(1) forecast variances at horizon h
        var_a_h = (sig_a ** 2) * sum(phi_a ** (2 * j) for j in range(horizon_weeks))
        var_b_h = (sig_b ** 2) * sum(phi_b ** (2 * j) for j in range(horizon_weeks))
        var_correction = 0.5 * (var_a_h + var_b_h)

        # Projected conditional means + log-normal variance adjustment
        mu_home = delta + (phi_a ** horizon_weeks) * alpha_h - (phi_b ** horizon_weeks) * beta_a
        mu_away = (phi_a ** horizon_weeks) * alpha_a - (phi_b ** horizon_weeks) * beta_h

        lambda_home = float(np.exp(mu_home + var_correction))
        lambda_away = float(np.exp(mu_away + var_correction))
        lambda_corr = float(max(0.0, gamma))

        return lambda_home, lambda_away, lambda_corr
    
    def predict(self, home_team, away_team, horizon_weeks: int = 1,**kwargs: Any) -> dict[str,int]:
        """
        Predict a score for a game between home_team and away_team in h week using the AR(1) state transition and trivariate reduction
        """
        # Project lambdas over the horizon weeks
        lambda_home, lambda_away, lambda_corr = self.get_projected_lambdas(home_team,away_team,horizon_weeks)
        
        #Simulate the scored goals
        home_goals = np.random.poisson(lambda_home,1)[0] #Z1
        away_goals = np.random.poisson(lambda_away,1)[0] #Z2
        # Transform it into bivariate Poisson with trivariate reduction (Holgate 1964)
        corr = np.random.poisson(lambda_corr,1)[0] #Z3
        home_goals += corr #X = Z1 + Z3
        away_goals += corr #Y = Z2 + Z3
        
        return {
        home_team: home_goals ,
        away_team: away_goals
    }
    
    def predict_proba(self, home_team, away_team, horizon_weeks: int = 1,**kwargs: Any) -> dict[str,float]:
        """
        Predict the probability of the exact scores for a match between home_team and away_team
        """
       # Project lambdas over the horizon weeks
        lambda_home, lambda_away, lambda_corr = self.get_projected_lambdas(home_team,away_team,horizon_weeks)
        
        # Possible home and away goals
        possible_goals = np.arange(0, 11)
        
        # Compute the theoretical probabilities of each score using the Bivariate Poisson pdf
        score_prob = dict()
        for h_goal in possible_goals:
            for a_goal in possible_goals:
                score_prob[f"{h_goal}-{a_goal}"] = self.bivariate_poisson_pdf(h_goal, a_goal, lambda_home, lambda_away, self.params["gamma"])
        
        empirical_results = dict(sorted(score_prob.items(), key=lambda x: x[1], reverse=True))
        return empirical_results
    
    def predict_result(self, home_team, away_team, horizon_weeks: int = 1 ,**kwargs: Any) -> dict[str,float]:

        """
        Predict the probability of each outcome for a match between home_team and away_team.
        This method is exactly the same as the StaticDoublePoissonModel as for simulating Bivariate Poisson, we use trivariate reduction but the outcome is not impacted by 
        the correlation random variable, if we remove it, we get exactly the same outcome (Victory/Draw/Lose for home team) and only 2 independent Poisson rv.
        """
        # Project lambdas over the horizon weeks
        lambda_home, lambda_away, lambda_corr = self.get_projected_lambdas(home_team,away_team,horizon_weeks)
        
        #Simulate the probability of the outcomes using Skellam distribution
        prob_draw = stats.skellam.pmf(0, lambda_home, lambda_away)
        prob_away = stats.skellam.cdf(-1, lambda_home, lambda_away)
        prob_home = 1 - stats.skellam.cdf(0, lambda_home, lambda_away)
        return {
            home_team: round(prob_home, 3),
            "Draw": round(prob_draw, 3),
            away_team: round(prob_away, 3)
        }

    def predict_season(self, season : pd.DataFrame,**kwargs: Any) -> tuple[pd.DataFrame,pd.DataFrame]:
        """
        Predict the ranking for the given season dynamically.
        """
        #Split the season
        played, left = self._split_matches(season)
        left = left.copy()
        played = played.copy()
        
        # Group the played and left matches by week
        weeks_groups_played = list(played.groupby("t", sort=True))
        total_weeks_played = len(weeks_groups_played) 
        weeks_groups = list(left.groupby("t", sort=True))
        
        
        simulated_weeks = []
        
        # Get team coefficients time series of the season
        if total_weeks_played > 0:
            alpha_series = np.array([self.alpha[team][-total_weeks_played:] for team in self.teams], dtype=np.float64)
            beta_series = np.array([self.beta[team][-total_weeks_played:] for team in self.teams], dtype=np.float64)
        else: 
            alpha_series = np.empty((self.n_teams, 0), dtype=np.float64)
            beta_series = np.empty((self.n_teams, 0), dtype=np.float64)
        
        # Get last team coefficients
        alpha_curr = alpha_series[:,-1]
        beta_curr =  beta_series[:,-1]
        
        # Get model params
        delta = self.params["delta"]
        gamma = self.params["gamma"]
        phi_a = self.params["phi_alpha"]
        phi_b = self.params["phi_beta"]
        sig_a = self.params["sigma_alpha"]
        sig_b = self.params["sigma_beta"]
        
        alpha_traj= [alpha_series[:, idx].copy() for idx in range(alpha_series.shape[1])]
        beta_traj = [beta_series[:, idx].copy() for idx in range(beta_series.shape[1])]
        
        for i, (t_week, df_week) in enumerate(weeks_groups):
            # Update alpha and beta coefficient for the new week before simulating it
            alpha_curr = phi_a * alpha_curr + np.random.normal(0, sig_a)
            beta_curr = phi_b * beta_curr + np.random.normal(0,sig_b)
            # Add in trajectory
            alpha_traj.append(alpha_curr.copy())
            beta_traj.append(beta_curr.copy())
            
            # Add new coeff values in the time series
            for idx, team in enumerate(self.teams):
                alpha_series = np.column_stack([alpha_series, alpha_curr])
                beta_series = np.column_stack([beta_series, beta_curr])

            # Team indices for the week
            h_idx = df_week["home_team"].map(self.team_to_idx).to_numpy()
            a_idx = df_week["away_team"].map(self.team_to_idx).to_numpy()
                
            # Lambda values for each match
            lambda_x = np.exp(delta + alpha_curr[h_idx] - beta_curr[a_idx])
            lambda_y = np.exp(alpha_curr[a_idx] - beta_curr[h_idx])
            
            # Trivariate reduction
            n_matches = len(df_week)
            z1 = np.random.poisson(lambda_x)
            z2 = np.random.poisson(lambda_y)
            z3 = np.random.poisson(gamma, size=n_matches)
            hg = z1 + z3
            ag = z2 + z3
            
            # Simulation
            df_week_sim = df_week.copy()
            df_week_sim["home_goals"] = hg
            df_week_sim["away_goals"] = ag
            df_week_sim["played"] = True
            
            # Add the simulated week in a list to merge later with the played matches
            simulated_weeks.append(df_week_sim)
        
        # Rebuild the DataFrame with all the simulated weeks
        left_sim = pd.concat(simulated_weeks, ignore_index=True)
        # Merge back both played and simulated matches
        season_sim = pd.concat([played,left_sim],ignore_index=True)
        
        # Compute standings
        standings = self._compute_standings(season_sim)
        
        # Reconstruct series
        alpha_series = np.column_stack(alpha_traj)
        beta_series = np.column_stack(beta_traj)
        
        return {"standings":standings, 
                "season_sim": season_sim, 
                "alpha_list" : {team: alpha_series[idx].tolist() for idx, team in enumerate(self.teams)}, 
                "beta_list" : {team: beta_series[idx].tolist() for idx, team in enumerate(self.teams)}}
    
    def predict_season_proba(self, season : pd.DataFrame, n_simu = 100, **kwargs: Any) -> tuple[pd.DataFrame,pd.DataFrame]:
        """
        Predict the ranking probabilities over multiple simulated seasons by simulating them dynamically
        """
        # List to score ranks
        records = []
        
        for sim_id in range (n_simu):
            #Simulate season
            res_simu = self.predict_season(season)
            standings = res_simu["standings"]
            # Store ranks
            sim_data = standings[['team', 'rank']].copy()
            sim_data['sim_id'] = sim_id
            records.append(sim_data)
        
        #Concatenate all simulation results
        all_sims_df = pd.concat(records, ignore_index=True)
        #Rank occurence matrix
        rank_counts = pd.crosstab(
            index=all_sims_df['team'], 
            columns=all_sims_df['rank']
        )
        
        # Compute general statistics
        # Rank probability matrix
        rank_probs = (rank_counts / n_simu * 100).round(1)
        # Title probability
        title_prob = rank_probs[1]

        # UCL qualification probability
        top_4_cols = [c for c in [1, 2, 3, 4] if c in rank_probs.columns]
        top_4_prob = rank_probs[top_4_cols].sum(axis=1)

        # Direct relegation probability
        relegation_cols = [c for c in [17, 18] if c in rank_probs.columns]
        relegation_prob = rank_probs[relegation_cols].sum(axis=1)

        # Recap
        season_recap = pd.DataFrame({
            "Title (%)": title_prob,
            "Top 4 (%)": top_4_prob,
            "Relegation (%)": relegation_prob
        }).sort_values(by="Title (%)", ascending=False)
        
            
        return {"rank_counts" : rank_counts, 
                        "season_recap" : season_recap}