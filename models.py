"""
models.py — ModelEngine v2
Improvements:
  - 5-fold cross-validation for reliable scoring
  - Optuna hyperparameter tuning on the best base model
  - LightGBM added as a candidate
  - Soft-voting ensemble of top-2 models
  - Stratified split for classification
  - Detailed leaderboard with CV mean ± std
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     KFold, cross_val_score)
from sklearn.metrics import accuracy_score, root_mean_squared_error, make_scorer
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                               VotingClassifier, VotingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

# Optional: LightGBM (graceful fallback if not installed)
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

# Optional: Optuna for hyperparameter tuning
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


class ModelEngine:
    def __init__(self, X, y, problem_type):
        self.X            = X
        self.y            = y
        self.problem_type = problem_type

    # ── public entry ──────────────────────────────────────────────────

    def train_and_evaluate(self):
        # 1. Clean
        mask    = self.y.notna()
        X_clean = self.X[mask].copy()
        y_clean = self.y[mask].copy()
        X_clean = X_clean.apply(pd.to_numeric, errors="coerce").fillna(0)

        if len(X_clean) < 10:
            raise ValueError(f"Only {len(X_clean)} usable rows — need ≥10.")

        # 2. Split  (stratified for classification when possible)
        stratify = None
        if self.problem_type == "CLASSIFICATION":
            counts = pd.Series(y_clean).value_counts()
            if counts.min() >= 2:
                stratify = y_clean

        X_train, X_test, y_train, y_test = train_test_split(
            X_clean, y_clean, test_size=0.2, random_state=42, stratify=stratify)

        med           = X_train.median().fillna(0)
        X_tr          = X_train.fillna(med)
        X_te          = X_test.fillna(med)

        # 3. Setup metric & CV
        is_clf = (self.problem_type == "CLASSIFICATION")
        if is_clf:
            n_classes        = int(y_clean.nunique())
            metric_name      = "Accuracy"
            higher_is_better = True
            cv_scorer        = "accuracy"
            cv               = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            best_score       = -1.0
        else:
            n_classes        = 0
            metric_name      = "RMSE"
            higher_is_better = False
            cv_scorer        = make_scorer(root_mean_squared_error,
                                           greater_is_better=False)
            cv               = KFold(n_splits=5, shuffle=True, random_state=42)
            best_score       = float("inf")

        # 4. Build candidate models
        candidates = self._build_candidates(is_clf, n_classes)

        # 5. Cross-val + hold-out evaluation
        results    = []
        trained    = {}   # name → fitted model (for ensemble)
        best_model = None
        best_name  = "None"

        for name, model in candidates.items():
            try:
                # Cross-validation on train split
                cv_scores = cross_val_score(
                    model, X_tr, y_train, cv=cv,
                    scoring=cv_scorer, n_jobs=-1)
                if not is_clf:
                    cv_scores = -cv_scores   # scorer returns negative RMSE

                cv_mean = float(np.mean(cv_scores))
                cv_std  = float(np.std(cv_scores))

                # Final fit on full train, evaluate on hold-out
                model.fit(X_tr, y_train)
                preds      = model.predict(X_te)
                holdout_sc = (accuracy_score(y_test, preds) if is_clf
                              else float(root_mean_squared_error(y_test, preds)))

                results.append({
                    "Model":       name,
                    f"CV {metric_name} (mean)": round(cv_mean, 4),
                    f"CV {metric_name} (±std)": round(cv_std,  4),
                    f"Hold-out {metric_name}":  round(holdout_sc, 4),
                })
                trained[name] = model

                # Track best by CV mean (more robust than hold-out)
                improved = (cv_mean > best_score) if higher_is_better \
                           else (cv_mean < best_score)
                if improved:
                    best_score = cv_mean
                    best_model = model
                    best_name  = name

            except Exception as e:
                print(f"⚠️  {name} failed: {e}")
                results.append({"Model": name,
                                 f"CV {metric_name} (mean)": "Error",
                                 f"CV {metric_name} (±std)": "Error",
                                 f"Hold-out {metric_name}":  "Error"})

        # 6. Optuna tuning on the best base model
        if HAS_OPTUNA and best_model is not None and len(X_tr) >= 50:
            tuned = self._tune_with_optuna(
                best_name, is_clf, n_classes,
                X_tr, y_train, cv, cv_scorer, higher_is_better)
            if tuned is not None:
                tuned.fit(X_tr, y_train)
                preds  = tuned.predict(X_te)
                tuned_score = (accuracy_score(y_test, preds) if is_clf
                               else float(root_mean_squared_error(y_test, preds)))
                results.append({
                    "Model": f"{best_name} (Tuned ✨)",
                    f"CV {metric_name} (mean)": "—",
                    f"CV {metric_name} (±std)": "—",
                    f"Hold-out {metric_name}":  round(tuned_score, 4),
                })
                improved = (tuned_score > best_score) if higher_is_better \
                           else (tuned_score < best_score)
                if improved:
                    best_score = tuned_score
                    best_model = tuned
                    best_name  = f"{best_name} (Tuned ✨)"
                trained[best_name] = tuned

        # 7. Soft-voting ensemble of top-2
        if len(trained) >= 2:
            ensemble = self._build_ensemble(
                trained, results, metric_name, is_clf, higher_is_better)
            if ensemble is not None:
                try:
                    ensemble.fit(X_tr, y_train)
                    preds = ensemble.predict(X_te)
                    ens_score = (accuracy_score(y_test, preds) if is_clf
                                 else float(root_mean_squared_error(y_test, preds)))
                    results.append({
                        "Model": "🤝 Ensemble (Top-2)",
                        f"CV {metric_name} (mean)": "—",
                        f"CV {metric_name} (±std)": "—",
                        f"Hold-out {metric_name}":  round(ens_score, 4),
                    })
                    improved = (ens_score > best_score) if higher_is_better \
                               else (ens_score < best_score)
                    if improved:
                        best_score = ens_score
                        best_model = ensemble
                        best_name  = "🤝 Ensemble (Top-2)"
                except Exception as e:
                    print(f"⚠️  Ensemble failed: {e}")

        # 8. Feature importance
        importance = self._get_importance(best_model)

        leaderboard = pd.DataFrame(results)
        return (best_model, best_name, best_score,
                metric_name, importance, leaderboard)

    # ── helpers ───────────────────────────────────────────────────────

    def _build_candidates(self, is_clf, n_classes):
        if is_clf:
            xgb_kw = dict(n_estimators=200, learning_rate=0.05, max_depth=6,
                          random_state=42, eval_metric="logloss",
                          use_label_encoder=False)
            if n_classes > 2:
                xgb_kw.update(objective="multi:softprob", num_class=n_classes)
            else:
                xgb_kw["objective"] = "binary:logistic"

            models = {
                "XGBoost":    XGBClassifier(**xgb_kw),
                "Random Forest": RandomForestClassifier(
                    n_estimators=200, class_weight="balanced",
                    random_state=42, n_jobs=-1),
                "Logistic Regression": LogisticRegression(
                    max_iter=5000, solver="lbfgs",
                    multi_class="auto", C=1.0),
            }
            if HAS_LGBM:
                models["LightGBM"] = LGBMClassifier(
                    n_estimators=200, learning_rate=0.05,
                    random_state=42, n_jobs=-1, verbose=-1)
        else:
            models = {
                "XGBoost": XGBRegressor(
                    n_estimators=200, learning_rate=0.05,
                    max_depth=6, random_state=42),
                "Random Forest": RandomForestRegressor(
                    n_estimators=200, random_state=42, n_jobs=-1),
                "Ridge": Ridge(alpha=1.0),
            }
            if HAS_LGBM:
                models["LightGBM"] = LGBMRegressor(
                    n_estimators=200, learning_rate=0.05,
                    random_state=42, n_jobs=-1, verbose=-1)
        return models

    def _tune_with_optuna(self, base_name, is_clf, n_classes,
                          X_tr, y_tr, cv, scorer, higher_is_better):
        """Run Optuna on XGBoost or LightGBM only (fastest to tune)."""
        if "XGBoost" not in base_name and "LightGBM" not in base_name:
            return None

        use_lgbm = "LightGBM" in base_name and HAS_LGBM

        def objective(trial):
            if use_lgbm:
                from lightgbm import LGBMClassifier, LGBMRegressor
                params = dict(
                    n_estimators    = trial.suggest_int("n_estimators", 100, 500),
                    learning_rate   = trial.suggest_float("lr", 0.01, 0.3, log=True),
                    num_leaves      = trial.suggest_int("num_leaves", 20, 150),
                    min_child_samples = trial.suggest_int("min_child_samples", 5, 50),
                    subsample       = trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree= trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    random_state=42, n_jobs=-1, verbose=-1,
                )
                model = (LGBMClassifier(**params) if is_clf
                         else LGBMRegressor(**params))
            else:
                params = dict(
                    n_estimators    = trial.suggest_int("n_estimators", 100, 500),
                    learning_rate   = trial.suggest_float("lr", 0.01, 0.3, log=True),
                    max_depth       = trial.suggest_int("max_depth", 3, 10),
                    subsample       = trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree= trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    random_state=42, eval_metric="logloss",
                    use_label_encoder=False,
                )
                if is_clf:
                    if n_classes > 2:
                        params.update(objective="multi:softprob", num_class=n_classes)
                    else:
                        params["objective"] = "binary:logistic"
                model = (XGBClassifier(**params) if is_clf
                         else XGBRegressor(**params))

            scores = cross_val_score(model, X_tr, y_tr, cv=cv,
                                     scoring=scorer, n_jobs=-1)
            val = float(np.mean(scores))
            return val if higher_is_better else -val

        try:
            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=30, show_progress_bar=False)
            best_p = study.best_params

            # Rebuild best model with found params
            if use_lgbm:
                from lightgbm import LGBMClassifier, LGBMRegressor
                kw = dict(n_estimators=best_p["n_estimators"],
                          learning_rate=best_p["lr"],
                          num_leaves=best_p["num_leaves"],
                          min_child_samples=best_p["min_child_samples"],
                          subsample=best_p["subsample"],
                          colsample_bytree=best_p["colsample_bytree"],
                          random_state=42, n_jobs=-1, verbose=-1)
                return (LGBMClassifier(**kw) if is_clf else LGBMRegressor(**kw))
            else:
                kw = dict(n_estimators=best_p["n_estimators"],
                          learning_rate=best_p["lr"],
                          max_depth=best_p["max_depth"],
                          subsample=best_p["subsample"],
                          colsample_bytree=best_p["colsample_bytree"],
                          random_state=42, eval_metric="logloss",
                          use_label_encoder=False)
                if is_clf:
                    if n_classes > 2:
                        kw.update(objective="multi:softprob", num_class=n_classes)
                    else:
                        kw["objective"] = "binary:logistic"
                return (XGBClassifier(**kw) if is_clf else XGBRegressor(**kw))
        except Exception as e:
            print(f"⚠️  Optuna tuning failed: {e}")
            return None

    def _build_ensemble(self, trained, results, metric_name, is_clf, higher_is_better):
        """Soft-vote / average ensemble of the top-2 models (exclude errors)."""
        col = f"Hold-out {metric_name}"
        scored = []
        for r in results:
            try:
                sc = float(r[col])
                if r["Model"] in trained:
                    scored.append((r["Model"], sc))
            except Exception:
                pass

        if len(scored) < 2:
            return None

        scored.sort(key=lambda x: x[1], reverse=higher_is_better)
        top2 = scored[:2]
        estimators = [(nm, trained[nm]) for nm, _ in top2]

        try:
            if is_clf:
                # Use soft voting only if all estimators support predict_proba
                voting = ("soft" if all(hasattr(m, "predict_proba")
                                        for _, m in estimators) else "hard")
                return VotingClassifier(estimators=estimators, voting=voting)
            else:
                return VotingRegressor(estimators=estimators)
        except Exception:
            return None

    def _get_importance(self, best_model):
        feat = self.X.columns.tolist()
        try:
            # Unwrap VotingClassifier/Regressor to get importances from sub-models
            model = best_model
            if hasattr(model, "estimators_"):
                # Average feature importances across sub-estimators that have them
                imps = []
                for est in model.estimators_:
                    if hasattr(est, "feature_importances_"):
                        imps.append(est.feature_importances_)
                    elif hasattr(est, "coef_"):
                        c = est.coef_
                        imps.append(np.abs(c[0]) if c.ndim > 1 else np.abs(c))
                if imps:
                    imp = np.mean(
                        [i[:len(feat)] if len(i) >= len(feat)
                         else np.pad(i, (0, len(feat)-len(i)))
                         for i in imps], axis=0)
                else:
                    imp = np.zeros(len(feat))
            elif hasattr(model, "feature_importances_"):
                imp = model.feature_importances_
            elif hasattr(model, "coef_"):
                c   = model.coef_
                imp = np.abs(c[0]) if c.ndim > 1 else np.abs(c)
                imp = imp[:len(feat)]
                if len(imp) < len(feat):
                    imp = np.pad(imp, (0, len(feat)-len(imp)))
            else:
                imp = np.zeros(len(feat))

            return (pd.DataFrame({"Feature": feat, "Importance": imp})
                      .sort_values("Importance", ascending=False)
                      .reset_index(drop=True))
        except Exception as e:
            print(f"⚠️  Feature importance failed: {e}")
            return pd.DataFrame({"Feature": feat,
                                  "Importance": np.zeros(len(feat))})