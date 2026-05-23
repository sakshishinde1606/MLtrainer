"""
engine.py — Bulletproof DataEngine v2
Handles all pandas 3.x dtypes, plus smarter feature engineering.
"""

import re
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, RobustScaler, TargetEncoder

warnings.filterwarnings("ignore")


# ── dtype helpers (pandas 3.x safe) ──────────────────────────────────────────

def _is_numeric(s):     return pd.api.types.is_numeric_dtype(s)
def _is_bool(s):        return pd.api.types.is_bool_dtype(s)
def _is_datetime(s):    return pd.api.types.is_datetime64_any_dtype(s)
def _is_cat_like(s):    return not _is_numeric(s) and not _is_datetime(s)

def _try_numeric(s):
    """Coerce string series to numeric if ≥50% parse successfully."""
    try:
        converted = pd.to_numeric(s, errors="coerce")
        if converted.notna().sum() / max(len(converted), 1) >= 0.5:
            return converted
    except Exception:
        pass
    return s

def _looks_like_date(s):
    if _is_datetime(s): return True
    if _is_numeric(s):  return False
    if not re.search(r"date|time|dt|year|month|day", str(s.name), re.I):
        return False
    sample  = s.dropna().astype(str).head(20)
    parsed  = pd.to_datetime(sample, errors="coerce")
    return parsed.notna().sum() / max(len(sample), 1) >= 0.6


# ── DataEngine ────────────────────────────────────────────────────────────────

class DataEngine:
    def __init__(self, df, target, entity_col=None):
        self.df           = df.copy()
        self.target       = target
        self.entity_col   = entity_col
        self.report       = []
        self.problem_type = "REGRESSION"
        self.is_time_series  = False
        self.is_imbalanced   = False
        self.target_encoder  = None
        self.scaler          = RobustScaler()
        self.date_cols       = []

    def _log(self, msg): self.report.append(msg)

    # ── public entry point ────────────────────────────────────────────

    def run_pipeline(self):
        self._sanitize()
        self._detect_target()
        self._build_X()
        self._detect_timeseries()
        self._drop_useless()
        self._cast_columns()
        self._engineer_features()        # NEW: interaction + poly features
        self._process_features()
        self._timeseries_features()
        self._scale()
        self._log(f"✅ Pipeline done. Final shape: {self.X.shape}")
        return (self.X, self.y, self.report, self.problem_type,
                self.is_time_series, self.is_imbalanced, self.target_encoder)

    # ── steps ─────────────────────────────────────────────────────────

    def _sanitize(self):
        # Dedup column names
        seen = {}
        new_cols = []
        for c in self.df.columns:
            if c in seen:
                seen[c] += 1
                new_cols.append(f"{c}_{seen[c]}")
            else:
                seen[c] = 0
                new_cols.append(c)
        self.df.columns = new_cols

        self.df = self.df.reset_index(drop=True)
        before = len(self.df)
        self.df = self.df.dropna(how="all").dropna(subset=[self.target])
        self._log(f"📋 Dataset: {len(self.df)} rows × {len(self.df.columns)} cols "
                  f"(dropped {before - len(self.df)} empty/null-target rows).")

    def _detect_target(self):
        raw = self.df[self.target].copy()
        if _is_bool(raw):
            raw = raw.astype(int)
        if not _is_numeric(raw):
            coerced = _try_numeric(raw)
            if _is_numeric(coerced) and coerced.notna().mean() >= 0.8:
                raw = coerced

        n_unique = raw.nunique(dropna=True)
        is_clf   = (not _is_numeric(raw)) or \
                   (np.issubdtype(raw.dtype, np.integer) and n_unique <= 20) or \
                   n_unique <= 2

        if is_clf:
            self.problem_type   = "CLASSIFICATION"
            self.target_encoder = LabelEncoder()
            self.y = pd.Series(
                self.target_encoder.fit_transform(raw.astype(str)),
                index=self.df.index, name=self.target)
            self._log(f"✅ CLASSIFICATION. Classes: {list(self.target_encoder.classes_)}")
        else:
            self.problem_type   = "REGRESSION"
            self.target_encoder = None
            self.y = pd.to_numeric(raw, errors="coerce")
            self.y = self.y.fillna(self.y.median())
            self.y.name = self.target
            self._log(f"✅ REGRESSION. Unique target values: {n_unique}")

        if self.problem_type == "CLASSIFICATION":
            dist = self.y.value_counts(normalize=True)
            if dist.min() < 0.15:
                self.is_imbalanced = True
                self._log(f"⚠️ Imbalanced dataset — minority class: {dist.min():.1%}")

    def _build_X(self):
        drop = [self.target]
        if self.entity_col and self.entity_col in self.df.columns:
            drop.append(self.entity_col)
        self.X = self.df.drop(columns=drop).copy()

    def _detect_timeseries(self):
        self.date_cols = [c for c in self.X.columns if _looks_like_date(self.X[c])]
        if not self.date_cols:
            return
        self.is_time_series = True
        primary = self.date_cols[0]
        self.X[primary] = pd.to_datetime(self.X[primary], errors="coerce")
        order  = self.X[primary].argsort()
        self.X = self.X.iloc[order].reset_index(drop=True)
        self.y = self.y.iloc[order].reset_index(drop=True)
        self._log(f"📅 Time-series detected. Sorted by '{primary}'.")

    def _drop_useless(self):
        drop = []
        for col in list(self.X.columns):
            s = self.X[col]
            if s.isna().all():
                drop.append(col); self._log(f"🗑️ '{col}': all null.")
            elif s.nunique(dropna=True) <= 1:
                drop.append(col); self._log(f"🗑️ '{col}': constant.")
            elif _is_cat_like(s) and not _is_datetime(s) \
                    and s.nunique() / len(s) > 0.95:
                drop.append(col); self._log(f"🗑️ '{col}': ID-like (>95% unique).")
        self.X.drop(columns=drop, inplace=True)

    def _cast_columns(self):
        for col in list(self.X.columns):
            if col in self.date_cols: continue
            s = self.X[col]
            if _is_bool(s):
                self.X[col] = s.astype(int)
            elif _is_cat_like(s):
                conv = _try_numeric(s)
                if _is_numeric(conv):
                    self.X[col] = conv
                    self._log(f"🔄 Cast '{col}' string→numeric.")

    def _engineer_features(self):
        """
        Lightweight automated feature engineering on numeric columns:
        - Ratio features between top correlated numeric pairs
        - Log transform of right-skewed columns (skew > 1)
        """
        num_cols = [c for c in self.X.columns
                    if _is_numeric(self.X[c]) and c not in self.date_cols]
        if len(num_cols) < 2:
            return

        # Log-transform skewed numeric columns
        for col in num_cols:
            s = self.X[col].dropna()
            if len(s) == 0: continue
            try:
                skewness = float(s.skew())
                if skewness > 1.5 and s.min() >= 0:
                    self.X[f"{col}_log"] = np.log1p(self.X[col].clip(lower=0))
                    self._log(f"📐 Log-transformed '{col}' (skew={skewness:.1f}).")
            except Exception:
                pass

        # Top-5 numeric pairs by absolute correlation → ratio feature
        try:
            corr = self.X[num_cols].fillna(0).corr().abs()
            np.fill_diagonal(corr.values, 0)
            pairs = (corr.where(corr > 0.3)
                        .stack()
                        .sort_values(ascending=False)
                        .head(5)
                        .index.tolist())
            added = set()
            for a, b in pairs:
                key = tuple(sorted([a, b]))
                if key in added: continue
                added.add(key)
                denom = self.X[b].replace(0, np.nan)
                self.X[f"{a}_div_{b}"] = (self.X[a] / denom).replace(
                    [np.inf, -np.inf], np.nan).fillna(0)
                self._log(f"🔗 Ratio feature: {a} / {b}")
        except Exception:
            pass

    def _process_features(self):
        """Impute, clip, encode all columns."""
        cat_ohe  = []   # low-cardinality  → one-hot
        cat_freq = []   # high-cardinality → frequency encode

        for col in list(self.X.columns):
            if col in self.date_cols: continue
            s = self.X[col]

            if _is_numeric(s):
                med = s.median()
                self.X[col] = s.fillna(0 if pd.isna(med) else med)
                try:
                    lo, hi = self.X[col].quantile([0.01, 0.99])
                    if lo < hi:
                        self.X[col] = self.X[col].clip(lo, hi)
                except Exception:
                    pass
            else:
                # Normalise to plain Python str (kills StringDtype / CategoricalDtype issues)
                self.X[col] = (self.X[col].astype(str)
                               .replace({"nan":"Unknown","None":"Unknown",
                                         "<NA>":"Unknown","":"Unknown"})
                               .fillna("Unknown"))
                n_u = self.X[col].nunique()
                if n_u <= 15:
                    cat_ohe.append(col)
                else:
                    cat_freq.append(col)

        # Frequency encode high-cardinality
        for col in cat_freq:
            freq = self.X[col].value_counts(normalize=True)
            self.X[col] = self.X[col].map(freq).fillna(0.0)
            self._log(f"🔢 Freq-encoded '{col}'.")

        # Batch OHE
        if cat_ohe:
            self.X = pd.get_dummies(self.X, columns=cat_ohe,
                                    drop_first=True, dtype=float)
            self._log(f"🎭 One-Hot Encoded: {cat_ohe}")

    def _timeseries_features(self):
        if not self.is_time_series: return

        self.X["target_lag_1"] = self.y.shift(1)
        self.X["target_lag_2"] = self.y.shift(2)
        self.X["target_lag_7"] = self.y.shift(7)
        self.X["roll_mean_7"]  = self.y.shift(1).rolling(7,  min_periods=1).mean()
        self.X["roll_mean_14"] = self.y.shift(1).rolling(14, min_periods=1).mean()
        self.X["roll_std_7"]   = self.y.shift(1).rolling(7,  min_periods=1).std().fillna(0)

        for d_col in self.date_cols:
            if d_col not in self.X.columns: continue
            dt = pd.to_datetime(self.X[d_col], errors="coerce")
            self.X[f"{d_col}_year"]      = dt.dt.year.fillna(0).astype(int)
            self.X[f"{d_col}_month"]     = dt.dt.month.fillna(0).astype(int)
            self.X[f"{d_col}_day"]       = dt.dt.day.fillna(0).astype(int)
            self.X[f"{d_col}_dayofweek"] = dt.dt.dayofweek.fillna(0).astype(int)
            self.X[f"{d_col}_quarter"]   = dt.dt.quarter.fillna(0).astype(int)
            self.X.drop(columns=[d_col], inplace=True)

        self._log("📈 Generated lag, rolling & date-part features.")
        mask   = self.X["target_lag_1"].notna()
        self.X = self.X[mask].reset_index(drop=True)
        self.y = self.y[mask].reset_index(drop=True)

    def _scale(self):
        self.X = self.X.fillna(0)
        for col in self.X.columns:
            if not _is_numeric(self.X[col]):
                try:
                    self.X[col] = pd.to_numeric(self.X[col], errors="coerce").fillna(0)
                except Exception:
                    self.X[col] = 0.0
        cols = self.X.columns.tolist()
        idx  = self.X.index
        self.X = pd.DataFrame(
            self.scaler.fit_transform(self.X.values.astype(float)),
            columns=cols, index=idx)