r"""
Nexabiz AI - a modular AI assistant for small businesses
==========================================================
COMP-212L Programming for AI Lab - Semester Project (CLO 2)

HOW TO RUN
    pip install streamlit pandas numpy matplotlib openpyxl qrcode scikit-learn
    streamlit run nexabiz_ai.py            -> web app (Streamlit)
    python nexabiz_ai.py --demo            -> run the whole pipeline in the terminal
    python nexabiz_ai.py --selftest        -> quick correctness checks
    (scikit-learn and qrcode are OPTIONAL: the app works without them.)

ARCHITECTURE (one shared base class, every module is a plugin)
    BaseModule (abstract)
      |- DataCleaner         support   messy CSV/Excel -> clean table (Pandas)
      |- SalesForecaster     AI        linear regression written from scratch (NumPy)
      |- CustomerSegmenter   AI        K-means (k-means++) written from scratch + RFM
      |- SentimentAnalyzer   AI        Naive Bayes written from scratch
      |- RouteOptimizer      AI        A* search + greedy + 2-opt delivery routing
      |- BusinessAdvisor     AI        rule-based expert system (forward chaining)
      |- MarketingTools      support   promo text + poster + QR code
    NexabizPipeline runs the modules in order and passes one shared "context"
    dictionary between them. Dashboard draws all the Matplotlib charts.

Data flow:  raw file -> DataCleaner -> SalesForecaster / CustomerSegmenter /
            SentimentAnalyzer / RouteOptimizer -> BusinessAdvisor -> MarketingTools
             cd "C:\Users\zaris\OneDrive\Desktop\PAI"
            python -m streamlit run nexabiz_ai.py
"""
from __future__ import annotations
import argparse
import base64
import heapq
import html
import io
import json
import math
import os
import random
import re
import sys
import tempfile
import zipfile
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
from difflib import get_close_matches
from typing import Callable
from urllib.parse import quote
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# 1. CONSTANTS, CONFIG AND CUSTOM EXCEPTIONS
DEFAULT_CONFIG = {
    "seed": 42,
    "k": 4,                 # number of customer segments
    "horizon": 3,           # months to forecast
    "n_stops": 5,           # cities in one shipping trip
    "shop_city": "Haripur", # deliveries start and end here
    "shop_name": "Al-Noor General Store",
    "shop_link": "https://example.com/al-noor-store",
}
CITIES = ["Haripur", "Abbottabad", "Islamabad", "Peshawar", "Rawalpindi", "Lahore"]
# product -> (category, base price in PKR)
PRODUCTS = {"Basmati Rice 5kg": ("Grocery", 1450), "Cooking Oil 5L": ("Grocery", 2650), "Black Tea 950g": ("Grocery", 1900), "White Sugar 5kg": ("Grocery", 650),
    "Laundry Detergent 2kg": ("Household", 980), "Dishwash Liquid": ("Household", 320), "Herbal Shampoo": ("Personal Care", 540), "Cream Biscuits": ("Snacks", 120),
    "Potato Chips Large": ("Snacks", 150), "Mineral Water 6-Pack": ("Beverages", 420), "Mango Juice 1L": ("Beverages", 290), "Chicken Masala": ("Grocery", 210),}
POS_PHRASES = ["great quality", "very fast delivery", "excellent service", "good price", "loved it", "highly recommend", "value for money", "fresh and genuine",
    "friendly staff", "bohat acha", "zabardast", "behtreen service", "mazedar", "time par delivery", "best shop", "not bad at all",]
NEG_PHRASES = ["bad quality", "very late delivery", "terrible service", "waste of money", "damaged packing", "not fresh", "rude staff", "overpriced", "never again",
    "worst experience", "bohat bura", "ghatia quality", "mehnga", "delivery late hui", "expired item", "not happy",]
NEGATION_WORDS = {"not", "no", "never", "nahi", "dont", "don't", "didnt", "didn't", "isnt", "isn't",
                  "wasnt", "wasn't", "doesnt", "doesn't", "cant", "can't", "wont", "won't"}
STOP_WORDS = {"the", "a", "an", "is", "was", "and", "it", "i", "this", "but", "of", "to", "in", "very",
              "at", "all", "so", "really", "my", "me", "are", "be", "hai", "tha", "thi", "bohat", "bahut"}
# everyday opinion words, so that new sentences typed by a user are understood too
POS_WORDS = ("good great nice excellent amazing awesome love loved like liked best happy satisfied perfect "
             "fresh fast quick friendly helpful recommend recommended fine wonderful superb clean cheap "
             "acha achi achay zabardast behtreen mazedar pasand khush umda").split()
NEG_WORDS = ("bad worst hate hated poor terrible awful horrible angry disappointed disappointing useless "
             "broken damaged late slow rude dirty expensive overpriced fake expired waste problem return "
             "bura buri ghatia bekar kharab mehnga ganda pareshan faltu").split()

class NexabizError(Exception):
    """Base class for all friendly, user-facing errors."""

class DataLoadError(NexabizError):
    """The uploaded file could not be read."""

class DataValidationError(NexabizError):
    """The data is readable but unusable (missing columns, too few rows...)."""

class ModelNotReadyError(NexabizError):
    """A module was run before the data it needs was produced."""

# 2. FILE HANDLING
def load_table(source, filename: str | None = None) -> pd.DataFrame:
    """Read a CSV or Excel file (path or uploaded file object) safely."""; name = (filename or getattr(source, "name", None) or str(source)).lower()
    try:
        if name.endswith(".csv"):
            try: df = pd.read_csv(source)
            except UnicodeDecodeError:
                if hasattr(source, "seek"): source.seek(0)
                df = pd.read_csv(source, encoding="latin-1")
        elif name.endswith((".xlsx", ".xls")): df = pd.read_excel(source)
        else: raise DataLoadError("Unsupported file type. Please upload a .csv or .xlsx file.")
    except NexabizError: raise
    except FileNotFoundError: raise DataLoadError(f"File not found: {name}")
    except pd.errors.EmptyDataError: raise DataLoadError("The file is empty.")
    except Exception as exc:  # corrupt file, bad Excel, etc.
        raise DataLoadError(f"Could not read the file ({exc}).")
    if df.empty: raise DataLoadError("The file has headers but no data rows.")
    return df

# 3. BASE CLASS (inheritance + polymorphism): every module plugs into this
@dataclass
class ModuleResult:
    module: str; ok: bool = True; summary: dict = field(default_factory=dict); tables: dict = field(default_factory=dict); notes: list = field(default_factory=list)
    error: str = ""

class BaseModule(ABC):
    name = "Base"
    kind = "core"            # "ai" or "support"
    description = ""
    requires: tuple = ()     # keys that must already exist in the context

    def check_inputs(self, ctx: dict) -> None:
        missing = [k for k in self.requires if ctx.get(k) is None]
        if missing: raise ModelNotReadyError(f"{self.name} needs {', '.join(missing)} first.")

    @abstractmethod
    def run(self, ctx: dict) -> ModuleResult:
        """Read what it needs from ctx, write its outputs back into ctx."""

    def safe_run(self, ctx: dict) -> ModuleResult:
        """Run the module; one failing module never crashes the whole app."""
        try: self.check_inputs(ctx); result = self.run(ctx)
        except NexabizError as exc: result = ModuleResult(self.name, ok=False, error=str(exc))
        except Exception as exc:  # unexpected bug: report, do not crash
            result = ModuleResult(self.name, ok=False, error=f"Unexpected error: {exc}")
        ctx.setdefault("results", {})[self.name] = result; return result

# 4. SAMPLE DATA GENERATOR (realistic and deliberately MESSY retail data)
def make_review(rng: np.random.Generator, negative: bool) -> str:
    pool = NEG_PHRASES if negative else POS_PHRASES; k = int(rng.integers(1, 3)); return " and ".join(rng.choice(pool, size=k, replace=False))

def _typo(text, rng: np.random.Generator):
    """Swap two neighbouring letters to imitate a typing mistake."""
    if not isinstance(text, str) or len(text) < 4: return text
    i = int(rng.integers(1, len(text) - 2)); return text[:i] + text[i + 1] + text[i] + text[i + 2:]

class SampleDataGenerator:
    """Creates a 2-year sales table for a small shop with 4 hidden customer types."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def generate(self, n_customers: int = 160, messy: bool = True) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed); days = pd.date_range("2024-10-01", "2026-09-30", freq="D"); n_days = len(days)
        season = 1 + 0.25 * np.cos(2 * np.pi * (days.month.to_numpy() - 12) / 12)
        w_all = np.linspace(0.6, 1.5, n_days) * season          # business is growing
        w_all /= w_all.sum()
        w_old = np.where(np.arange(n_days) < 540, 1.0, 0.0)     # at-risk: stopped buying
        w_old /= w_old.sum(); names = list(PRODUCTS); p_prod = 1 / np.arange(1, len(names) + 1) ** 0.7; p_prod /= p_prod.sum()
        city_p = np.array([0.30, 0.20, 0.18, 0.12, 0.12, 0.08])
        profiles = rng.choice(["loyal", "big", "at_risk", "casual"], size=n_customers, p=[0.30, 0.15, 0.25, 0.30]); rows = []
        for cid, prof in enumerate(profiles, start=1):
            city = str(rng.choice(CITIES, p=city_p))
            if prof == "loyal": n, qty_rng, w = int(rng.integers(18, 32)), (1, 4), w_all
            elif prof == "big": n, qty_rng, w = int(rng.integers(6, 12)), (6, 15), w_all
            elif prof == "at_risk": n, qty_rng, w = int(rng.integers(6, 14)), (1, 4), w_old
            else: n, qty_rng, w = int(rng.integers(2, 6)), (1, 3), w_all
            p_neg = 0.5 if prof == "at_risk" else 0.15
            for di in rng.choice(n_days, size=n, p=w):
                prod = str(rng.choice(names, p=p_prod)); category, base = PRODUCTS[prod]; price = base * (1 + 0.15 * di / n_days) * rng.uniform(0.96, 1.04)
                review = make_review(rng, rng.random() < p_neg) if rng.random() < 0.35 else None
                rows.append({"date": days[di], "customer_id": f"C{cid:03d}", "city": city, "product": prod, "category": category,
                    "quantity": int(rng.integers(qty_rng[0], qty_rng[1] + 1)), "unit_price": round(price, 0), "review": review,})
        df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True); df.insert(0, "invoice_id", [f"INV-{i:05d}" for i in range(1, len(df) + 1)])
        return self._make_messy(df, rng) if messy else df

    @staticmethod
    def _make_messy(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        df = df.copy(); n = len(df); dates = df["date"].copy(); df["date"] = dates.dt.strftime("%Y-%m-%d").astype(object); r = rng.random(n)
        df.loc[r < 0.15, "date"] = dates[r < 0.15].dt.strftime("%d/%m/%Y")
        df.loc[(r >= 0.15) & (r < 0.30), "date"] = dates[(r >= 0.15) & (r < 0.30)].dt.strftime("%d-%b-%Y"); df.loc[rng.random(n) < 0.02, "date"] = "not a date"
        m = rng.random(n) < 0.06; df.loc[m, "product"] = df.loc[m, "product"].str.upper(); m = rng.random(n) < 0.05
        df.loc[m, "product"] = df.loc[m, "product"] + "  "; m = rng.random(n) < 0.03; df.loc[m, "product"] = df.loc[m, "product"].map(lambda s: _typo(s, rng))
        m = rng.random(n) < 0.05; df.loc[m, "city"] = df.loc[m, "city"].str.lower(); m = rng.random(n) < 0.03
        df.loc[m, "city"] = df.loc[m, "city"].map(lambda s: _typo(s, rng)); df.loc[rng.random(n) < 0.02, "city"] = np.nan
        df["quantity"] = df["quantity"].astype(float); df.loc[rng.random(n) < 0.03, "quantity"] = np.nan; df.loc[rng.random(n) < 0.01, "quantity"] *= -1
        df.loc[rng.random(n) < 0.005, "quantity"] *= 100; df["unit_price"] = df["unit_price"].astype(object); m = rng.random(n) < 0.04
        df.loc[m, "unit_price"] = df.loc[m, "unit_price"].map(lambda p: f"Rs. {float(p):,.0f}"); df.loc[rng.random(n) < 0.03, "unit_price"] = np.nan
        df.loc[rng.random(n) < 0.005, "customer_id"] = np.nan; dups = df.sample(frac=0.04, random_state=int(rng.integers(0, 10_000)))
        return pd.concat([df, dups]).sample(frac=1, random_state=1).reset_index(drop=True)

# 5. MODULE: DATA CLEANER (Pandas + NumPy)
def unify_text(series: pd.Series, cutoff: float = 0.82) -> pd.Series:
    """Merge spelling/case variants ('LAHORE', 'lahore ', 'Lahroe') into one form.

    Values are matched case-insensitively, then rare spellings that are very
    similar to a much more common one are merged into it (difflib).
    """
    s = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True); low = s.str.lower(); counts = low.value_counts(); anchors: list[str] = []
    mapping: dict[str, str] = {}
    for key in counts.index:                       # most frequent first
        match = get_close_matches(key, anchors, n=1, cutoff=cutoff)
        if match and counts[key] <= 0.2 * counts[match[0]]: mapping[key] = match[0]
        else: anchors.append(key); mapping[key] = key
    canon = low.map(mapping); display = (pd.DataFrame({"c": canon, "o": s}).dropna() .groupby("c")["o"].agg(lambda x: x.value_counts().index[0]))
    return canon.map(display).astype(object)

def to_number(series: pd.Series) -> pd.Series:
    """'Rs. 1,450' -> 1450.0 ; garbage -> NaN."""
    if pd.api.types.is_numeric_dtype(series): return pd.to_numeric(series, errors="coerce")
    cleaned = (series.astype("string") .str.replace(r"(?i)rs\.?|pkr|₨", "", regex=True) .str.replace(",", "", regex=False).str.strip())
    return pd.to_numeric(cleaned, errors="coerce")

def parse_dates(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    # ISO dates (YYYY-MM-DD) must NOT be read day-first, or 2026-09-10 becomes 9 Oct.
    iso = text.str.match(r"^\d{4}-\d{1,2}-\d{1,2}", na=False); out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if iso.any(): out[iso] = pd.to_datetime(text[iso], errors="coerce", format="mixed")
    rest = ~iso
    if rest.any():
        try: out[rest] = pd.to_datetime(text[rest], errors="coerce", format="mixed", dayfirst=True)
        except (TypeError, ValueError):            # older pandas versions
            out[rest] = pd.to_datetime(text[rest], errors="coerce", dayfirst=True)
    return out

class DataCleaner(BaseModule):
    name = "Data Cleaner"; kind = "support"; description = "Fixes missing values, duplicates, wrong formats and outliers."; requires = ("raw_df",)
    REQUIRED = ["date", "customer_id", "product", "quantity", "unit_price"]
    ALIASES = {"price": "unit_price", "qty": "quantity", "customer": "customer_id", "item": "product", "order_date": "date", "sale_date": "date",
               "feedback": "review", "comment": "review"}

    def run(self, ctx: dict) -> ModuleResult:
        df = ctx["raw_df"].copy(); rep = {"rows_in": len(df)}; df.columns = [re.sub(r"\W+", "_", str(c).strip().lower()).strip("_") for c in df.columns]
        df = df.rename(columns={a: b for a, b in self.ALIASES.items() if a in df.columns and b not in df.columns})
        missing = [c for c in self.REQUIRED if c not in df.columns]
        if missing: raise DataValidationError(f"Missing required column(s): {', '.join(missing)}. " f"Your file has: {', '.join(df.columns)}")
        # --- text columns: trim, unify case, merge typos -------------------
        before = {c: df[c].nunique() for c in ("product", "city") if c in df.columns}
        df["customer_id"] = df["customer_id"].astype("string").str.strip().str.upper()
        for col in ("product", "category", "city"):
            if col in df.columns: df[col] = unify_text(df[col])
        if "review" in df.columns: df["review"] = df["review"].astype("string").str.strip().replace("", pd.NA).astype(object)
        rep["text_variants_merged"] = sum(before[c] - df[c].nunique() for c in before)
        # --- dates and numbers -----------------------------------------------
        df["date"] = parse_dates(df["date"]); df["quantity"] = to_number(df["quantity"]); df["unit_price"] = to_number(df["unit_price"])
        rep["invalid_dates"] = int(df["date"].isna().sum())
        # --- remove rows we cannot trust or repair ------------------------------
        key_missing = df["date"].isna() | df["customer_id"].isna() | df["product"].isna(); rep["rows_dropped_missing_key"] = int(key_missing.sum())
        df = df[~key_missing]; before_dup = len(df); df = df.drop_duplicates(); rep["duplicates_removed"] = before_dup - len(df)
        # --- repair numbers: bad quantity/price -> typical value for that product
        bad_q = df["quantity"].isna() | (df["quantity"] <= 0); bad_p = df["unit_price"].isna() | (df["unit_price"] <= 0)
        med_q = df.loc[~bad_q].groupby("product")["quantity"].median(); med_p = df.loc[~bad_p].groupby("product")["unit_price"].median()
        df.loc[bad_q, "quantity"] = df.loc[bad_q, "product"].map(med_q); df.loc[bad_p, "unit_price"] = df.loc[bad_p, "product"].map(med_p)
        rep["quantity_repaired"], rep["price_repaired"] = int(bad_q.sum()), int(bad_p.sum()); df = df.dropna(subset=["quantity", "unit_price"])
        if "city" in df.columns: df["city"] = df["city"].fillna("Unknown")
        # --- unusual values: judged separately for every product -----------------
        # (a value is unusual only if it is far above what is normal for THAT product,
        #  so genuine bulk orders are not damaged)
        fixed = 0
        for col, times in (("quantity", 10), ("unit_price", 3)):
            grp = df.groupby("product")[col]; med = grp.transform("median"); q1, q3 = grp.transform("quantile", 0.25), grp.transform("quantile", 0.75)
            limit = np.maximum(q3 + 3 * (q3 - q1), times * med); unusual = df[col] > limit; fixed += int(unusual.sum()); df.loc[unusual, col] = med[unusual]
        rep["outliers_capped"] = fixed
        if df.empty: raise DataValidationError("No usable rows remain after cleaning.")
        df["quantity"] = df["quantity"].round().astype(int); df["total"] = df["quantity"] * df["unit_price"]
        df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
        # oldest first; rows of the same day follow their invoice number
        if "invoice_id" in df.columns:
            df["_no"] = pd.to_numeric(df["invoice_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
            df = df.sort_values(["date", "_no"], kind="stable").drop(columns="_no")
        else: df = df.sort_values("date", kind="stable")
        df = df.reset_index(drop=True); rep["rows_out"] = len(df)
        fixes = (rep["rows_in"] - rep["rows_out"] + rep["quantity_repaired"] + rep["price_repaired"] + rep["outliers_capped"])
        rep["dirty_ratio"] = round(fixes / rep["rows_in"], 3); ctx["clean_df"], ctx["cleaning_report"] = df, rep
        table = pd.DataFrame({"check": list(rep), "value": list(rep.values())})
        return ModuleResult(self.name, summary=rep, tables={"Cleaning report": table}, notes=[f"{rep['rows_in']} rows in, {rep['rows_out']} clean rows out."])

# 6. MODULE: SALES FORECASTER (linear regression from scratch)
class LinearRegressionScratch:
    """Multiple linear regression trained by gradient descent (NumPy only)."""

    def __init__(self, lr: float = 0.05, epochs: int = 4000):
        self.lr, self.epochs = lr, epochs; self.w = self.b = None

    def fit(self, X, y) -> "LinearRegressionScratch":
        X, y = np.asarray(X, float), np.asarray(y, float).ravel(); self.mu, self.sd = X.mean(0), X.std(0); self.sd[self.sd == 0] = 1.0
        self.ymu, self.ysd = y.mean(), (y.std() or 1.0); Z, t = (X - self.mu) / self.sd, (y - self.ymu) / self.ysd; n, d = Z.shape
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(self.epochs): err = Z @ self.w + self.b - t; self.w -= self.lr * (2 / n) * (Z.T @ err); self.b -= self.lr * (2 / n) * err.sum()
        return self

    def predict(self, X) -> np.ndarray:
        if self.w is None: raise ModelNotReadyError("Model must be fitted before predicting.")
        Z = (np.asarray(X, float) - self.mu) / self.sd; return (Z @ self.w + self.b) * self.ysd + self.ymu

def regression_metrics(actual, pred) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float); err = actual - pred; ss_tot = ((actual - actual.mean()) ** 2).sum(); nz = actual != 0
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAPE_%": float(np.abs(err[nz] / actual[nz]).mean() * 100) if nz.any() else float("nan"),
        "R2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),}

class SalesForecaster(BaseModule):
    name = "Sales Forecaster"; kind = "ai"; description = "Tests several forecasting methods and uses the most accurate one."; requires = ("clean_df",)

    @staticmethod
    def _features(t: np.ndarray, month_no: np.ndarray, season: bool) -> np.ndarray:
        cols = [t]
        if season: ang = 2 * np.pi * month_no / 12; cols += [np.sin(ang), np.cos(ang)]
        return np.column_stack(cols)

    def _predict(self, method: str, y: np.ndarray, month_no: np.ndarray, future_no: np.ndarray) -> np.ndarray:
        """Forecast len(future_no) months after the history y using one method."""; n, h = len(y), len(future_no)
        if method == "Average of last 3 months": return np.full(h, y[-3:].mean())
        start = max(n - 6, 0) if method == "Trend of last 6 months" else 0; season = method == "Trend with season"; t = np.arange(n + h, dtype=float)
        model = LinearRegressionScratch(epochs=2000).fit(self._features(t[start:n], month_no[start:], season), y[start:])
        return np.maximum(model.predict(self._features(t[n:], future_no, season)), 0)

    def run(self, ctx: dict) -> ModuleResult:
        df, cfg = ctx["clean_df"], ctx.get("config", DEFAULT_CONFIG); monthly = df.groupby("month")["total"].sum().asfreq("MS", fill_value=0.0)
        # a half-finished last month would look like a sudden fall, so leave it out
        last_day = df["date"].max()
        if last_day.day < 25 and len(monthly) > 8: monthly = monthly.iloc[:-1]
        n = len(monthly)
        if n < 8: raise DataValidationError(f"Need at least 8 months of sales to forecast (found {n}).")
        y = monthly.to_numpy(float); month_no = monthly.index.month.to_numpy(float)
        methods = ["Average of last 3 months", "Trend of last 6 months", "Long-term trend"]
        if n >= 18: methods.append("Trend with season")
        # honest test: hide one month, predict it from the months before, repeat
        tests = min(6, n - 6); scores, predictions = [], {}
        for method in methods:
            pred = np.array([self._predict(method, y[:i], month_no[:i], month_no[i:i + 1])[0] for i in range(n - tests, n)]); predictions[method] = pred
            m = regression_metrics(y[-tests:], pred)
            scores.append({"method": method, "average_error": round(m["MAE"]), "accuracy": round(max(0.0, 100 - m["MAPE_%"]), 1)})
        scores = pd.DataFrame(scores).sort_values("average_error").reset_index(drop=True); best = scores.loc[0, "method"]; pred = predictions[best]
        holdout = pd.DataFrame({"month": monthly.index[-tests:], "actual": y[-tests:], "predicted": pred}); horizon = int(cfg.get("horizon", 3))
        future = pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
        fc = self._predict(best, y, month_no, future.month.to_numpy(float)); spread = 1.96 * float(np.sqrt(np.mean((y[-tests:] - pred) ** 2)))
        forecast = pd.DataFrame({"month": future, "forecast": fc, "lower": np.maximum(fc - spread, 0), "upper": fc + spread}); recent_avg = float(y[-3:].mean())
        growth = float((fc[0] / recent_avg - 1) * 100) if recent_avg > 0 else 0.0
        ctx.update(monthly=monthly, forecast_df=forecast, holdout=holdout, method_scores=scores, forecast_growth=growth, product_trends=self._product_trends(df))
        summary = {"months_of_history": n, "best_method": best, "accuracy": float(scores.loc[0, "accuracy"]), "average_error": int(scores.loc[0, "average_error"]),
                   "next_month_forecast": round(float(fc[0])), "change": round(growth, 1)}
        return ModuleResult(self.name, summary=summary, tables={"Forecast": forecast, "Test on past months": holdout,
                                    "Method comparison": scores, "Product trends": ctx["product_trends"]})

    @staticmethod
    def _product_trends(df: pd.DataFrame) -> pd.DataFrame:
        last = df["month"].max(); recent = df[df["month"] > last - pd.DateOffset(months=3)].groupby("product")["total"].sum()
        prior = df[(df["month"] <= last - pd.DateOffset(months=3)) & (df["month"] > last - pd.DateOffset(months=6))].groupby("product")["total"].sum()
        t = pd.DataFrame({"recent_3m": recent, "prior_3m": prior}).fillna(0)
        t["growth_%"] = np.where(t["prior_3m"] > 0, (t["recent_3m"] / t["prior_3m"].replace(0, np.nan) - 1) * 100, np.nan)
        return t.sort_values("recent_3m", ascending=False).round(1).reset_index()

# 7. MODULE: CUSTOMER SEGMENTER (K-means from scratch + RFM)
class KMeansScratch:
    """K-means with k-means++ initialisation and several restarts."""

    def __init__(self, k: int = 4, n_init: int = 8, max_iter: int = 200, seed: int = 42):
        self.k, self.n_init, self.max_iter, self.seed = k, n_init, max_iter, seed; self.centers = self.labels = None; self.inertia = float("inf")

    @staticmethod
    def _sqdist(X, C):
        return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)

    def _init_pp(self, X, rng):
        centers = [X[rng.integers(len(X))]]
        for _ in range(self.k - 1):
            d2 = self._sqdist(X, np.array(centers)).min(axis=1); p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(X), 1 / len(X))
            centers.append(X[rng.choice(len(X), p=p)])
        return np.array(centers)

    def fit(self, X) -> "KMeansScratch":
        X = np.asarray(X, float)
        if len(X) < self.k: raise DataValidationError(f"Only {len(X)} customers - cannot make {self.k} segments.")
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_init):
            C = self._init_pp(X, rng)
            for _ in range(self.max_iter):
                labels = self._sqdist(X, C).argmin(axis=1)
                new = np.array([X[labels == j].mean(0) if (labels == j).any() else X[rng.integers(len(X))] for j in range(self.k)]); moved = np.abs(new - C).max()
                C = new
                if moved < 1e-7: break
            labels = self._sqdist(X, C).argmin(axis=1); inertia = float(self._sqdist(X, C)[np.arange(len(X)), labels].sum())
            if inertia < self.inertia: self.inertia, self.centers, self.labels = inertia, C, labels
        return self

    def predict(self, X) -> np.ndarray:
        return self._sqdist(np.asarray(X, float), self.centers).argmin(axis=1)

def silhouette_score_scratch(X, labels, max_n: int = 1500) -> float:
    X, labels = np.asarray(X, float), np.asarray(labels)
    if len(X) > max_n: idx = np.random.default_rng(0).choice(len(X), max_n, replace=False); X, labels = X[idx], labels[idx]
    uniq = np.unique(labels)
    if len(uniq) < 2: return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)); scores = []
    for i in range(len(X)):
        same = labels == labels[i]
        if same.sum() <= 1: scores.append(0.0); continue
        a = D[i, same].sum() / (same.sum() - 1); b = min(D[i, labels == c].mean() for c in uniq if c != labels[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))

class CustomerSegmenter(BaseModule):
    name = "Customer Segmenter"; kind = "ai"; description = "Groups customers into types using RFM + K-means."; requires = ("clean_df",)

    def run(self, ctx: dict) -> ModuleResult:
        df, cfg = ctx["clean_df"], ctx.get("config", DEFAULT_CONFIG); k = int(cfg.get("k", 4)); ref = df["date"].max() + pd.Timedelta(days=1)
        rfm = df.groupby("customer_id").agg(recency=("date", lambda d: (ref - d.max()).days), frequency=("date", "count"), monetary=("total", "sum")).reset_index()
        feats = np.column_stack([rfm["recency"], rfm["frequency"], np.log1p(rfm["monetary"])]).astype(float); sd = feats.std(0); sd[sd == 0] = 1
        Z = (feats - feats.mean(0)) / sd; elbow = []
        for kk in range(2, min(7, len(Z))):
            km = KMeansScratch(kk, n_init=4, seed=cfg.get("seed", 42)).fit(Z)
            elbow.append({"k": kk, "inertia": round(km.inertia, 2), "silhouette": round(silhouette_score_scratch(Z, km.labels), 3)})
        km = KMeansScratch(k, seed=cfg.get("seed", 42)).fit(Z); rfm["cluster"] = km.labels; names = self._name_clusters(rfm)
        rfm["segment"] = rfm["cluster"].map(names); total_rev = rfm["monetary"].sum()
        summary_tbl = (rfm.groupby("segment").agg(customers=("customer_id", "count"), avg_recency_days=("recency", "mean"), avg_orders=("frequency", "mean"),
                                                  avg_spend=("monetary", "mean"), revenue=("monetary", "sum")))
        summary_tbl["customer_share_%"] = summary_tbl["customers"] / len(rfm) * 100; summary_tbl["revenue_share_%"] = summary_tbl["revenue"] / total_rev * 100
        summary_tbl = summary_tbl.round(1).reset_index()
        ctx.update(rfm=rfm, segment_summary=summary_tbl, elbow=pd.DataFrame(elbow), segment_silhouette=silhouette_score_scratch(Z, km.labels))
        return ModuleResult(self.name, summary={"customers": len(rfm), "k": k, "inertia": round(km.inertia, 2), "silhouette": round(ctx["segment_silhouette"], 3)},
                            tables={"Segments": summary_tbl, "Elbow / silhouette": ctx["elbow"]})

    @staticmethod
    def _name_clusters(rfm: pd.DataFrame) -> dict:
        """Give each cluster a business name using simple rules on its averages."""; prof = rfm.groupby("cluster")[["recency", "frequency", "monetary"]].mean()
        names, left = {}, list(prof.index)

        def take(label, column, largest=True):
            if not left: return
            sub = prof.loc[left, column]; pick = sub.idxmax() if largest else sub.idxmin(); names[pick] = label; left.remove(pick)
        take("At Risk", "recency"); take("Big Spenders", "monetary"); take("Champions", "frequency")
        for c in left: names[c] = "Occasional" if c == left[0] else f"Occasional {left.index(c) + 1}"
        return names

# 8. MODULE: SENTIMENT ANALYZER (Naive Bayes from scratch)
def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z']+", str(text).lower().replace("\u2019", "'")); tokens, i = [], 0
    while i < len(words):
        w = words[i]
        if w == "nahi" and tokens and (i + 1 >= len(words) or words[i + 1] not in POS_WORDS + NEG_WORDS):
            tokens[-1] = f"not_{tokens[-1]}"                  # Roman Urdu: "acha nahi"
        elif w in NEGATION_WORDS:
            j = i + 1
            while j < len(words) and words[j] in STOP_WORDS:  # "not very good" -> "not_good"
                j += 1
            if j < len(words): tokens.append(f"not_{words[j]}"); i = j
        elif w not in STOP_WORDS: tokens.append(w)
        i += 1
    return tokens

class NaiveBayesScratch:
    """Multinomial Naive Bayes with Laplace smoothing (works in log space)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha; self.classes: list[str] = []

    def fit(self, texts, labels) -> "NaiveBayesScratch":
        self.classes = sorted(set(labels)); self.word_counts = {c: {} for c in self.classes}; self.class_counts = {c: 0 for c in self.classes}
        for text, label in zip(texts, labels):
            self.class_counts[label] += 1
            for tok in tokenize(text): self.word_counts[label][tok] = self.word_counts[label].get(tok, 0) + 1
        self.vocab = {w for c in self.classes for w in self.word_counts[c]}; self.total_words = {c: sum(self.word_counts[c].values()) for c in self.classes}
        self.n_docs = len(texts); return self

    def predict_proba(self, text: str) -> dict:
        if not self.classes: raise ModelNotReadyError("Naive Bayes must be trained first.")
        V = len(self.vocab); logp = {}
        for c in self.classes:
            lp = math.log(self.class_counts[c] / self.n_docs)
            for tok in tokenize(text):
                word, source = tok, c
                if tok not in self.vocab and tok.startswith("not_") and len(self.classes) == 2:
                    # unseen "not X": count X as evidence for the opposite class
                    word, source = tok[4:], next(o for o in self.classes if o != c)
                if word in self.vocab: lp += math.log((self.word_counts[source].get(word, 0) + self.alpha) / (self.total_words[source] + self.alpha * V))
            logp[c] = lp
        m = max(logp.values()); exp = {c: math.exp(v - m) for c, v in logp.items()}; s = sum(exp.values()); return {c: v / s for c, v in exp.items()}

    def predict(self, text: str) -> str:
        proba = self.predict_proba(text); return max(proba, key=proba.get)

    def knows(self, text: str) -> bool:
        """True if at least one word of the text was seen in training."""
        return any(t in self.vocab or (t.startswith("not_") and t[4:] in self.vocab) for t in tokenize(text))

def word_examples() -> tuple[list[str], list[str]]:
    """Single opinion words used as extra training examples."""; texts = (POS_WORDS + NEG_WORDS) * 4
    return texts, (["positive"] * len(POS_WORDS) + ["negative"] * len(NEG_WORDS)) * 4

def train_review_model(texts: list[str], labels: list[str]) -> NaiveBayesScratch:
    extra_texts, extra_labels = word_examples(); return NaiveBayesScratch().fit(list(texts) + extra_texts, list(labels) + extra_labels)

def build_corpus(n: int = 600, seed: int = 7) -> tuple[list[str], list[str]]:
    """Labelled training reviews (English + Roman Urdu), with 12% noisy 'but' phrases.
    Replace/extend this with your own real labelled reviews for better accuracy."""
    rng = random.Random(seed); texts, labels = [], []
    for _ in range(n):
        positive = rng.random() < 0.5; main, other = (POS_PHRASES, NEG_PHRASES) if positive else (NEG_PHRASES, POS_PHRASES)
        parts = rng.sample(main, rng.randint(1, 3))
        if rng.random() < 0.12: parts.insert(rng.randint(0, len(parts)), "but " + rng.choice(other))
        texts.append(" and ".join(parts)); labels.append("positive" if positive else "negative")
    return texts, labels

def complaint_words(reviews: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """Most common words (or "not ..." pairs) in the reviews marked negative."""
    counts = Counter(t.replace("_", " ") for text in reviews.loc[reviews["sentiment"] == "negative", "review"] for t in tokenize(text) if t not in POS_WORDS)
    return pd.DataFrame(counts.most_common(top), columns=["word", "mentions"])

class SentimentAnalyzer(BaseModule):
    name = "Sentiment Analyzer"; kind = "ai"; description = "Labels customer reviews positive/negative (Naive Bayes)."; requires = ("clean_df",)

    def run(self, ctx: dict) -> ModuleResult:
        df = ctx["clean_df"]; texts, labels = build_corpus(); cut = int(len(texts) * 0.8); model = train_review_model(texts[:cut], labels[:cut])
        preds = [model.predict(t) for t in texts[cut:]]; truth = labels[cut:]; tp = sum(p == t == "positive" for p, t in zip(preds, truth))
        fp = sum(p == "positive" and t == "negative" for p, t in zip(preds, truth)); fn = sum(p == "negative" and t == "positive" for p, t in zip(preds, truth))
        tn = len(truth) - tp - fp - fn
        metrics = {"accuracy_%": round((tp + tn) / len(truth) * 100, 1), "precision_pos_%": round(tp / (tp + fp) * 100, 1) if tp + fp else 0.0,
                   "recall_pos_%": round(tp / (tp + fn) * 100, 1) if tp + fn else 0.0, "test_reviews": len(truth)}
        model = train_review_model(texts, labels)            # final model on all data
        ctx["sentiment_model"], ctx["sentiment_confusion"] = model, {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
        if "review" not in df.columns or df["review"].notna().sum() == 0:
            raise DataValidationError("No 'review' column with text found, so sentiment scoring was skipped "
                                      "(the model itself is trained and can still test your own sentences).")
        rev = df.loc[df["review"].notna(), ["product", "review"]].copy(); scored = rev["review"].map(model.predict_proba)
        rev["sentiment"] = scored.map(lambda p: max(p, key=p.get)); rev["confidence"] = scored.map(lambda p: round(max(p.values()), 3)); ctx["review_scored"] = rev
        prod = rev.groupby("product").agg(reviews=("sentiment", "count"), pct_negative=("sentiment", lambda s: (s == "negative").mean() * 100)).round(1)
        prod = prod.sort_values("pct_negative", ascending=False).reset_index(); ctx["product_sentiment"], ctx["complaint_words"] = prod, complaint_words(rev)
        overall_pos = float((rev["sentiment"] == "positive").mean() * 100)
        return ModuleResult(self.name, summary={**metrics, "reviews_scored": len(rev), "overall_positive_%": round(overall_pos, 1)},
                            tables={"Complaint words": ctx["complaint_words"], "Product sentiment": prod, "Scored reviews": rev.head(50)})

# 9. MODULE: ROUTE OPTIMIZER (A* search on a road map + nearest neighbour + 2-opt)
# city -> (latitude, longitude)
CITY_COORDS = {"Abbottabad": (34.169, 73.221), "Attock": (33.766, 72.360), "Bahawalpur": (29.395, 71.683),
    "Dera Ismail Khan": (31.831, 70.902), "Faisalabad": (31.450, 73.135), "Gujranwala": (32.188, 74.195),
    "Gujrat": (32.574, 74.079), "Haripur": (33.994, 72.933), "Hyderabad": (25.396, 68.358),
    "Islamabad": (33.684, 73.048), "Jhelum": (32.940, 73.727), "Karachi": (24.861, 67.010),
    "Kohat": (33.587, 71.443), "Lahore": (31.550, 74.344), "Mansehra": (34.333, 73.200),
    "Mardan": (34.198, 72.045), "Multan": (30.158, 71.525), "Murree": (33.907, 73.394),
    "Nowshera": (34.015, 71.975), "Peshawar": (34.015, 71.580), "Quetta": (30.180, 66.975),
    "Rawalpindi": (33.598, 73.044), "Sahiwal": (30.668, 73.111), "Sargodha": (32.084, 72.671),
    "Sialkot": (32.494, 74.523), "Sukkur": (27.705, 68.857), "Swabi": (34.120, 72.470),
    "Swat": (34.775, 72.362), "Taxila": (33.746, 72.839), "Wah Cantt": (33.771, 72.751),}
# main roads with APPROXIMATE driving distance in km
ROADS = [("Peshawar", "Nowshera", 45), ("Peshawar", "Mardan", 62), ("Peshawar", "Kohat", 65),
    ("Nowshera", "Mardan", 28), ("Nowshera", "Attock", 55), ("Mardan", "Swabi", 45), ("Mardan", "Swat", 115), ("Swabi", "Haripur", 70), ("Swabi", "Attock", 55),
    ("Attock", "Wah Cantt", 50), ("Wah Cantt", "Taxila", 12), ("Wah Cantt", "Haripur", 40),
    ("Taxila", "Haripur", 40), ("Taxila", "Rawalpindi", 35), ("Rawalpindi", "Islamabad", 18),
    ("Haripur", "Abbottabad", 40), ("Abbottabad", "Mansehra", 25), ("Abbottabad", "Murree", 85),
    ("Islamabad", "Murree", 55), ("Rawalpindi", "Jhelum", 115), ("Jhelum", "Gujrat", 55),
    ("Gujrat", "Gujranwala", 50), ("Gujrat", "Sialkot", 60), ("Gujranwala", "Sialkot", 55),
    ("Gujranwala", "Lahore", 75), ("Jhelum", "Sargodha", 145), ("Sargodha", "Faisalabad", 95),
    ("Faisalabad", "Lahore", 180), ("Faisalabad", "Multan", 240), ("Faisalabad", "Sahiwal", 110),
    ("Lahore", "Sahiwal", 175), ("Sahiwal", "Multan", 175), ("Multan", "Bahawalpur", 100),
    ("Multan", "Dera Ismail Khan", 235), ("Multan", "Sukkur", 410), ("Bahawalpur", "Sukkur", 380),
    ("Sukkur", "Hyderabad", 330), ("Hyderabad", "Karachi", 165), ("Sukkur", "Quetta", 395), ("Kohat", "Dera Ismail Khan", 240),]
CITY_ALIASES = {"pindi": "Rawalpindi", "mingora": "Swat", "d.i. khan": "Dera Ismail Khan",
                "di khan": "Dera Ismail Khan", "wah": "Wah Cantt", "isb": "Islamabad", "lhr": "Lahore"}

def find_city(text) -> str | None:
    """Match a city name from a file (any capitals) with a city on the map."""; key = str(text).strip().lower()
    if key in CITY_ALIASES: return CITY_ALIASES[key]
    return next((c for c in CITY_COORDS if c.lower() == key), None)

def straight_km(a: str, b: str) -> float:
    """Straight-line (haversine) distance between two cities."""; (la1, lo1), (la2, lo2) = CITY_COORDS[a], CITY_COORDS[b]
    p1, p2 = math.radians(la1), math.radians(la2); h = (math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(h))

def road_graph(closed=()) -> dict:
    g: dict = {c: {} for c in CITY_COORDS}
    for a, b, km in ROADS:
        if (a, b) in closed: continue
        g[a][b] = g[b][a] = max(km, straight_km(a, b))   # a road is never shorter than a straight line
    return g

def astar(graph: dict, start: str, goal: str):
    """A* shortest road path; the heuristic is straight-line distance. Returns (path, km)."""
    heap, came, g = [(straight_km(start, goal), 0.0, start)], {start: None}, {start: 0.0}
    while heap:
        _, cost, cur = heapq.heappop(heap)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur); cur = came[cur]
            return path[::-1], cost
        if cost > g.get(cur, math.inf): continue
        for nxt, km in graph[cur].items():
            ng = cost + km
            if ng < g.get(nxt, math.inf): g[nxt], came[nxt] = ng, cur; heapq.heappush(heap, (ng + straight_km(nxt, goal), ng, nxt))
    return None, math.inf

def plan_route(shop: str, cities: list[str], closed=()) -> dict:
    """Shortest round trip: shop -> every city -> shop."""; cities = [c for c in dict.fromkeys(cities) if c != shop]
    if not cities: raise DataValidationError("Choose at least one delivery city other than the shop city.")
    graph, nodes, n = road_graph(closed), [shop] + cities, len(cities); dist, paths = np.zeros((n + 1, n + 1)), {}
    for i in range(n + 1):
        for j in range(n + 1):
            if i != j:
                paths[(i, j)], dist[i, j] = astar(graph, nodes[i], nodes[j])
                if paths[(i, j)] is None: raise DataValidationError(f"Closed roads cut off {nodes[j]} from {nodes[i]}. Reopen a road.")
    tour_len = lambda order: float(sum(dist[a, b] for a, b in zip([0] + order, order + [0]))); as_listed = list(range(1, n + 1))
    greedy, left, cur = [], set(as_listed), 0
    while left:
        cur = min(left, key=lambda j: dist[cur, j]); greedy.append(cur); left.remove(cur)
    best, improved = greedy[:], True
    while improved:                                        # 2-opt improvement
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if tour_len(cand) < tour_len(best) - 1e-9: best, improved = cand, True
    full_path, legs = [shop], []
    for a, b in zip([0] + best, best + [0]): full_path += paths[(a, b)][1:]; legs.append({"from": nodes[a], "to": nodes[b], "km": round(float(dist[a, b]))})
    base, total = tour_len(as_listed), tour_len(best)
    return {"shop": shop, "order": [nodes[i] for i in best], "path": full_path, "legs": legs,
            "as_listed_km": round(base), "nearest_km": round(tour_len(greedy)), "total_km": round(total),
            "saved_km": round(base - total), "saving_pct": (base - total) / base * 100 if base else 0.0, "hours": total / 60}

def grid_astar(blocked: set, start: tuple, goal: tuple, size: int):
    """A* between two boxes of the drawing grid (moves: up, down, left, right)."""; h = lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    heap, came, g = [(h(start), 0, start)], {start: None}, {start: 0}
    while heap:
        _, cost, cur = heapq.heappop(heap)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur); cur = came[cur]
            return path[::-1]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (cur[0] + dx, cur[1] + dy)
            if 0 <= nxt[0] < size and 0 <= nxt[1] < size and nxt not in blocked and cost + 1 < g.get(nxt, math.inf):
                g[nxt], came[nxt] = cost + 1, cur; heapq.heappush(heap, (cost + 1 + h(nxt), cost + 1, nxt))
    return None

def box_layout(route: dict, size: int = 16, seed: int = 42) -> dict:
    """Place the shop and cities on a box grid (roughly where they really are) and draw paths."""; names = [route["shop"], *route["order"]]
    lat0 = math.cos(math.radians(np.mean([CITY_COORDS[c][0] for c in names]))); pts = np.array([[CITY_COORDS[c][1] * lat0, CITY_COORDS[c][0]] for c in names])
    span = max(float(np.ptp(pts, axis=0).max()), 0.1); target = (pts - (pts.min(0) + pts.max(0)) / 2) / span * (size - 5) + (size - 1) / 2; cells = []
    for want in target:                      # nearest box that is not crowded by another stop
        free = [(x, y) for x in range(1, size - 1) for y in range(1, size - 1) if all(abs(x - a) + abs(y - b) >= 3 for a, b in cells)]
        cells.append(min(free, key=lambda c: (c[0] - want[0]) ** 2 + (c[1] - want[1]) ** 2))
    near = {(x + dx, y + dy) for x, y in cells for dx in (-1, 0, 1) for dy in (-1, 0, 1)}; rng = random.Random(seed)
    blocked = {(x, y) for x in range(size) for y in range(size) if rng.random() < 0.18} - near; legs = []
    for i, start in enumerate(cells):
        goal = cells[(i + 1) % len(cells)]; path = grid_astar(blocked, start, goal, size)
        if path is None:                     # walled in: open the map and try again
            blocked, path = set(), grid_astar(set(), start, goal, size)
        legs.append(path)
    return {"size": size, "cells": cells, "blocked": blocked, "legs": legs}

class RouteOptimizer(BaseModule):
    name = "Route Optimizer"; kind = "ai"; description = "Plans the shortest delivery trip between cities (A* + 2-opt)."; requires = ("clean_df",)

    def run(self, ctx: dict) -> ModuleResult:
        df, cfg = ctx["clean_df"], ctx.get("config", DEFAULT_CONFIG)
        if "city" not in df.columns: raise DataValidationError("No 'city' column, so delivery cities cannot be read from the file.")
        shop = cfg.get("shop_city", "Haripur")
        # units of each product a city buys in a normal month (average of the last 3 months)
        recent = df[df["month"] > df["month"].max() - pd.DateOffset(months=3)]
        monthly = recent.groupby(["city", "product"])["quantity"].sum() / recent["month"].nunique(); shipments, unknown = {}, []
        for (name, product), units in monthly.items():
            city = find_city(name)
            if city: items = shipments.setdefault(city, {}); items[product] = items.get(product, 0) + max(1, round(units))
            elif str(name).lower() != "unknown" and str(name) not in unknown: unknown.append(str(name))
        counts = {c: sum(items.values()) for c, items in shipments.items()}; counts = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
        cities = [c for c in counts if c != shop][: int(cfg.get("n_stops", 10))]; route = plan_route(shop, cities)
        ctx.update(route=route, city_units=counts, shipments=shipments, unknown_cities=unknown)
        compare = pd.DataFrame({"method": ["Biggest shipment first", "Nearest city first", "Improved route (2-opt)"],
                                "total_km": [route["as_listed_km"], route["nearest_km"], route["total_km"]]})
        return ModuleResult(self.name, summary={"cities": len(route["order"]), "total_km": route["total_km"], "saved_km": route["saved_km"]},
                            tables={"Method comparison": compare, "Route legs": pd.DataFrame(route["legs"])})

# 10. MODULE: BUSINESS ADVISOR (rule-based expert system, forward chaining)
@dataclass
class Rule:
    name: str
    priority: int                                  # 1 = High, 2 = Medium, 3 = Low
    source: str                                    # which module supplied the facts
    condition: Callable[[dict], bool]; action: Callable[[dict], str]; reason: Callable[[dict], str]; campaign: str | None = None; discount: int = 0

def _seg(f: dict, name: str, col: str) -> float:
    return f.get("segments", {}).get(name, {}).get(col, 0.0)
RULES = [
    Rule("Restock fast sellers", 1, "Sales Forecaster",
         lambda f: f.get("growth") is not None and f["growth"] > 8,
         lambda f: f"Restock ahead of demand: {', '.join(f['hot_products'])}.",
         lambda f: f"Forecast for next month is {f['growth']:+.1f}% versus the last 3-month average "
                   f"({f['next_forecast']:,.0f} PKR).", "restock"),
    Rule("Stock up rising products", 2, "Sales Forecaster",
         lambda f: f.get("growth") is not None and f["growth"] <= 8 and bool(f.get("rising")),
         lambda f: f"Keep extra stock of: {', '.join(f['rising'])}.",
         lambda f: "Their sales grew more than 10% compared with the 3 months before.", "restock"),
    Rule("Boost slow sales", 1, "Sales Forecaster",
         lambda f: f.get("growth") is not None and f["growth"] < -5,
         lambda f: f"Run a limited-time discount on slow movers: {', '.join(f['slow_products'])}.",
         lambda f: f"Forecast shows sales falling {abs(f['growth']):.1f}% next month.", "discount", 15),
    Rule("Win back at-risk customers", 1, "Customer Segmenter",
         lambda f: _seg(f, "At Risk", "customer_share_%") >= 15,
         lambda f: f"Send a win-back offer to the {int(_seg(f, 'At Risk', 'customers'))} 'At Risk' customers.",
         lambda f: f"{_seg(f, 'At Risk', 'customer_share_%'):.0f}% of customers have not bought for "
                   f"{_seg(f, 'At Risk', 'avg_recency_days'):.0f} days on average.", "winback", 15),
    Rule("Reward big spenders", 2, "Customer Segmenter",
         lambda f: _seg(f, "Big Spenders", "revenue_share_%") >= 25,
         lambda f: "Create VIP perks (free delivery, early access) for 'Big Spenders'.",
         lambda f: f"Big Spenders are {_seg(f, 'Big Spenders', 'customer_share_%'):.0f}% of customers but bring "
                   f"{_seg(f, 'Big Spenders', 'revenue_share_%'):.0f}% of revenue.", "vip", 5),
    Rule("Grow the loyal base", 2, "Customer Segmenter",
         lambda f: _seg(f, "Champions", "customer_share_%") >= 15,
         lambda f: "Start a refer-a-friend programme with points for 'Champions' customers.",
         lambda f: f"Champions customers place {_seg(f, 'Champions', 'avg_orders'):.0f} orders on average - "
                   "they are your best ambassadors.", "referral", 10),
    Rule("Fix product quality", 1, "Sentiment Analyzer",
         lambda f: bool(f.get("bad_products")),
         lambda f: f"Check supplier/quality for: {', '.join(p for p, _ in f['bad_products'])}.",
         lambda f: "; ".join(f"{p}: {pct:.0f}% negative reviews" for p, pct in f["bad_products"]) + ".",
         "quality"),
    Rule("Use happy reviews in marketing", 3, "Sentiment Analyzer",
         lambda f: f.get("positive_pct", 0) >= 65,
         lambda f: "Share your best customer reviews on WhatsApp/Facebook as social proof.",
         lambda f: f"{f['positive_pct']:.0f}% of reviews are positive.", "social"),
    Rule("Optimise deliveries", 3, "Route Optimizer",
         lambda f: f.get("route_saving", 0) >= 5,
         lambda f: f"Deliver in this order: {f['route_text']}.",
         lambda f: f"This trip is {f['route_saving']:.0f}% shorter than delivering the biggest shipment first."),
    Rule("Improve data entry", 3, "Data Cleaner",
         lambda f: f.get("dirty_ratio", 0) > 0.15,
         lambda f: "Train staff on consistent data entry (dates, prices, product names).",
         lambda f: f"{f['dirty_ratio'] * 100:.0f}% of rows needed repair or removal."),
    # META-RULE: fires only after other rules fired (forward chaining, 2nd pass)
    Rule("Urgent retention plan", 1, "Advisor (combined)",
         lambda f: {"Boost slow sales", "Win back at-risk customers"} <= f.get("fired", set()),
         lambda f: "Combine discounts and win-back messages into ONE 20%-off retention week.",
         lambda f: "Sales are falling AND many customers are drifting away - act on both together.",
         "retention", 20),
]

class BusinessAdvisor(BaseModule):
    name = "Business Advisor"; kind = "ai"; description = "Rule-based expert system that turns AI results into actions."; requires = ("clean_df",)

    @staticmethod
    def collect_facts(ctx: dict) -> dict:
        f: dict = {"fired": set()}
        if ctx.get("forecast_df") is not None:
            f["growth"] = ctx["forecast_growth"]; f["next_forecast"] = float(ctx["forecast_df"]["forecast"].iloc[0]); trends = ctx["product_trends"]
            growing = trends[trends["growth_%"].fillna(0) > 10]; f["hot_products"] = (growing if len(growing) else trends).head(3)["product"].tolist()
            f["rising"] = growing.head(3)["product"].tolist(); f["slow_products"] = trends.sort_values("recent_3m").head(3)["product"].tolist()
        if ctx.get("segment_summary") is not None: f["segments"] = ctx["segment_summary"].set_index("segment").to_dict("index")
        if ctx.get("product_sentiment") is not None:
            ps = ctx["product_sentiment"]
            f["bad_products"] = [(r["product"], r["pct_negative"]) for _, r in ps.iterrows() if r["reviews"] >= 5 and r["pct_negative"] >= 30][:3]
            rs = ctx["review_scored"]; f["positive_pct"] = float((rs["sentiment"] == "positive").mean() * 100)
        if ctx.get("route"): f["route_saving"] = ctx["route"]["saving_pct"]; r = ctx["route"]; f["route_text"] = " → ".join([r["shop"], *r["order"], r["shop"]])
        f["dirty_ratio"] = ctx.get("cleaning_report", {}).get("dirty_ratio", 0); return f

    def run(self, ctx: dict) -> ModuleResult:
        facts, advice, fired = self.collect_facts(ctx), [], set(); changed = True
        while changed:                       # keep looping until no new rule fires
            changed = False
            for rule in sorted(RULES, key=lambda r: r.priority):
                if rule.name in fired: continue
                try: ok = rule.condition(facts)
                except (KeyError, TypeError): ok = False
                if ok:
                    fired.add(rule.name); facts["fired"] = set(fired)
                    advice.append({"priority": {1: "High", 2: "Medium", 3: "Low"}[rule.priority], "rule": rule.name, "source": rule.source,
                                   "recommendation": rule.action(facts), "why": rule.reason(facts), "campaign": rule.campaign, "discount_%": rule.discount})
                    changed = True
        table = pd.DataFrame(advice)
        if not table.empty:
            order = {"High": 0, "Medium": 1, "Low": 2}; table = table.sort_values("priority", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
        ctx["advice"] = table; return ModuleResult(self.name, summary={"rules_checked": len(RULES), "rules_fired": len(fired)}, tables={"Recommendations": table})

# 11. MODULE: MARKETING TOOLS (promo text, poster, QR code)
PROMO_TEMPLATES = {"winback": ("We miss you at {shop}! Come back this week and enjoy {d}% OFF your next order. Valid till {end}.",
                "{shop} ko aap yaad aa rahe hain! Is hafte wapas aaiye aur agle order par {d}% chhoot payein. {end} tak."),
    "discount": ("Weekend sale at {shop}! Get {d}% OFF on selected items. Hurry, offer ends {end}.",
                 "{shop} par sale! Chunay huay items par {d}% chhoot. Offer {end} tak hai."),
    "retention": ("{shop} Retention Week: {d}% OFF for our valued customers. Valid till {end}.",
                  "{shop} Retention Week: qadardaan customers ke liye {d}% chhoot. {end} tak."),
    "vip": ("VIP offer for you at {shop}: {d}% OFF plus FREE home delivery until {end}.",
            "{shop} ki taraf se VIP offer: {d}% chhoot aur free home delivery {end} tak."),
    "referral": ("Refer a friend to {shop} and you both get {d}% OFF! Offer valid till {end}.",
                 "Dost ko {shop} ka batayein, dono ko {d}% chhoot milegi! Offer {end} tak."),
    "restock": ("Fresh stock just arrived at {shop}! Order now before it runs out.", "{shop} par naya stock aa gaya hai! Khatam hone se pehle order karein."),
    "social": ("Our customers love {shop}! Read their reviews and see why.", "Hamare customers {shop} ko pasand karte hain! Reviews parhein."), "quality": ("", ""),
}
CARD_COLORS = {"winback": "#1565C0", "discount": "#C62828", "retention": "#6A1B9A", "vip": "#EF6C00",
                 "referral": "#2E7D32", "restock": "#00695C", "social": "#AD1457"}

def qr_matrix(text: str):
    """Return a QR code as a boolean matrix, or None if 'qrcode' is not installed."""
    try: import qrcode; qr = qrcode.QRCode(border=1); qr.add_data(text); qr.make(fit=True); return np.array(qr.get_matrix(), dtype=bool)
    except ImportError: return None

class MarketingTools(BaseModule):
    name = "Marketing Tools"; kind = "support"; description = "Turns advisor recommendations into promo texts, posters and QR codes."; requires = ("advice",)

    def run(self, ctx: dict) -> ModuleResult:
        cfg = ctx.get("config", DEFAULT_CONFIG); end = (date.today() + timedelta(days=7)).strftime("%d %b %Y"); rows = []
        for _, a in ctx["advice"].iterrows() if not ctx["advice"].empty else []:
            tmpl = PROMO_TEMPLATES.get(a["campaign"])
            if not tmpl or not tmpl[0]: continue
            fill = dict(shop=cfg["shop_name"], d=a["discount_%"], end=end)
            rows.append({"campaign": a["campaign"], "discount_%": a["discount_%"], "english": tmpl[0].format(**fill), "roman_urdu": tmpl[1].format(**fill)})
        promos = pd.DataFrame(rows); ctx["promos"] = promos
        return ModuleResult(self.name, summary={"campaigns_created": len(promos), "qr_available": qr_matrix("test") is not None}, tables={"Promo texts": promos})

    @staticmethod
    def build_card(promo: dict, shop: str, link: str = ""):
        """A clean offer card. A QR code is added only when a link is given."""; color = CARD_COLORS.get(promo["campaign"], "#37474F"); d = int(promo["discount_%"])
        fig = plt.figure(figsize=(8, 4.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 16), ylim=(0, 9)); ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 16, 9, color="white")); ax.add_patch(plt.Rectangle((0, 0), 5.6, 9, color=color))
        for x, y, r in ((0.3, 8.6, 1.8), (5.2, 0.6, 1.4)): ax.add_patch(plt.Circle((x, y), r, color="white", alpha=0.10))
        ax.text(2.8, 5.3, f"{d}%" if d else "NEW", ha="center", va="center", color="white", fontsize=54 if d else 40, weight="bold")
        ax.text(2.8, 3.6, "OFF" if d else "FOR YOU", ha="center", color="white", fontsize=22, weight="bold")
        ax.text(6.3, 7.8, shop, color=color, fontsize=19, weight="bold", va="center"); ax.plot([6.3, 8.3], [7.15, 7.15], color=color, lw=3)
        ax.text(6.3, 6.7, "\n".join(_wrap(promo["english"], 40)), va="top", color="#212121", fontsize=12.5, linespacing=1.5)
        ax.text(6.3, 4.2, "\n".join(_wrap(promo["roman_urdu"], 46)), va="top", color="#616161", fontsize=11, style="italic", linespacing=1.5)
        if d:
            code = f"{promo['campaign'].upper()}{d}"; ax.add_patch(plt.Rectangle((6.3, 0.8), 5.2, 1.3, fill=False, ec=color, lw=1.8, ls="--"))
            ax.text(8.9, 1.45, f"CODE: {code}", ha="center", va="center", color=color, fontsize=13, weight="bold")
        qr = qr_matrix(link) if link else None
        if qr is not None: qa = fig.add_axes([0.77, 0.06, 0.18, 0.28]); qa.imshow(~qr, cmap="gray", interpolation="nearest"); qa.axis("off")
        return fig

def _wrap(text: str, width: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for w in words:
        if len(line) + len(w) + 1 > width and line: lines.append(line); line = w
        else: line = f"{line} {w}".strip()
    return lines + ([line] if line else [])

# 12. DASHBOARD (Matplotlib charts)
BLUE, ORANGE, GREEN, RED, TEAL, GREY = "#3B76B0", "#E08E3C", "#479C6C", "#CF5F58", "#35959C", "#CBD5E1"
SEGMENT_COLORS = {"Champions": GREEN, "Big Spenders": TEAL, "At Risk": RED, "Occasional": ORANGE}

def _money(v, _=None) -> str:
    return f"{v / 1e6:.1f}M" if abs(v) >= 1e6 else f"{v / 1e3:.0f}K" if abs(v) >= 1e3 else f"{v:.0f}"

def _chart(size=(8, 4), title: str = ""):
    fig, ax = plt.subplots(figsize=size); _style(ax, title); return fig, ax

def _style(ax, title: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#0F172A", pad=12); ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY); ax.tick_params(colors="#475569", labelsize=9); ax.set_axisbelow(True); ax.grid(alpha=0.25)

class Dashboard:

    @staticmethod
    def complaints(words):
        fig, ax = _chart((8, 3.2), "Most common words in negative reviews"); bars = ax.barh(words["word"][::-1], words["mentions"][::-1], color=RED)
        ax.bar_label(bars, padding=3, fontsize=9); ax.margins(x=0.12); fig.tight_layout(); return fig

    @staticmethod
    def sales_forecast(monthly, forecast):
        fig, ax = _chart((10, 4), "Monthly sales and what is expected next (PKR)"); ax.fill_between(monthly.index, monthly.values, color=BLUE, alpha=0.08)
        ax.plot(monthly.index, monthly.values, marker="o", color=BLUE, lw=2, label="Actual sales"); x = [monthly.index[-1], *forecast["month"]]
        ax.plot(x, [monthly.iloc[-1], *forecast["forecast"]], marker="o", color=ORANGE, lw=2, ls="--", label="Expected sales")
        ax.fill_between(forecast["month"], forecast["lower"], forecast["upper"], color=ORANGE, alpha=0.18, label="Likely range")
        ax.yaxis.set_major_formatter(_money); ax.set_ylim(bottom=0); ax.legend(frameon=False, loc="upper left"); fig.autofmt_xdate(); fig.tight_layout(); return fig

    @staticmethod
    def forecast_accuracy(holdout):
        fig, ax = _chart((6, 3.8), "Past months: real vs predicted"); x = np.arange(len(holdout))
        ax.bar(x - 0.2, holdout["actual"], 0.4, label="Real sales", color=BLUE); ax.bar(x + 0.2, holdout["predicted"], 0.4, label="Predicted", color=ORANGE)
        ax.set_xticks(x, [m.strftime("%b %y") for m in holdout["month"]]); ax.yaxis.set_major_formatter(_money)
        ax.set_ylim(0, float(holdout[["actual", "predicted"]].to_numpy().max()) * 1.25); ax.legend(frameon=False, ncol=2, loc="upper left"); fig.tight_layout()
        return fig

    @staticmethod
    def product_sales(trends):
        t = trends.head(10).iloc[::-1]; fig, ax = _chart((6, 3.8), "Product sales: now vs before"); y = np.arange(len(t))
        ax.barh(y + 0.2, t["recent_3m"], 0.4, color=BLUE, label="Last 3 months"); ax.barh(y - 0.2, t["prior_3m"], 0.4, color=GREY, label="3 months before")
        ax.set_yticks(y, t["product"]); ax.xaxis.set_major_formatter(_money); ax.legend(frameon=False); fig.tight_layout(); return fig

    @staticmethod
    def segment_map(rfm):
        fig, ax = _chart((6, 3.4), "K-means customer groups (each dot is one customer)")
        for seg, grp in rfm.groupby("segment"):
            ax.scatter(grp["recency"], grp["monetary"], label=seg, s=22, alpha=0.85, color=SEGMENT_COLORS.get(seg, GREY), edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Days since last purchase", fontsize=9); ax.set_ylabel("Money spent (PKR)", fontsize=9); ax.yaxis.set_major_formatter(_money)
        ax.legend(frameon=False, fontsize=8); fig.tight_layout(); return fig

    @staticmethod
    def segment_compare(summary):
        fig, axes = plt.subplots(1, 2, figsize=(9, 2.8)); colors = [SEGMENT_COLORS.get(s, GREY) for s in summary["segment"]]
        for ax, col, title, fmt in ((axes[0], "avg_spend", "Average money spent (PKR)", _money), (axes[1], "avg_recency_days", "Days since last purchase", None)):
            _style(ax, title); bars = ax.bar(summary["segment"], summary[col], color=colors, width=0.6)
            ax.bar_label(bars, labels=[_money(v) if fmt else f"{v:.0f}" for v in summary[col]], fontsize=9); ax.set_yticks([]); ax.spines["left"].set_visible(False)
            ax.margins(y=0.15); ax.tick_params(axis="x", labelsize=8)
        fig.tight_layout(w_pad=3); return fig

    @staticmethod
    def donut(labels, values, title, center, colors):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.pie(values, labels=labels, colors=colors, startangle=90, autopct="%1.0f%%", pctdistance=0.79,
               wedgeprops={"width": 0.42, "edgecolor": "white"}, textprops={"fontsize": 9})
        ax.text(0, 0, center, ha="center", va="center", fontsize=12, weight="bold", color="#0F172A")
        ax.set_title(title, fontsize=12, weight="bold", color="#0F172A"); fig.tight_layout(); return fig

    @staticmethod
    def group_choice(elbow):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        for ax, col, title, color in ((axes[0], "inertia", "Spread inside groups (lower is tighter)", BLUE),
                                      (axes[1], "silhouette", "Group separation (higher is better)", GREEN)):
            _style(ax, title); ax.plot(elbow["k"], elbow[col], marker="o", color=color, lw=2); ax.set_xlabel("Number of groups"); ax.set_xticks(elbow["k"])
        fig.tight_layout(); return fig

    @staticmethod
    def sentiment_bars(prod):
        p = prod.sort_values("pct_negative"); fig, ax = _chart((9, 4.4), "Customer opinion for each product (%)")
        ax.barh(p["product"], 100 - p["pct_negative"], color=GREEN, label="Positive")
        ax.barh(p["product"], p["pct_negative"], left=100 - p["pct_negative"], color=RED, label="Negative"); ax.set_xlim(0, 100); ax.grid(False)
        ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.07)); fig.tight_layout(); return fig

    @staticmethod
    def route_map(route):
        """Box map: grey boxes are blocked, orange circles are delivery cities."""; layout = box_layout(route); size, cells = layout["size"], layout["cells"]
        fig, ax = plt.subplots(figsize=(6, 6))
        for x, y in layout["blocked"]: ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color="#546E7A"))
        for path in layout["legs"]: ax.plot(*zip(*path), color=BLUE, lw=2.5, alpha=0.85, zorder=2)
        for i, (name, (x, y)) in enumerate(zip([route["shop"], *route["order"]], cells)):
            ax.scatter(x, y, s=330, marker="s" if i == 0 else "o", color=GREEN if i == 0 else ORANGE, zorder=3)
            ax.text(x, y, "S" if i == 0 else str(i), ha="center", va="center", color="white", weight="bold", fontsize=10, zorder=4)
            ax.text(x, y - 0.85, name, ha="center", va="center", fontsize=8.5, weight="bold", zorder=5,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": GREY})
        ax.set(xlim=(-0.5, size - 0.5), ylim=(-0.5, size - 0.5), aspect="equal"); ax.set_xticks(np.arange(-0.5, size), labels=[])
        ax.set_yticks(np.arange(-0.5, size), labels=[]); ax.tick_params(length=0); ax.grid(alpha=0.25)
        ax.set_title("Shipping route  (S = shop, grey = blocked)", loc="left", fontsize=11, weight="bold"); fig.tight_layout(); return fig

    @staticmethod
    def city_units(counts):
        items = sorted(counts.items(), key=lambda kv: kv[1]); fig, ax = _chart((6, 3.2), "Units to ship to each city (one month)")
        bars = ax.barh([k for k, _ in items], [v for _, v in items], color=TEAL); ax.bar_label(bars, padding=3, fontsize=8); ax.margins(x=0.12); fig.tight_layout()
        return fig

    @staticmethod
    def route_methods(route):
        fig, ax = _chart((8, 2.6), "Total trip distance by planning method (km)"); names = ["Improved route", "Nearest city first", "Biggest shipment first"]
        values = [route["total_km"], route["nearest_km"], route["as_listed_km"]]; bars = ax.barh(names, values, color=[GREEN, BLUE, GREY])
        ax.bar_label(bars, padding=3, fontsize=9); ax.margins(x=0.12); fig.tight_layout(); return fig

    @staticmethod
    def cleaning(report):
        keys = ["duplicates_removed", "rows_dropped_missing_key", "quantity_repaired", "price_repaired", "outliers_capped", "text_variants_merged"]
        fig, ax = _chart((6.5, 3.6), "Problems found and fixed"); bars = ax.barh([LABELS[k] for k in keys], [report[k] for k in keys], color=TEAL)
        ax.bar_label(bars, padding=3, fontsize=9); ax.margins(x=0.12); fig.tight_layout(); return fig

# 13. PIPELINE (runs every module in order; supports adding new plugins)
class NexabizPipeline:

    def __init__(self, modules: list[BaseModule] | None = None):
        self.modules = modules or [DataCleaner(), SalesForecaster(), CustomerSegmenter(),
                                   SentimentAnalyzer(), RouteOptimizer(), BusinessAdvisor(), MarketingTools()]

    def register(self, module: BaseModule, before: str | None = None) -> None:
        """Plug a new module in (polymorphism: any BaseModule subclass works)."""
        if before: idx = next((i for i, m in enumerate(self.modules) if m.name == before), len(self.modules)); self.modules.insert(idx, module)
        else: self.modules.append(module)

    def run(self, raw_df: pd.DataFrame, config: dict | None = None) -> dict:
        ctx: dict = {"raw_df": raw_df, "config": {**DEFAULT_CONFIG, **(config or {})}}
        for module in self.modules:
            if module.name != "Data Cleaner" and ctx.get("clean_df") is None:
                ctx.setdefault("results", {})[module.name] = ModuleResult(module.name, ok=False, error="Skipped because data cleaning failed."); continue
            module.safe_run(ctx)
        return ctx

# 14. EXPORT AND DISPLAY NAMES (plain words instead of code names)
LABELS = {"invoice_id": "Invoice No", "date": "Date", "customer_id": "Customer", "city": "City",
    "product": "Product", "category": "Category", "quantity": "Quantity", "unit_price": "Price (PKR)", "review": "Review", "total": "Total (PKR)", "month": "Month",
    "rows_in": "Rows received", "text_variants_merged": "Spelling variants merged",
    "invalid_dates": "Unreadable dates", "rows_dropped_missing_key": "Incomplete rows removed",
    "duplicates_removed": "Duplicate rows removed", "quantity_repaired": "Quantities repaired",
    "price_repaired": "Prices repaired", "outliers_capped": "Unusual values corrected",
    "rows_out": "Clean rows produced", "dirty_ratio": "Share of rows with problems",
    "forecast": "Expected sales (PKR)", "lower": "Lowest likely (PKR)", "upper": "Highest likely (PKR)",
    "actual": "Real sales (PKR)", "predicted": "Predicted (PKR)", "method": "Method", "average_error": "Average error (PKR)", "accuracy": "Accuracy (%)",
    "recent_3m": "Last 3 months (PKR)", "prior_3m": "3 months before (PKR)", "growth_%": "Change (%)",
    "status": "Status", "segment": "Customer group", "customers": "Customers", "avg_recency_days": "Days since last purchase", "avg_orders": "Average orders",
    "avg_spend": "Average spend (PKR)", "revenue": "Total sales (PKR)", "customer_share_%": "Share of customers (%)",
    "revenue_share_%": "Share of sales (%)", "recency": "Days since last purchase", "frequency": "Orders",
    "monetary": "Total spent (PKR)", "sentiment": "Opinion", "confidence": "Sureness",
    "word": "Word", "mentions": "Times mentioned", "reviews": "Reviews", "pct_negative": "Negative (%)", "priority": "Priority",
    "recommendation": "What to do", "why": "Why", "rule": "Rule", "source": "Based on",
    "campaign": "Offer type", "discount_%": "Discount (%)", "english": "English message", "roman_urdu": "Roman Urdu message",}

def pretty(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of a table with readable dates and column names."""; out = df.copy()
    for col in out.columns:
        if col == "month": out[col] = out[col].dt.strftime("%b %Y")
        elif pd.api.types.is_datetime64_any_dtype(out[col]): out[col] = out[col].dt.strftime("%d %b %Y")
    key = lambda c: re.sub(r"\W+", "_", str(c).strip().lower())
    return out.rename(columns=lambda c: LABELS.get(key(c), str(c).replace("_", " ").strip().capitalize()))

def export_report(ctx: dict, folder: str) -> list[str]:
    """Save cleaned data, forecasts, groups, advice, offers, an offer card and a summary."""; os.makedirs(folder, exist_ok=True)
    sheets = [("Clean sales", "clean_df"), ("Forecast", "forecast_df"), ("Customers", "rfm"),
              ("Customer groups", "segment_summary"), ("Product opinion", "product_sentiment"),
              ("Complaint words", "complaint_words"), ("Advice", "advice"), ("Offers", "promos")]
    tables, out = {}, []
    for title, key in sheets:
        df = ctx.get(key)
        if isinstance(df, pd.DataFrame) and not df.empty:
            tables[title] = pretty(df.drop(columns=["cluster", "month"] if key == "clean_df" else ["cluster"], errors="ignore"))
    for title, df in tables.items(): path = os.path.join(folder, title.lower().replace(" ", "_") + ".csv"); df.to_csv(path, index=False); out.append(path)
    summary = {name: {"ok": r.ok, "summary": r.summary, "error": r.error} for name, r in ctx.get("results", {}).items()}
    path = os.path.join(folder, "summary.json")
    with open(path, "w", encoding="utf-8") as fh: json.dump(summary, fh, indent=2, default=str)
    out.append(path)
    try:  # one Excel workbook with several sheets (needs openpyxl)
        xl = os.path.join(folder, "nexabiz_report.xlsx")
        with pd.ExcelWriter(xl) as writer:
            for title, df in tables.items(): df.to_excel(writer, sheet_name=title, index=False)
        out.append(xl)
    except ImportError: pass
    promos = ctx.get("promos")
    if isinstance(promos, pd.DataFrame) and not promos.empty:
        fig = MarketingTools.build_card(promos.iloc[0].to_dict(), ctx["config"]["shop_name"]); path = os.path.join(folder, "offer_card.png")
        fig.savefig(path, dpi=160); plt.close(fig); out.append(path)
    return out

def report_files(ctx: dict) -> dict:
    """Every exported file as {name: bytes}."""
    with tempfile.TemporaryDirectory() as tmp:
        files = {}
        for path in export_report(ctx, tmp):
            with open(path, "rb") as fh: files[os.path.basename(path)] = fh.read()
        return files

def zip_report(ctx: dict) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        files = export_report(ctx, tmp); buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files: zf.write(f, os.path.basename(f))
        return buf.getvalue()

# 15. STREAMLIT WEB INTERFACE
CSS = """<style>
.hero{background:linear-gradient(120deg,#1E3A8A,#2563EB 60%,#0EA5E9);border-radius:18px;padding:22px 28px;
display:flex;align-items:center;gap:20px;margin-bottom:14px}
.hero h1{color:#fff;margin:0;padding:0;font-size:34px}.hero p{color:#DBEAFE;margin:4px 0 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:6px 0 18px}
.card{background:#fff;border:1px solid #E2E8F0;border-radius:14px;padding:14px 16px;
box-shadow:0 2px 8px rgba(15,23,42,.06)}
.card .t{color:#64748B;font-size:13px}.card .v{color:#0F172A;font-size:24px;font-weight:700;margin-top:2px}
.card .s{font-size:13px;color:#475569;margin-top:2px}
.pill{display:inline-block;border-radius:20px;padding:2px 10px;font-size:12px;font-weight:600;margin-top:8px}
.good{background:#DCFCE7;color:#166534}.warn{background:#FEF3C7;color:#92400E}.bad{background:#FEE2E2;color:#991B1B}
.tbl{max-height:420px;overflow:auto;border:1px solid #E2E8F0;border-radius:12px;background:#fff;margin-bottom:16px}
.tbl table{width:100%;border-collapse:collapse;margin:0;font-size:13px}
.tbl th{position:sticky;top:0;background:#1E3A8A;color:#fff;text-align:left;padding:8px 10px;border:0}
.tbl td{padding:7px 10px;border:0;border-bottom:1px solid #EEF2F7;color:#0F172A;vertical-align:top;
white-space:normal;overflow-wrap:break-word}
.tbl td.short{white-space:nowrap}
.tbl tr:nth-child(even) td{background:#F8FAFC}
.trip{margin-bottom:8px}
.step{display:flex;gap:12px;align-items:center;background:#fff;border:1px solid #E2E8F0;border-radius:12px;
padding:8px 12px;margin-bottom:6px;color:#0F172A}
.dot{width:30px;height:30px;border-radius:50%;color:#fff;font-weight:700;display:flex;align-items:center;
justify-content:center;flex:none}
.info{flex:1;font-size:14px}.info div{color:#64748B;font-size:12px}
.when{font-size:12px;font-weight:600;color:#3B76B0;white-space:nowrap}
.advice{background:#fff;border:1px solid #E2E8F0;border-left:6px solid #2563EB;border-radius:12px;
padding:12px 16px;margin-bottom:10px;color:#0F172A}
.advice .w{color:#475569;font-size:14px;margin-top:4px}.advice .f{color:#94A3B8;font-size:12px;margin-top:4px}
</style>"""
# simple line icons (24 x 24), drawn for this project
ICONS = {"clean": '<path d="M4 6h16M7 12h10M10 18h4"/>', "forecast": '<path d="M3 20h18M4 15l5-5 4 3 7-8M15 5h5v5"/>',
    "people": '<circle cx="9" cy="8" r="3"/><path d="M3 20c0-4 3-6 6-6s6 2 6 6"/><path d="M16 6a3 3 0 010 6M18 15c2 1 3 2 3 5"/>',
    "review": '<path d="M4 5h16v11H10l-5 4v-4H4z"/><path d="M8 9h8M8 12h5"/>',
    "route": '<circle cx="6" cy="18" r="2"/><circle cx="18" cy="6" r="2"/><path d="M8 18h6a3 3 0 000-6h-4a3 3 0 010-6h6"/>',
    "advice": '<path d="M9 18h6M10 21h4M12 3a6 6 0 00-3 11v2h6v-2a6 6 0 00-3-11z"/>', "offer": '<path d="M3 12V3h9l9 9-9 9z"/><circle cx="8" cy="8" r="1.5"/>',
    "shop": '<path d="M4 10v10h16V10M3 10l2-6h14l2 6zM9 20v-6h6v6"/>',}
MODULE_ICONS = {"Data Cleaner": ("clean", TEAL), "Sales Forecaster": ("forecast", BLUE),
                "Customer Segmenter": ("people", GREEN), "Sentiment Analyzer": ("review", ORANGE),
                "Route Optimizer": ("route", "#0EA5E9"), "Business Advisor": ("advice", "#D97706"), "Marketing Tools": ("offer", RED)}

def icon(name: str, color: str, size: int = 38) -> str:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')
    data = base64.b64encode(svg.encode()).decode(); return f'<img alt="" width="{size}" height="{size}" src="data:image/svg+xml;base64,{data}">'

def _esc(value) -> str:
    if isinstance(value, float):
        if math.isnan(value): return "—"
        value = f"{value:,.0f}" if value.is_integer() or abs(value) >= 1000 else f"{value:,.1f}"
    elif isinstance(value, (int, np.integer)): value = f"{value:,}"
    elif value is None or value is pd.NA: return "—"
    return html.escape(str(value)).replace("$", "&#36;")

def table_html(df: pd.DataFrame, limit: int = 300) -> str:
    """A table that fits the page: long text wraps, only long lists scroll."""; t = pretty(df.head(limit)); head = "".join(f"<th>{_esc(c)}</th>" for c in t.columns)
    cell = lambda v: (f'<td class="short">{v}</td>' if len(v) <= 14 else f"<td>{v}</td>")
    body = "".join("<tr>" + "".join(cell(_esc(v)) for v in row) + "</tr>" for row in t.astype(object).itertuples(index=False, name=None))
    return f'<div class="tbl"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def trip_schedule(route: dict, speed: float = 60.0, stop_min: int = 30) -> list[dict]:
    """Arrival time at every stop: drive 8 AM to 8 PM, continue the next day if needed."""; clock, day, rows = 8 * 60.0, 1, []
    for number, leg in enumerate(route["legs"], start=1):
        drive = leg["km"] / speed * 60; clock += drive
        while clock > 20 * 60:               # night halt, the rest is driven next morning
            clock -= 12 * 60; day += 1
        hour, minute = divmod(int(round(clock)), 60); back = number == len(route["legs"])
        rows.append({"number": "S" if back else number, "city": leg["to"], "km": leg["km"], "drive": drive,
                     "day": day, "time": f"{(hour - 1) % 12 + 1}:{minute:02d} {'AM' if hour < 12 else 'PM'}", "back": back})
        clock += stop_min
    return rows

def schedule_html(route: dict, shipments: dict) -> str:

    def row(dot, colour, title, detail, when):
        return (f'<div class="step"><div class="dot" style="background:{colour}">{dot}</div>'
                f'<div class="info"><b>{title}</b><div>{detail}</div></div><div class="when">{when}</div></div>')
    out = row("S", GREEN, f'Start: {_esc(route["shop"])}', "Leave the shop", "Day 1 · 8:00 AM")
    for r in trip_schedule(route):
        hours, minutes = divmod(int(round(r["drive"])), 60); detail = f'{r["km"]} km · {f"{hours} h " if hours else ""}{minutes} min drive'
        items = shipments.get(r["city"], {})
        if not r["back"] and items:
            top = sorted(items.items(), key=lambda kv: -kv[1])[:3]; others = sum(items.values()) - sum(v for _, v in top)
            detail += "<br>Ship: " + ", ".join(f"{_esc(k)} × {v}" for k, v in top)
            if others: detail += f" + {others} other units"
        title = f'Back to shop: {_esc(r["city"])}' if r["back"] else _esc(r["city"])
        out += row(r["number"], GREEN if r["back"] else ORANGE, title, detail, f'Day {r["day"]} · {r["time"]}')
    return f'<div class="trip">{out}</div>'

def cards_html(cards) -> str:
    """cards = list of (title, value, extra_html)"""
    return '<div class="grid">' + "".join(f'<div class="card"><div class="t">{_esc(t)}</div><div class="v">{_esc(v)}</div>{s}</div>'
        for t, v, s in cards) + "</div>"

def card_file_name(row: dict, shop: str) -> str:
    """A different file for each offer, so old QR codes keep their own card."""
    import hashlib
    key = f"{shop}|{row['english']}|{row['roman_urdu']}|{row['discount_%']}"
    return f"offer_{hashlib.md5(key.encode()).hexdigest()[:10]}.png"

def local_address(port: int) -> str:
    """This computer's address on the Wi-Fi network (a phone cannot use 'localhost')."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
        except OSError:
            ip = "127.0.0.1"
    return f"http://{ip}:{port}"

def run_streamlit() -> None:
    import streamlit as st; st.set_page_config(page_title="Nexabiz AI", page_icon="🛍️", layout="wide")

    def put(markup):
        st.markdown(markup, unsafe_allow_html=True)

    def table(df, limit=300):
        put(table_html(df, limit))
        if len(df) > limit: st.caption(f"Showing the first {limit:,} of {len(df):,} rows.")

    def show(fig, wide=False):
        """Charts that would fill the page are centred in a narrower column."""
        if wide: st.columns([1, 4, 1])[1].pyplot(fig)
        else: st.pyplot(fig)
        plt.close(fig)
    put(CSS)
    put(f'<div class="hero">{icon("shop", "#FFFFFF", 64)}<div><h1>Nexabiz AI</h1>'
        '<p>Smart assistant for small shops: clean data, forecast sales, know customers, read reviews, ' 'plan deliveries and create offers.</p></div></div>')
    with st.sidebar:
        st.header("1. Data"); source = st.radio("Choose data", ["Built-in sample shop", "Upload my own file"]); upload, n_cust = None, 160
        if source == "Upload my own file":
            upload = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"])
            st.caption("The file needs: Date, Customer ID, Product, Quantity, Unit Price. " "Optional: City, Category, Review.")
        else: n_cust = st.slider("Number of customers", 60, 400, 160, 20)
        st.header("2. Settings"); shop = st.text_input("Shop name", DEFAULT_CONFIG["shop_name"]); cities = sorted(CITY_COORDS)
        shop_city = st.selectbox("Shop city", cities, index=cities.index(DEFAULT_CONFIG["shop_city"])); k = st.slider("Number of customer groups", 2, 6, 4)
        horizon = st.slider("Months to forecast", 1, 6, 3); run = st.button("Analyse my shop", type="primary")
    if run:
        try:
            if source == "Upload my own file":
                if upload is None: raise DataLoadError("Please upload a file first.")
                raw = load_table(upload, upload.name)
            else: raw = SampleDataGenerator(DEFAULT_CONFIG["seed"]).generate(n_cust)
            cfg = {"k": k, "horizon": horizon, "shop_name": shop, "shop_city": shop_city}
            with st.spinner("Analysing..."): st.session_state["ctx"] = NexabizPipeline().run(raw, cfg)
        except NexabizError as exc: st.session_state.pop("ctx", None); st.error(str(exc))
    ctx = st.session_state.get("ctx")
    if ctx is None: st.info("Choose data in the sidebar and press **Analyse my shop**."); return
    res = ctx["results"]

    def failed(name):
        r = res.get(name)
        if r is not None and not r.ok: st.warning(f"{name}: {r.error}"); return True
        return False
    tabs = st.tabs(["Overview", "Data Cleaning", "Sales Forecast", "Customers", "Reviews", "Delivery", "Advice", "Offers", "Download"])
    with tabs[0]:
        df = ctx.get("clean_df")
        if df is not None:
            kpi = [("Sales records", f"{len(df):,}", ""), ("Customers", f"{df['customer_id'].nunique():,}", ""),
                   ("Total sales (PKR)", f"{df['total'].sum():,.0f}", "")]
            if ctx.get("forecast_df") is not None:
                g = ctx["forecast_growth"]
                kpi.append(("Expected next month (PKR)", f"{ctx['forecast_df']['forecast'].iloc[0]:,.0f}",
                            f'<span class="pill {"good" if g >= 0 else "bad"}">{g:+.1f}% vs recent months</span>'))
            put(cards_html(kpi))
        st.subheader("System check"); boxes = ""
        for name, r in res.items():
            pic, color = MODULE_ICONS.get(name, ("shop", BLUE))
            pill = ('<span class="pill good">Completed</span>' if r.ok else '<span class="pill warn">Needs attention</span>')
            boxes += f'<div class="card">{icon(pic, color)}<div class="s"><b>{_esc(name)}</b></div>{pill}</div>'
        put(f'<div class="grid">{boxes}</div>')
        for r in res.values():
            if not r.ok: st.warning(f"{r.module}: {r.error}")
        adv = ctx.get("advice")
        if adv is not None and not adv.empty: st.subheader("Top recommendations"); table(adv[["priority", "recommendation", "why"]].head(4))
    with tabs[1]:
        if not failed("Data Cleaner"):
            rep = ctx["cleaning_report"]
            put(cards_html([("Rows received", f"{rep['rows_in']:,}", ""), ("Clean rows", f"{rep['rows_out']:,}", ""),
                            ("Duplicates removed", rep["duplicates_removed"], ""), ("Rows with problems", f"{rep['dirty_ratio'] * 100:.1f}%", "")]))
            left, right = st.columns([3, 2])
            with left: show(Dashboard.cleaning(rep))
            with right:
                report = res["Data Cleaner"].tables["Cleaning report"].copy()
                report["value"] = [f"{v * 100:.1f}%" if c == "dirty_ratio" else f"{int(v):,}" for c, v in zip(report["check"], report["value"])]
                report["check"] = report["check"].map(LABELS); table(report)
            st.subheader("Before cleaning (as received)"); table(ctx["raw_df"], 50); st.subheader("After cleaning (oldest first, then invoice number)")
            table(ctx["clean_df"].drop(columns="month"), 100)
            st.caption("A missing invoice number means that row was removed, for example because " "its date could not be read.")
    with tabs[2]:
        if not failed("Sales Forecaster"):
            s = res["Sales Forecaster"].summary
            put(cards_html([("Next month (PKR)", f"{s['next_month_forecast']:,}", ""), ("Change vs recent months", f"{s['change']:+.1f}%", ""),
                            ("Accuracy on past months", f"{s['accuracy']:.1f}%", ""), ("Method chosen", s["best_method"], "")]))
            show(Dashboard.sales_forecast(ctx["monthly"], ctx["forecast_df"]), wide=True)
            st.info("How it works: the system hides a past month, predicts it, and compares with the real "
                    "sales. It repeats this for recent months and uses the method with the smallest error.")
            left, right = st.columns(2)
            with left: show(Dashboard.forecast_accuracy(ctx["holdout"])); table(ctx["method_scores"])
            with right: show(Dashboard.product_sales(ctx["product_trends"]))
            st.subheader("Expected sales"); table(ctx["forecast_df"].round({"forecast": 0, "lower": 0, "upper": 0}))
            st.subheader("Which products are rising or falling?"); trends = ctx["product_trends"].copy()
            trends["status"] = ["New" if pd.isna(g) else "Rising" if g > 10 else "Falling" if g < -10 else "Steady" for g in trends["growth_%"]]; table(trends)
    with tabs[3]:
        if not failed("Customer Segmenter"):
            summary = ctx["segment_summary"]
            meaning = {"Champions": "Buy again and again", "Big Spenders": "Spend a lot of money",
                       "At Risk": "Have not come for a long time", "Occasional": "Buy once in a while"}
            put(cards_html([(r["segment"], f"{int(r['customers'])} customers", f'<div class="s">{meaning.get(r["segment"], "Buy once in a while")}</div>')
                            for _, r in summary.iterrows()]))
            colors = [SEGMENT_COLORS.get(s, GREY) for s in summary["segment"]]; _, left, right, _ = st.columns([1, 3, 3, 1])
            with left:
                show(Dashboard.donut(summary["segment"], summary["customers"], "Share of customers", f"{int(summary['customers'].sum())}\ncustomers", colors))
            with right: show(Dashboard.donut(summary["segment"], summary["revenue"], "Share of sales", _money(summary["revenue"].sum()) + "\nPKR", colors))
            show(Dashboard.segment_map(ctx["rfm"]), wide=True); show(Dashboard.segment_compare(summary), wide=True); st.subheader("Group details")
            table(summary.drop(columns="revenue"))
            with st.expander("How good is this grouping?"): show(Dashboard.group_choice(ctx["elbow"]))
            st.subheader("Customer list"); table(ctx["rfm"].drop(columns="cluster").sort_values("monetary", ascending=False), 100)
    with tabs[4]:
        failed("Sentiment Analyzer")
        if ctx.get("product_sentiment") is not None:
            s = res["Sentiment Analyzer"].summary
            put(cards_html([("Reviews read", f"{s['reviews_scored']:,}", ""), ("Positive reviews", f"{s['overall_positive_%']:.0f}%", ""),
                            ("Negative reviews", f"{100 - s['overall_positive_%']:.0f}%", "")]))
            show(Dashboard.sentiment_bars(ctx["product_sentiment"]), wide=True); table(ctx["product_sentiment"])
            if not ctx["complaint_words"].empty: st.subheader("What customers complain about"); show(Dashboard.complaints(ctx["complaint_words"]), wide=True)
        if ctx.get("sentiment_model") is not None:
            st.subheader("Try your own review"); text = st.text_input("English or Roman Urdu", "bohat acha and great quality"); model = ctx["sentiment_model"]
            proba = model.predict_proba(text); label = max(proba, key=proba.get)
            if not model.knows(text) or proba[label] < 0.65: put(cards_html([("Opinion", "Not sure", '<span class="pill warn">No clear opinion words</span>')]))
            else:
                put(cards_html([("Opinion", label.capitalize(), f'<span class="pill {"good" if label == "positive" else "bad"}">'
                                 f'{proba[label] * 100:.0f}% sure</span>')]))
            st.caption("The model learns from shop review phrases and everyday opinion words. " "Sarcasm or unusual wording can still confuse it.")
    with tabs[5]:
        failed("Route Optimizer"); st.subheader("Plan product shipping"); found = ctx.get("city_units", {}); start = ctx["config"]["shop_city"]
        chosen = st.multiselect("Ship to (add or remove any city)", sorted(CITY_COORDS), default=[c for c in found if c != start][:5])
        if ctx.get("unknown_cities"): st.warning("Not on the map: " + ", ".join(ctx["unknown_cities"]))
        closed = st.multiselect("Closed roads (obstacles the route must go around)", [(a, b) for a, b, _ in ROADS], format_func=lambda r: f"{r[0]} to {r[1]}")
        try:
            route = plan_route(start, chosen, closed)
            put(cards_html([("Trip distance", f"{route['total_km']:,} km", '<div class="s">there and back</div>'),
                            ("Driving time", f"{route['hours']:.1f} hours", '<div class="s">at 60 km/h</div>'),
                            ("Distance saved", f"{route['saved_km']:,} km", '<div class="s">by planning</div>'),
                            ("Cities", len(route["order"]), f'<div class="s">starting from {_esc(start)}</div>')]))
            plan, picture = st.columns([2, 3])
            with plan: st.markdown("**Trip plan**"); put(schedule_html(route, ctx.get("shipments", {})))
            with picture:
                show(Dashboard.route_map(route))
                if found: show(Dashboard.city_units(found))
            show(Dashboard.route_methods(route), wide=True)
            st.caption("The box map is a simplified picture; distances come from main roads and are approximate. Times assume 60 km/h, 30 minutes at each stop "
                       "and driving between 8 AM and 8 PM.")
        except NexabizError as exc: st.info(str(exc))
    with tabs[6]:
        adv = ctx.get("advice")
        if adv is None or adv.empty: st.info("No advice for this data.")
        else:
            colors = {"High": RED, "Medium": ORANGE, "Low": GREEN}
            for _, a in adv.iterrows():
                c = colors[a["priority"]]
                put(f'<div class="advice" style="border-left-color:{c}"><b>{_esc(a["recommendation"])}</b>' f'<div class="w">Why: {_esc(a["why"])}</div>'
                    f'<div class="f">{a["priority"]} priority · based on {_esc(a["source"])}</div></div>')
    with tabs[7]:
        promos = ctx.get("promos")
        if promos is None or promos.empty: st.info("No offers to create yet.")
        else:
            names = {"winback": "Come back offer", "discount": "Sale offer", "retention": "Retention week",
                     "vip": "VIP customer offer", "referral": "Bring a friend offer", "restock": "New stock notice", "social": "Happy customers post"}
            pick = st.selectbox("Choose an offer", list(dict.fromkeys(promos["campaign"])), format_func=names.get)
            row = promos[promos["campaign"] == pick].iloc[0].to_dict()
            link, name = "", card_file_name(row, ctx["config"]["shop_name"])
            if st.checkbox("Add a QR code (scan to open this card)", value=True):
                base = st.text_input("App address", local_address(st.get_option("server.port")))
                link = f"{base.rstrip('/')}/app/static/{name}"
                if not st.get_option("server.enableStaticServing"):
                    st.warning("Close the app completely and start it again.")
            fig = MarketingTools.build_card(row, ctx["config"]["shop_name"], link)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=160)
            plt.close(fig)
            if link:
                folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, name), "wb") as fh:
                    fh.write(buf.getvalue())
                st.caption(f"QR code opens: {link}")
            left, right = st.columns([3, 2]); left.image(buf.getvalue())
            with right:
                st.markdown("**Message to send**"); put(f'<div class="advice">{_esc(row["english"])}<div class="w">{_esc(row["roman_urdu"])}</div></div>')
                st.link_button("Share on WhatsApp", "https://wa.me/?text=" + quote(f"{row['english']}\n\n{row['roman_urdu']}"))
                st.download_button("Download card (PNG)", buf.getvalue(), f"offer_{pick}.png", "image/png")
    with tabs[8]:
        st.write("Get all results: Excel workbook, CSV files, summary and offer card."); files = report_files(ctx)
        if "nexabiz_report.xlsx" in files: st.download_button("Download Excel report", files["nexabiz_report.xlsx"], "nexabiz_report.xlsx")
        st.download_button("Download summary (JSON)", files["summary.json"], "summary.json", "application/json")
        st.download_button("Download full report (ZIP)", zip_report(ctx), "nexabiz_report.zip", "application/zip")

# 16. COMMAND-LINE DEMO AND SELF-TESTS
def run_demo(out_dir: str | None = None) -> dict:
    print("Nexabiz AI - demo run\n" + "=" * 60); ctx = NexabizPipeline().run(SampleDataGenerator(42).generate())
    for name, r in ctx["results"].items(): print(f"\n[{'OK' if r.ok else 'ISSUE'}] {name}"); print("   ", r.summary if r.ok else r.error)
    print("\nRECOMMENDATIONS\n" + "-" * 60)
    for _, a in ctx.get("advice", pd.DataFrame()).iterrows(): print(f"[{a['priority']}] {a['recommendation']}\n      why: {a['why']}")
    if out_dir: files = export_report(ctx, out_dir); print(f"\nSaved {len(files)} files to: {out_dir}")
    return ctx

def run_selftest() -> None:
    """Small automatic checks - good to show in the lab viva."""; rng = np.random.default_rng(0)

    # 1. linear regression recovers a known line
    X = np.arange(30, dtype=float).reshape(-1, 1); y = 3 * X.ravel() + 5 + rng.normal(0, 0.1, 30); lr = LinearRegressionScratch().fit(X, y)
    assert abs(lr.predict([[40]])[0] - 125) < 1.0, "linear regression failed"

    # 2. k-means separates two obvious blobs
    A = np.vstack([rng.normal(0, 0.3, (40, 2)), rng.normal(6, 0.3, (40, 2))]); km = KMeansScratch(2).fit(A)
    assert len(set(km.labels[:40])) == 1 and len(set(km.labels[40:])) == 1 and km.labels[0] != km.labels[-1]

    # 3. naive bayes understands obvious reviews (including negation + Roman Urdu)
    nb = train_review_model(*build_corpus()); assert nb.predict("great quality very fast delivery") == "positive"
    assert nb.predict("worst experience bohat bura") == "negative"; assert nb.predict("not fresh") == "negative"
    for text in ("I hate it", "I don't like it", "not very good", "acha nahi hai", "product is useless"): assert nb.predict(text) == "negative", text
    for text in ("I love it", "nice product", "not bad at all", "mujhe pasand hai"): assert nb.predict(text) == "positive", text
    assert not nb.knows("table chair window")

    # 4. A* gives the same shortest distances as plain Dijkstra, and finds a known road path
    graph = road_graph()
    for start in graph:
        best, heap = {start: 0.0}, [(0.0, start)]
        while heap:
            d, u = heapq.heappop(heap)
            for v, km in graph[u].items():
                if d + km < best.get(v, math.inf): best[v] = d + km; heapq.heappush(heap, (d + km, v))
        for goal in graph: assert abs(astar(graph, start, goal)[1] - best[goal]) < 1e-6, "A* failed"
    assert astar(graph, "Haripur", "Abbottabad") == (["Haripur", "Abbottabad"], 40); wall = {(1, y) for y in range(4)}
    assert len(grid_astar(wall, (0, 0), (2, 0), 5)) == 11, "box-map A* failed"

    # 5. cleaner survives messy data and raises a friendly error on bad data
    ctx = NexabizPipeline().run(SampleDataGenerator(1).generate(80)); assert ctx["results"]["Data Cleaner"].ok and ctx["clean_df"]["quantity"].min() > 0
    bad = NexabizPipeline().run(pd.DataFrame({"foo": [1, 2], "bar": [3, 4]}))
    assert not bad["results"]["Data Cleaner"].ok and "Missing required" in bad["results"]["Data Cleaner"].error

    # 6. no missing or duplicate values, repeatable K-means, 2-opt never makes a route longer
    clean = ctx["clean_df"]; assert not clean[DataCleaner.REQUIRED].isna().any().any() and not clean.duplicated().any()
    assert (KMeansScratch(2, seed=1).fit(A).labels == KMeansScratch(2, seed=1).fit(A).labels).all()
    for cities in (["Lahore", "Peshawar", "Mardan", "Jhelum"], ["Swat", "Abbottabad", "Islamabad", "Attock"]):
        route = plan_route("Haripur", cities); assert route["total_km"] <= route["nearest_km"], "2-opt made the route longer"
    assert plan_route("Haripur", ["Abbottabad"], [("Haripur", "Abbottabad")])["total_km"] > 80; print("All self-tests passed."); compare_with_sklearn()

def compare_with_sklearn() -> None:
    """Our from-scratch models against scikit-learn on the same data."""
    try:
        from sklearn.cluster import KMeans; from sklearn.feature_extraction.text import CountVectorizer; from sklearn.linear_model import LinearRegression
        from sklearn.naive_bayes import MultinomialNB
    except ImportError: print("Install scikit-learn to see the comparison."); return
    rng = np.random.default_rng(1); X = rng.uniform(0, 24, (40, 3)); y = X @ np.array([5.0, -2.0, 3.0]) + 50 + rng.normal(0, 4, 40)
    ours = LinearRegressionScratch().fit(X, y).predict(X); theirs = LinearRegression().fit(X, y).predict(X)
    pts = np.vstack([rng.normal(c, 0.8, (40, 2)) for c in (0, 5, 10)]); k_ours = KMeansScratch(3).fit(pts).inertia
    k_theirs = KMeans(3, n_init=8, random_state=42).fit(pts).inertia_; texts, labels = build_corpus(); extra, extra_labels = word_examples()
    train, train_labels = texts[:480] + extra, labels[:480] + extra_labels; nb = NaiveBayesScratch().fit(train, train_labels)
    words = CountVectorizer(analyzer=tokenize); sk = MultinomialNB().fit(words.fit_transform(train), train_labels)
    mine = np.array([nb.predict(t) for t in texts[480:]]); other = sk.predict(words.transform(texts[480:])); truth = np.array(labels[480:])
    print("Comparison with scikit-learn (ours / scikit-learn)")
    print(f"  Linear regression, average error : {np.abs(y - ours).mean():.3f} / {np.abs(y - theirs).mean():.3f}")
    print(f"  K-means, inertia                 : {k_ours:.2f} / {k_theirs:.2f}")
    print(f"  Naive Bayes, test accuracy       : {(mine == truth).mean():.1%} / {(other == truth).mean():.1%}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Nexabiz AI"); parser.add_argument("--demo", action="store_true", help="run the full pipeline in the terminal")
    parser.add_argument("--out", default=None, help="folder to export demo results to")
    parser.add_argument("--selftest", action="store_true", help="run built-in correctness checks"); args, _ = parser.parse_known_args()
    if args.selftest: run_selftest()
    elif args.demo: run_demo(args.out)
    else:
        try: from streamlit.runtime.scriptrunner import get_script_run_ctx; inside = get_script_run_ctx() is not None
        except Exception: inside = False
        if inside: run_streamlit()
        else: print("Start the web app with:  streamlit run nexabiz_ai.py\n" "Or try:  python nexabiz_ai.py --demo   |   python nexabiz_ai.py --selftest")
if __name__ == "__main__": main()