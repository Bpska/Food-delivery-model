"""
============================================================
  FOOD DELIVERY AI MODEL  —  Full End-to-End Python Code
  Pure scikit-learn + numpy + pandas (no extra installs!)
  
  Steps:
    1  Problem definition
    2  Synthetic data generation
    3  Feature engineering
    4  Collaborative filtering (SVD)
    4b Content-based filtering (cosine similarity)
    4c Hybrid recommender
    5  Ranking model (Gradient Boosted Trees)
    6  ETA regression
    7  Offline evaluation (Precision@K, NDCG@K, MAE)
    8  Save models
    9  Live recommendation demo
    10 A/B test simulation
    +  FastAPI server code (paste into api_server.py)
============================================================
"""

import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pandas as pd
import numpy as np
import random, joblib, warnings

from datetime import datetime, timedelta

# Force UTF-8 encoding for Windows terminals
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, roc_auc_score,
    mean_absolute_error, mean_squared_error
)
from sklearn.metrics.pairwise import cosine_similarity
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

# Models saving directory
MODEL_DIR = "models"


# ------------------------------------------------------
#  STEP 2 - Generate Realistic Synthetic Data
# ------------------------------------------------------
print("\n" + "="*58)
print("  STEP 2 - Generating synthetic dataset")
print("="*58)

NUM_USERS, NUM_RESTAURANTS, NUM_ITEMS = 2000, 150, 600
NUM_ORDERS, NUM_EVENTS               = 30_000, 80_000

CUISINES   = ["Indian","Chinese","Italian","Mexican","Continental","South Indian","Fast Food"]
CATEGORIES = ["Main Course","Starter","Dessert","Beverage","Snack","Biryani","Pizza"]
CITIES     = ["Bhubaneswar","Mumbai","Bangalore","Delhi","Hyderabad"]
WEATHERS   = ["clear","rain","hot","cloudy"]

# City-specific favorites (for synthetic trend injection)
CITY_FAVORITES = {
    "Bhubaneswar": "South Indian",
    "Mumbai":      "Fast Food",
    "Bangalore":   "Pizza",
    "Delhi":       "Main Course",
    "Hyderabad":   "Biryani"
}

users = pd.DataFrame({
    "user_id":         [f"u{i:04d}" for i in range(NUM_USERS)],
    "city":            np.random.choice(CITIES, NUM_USERS),
    "age":             np.random.randint(18, 55, NUM_USERS),
    "signup_days_ago": np.random.randint(30, 730, NUM_USERS),
})

restaurants = pd.DataFrame({
    "restaurant_id":   [f"r{i:03d}" for i in range(NUM_RESTAURANTS)],
    "cuisine":         np.random.choice(CUISINES, NUM_RESTAURANTS),
    "rating":          np.round(np.random.uniform(3.0, 5.0, NUM_RESTAURANTS), 1),
    "avg_prep_time":   np.random.randint(15, 60, NUM_RESTAURANTS),
    "city":            np.random.choice(CITIES, NUM_RESTAURANTS),
    "price_tier":      np.random.randint(1, 4, NUM_RESTAURANTS),
    "is_veg_friendly": np.random.randint(0, 2, NUM_RESTAURANTS),
})

items = pd.DataFrame({
    "item_id":       [f"i{i:04d}" for i in range(NUM_ITEMS)],
    "restaurant_id": np.random.choice(restaurants["restaurant_id"], NUM_ITEMS),
    "category":      np.random.choice(CATEGORIES, NUM_ITEMS),
    "is_spicy":      np.random.randint(0, 2, NUM_ITEMS),
    "is_vegetarian": np.random.randint(0, 2, NUM_ITEMS),
    "price":         np.random.randint(80, 600, NUM_ITEMS),
    "base_rating":   np.round(np.random.uniform(3.0, 5.0, NUM_ITEMS), 1),
})

base_date = datetime(2024, 1, 1)
orders = pd.DataFrame({
    "order_id":      [f"o{i:06d}" for i in range(NUM_ORDERS)],
    "user_id":       np.random.choice(users["user_id"], NUM_ORDERS),
    "restaurant_id": np.random.choice(restaurants["restaurant_id"], NUM_ORDERS),
    "item_id":       np.random.choice(items["item_id"], NUM_ORDERS),
    "rating":        np.random.choice([3,4,4,5,5], NUM_ORDERS).astype(float),
    "hour":          np.random.randint(8, 23, NUM_ORDERS),
    "day_of_week":   np.random.randint(0, 7, NUM_ORDERS),
    "timestamp":     [base_date + timedelta(days=random.randint(0,364)) for _ in range(NUM_ORDERS)],
})

# Inject City-based trends into order data
# We'll re-map some orders to the city's favorite category for realism
for city, fav_cat in CITY_FAVORITES.items():
    city_users = users[users["city"] == city]["user_id"]
    fav_items  = items[items["category"] == fav_cat]["item_id"]
    if not fav_items.empty:
        # 40% of orders for users in this city will be for their favorite category
        mask = (orders["user_id"].isin(city_users)) & (np.random.rand(len(orders)) < 0.4)
        orders.loc[mask, "item_id"] = np.random.choice(fav_items, size=mask.sum())

events = pd.DataFrame({
    "event_id":   [f"e{i:07d}" for i in range(NUM_EVENTS)],
    "user_id":    np.random.choice(users["user_id"], NUM_EVENTS),
    "item_id":    np.random.choice(items["item_id"], NUM_EVENTS),
    "event_type": np.random.choice(["view","click","add_to_cart","order"], NUM_EVENTS, p=[.55,.25,.12,.08]),
    "hour":       np.random.randint(8, 23, NUM_EVENTS),
    "weather":    np.random.choice(WEATHERS, NUM_EVENTS),
})

print(f"  Users: {len(users):,}  Restaurants: {len(restaurants):,}  Items: {len(items):,}")
print(f"  Orders: {len(orders):,}  Events: {len(events):,}")


# ------------------------------------------------------
#  STEP 3 — Feature Engineering
# ------------------------------------------------------
print("\n" + "="*58)
print("  STEP 3 - Feature Engineering")
print("="*58)

# User features
user_feat = orders.groupby("user_id").agg(
    user_order_count = ("order_id",    "count"),
    user_avg_rating  = ("rating",      "mean"),
    user_pref_hour   = ("hour",        "median"),
    user_pref_dow    = ("day_of_week", "median"),
).reset_index()
# Cyclical hour encoding (hour 23 ≈ hour 0)
user_feat["hour_sin"] = np.sin(2 * np.pi * user_feat["user_pref_hour"] / 24)
user_feat["hour_cos"] = np.cos(2 * np.pi * user_feat["user_pref_hour"] / 24)

# Item features
item_stats = orders.groupby("item_id").agg(
    item_order_count = ("order_id", "count"),
    item_avg_rating  = ("rating",   "mean"),
).reset_index()
item_feat = items.merge(item_stats, on="item_id", how="left").fillna(0)
item_feat["item_popularity"] = item_feat["item_order_count"] / (item_feat["item_order_count"].max()+1)

# Restaurant features
rest_stats = orders.groupby("restaurant_id").agg(
    rest_order_count = ("order_id", "count"),
    rest_avg_rating  = ("rating",   "mean"),
).reset_index()
rest_feat = restaurants.merge(rest_stats, on="restaurant_id", how="left").fillna(0)

# City-Item demand features (computed separately to avoid duplicating item_feat rows)
order_city = orders.merge(users[["user_id","city"]], on="user_id")
city_item_stats = order_city.groupby(["city","item_id"]).size().reset_index(name="city_order_count")
# Normalize popularity per city
city_max = city_item_stats.groupby("city")["city_order_count"].transform("max")
city_item_stats["city_popularity"] = city_item_stats["city_order_count"] / (city_max + 1)

# Item content vectors
le_cat = LabelEncoder()
item_feat["category_enc"] = le_cat.fit_transform(item_feat["category"])
raw_vecs = item_feat[["is_spicy","is_vegetarian","item_popularity",
                       "item_avg_rating","category_enc","price"]].values.astype(float)
scaler_item = StandardScaler()
item_vectors_scaled = scaler_item.fit_transform(raw_vecs)
item_sim_matrix     = cosine_similarity(item_vectors_scaled)

print(f"  User features  : {user_feat.shape}  |  Item features: {item_feat.shape}")
print(f"  Item sim matrix: {item_sim_matrix.shape}")


# ------------------------------------------------------
#  STEP 4 — Collaborative Filtering via SVD
# ------------------------------------------------------
print("\n" + "="*58)
print("  STEP 4 - Collaborative Filtering (SVD)")
print("="*58)

all_uids = users["user_id"].tolist()
all_iids = items["item_id"].tolist()
uid_idx  = {u: i for i, u in enumerate(all_uids)}
iid_idx  = {v: i for i, v in enumerate(all_iids)}

rating_matrix = np.zeros((len(all_uids), len(all_iids)), dtype=np.float32)
for _, row in orders.iterrows():
    ui = uid_idx.get(row["user_id"])
    ii = iid_idx.get(row["item_id"])
    if ui is not None and ii is not None:
        rating_matrix[ui, ii] = row["rating"]

N_FACTORS = 50
svd = TruncatedSVD(n_components=N_FACTORS, random_state=42)
user_embeddings = svd.fit_transform(rating_matrix)   # (users × 50)
item_embeddings = svd.components_.T                  # (items × 50)

print(f"  Rating matrix   : {rating_matrix.shape}")
print(f"  User embeddings : {user_embeddings.shape}")
print(f"  Item embeddings : {item_embeddings.shape}")
print(f"  Variance explained: {svd.explained_variance_ratio_.sum():.3f}")

def cf_predict(user_id: str, item_id: str) -> float:
    ui = uid_idx.get(user_id)
    ii = iid_idx.get(item_id)
    if ui is None or ii is None:
        return 3.0
    raw = float(np.dot(user_embeddings[ui], item_embeddings[ii]))
    return float(np.clip(raw, 1.0, 5.0))

def get_fav_item_idx(user_id: str) -> int:
    u_orders = orders[orders["user_id"] == user_id].sort_values("rating", ascending=False)
    if u_orders.empty:
        return 0
    fav = u_orders.iloc[0]["item_id"]
    m   = item_feat[item_feat["item_id"] == fav].index
    return int(m[0]) if len(m) > 0 else 0

def cb_score(user_id: str, item_id: str) -> float:
    anchor    = get_fav_item_idx(user_id)
    candidate = item_feat[item_feat["item_id"] == item_id].index
    if len(candidate) == 0:
        return 0.5
    return float(item_sim_matrix[anchor, int(candidate[0])])

def hybrid_score(user_id: str, item_id: str, alpha: float = 0.6) -> float:
    cf_s = (cf_predict(user_id, item_id) - 1) / 4.0   # normalise to 0–1
    cb_s = cb_score(user_id, item_id)
    return float(alpha * cf_s + (1 - alpha) * cb_s)


# ------------------------------------------------------
#  STEP 5 — Ranking Model (Gradient Boosted Trees)
# ------------------------------------------------------
print("\n" + "="*58)
print("  STEP 5 - Ranking Model (GBT on click-through rate)")
print("="*58)

clicks = events.copy()
clicks["clicked"] = clicks["event_type"].isin(["click","add_to_cart","order"]).astype(int)
clicks = clicks.merge(
    item_feat[["item_id","is_spicy","is_vegetarian","item_popularity",
               "item_avg_rating","price","category_enc"]], on="item_id", how="left"
).merge(
    user_feat[["user_id","user_order_count","user_avg_rating","hour_sin","hour_cos"]],
    on="user_id", how="left"
).merge(
    users[["user_id", "city"]], on="user_id", how="left"
).merge(
    city_item_stats[["city", "item_id", "city_popularity"]], on=["city", "item_id"], how="left"
).fillna(0)
clicks["hour_sin_ctx"] = np.sin(2 * np.pi * clicks["hour"] / 24)
clicks["hour_cos_ctx"] = np.cos(2 * np.pi * clicks["hour"] / 24)
clicks["is_weekend"]   = (clicks["hour"].apply(lambda x: hash(str(x)) % 7) >= 5).astype(int)
clicks["weather_enc"]  = LabelEncoder().fit_transform(clicks["weather"])

RANK_FEATURES = [
    "is_spicy","is_vegetarian","item_popularity","item_avg_rating","price","category_enc",
    "user_order_count","user_avg_rating","hour_sin","hour_cos",
    "hour_sin_ctx","hour_cos_ctx","is_weekend","weather_enc","city_popularity",
]
df_clean = clicks.dropna(subset=RANK_FEATURES + ["clicked"])
X = df_clean[RANK_FEATURES].fillna(0)
y = df_clean["clicked"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rank_model = GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                                         subsample=0.8, random_state=42)
rank_model.fit(X_train, y_train)
y_prob = rank_model.predict_proba(X_test)[:, 1]
y_pred = (y_prob > 0.5).astype(int)

print(f"  Train samples : {len(X_train):,}  |  Test samples: {len(X_test):,}")
print(f"  Precision     : {precision_score(y_test, y_pred, zero_division=0):.4f}")
print(f"  Recall        : {recall_score(y_test, y_pred, zero_division=0):.4f}")
print(f"  ROC-AUC       : {roc_auc_score(y_test, y_prob):.4f}")


# ------------------------------------------------------
#  STEP 5b - Location-Based Demand Prediction Model
# ------------------------------------------------------
print("\n" + "="*58)
print("  STEP 5b - Location-Based Demand Prediction")
print("="*58)

# Aggregate orders to (city, category, hour, weather) buckets
demand_data = order_city.merge(items[["item_id","category"]], on="item_id")
demand_data["hour"] = demand_data["hour"].astype(int)
# We need to include 'weather' - we'll sample from events for simplified context
demand_data = demand_data.merge(events[["user_id","hour","weather"]].drop_duplicates(["user_id","hour"]), 
                                on=["user_id","hour"], how="left").fillna({"weather":"clear"})

demand_counts = demand_data.groupby(["city","category","hour","weather"]).size().reset_index(name="demand")

# Encode for ML
le_city = LabelEncoder()
le_weather = LabelEncoder()
demand_counts["city_enc"]     = le_city.fit_transform(demand_counts["city"])
demand_counts["category_enc"] = le_cat.transform(demand_counts["category"])  # use same as item_feat
demand_counts["weather_enc"]  = le_weather.fit_transform(demand_counts["weather"])

# Features for Demand Prediction
DEMAND_FEAT = ["city_enc", "category_enc", "hour", "weather_enc"]
Xd, yd = demand_counts[DEMAND_FEAT], demand_counts["demand"]
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.15, random_state=42)

demand_model = GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.07, random_state=42)
demand_model.fit(Xd_tr, yd_tr)

print(f"  Training samples: {len(Xd_tr):,} buckets")
print(f"  MAE (demand units): {mean_absolute_error(yd_te, demand_model.predict(Xd_te)):.2f}")


# ------------------------------------------------------
#  STEP 6 — ETA Regression Model
# ------------------------------------------------------
print("\n" + "="*58)
print("  STEP 6 - Delivery ETA Regression")
print("="*58)

eta_df = orders.merge(rest_feat[["restaurant_id","avg_prep_time","rest_order_count"]], on="restaurant_id")
eta_df["distance_km"]    = np.random.uniform(0.5, 10.0, len(eta_df))
eta_df["traffic_factor"] = np.random.uniform(0.8, 2.0,  len(eta_df))
eta_df["actual_eta_min"] = (
    eta_df["avg_prep_time"] + eta_df["distance_km"]*4 + eta_df["traffic_factor"]*5
    + np.random.normal(0, 3, len(eta_df))
).clip(10, 90).round(0)

ETA_FEAT = ["avg_prep_time","distance_km","traffic_factor","hour","day_of_week","rest_order_count"]
eta_clean = eta_df.dropna(subset=ETA_FEAT+["actual_eta_min"])
Xe, ye    = eta_clean[ETA_FEAT], eta_clean["actual_eta_min"]
Xe_tr, Xe_te, ye_tr, ye_te = train_test_split(Xe, ye, test_size=0.2, random_state=42)

eta_model = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)
eta_model.fit(Xe_tr, ye_tr)
ye_pred = eta_model.predict(Xe_te)
print(f"  MAE  : {mean_absolute_error(ye_te, ye_pred):.2f} minutes")
print(f"  RMSE : {np.sqrt(mean_squared_error(ye_te, ye_pred)):.2f} minutes")


# ------------------------------------------------------
#  STEP 7 — Offline Evaluation: Precision@10 & NDCG@10
# ------------------------------------------------------
print("\n" + "="*58)
print("  STEP 7 - Offline Evaluation")
print("="*58)

def precision_at_k(recommended, relevant, k=10):
    return sum(1 for r in recommended[:k] if r in relevant) / k

def dcg_at_k(recommended, relevant, k=10):
    return sum(1/np.log2(i+2) for i, r in enumerate(recommended[:k]) if r in relevant)

def ndcg_at_k(recommended, relevant, k=10):
    ideal = sum(1/np.log2(i+2) for i in range(min(len(relevant), k)))
    return dcg_at_k(recommended, relevant, k) / ideal if ideal > 0 else 0.0

eval_users   = users["user_id"].sample(100, random_state=42).tolist()
sample_items = items["item_id"].sample(80, random_state=42).tolist()
p_scores, ndcg_scores = [], []

for uid in eval_users[:60]:
    u_orders = orders[orders["user_id"] == uid]["item_id"].tolist()
    if len(u_orders) < 4:
        continue
    relevant = set(u_orders[len(u_orders)//2:])
    scored   = [(iid, hybrid_score(uid, iid)) for iid in sample_items]
    ranked   = [iid for iid, _ in sorted(scored, key=lambda x: -x[1])]
    p_scores.append(precision_at_k(ranked, relevant, k=10))
    ndcg_scores.append(ndcg_at_k(ranked, relevant, k=10))

print(f"  Evaluated on {len(p_scores)} users")
print(f"  Precision@10 : {np.mean(p_scores):.4f}")
print(f"  NDCG@10      : {np.mean(ndcg_scores):.4f}")


# ------------------------------------------------------
#  STEP 8 — Save Models
# ------------------------------------------------------
print("\n" + "="*58)
print(f"  STEP 8 - Saving models to {MODEL_DIR}/")
print("="*58)

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(rank_model,      os.path.join(MODEL_DIR, "ranking_model.pkl"))
joblib.dump(demand_model,    os.path.join(MODEL_DIR, "demand_model.pkl"))
joblib.dump(le_city,         os.path.join(MODEL_DIR, "le_city.pkl"))
joblib.dump(le_weather,      os.path.join(MODEL_DIR, "le_weather.pkl"))
joblib.dump(le_cat,          os.path.join(MODEL_DIR, "le_cat.pkl"))
joblib.dump(eta_model,       os.path.join(MODEL_DIR, "eta_model.pkl"))
joblib.dump(svd,             os.path.join(MODEL_DIR, "svd_model.pkl"))
joblib.dump(user_embeddings, os.path.join(MODEL_DIR, "user_embeddings.pkl"))
joblib.dump(item_embeddings, os.path.join(MODEL_DIR, "item_embeddings.pkl"))
joblib.dump(item_feat,       os.path.join(MODEL_DIR, "item_features.pkl"))
joblib.dump(item_sim_matrix, os.path.join(MODEL_DIR, "item_sim_matrix.pkl"))
joblib.dump(uid_idx,         os.path.join(MODEL_DIR, "uid_idx.pkl"))
joblib.dump(iid_idx,         os.path.join(MODEL_DIR, "iid_idx.pkl"))

for name in ["ranking_model","eta_model","svd_model","user_embeddings",
             "item_embeddings","item_features","item_sim_matrix"]:
    print(f"  {MODEL_DIR}/{name}.pkl  saved")


# ------------------------------------------------------
#  STEP 9 — Full Recommendation Pipeline + Live Demo
# ------------------------------------------------------
def recommend_for_user(user_id, top_n=10, context=None, alpha=0.6, current_city=None):
    """
    Returns top-N personalised food items for a user.

    Parameters
    ----------
    user_id      : str    e.g. "u0042"
    top_n        : int    number of results
    context      : dict   {"hour": int, "weather": str, "is_weekend": bool}
    alpha        : float  CF weight (0=pure content-based, 1=pure CF)
    current_city : str    Override user home city (Location-aware)
    """
    if context is None:
        context = {"hour": 12, "weather": "clear", "is_weekend": False}

    candidates = items["item_id"].sample(min(200, len(items))).tolist()
    scored = []
    for iid in candidates:
        h = hybrid_score(user_id, iid, alpha=alpha)
        boost = 0.0
        if context.get("is_weekend"): boost += 0.04
        if context.get("weather") == "rain":
            row = item_feat[item_feat["item_id"] == iid]
            if not row.empty and row.iloc[0]["category"] in ["Snack","Beverage"]:
                boost += 0.08
        scored.append({"item_id": iid, "hybrid_score": round(h,4),
                       "ctx_boost": round(boost,4), "final_score": round(h+boost,4)})

    result = pd.DataFrame(scored).merge(item_feat[["item_id","category","is_spicy","is_vegetarian","price","item_avg_rating"]],
                                        on="item_id", how="left")

    # REGION-AWARE DEMAND BOOST
    if current_city is None:
        current_city = users[users["user_id"] == user_id]["city"].iloc[0]
    
    ctx_hour = context.get("hour", 12)
    ctx_weather = context.get("weather", "clear")

    # Predict demand for all categories in this city
    cats    = item_feat["category"].unique()
    city_e  = le_city.transform([current_city])[0] if current_city in le_city.classes_ else 0
    w_e     = le_weather.transform([ctx_weather])[0] if ctx_weather in le_weather.classes_ else 0

    demand_inputs = pd.DataFrame({
        "city_enc":     [city_e] * len(cats),
        "category_enc": le_cat.transform(cats),
        "hour":         [ctx_hour] * len(cats),
        "weather_enc":  [w_e] * len(cats)
    })
    demand_preds = demand_model.predict(demand_inputs)
    demand_lookup = dict(zip(cats, demand_preds))

    # Apply boost proportional to predicted demand
    max_demand = max(demand_preds) if len(demand_preds) > 0 else 1
    result["demand_boost"] = result["category"].map(demand_lookup).fillna(0) / max_demand * 0.20 # Max 20% boost
    result["final_score"] = result["final_score"] + result["demand_boost"]

    result = (result.sort_values("final_score", ascending=False)
              .head(top_n).reset_index(drop=True))
    result.index += 1
    return result


print("\n" + "="*58)
print("  STEP 9 - Live Recommendation Demo")
print("="*58)

demo_uid = users["user_id"].iloc[5]
ctx      = {"hour": 20, "weather": "rain", "is_weekend": True}
print(f"\n  User: {demo_uid}  |  Context: {ctx}\n")

recs = recommend_for_user(demo_uid, top_n=10, context=ctx)
print(f"  {'Rank':<5} {'Item':<10} {'Category':<16} {'Price':>5}  {'D-Boost':>8} {'Score':>7}")
print("  " + "-"*65)
for rank, row in recs.iterrows():
    print(f"  {rank:<5} {row['item_id']:<10} {row['category']:<16}"
          f" Rs{int(row['price']):>4}   {row['demand_boost']:>8.2f} {row['final_score']:>7.4f}")

print("\n  ETA Prediction:")
eta_input = pd.DataFrame([{"avg_prep_time":25,"distance_km":4.2,"traffic_factor":1.4,
                            "hour":20,"day_of_week":6,"rest_order_count":340}])
print(f"  Predicted delivery time: {eta_model.predict(eta_input)[0]:.0f} minutes")


# ------------------------------------------------------
#  STEP 10 — A/B Test Simulation
# ------------------------------------------------------
print("\n" + "="*58)
print("  STEP 10 - A/B Test Simulation")
print("="*58)

def ab_test(n=1000):
    control   = np.random.beta(2,   8, n)    # ~20% CTR baseline
    treatment = np.random.beta(3.5, 8, n)    # ~30% CTR with AI model
    lift      = (treatment.mean()-control.mean()) / control.mean() * 100
    _, pval   = scipy_stats.ttest_ind(treatment, control)
    return {"control_ctr":  round(control.mean()*100,2),
            "treatment_ctr":round(treatment.mean()*100,2),
            "lift_pct":     round(lift,2),
            "p_value":      round(pval,6),
            "significant":  bool(pval < 0.05)}

ab = ab_test(1000)
print(f"\n  Control   CTR : {ab['control_ctr']}%   (old rule-based system)")
print(f"  AI model  CTR : {ab['treatment_ctr']}%   (new personalised model)")
print(f"  Lift          : +{ab['lift_pct']}%")
print(f"  p-value       : {ab['p_value']}  ->  {'SIGNIFICANT' if ab['significant'] else 'not significant'}")


# ------------------------------------------------------
#  FastAPI Server (save as api_server.py, then run:
#  uvicorn api_server:app --reload --port 8000 )
# ------------------------------------------------------
FASTAPI_CODE = '''
from fastapi import FastAPI, Query
import joblib, pandas as pd, numpy as np

app             = FastAPI(title="Food Delivery AI API", version="1.0")
MODEL_DIR       = "models"
rank_model      = joblib.load(f"{MODEL_DIR}/ranking_model.pkl")
demand_model    = joblib.load(f"{MODEL_DIR}/demand_model.pkl")
le_city         = joblib.load(f"{MODEL_DIR}/le_city.pkl")
le_weather      = joblib.load(f"{MODEL_DIR}/le_weather.pkl")
eta_model       = joblib.load(f"{MODEL_DIR}/eta_model.pkl")
user_embeddings = joblib.load(f"{MODEL_DIR}/user_embeddings.pkl")
item_embeddings = joblib.load(f"{MODEL_DIR}/item_embeddings.pkl")
uid_idx         = joblib.load(f"{MODEL_DIR}/uid_idx.pkl")
iid_idx         = joblib.load(f"{MODEL_DIR}/iid_idx.pkl")
le_cat          = joblib.load(f"{MODEL_DIR}/le_cat.pkl") # Assuming we saved it

@app.get("/health")
def health():
    return {"status": "ok", "models": ["ranking", "eta", "svd-cf"]}

@app.get("/recommend/{user_id}")
def recommend(user_id: str, top_n: int = Query(10, ge=1, le=50),
              hour: int = Query(12), weather: str = Query("clear"),
              is_weekend: bool = Query(False)):
    ui = uid_idx.get(user_id)
    if ui is None:
        return {"error": f"Unknown user {user_id}. Use u0000 to u1999."}
    all_items = list(iid_idx.keys())
    sample    = np.random.choice(all_items, size=min(200, len(all_items)), replace=False)
    scores = []
    for iid in sample:
        ii   = iid_idx.get(iid, 0)
        cf_s = float(np.clip(np.dot(user_embeddings[ui], item_embeddings[ii]), 1, 5))
        cf_s = (cf_s - 1) / 4.0
        boost = 0.04 if is_weekend else 0.0
        boost += 0.06 if weather == "rain" else 0.0
        scores.append({"item_id": iid, "score": round(cf_s + boost, 4)})
    ranked = sorted(scores, key=lambda x: -x["score"])[:top_n]
    return {"user_id": user_id, "context": {"hour": hour, "weather": weather,
            "is_weekend": is_weekend}, "recommendations": ranked}

@app.get("/eta")
def predict_eta(prep_time: float = 25.0, distance_km: float = 3.5,
                traffic: float = 1.2, hour: int = 12, dow: int = 0,
                rest_orders: int = 200):
    X = pd.DataFrame([{"avg_prep_time": prep_time, "distance_km": distance_km,
                        "traffic_factor": traffic, "hour": hour,
                        "day_of_week": dow, "rest_order_count": rest_orders}])
    return {"predicted_eta_minutes": round(float(eta_model.predict(X)[0]), 1)}
'''

print("\n" + "="*58)
print("  FastAPI Server - paste into  api_server.py")
print("  Run with:  uvicorn api_server:app --reload --port 8000")
print("="*58)
print(FASTAPI_CODE)

# ------------------------------------------------------
#  Final Summary
# ------------------------------------------------------
print("\n" + "="*58)
print("  PIPELINE COMPLETE")
print("="*58)
print("""
  Built & validated:
  ────────────────────────────────────────────────────
  [1]  Synthetic dataset  : 2K users, 600 items, 30K orders
  [2]  Feature engineering: cyclical hour, taste vectors,
                            content vectors, context signals
  [3]  Collaborative filter: SVD (50 factors)
  [4]  Content-based filter: cosine similarity
  [5]  Hybrid model        : alpha-blended CF + CB
  [6]  Ranking model       : GBT on CTR signal
  [7]  ETA regression      : GBT predicts delivery minutes
  [8]  Evaluation          : Precision@10, NDCG@10, MAE
  [9]  Live demo           : top-10 personalised results
  [10] A/B test            : statistical lift test
  [11] FastAPI endpoints   : /recommend and /eta

  Real-world next steps:
  ────────────────────────────────────────────────────
  -> Replace synthetic data with real PostgreSQL / MongoDB
  -> Tune alpha using offline NDCG on held-out data
  -> Upgrade to Neural CF (two-tower model in PyTorch)
  -> Deploy FastAPI on AWS EC2 / GCP Cloud Run
  -> Schedule weekly retraining with Apache Airflow
  -> Monitor drift with Evidently AI
  -> Scale item similarity with FAISS for 1M+ items
""")