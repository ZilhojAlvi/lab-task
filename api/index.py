import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, render_template, request
import joblib, numpy as np

BASE      = os.path.dirname(os.path.dirname(__file__))
TMPL_DIR  = os.path.join(BASE, "templates")
STATIC    = os.path.join(BASE, "static")
API_DIR   = os.path.dirname(__file__)

app = Flask(__name__, template_folder=TMPL_DIR, static_folder=STATIC)

# Load model
try:
    model   = joblib.load(os.path.join(API_DIR, "model.pkl"))
    encoder = joblib.load(os.path.join(API_DIR, "encoder.pkl"))
    LOADED  = True
except:
    LOADED  = False

LOCATIONS = ["Dhaka", "Chittagong", "Sylhet", "Khulna", "Rajshahi", "Barishal"]

# ── Simple built-in AI logic (no heavy imports) ────────────────────────────

def get_zone_tier(location):
    tiers = {"Dhaka": "Premium 🔴", "Chittagong": "Premium 🔴",
             "Sylhet": "Standard 🔵", "Khulna": "Economy 🟢",
             "Rajshahi": "Economy 🟢", "Barishal": "Budget 🟡"}
    return tiers.get(location, "Standard 🔵")

def get_risk(location, price, age, budget):
    score = 0.5
    if location in ["Dhaka", "Chittagong"]: score += 0.15
    if price <= budget: score += 0.15
    if age < 5:  score += 0.15
    elif age > 15: score -= 0.15
    score = max(0, min(1, score))
    pct   = round(score * 100, 1)
    label = "Low Risk ✅" if score >= 0.6 else ("Medium Risk ⚠️" if score >= 0.35 else "High Risk ❌")
    return pct, label

def get_negotiation(price):
    if price > 15_000_000:
        return {"strategy": "Aggressive Offer 💪", "tip": "Start 20-25% below asking — strong bargaining room.", "optimal": round(price * 0.78), "savings_pct": 22}
    elif price > 8_000_000:
        return {"strategy": "Moderate Offer 🤝", "tip": "Offer 10-15% below asking — balanced approach.", "optimal": round(price * 0.88), "savings_pct": 12}
    else:
        return {"strategy": "Passive Offer 😌", "tip": "Market is competitive — offer close to asking price.", "optimal": round(price * 0.97), "savings_pct": 3}

def best_property(budget, size):
    props = [
        {"name": "Dhanmondi Flat",    "price": 9_500_000,  "size": 1200, "rooms": 3, "location": "Dhaka"},
        {"name": "Gulshan Apartment", "price": 15_000_000, "size": 1800, "rooms": 4, "location": "Dhaka"},
        {"name": "Mirpur Studio",     "price": 5_500_000,  "size": 800,  "rooms": 2, "location": "Dhaka"},
        {"name": "Banani Penthouse",  "price": 22_000_000, "size": 2500, "rooms": 6, "location": "Dhaka"},
        {"name": "Agrabad Flat",      "price": 7_500_000,  "size": 1100, "rooms": 3, "location": "Chittagong"},
        {"name": "Nasirabad House",   "price": 11_000_000, "size": 1600, "rooms": 4, "location": "Chittagong"},
        {"name": "Khulna New Town",   "price": 5_000_000,  "size": 1000, "rooms": 3, "location": "Khulna"},
        {"name": "Sylhet Upashahar",  "price": 8_000_000,  "size": 1400, "rooms": 4, "location": "Sylhet"},
        {"name": "Rajshahi Padma",    "price": 6_200_000,  "size": 1200, "rooms": 3, "location": "Rajshahi"},
    ]
    best, best_score = None, float("inf")
    for p in props:
        score = abs(p["price"] - budget) / budget + abs(p["size"] - size) / size
        if score < best_score:
            best_score, best = score, p
    return best

def filtered_props(budget, size, rooms):
    props = [
        {"name": "Dhanmondi Flat",    "price": 9_500_000,  "size": 1200, "rooms": 3, "location": "Dhaka"},
        {"name": "Mirpur Studio",     "price": 5_500_000,  "size": 800,  "rooms": 2, "location": "Dhaka"},
        {"name": "Agrabad Flat",      "price": 7_500_000,  "size": 1100, "rooms": 3, "location": "Chittagong"},
        {"name": "Nasirabad House",   "price": 11_000_000, "size": 1600, "rooms": 4, "location": "Chittagong"},
        {"name": "Khulna New Town",   "price": 5_000_000,  "size": 1000, "rooms": 3, "location": "Khulna"},
        {"name": "Sylhet Upashahar",  "price": 8_000_000,  "size": 1400, "rooms": 4, "location": "Sylhet"},
        {"name": "Rajshahi Padma",    "price": 6_200_000,  "size": 1200, "rooms": 3, "location": "Rajshahi"},
    ]
    return [p for p in props if p["price"] <= budget * 1.1 and p["size"] >= size * 0.8 and p["rooms"] >= max(1, rooms - 1)][:3]


@app.route("/")
def home():
    return render_template("index.html", locations=LOCATIONS)


@app.route("/predict", methods=["POST"])
def predict():
    if not LOADED:
        return render_template("index.html", locations=LOCATIONS,
                               error="Model not loaded. Please check deployment.")
    try:
        location = request.form["location"]
        size     = float(request.form["size"])
        rooms    = int(request.form["rooms"])
        age      = int(request.form["age"])
        floors   = int(request.form.get("floors", 2))
        budget   = float(request.form.get("budget", 10_000_000))

        try:
            loc_enc = encoder.transform([location])[0]
        except:
            loc_enc = 0

        price = model.predict(np.array([[loc_enc, size, rooms, age, floors]]))[0]

        nego       = get_negotiation(price)
        risk_pct, risk_label = get_risk(location, price, age, budget)
        zone_tier  = get_zone_tier(location)
        best_prop  = best_property(budget, size)
        f_props    = filtered_props(budget, size, rooms)

        return render_template("index.html",
            locations=LOCATIONS,
            result=True,
            location=location, size=size, rooms=rooms, age=age, floors=floors, budget=budget,
            price=round(price),
            zone_tier=zone_tier,
            risk_pct=risk_pct, risk_label=risk_label,
            nego=nego,
            best_prop=best_prop,
            f_props=f_props,
        )
    except Exception as e:
        return render_template("index.html", locations=LOCATIONS, error=str(e))
