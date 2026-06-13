"""
Model Deployment — Step-by-Step Mathematical & Conceptual Walkthrough
Latency math, throughput, REST API theory, serialization, model versioning.
All formulas shown symbolically then substituted with real numbers.
"""
import numpy as np

print("=" * 70)
print("MODULE 7: DEPLOYMENT — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: PERFORMANCE METRICS — LATENCY & THROUGHPUT
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: API PERFORMANCE MATH — LATENCY & THROUGHPUT")
print("-" * 50)
print("""
Key metrics for any deployed ML service:

  Latency (L):   Time from request received to response sent
                 L = T_preprocess + T_inference + T_postprocess

  Throughput (Q): Requests served per second
                  Q = 1 / L  (for a single-threaded server)
                  Q = W / L  (W = number of workers in parallel)

  Little's Law:   N = λ × L
                  N = avg number of requests in system
                  λ = arrival rate (requests/second)
                  L = avg latency (seconds)
""")

T_pre  = 0.002   # 2ms
T_inf  = 0.015   # 15ms
T_post = 0.001   # 1ms
L = T_pre + T_inf + T_post
W = 4             # 4 workers

print(f"Example timing breakdown:")
print(f"  T_preprocess  = {T_pre*1000:.1f} ms")
print(f"  T_inference   = {T_inf*1000:.1f} ms")
print(f"  T_postprocess = {T_post*1000:.1f} ms")
print(f"\n  L = T_pre + T_inf + T_post")
print(f"    = {T_pre*1000:.1f} + {T_inf*1000:.1f} + {T_post*1000:.1f} ms")
print(f"    = {L*1000:.1f} ms = {L:.4f} s")

Q_single = 1 / L
Q_multi  = W / L
print(f"\n  Throughput (single-threaded): Q = 1/L = 1/{L:.4f} = {Q_single:.1f} req/s")
print(f"  Throughput (W={W} workers):   Q = {W}/{L:.4f} = {Q_multi:.1f} req/s")

# Little's Law
lambda_rate = 80  # 80 requests/second arriving
N = lambda_rate * L
print(f"\nLittle's Law: N = λ × L")
print(f"  λ = {lambda_rate} req/s, L = {L:.4f} s")
print(f"  N = {lambda_rate} × {L:.4f} = {N:.2f} requests in-flight on average")

# Percentile latency
print(f"\nLatency Percentiles (simulated 1000 requests):")
np.random.seed(42)
latencies_ms = np.concatenate([
    np.random.normal(18, 3, 950),
    np.random.normal(80, 15, 45),
    np.random.uniform(200, 500, 5)
])
for p in [50, 75, 90, 95, 99, 99.9]:
    val = np.percentile(latencies_ms, p)
    print(f"  p{p:<5} = {val:.2f} ms")

print(f"\nFormula: p99 = value V such that P(L ≤ V) = 0.99")
print(f"  99% of requests complete in ≤ {np.percentile(latencies_ms, 99):.1f} ms")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: BATCHING — THROUGHPUT OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: BATCHING — MATHEMATICAL BENEFIT")
print("-" * 50)
print("""
Without batching:
  Process N requests one-by-one:
  Total time = N × (T_overhead + T_per_sample)

With batching (batch size B):
  Total time ≈ N/B × (T_overhead + B × T_per_sample)
  But T_overhead is paid once per BATCH, not per sample.

  Speedup ≈ (N × T_overhead) / (N/B × T_overhead)
           = B    (when T_overhead >> T_per_sample)
""")

T_overhead = 0.010   # 10ms per request (network, de-serialization)
T_per_sample = 0.002  # 2ms per inference

print(f"T_overhead (per request)  = {T_overhead*1000:.1f} ms")
print(f"T_per_sample (inference)  = {T_per_sample*1000:.1f} ms")

print(f"\n{'Batch Size':<12} {'Total Time(ms)':<18} {'Throughput(req/s)':<20} {'Speedup':<10}")
print(f"{'-'*60}")
base_time = None
for B in [1, 4, 8, 16, 32, 64, 128]:
    N = 128
    n_batches = N / B
    total_t = n_batches * (T_overhead + B * T_per_sample)
    throughput = N / total_t
    if B == 1:
        base_time = total_t
    speedup = base_time / total_t
    print(f"{B:<12} {total_t*1000:<18.1f} {throughput:<20.1f} {speedup:<10.2f}x")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: REST API DESIGN — HTTP STATUS CODES
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: REST API DESIGN PATTERNS")
print("-" * 50)
print("""
REST = REpresentational State Transfer

HTTP Methods:
  GET    → Read/retrieve data (idempotent, no side effects)
  POST   → Create new resource or trigger action (not idempotent)
  PUT    → Update/replace resource (idempotent)
  DELETE → Remove resource (idempotent)
  PATCH  → Partially update resource

Status Codes for ML APIs:
  200 OK           → Successful prediction returned
  201 Created      → New resource created (e.g., training job started)
  400 Bad Request  → Invalid input (wrong feature count, wrong type)
  401 Unauthorized → Missing/invalid API key
  404 Not Found    → Model version not found
  422 Unprocessable→ Syntactically valid but semantically wrong
  429 Rate Limited → Too many requests
  500 Server Error → Model inference crashed
  503 Unavailable  → Model loading or warmup in progress
""")

print("Request/Response Cycle (HTTP):")
print("""
  CLIENT                                     SERVER
    │                                           │
    ├─── POST /predict HTTP/1.1 ───────────────►│
    │    Content-Type: application/json          │
    │    {"features": [5.1, 3.5, 1.4, 0.2]}    │
    │                                           │
    │                              [validate]   │
    │                              [preprocess] │
    │                              [inference]  │
    │                                           │
    │◄── HTTP/1.1 200 OK ────────────────────── │
    │    Content-Type: application/json          │
    │    {"prediction": "setosa",                │
    │     "confidence": 0.98,                    │
    │     "latency_ms": 3.2}                    │
    │                                           │
""")

# Simulate request validation
print("Input Validation Logic:")
test_inputs = [
    {"features": [5.1, 3.5, 1.4, 0.2]},        # valid
    {"features": [5.1, 3.5, 1.4]},              # wrong count
    {"features": [5.1, 3.5, 1.4, "bad"]},       # wrong type
    {"wrong_key": [5.1, 3.5, 1.4, 0.2]},        # missing key
    {"features": [-999, 3.5, 1.4, 0.2]},         # out of range
]

for req in test_inputs:
    if "features" not in req:
        status, msg = 400, "Missing 'features' key"
    elif not isinstance(req["features"], list):
        status, msg = 422, "features must be a list"
    elif len(req["features"]) != 4:
        status, msg = 400, f"Expected 4 features, got {len(req['features'])}"
    elif not all(isinstance(v, (int, float)) for v in req["features"]):
        status, msg = 422, "All features must be numeric"
    elif req["features"][0] < 0:
        status, msg = 422, "Feature values out of expected range"
    else:
        status, msg = 200, "OK"
    print(f"  {str(req)[:55]:<55} → {status} {msg}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: SERIALIZATION — PICKLE vs JOBLIB vs ONNX
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: MODEL SERIALIZATION FORMATS")
print("-" * 50)
print("""
Serialization converts a Python object into bytes for storage/transfer.
De-serialization converts bytes back to a Python object.

Formats:
  pickle  → Python-specific, built-in, simple, NOT safe to deserialize
             from untrusted sources (arbitrary code execution risk)
  joblib  → Optimized for NumPy arrays (ML models), uses memmap for
             large arrays, much faster than pickle for sklearn models
  ONNX    → Open Neural Network Exchange, cross-framework format,
             allows sklearn/PyTorch/TensorFlow models to run in C++/Java/Go
  PMML    → Predictive Model Markup Language (XML), older standard

Serialization size comparison (conceptual):
  Small model (10 features, 100 trees): pickle ≈ joblib ≈ few MB
  Large model (deep learning):          joblib saves ~3x faster than pickle
""")

import time
import pickle
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X, y)

# Compare serialization
print("Serialization benchmark (50 trees, 20 features):")
print(f"\n{'Format':<10} {'Save time(ms)':<16} {'Load time(ms)':<16} {'File size(KB)':<15}")
print(f"{'-'*57}")

# pickle
t0 = time.time()
with open('/tmp/model_test.pkl', 'wb') as f:
    pickle.dump(model, f)
t_save_pkl = (time.time() - t0) * 1000
size_pkl = os.path.getsize('/tmp/model_test.pkl') / 1024

t0 = time.time()
with open('/tmp/model_test.pkl', 'rb') as f:
    _ = pickle.load(f)
t_load_pkl = (time.time() - t0) * 1000
print(f"{'pickle':<10} {t_save_pkl:<16.2f} {t_load_pkl:<16.2f} {size_pkl:<15.1f}")

# joblib
t0 = time.time()
joblib.dump(model, '/tmp/model_test.joblib')
t_save_jbl = (time.time() - t0) * 1000
size_jbl = os.path.getsize('/tmp/model_test.joblib') / 1024

t0 = time.time()
_ = joblib.load('/tmp/model_test.joblib')
t_load_jbl = (time.time() - t0) * 1000
print(f"{'joblib':<10} {t_save_jbl:<16.2f} {t_load_jbl:<16.2f} {size_jbl:<15.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: MODEL VERSIONING & A/B TESTING MATH
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 5: MODEL VERSIONING & A/B TESTING")
print("-" * 50)
print("""
Model Versioning:
  Semantic versioning MAJOR.MINOR.PATCH
    MAJOR → breaking API change or architecture change
    MINOR → new features, backward compatible
    PATCH → bug fix, small retraining

A/B Test: compare Model A (control) vs Model B (treatment)
  Split traffic: p% → Model A, (1-p)% → Model B
  Measure: conversion rate, click-through, accuracy

Hypothesis test for A/B:
  H₀: p_A = p_B (no difference)
  H₁: p_A ≠ p_B (there is a difference)

  Z-test statistic:
    z = (p̂_B - p̂_A) / SE_pooled

    p̂_pool = (n_A × p̂_A + n_B × p̂_B) / (n_A + n_B)
    SE = √(p̂_pool × (1 - p̂_pool) × (1/n_A + 1/n_B))

  Reject H₀ if |z| > z_α/2 (e.g., 1.96 for α=0.05)
""")

n_A, n_B = 5000, 5000
converts_A = 350
converts_B = 410

p_A = converts_A / n_A
p_B = converts_B / n_B
p_pool = (converts_A + converts_B) / (n_A + n_B)
SE = np.sqrt(p_pool * (1 - p_pool) * (1/n_A + 1/n_B))
z_stat = (p_B - p_A) / SE

print(f"Model A: n={n_A}, conversions={converts_A}")
print(f"Model B: n={n_B}, conversions={converts_B}")
print(f"\nStep 1 — Conversion rates:")
print(f"  p̂_A = {converts_A}/{n_A} = {p_A:.4f} = {p_A*100:.2f}%")
print(f"  p̂_B = {converts_B}/{n_B} = {p_B:.4f} = {p_B*100:.2f}%")
print(f"\nStep 2 — Pooled proportion:")
print(f"  p̂_pool = ({converts_A} + {converts_B}) / ({n_A} + {n_B})")
print(f"         = {converts_A + converts_B} / {n_A + n_B}")
print(f"         = {p_pool:.4f}")
print(f"\nStep 3 — Standard error:")
print(f"  SE = √(p̂_pool × (1-p̂_pool) × (1/n_A + 1/n_B))")
print(f"     = √({p_pool:.4f} × {1-p_pool:.4f} × (1/{n_A} + 1/{n_B}))")
print(f"     = √({p_pool:.4f} × {1-p_pool:.4f} × {1/n_A + 1/n_B:.6f})")
print(f"     = √({p_pool * (1-p_pool) * (1/n_A + 1/n_B):.8f})")
print(f"     = {SE:.6f}")
print(f"\nStep 4 — Z-statistic:")
print(f"  z = (p̂_B - p̂_A) / SE")
print(f"    = ({p_B:.4f} - {p_A:.4f}) / {SE:.6f}")
print(f"    = {p_B - p_A:.4f} / {SE:.6f}")
print(f"    = {z_stat:.4f}")
print(f"\nStep 5 — Decision (α=0.05, z_crit=1.96):")
print(f"  |z| = {abs(z_stat):.4f} {'>' if abs(z_stat) > 1.96 else '<'} 1.96")
if abs(z_stat) > 1.96:
    print(f"  REJECT H₀ → Model B is significantly better at α=0.05")
    lift = (p_B - p_A) / p_A
    print(f"  Lift = (p̂_B - p̂_A) / p̂_A = {p_B-p_A:.4f} / {p_A:.4f} = {lift:.4f} = {lift*100:.2f}%")
else:
    print(f"  FAIL to reject H₀ → No significant difference detected")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: CANARY DEPLOYMENT — TRAFFIC SPLITTING MATH
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 6: DEPLOYMENT STRATEGIES — TRAFFIC MATH")
print("-" * 50)
print("""
Deployment Strategies:
  Blue/Green:   100% traffic switches from old (blue) to new (green)
                Rollback = flip traffic back instantly
                Cost: 2x infrastructure during switch

  Canary:       Gradually increase traffic to new version
                Start small (1-5%), monitor, increase if healthy
                Rollback = reduce canary traffic to 0%

  Shadow:       New model receives ALL traffic but responses are discarded
                Compare new model output vs old in real time
                Zero risk to users, expensive (2x compute)
""")

print("Canary Rollout Schedule:")
total_traffic = 100000
print(f"\nTotal daily traffic: {total_traffic:,} requests")
print(f"\n{'Day':<6} {'Canary%':<10} {'Canary Requests':<18} {'Rollback Risk':<15} {'Decision':<10}")
print(f"{'-'*59}")

canary_schedule = [
    (1,  1,   "Low — few users affected"),
    (2,  5,   "Low — monitoring"),
    (3,  10,  "Low — metrics stable"),
    (5,  25,  "Medium — broader test"),
    (7,  50,  "Medium — half traffic"),
    (10, 100, "Full rollout complete"),
]

for day, pct, risk in canary_schedule:
    n_req = int(total_traffic * pct / 100)
    decision = "PROCEED" if pct < 100 else "COMPLETE"
    print(f"{day:<6} {pct:<10} {n_req:<18,} {risk:<35} {decision:<10}")

# Expected error calculation
print(f"\nError rate impact calculation:")
error_rate_old = 0.002   # 0.2%
error_rate_new = 0.004   # 0.4% (canary has slightly higher error — catch it early!)
pct_canary = 0.05

blended_error = pct_canary * error_rate_new + (1 - pct_canary) * error_rate_old
print(f"  Old model error rate:   {error_rate_old*100:.2f}%")
print(f"  New model error rate:   {error_rate_new*100:.2f}% (detected in canary!)")
print(f"  Canary traffic:         {pct_canary*100:.0f}%")
print(f"  Blended error rate:     E = p_canary × e_new + (1-p_canary) × e_old")
print(f"                          E = {pct_canary} × {error_rate_new} + {1-pct_canary} × {error_rate_old}")
print(f"                          E = {pct_canary*error_rate_new:.5f} + {(1-pct_canary)*error_rate_old:.5f}")
print(f"                          E = {blended_error:.5f} = {blended_error*100:.3f}%")
print(f"  Decision: ROLLBACK — error rate elevated ({error_rate_new*100:.2f}% > {error_rate_old*100:.2f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: DATA DRIFT DETECTION — PSI (Population Stability Index)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 7: DATA DRIFT — POPULATION STABILITY INDEX (PSI)")
print("-" * 50)
print("""
PSI measures how much a feature's distribution has shifted:
  PSI = Σ (actual_% - expected_%) × ln(actual_% / expected_%)

  PSI < 0.1    → No significant change
  PSI 0.1-0.25 → Moderate shift, monitor
  PSI > 0.25   → Large shift, investigate/retrain

""")

# Baseline (training) vs live feature distribution over bins
bins_expected = np.array([0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05])  # training
bins_actual   = np.array([0.03, 0.07, 0.15, 0.28, 0.25, 0.14, 0.08])  # live

print(f"Feature sepal_length distribution (7 bins):")
print(f"\n{'Bin':<6} {'Expected%':<12} {'Actual%':<12} {'Diff':<10} {'ln(A/E)':<12} {'Contrib':<12}")
print(f"{'-'*64}")

psi_total = 0
for i, (e, a) in enumerate(zip(bins_expected, bins_actual)):
    eps = 1e-10
    diff = a - e
    log_ratio = np.log((a + eps) / (e + eps))
    contrib = diff * log_ratio
    psi_total += contrib
    print(f"  {i+1:<4} {e*100:<12.1f} {a*100:<12.1f} {diff*100:<+10.1f} {log_ratio:<12.4f} {contrib:<12.6f}")

print(f"\n  PSI = Σ(A-E)×ln(A/E) = {psi_total:.6f}")
if psi_total < 0.1:
    label = "No significant change"
elif psi_total < 0.25:
    label = "Moderate shift — monitor closely"
else:
    label = "Large shift — retrain model!"
print(f"  Interpretation: {label}")

print("\n" + "=" * 70)
print("ALL DEPLOYMENT MATH COMPLETE")
print("=" * 70)

import os
