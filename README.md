# Queueing Model Lab

Interactive Streamlit laboratory for analytical queueing models and discrete-event simulation.

## Features
- M/M/1, M/M/c, M/M/∞, M/M/1/K, M/M/c/K, and general simulation configurations.
- Exponential/Poisson, deterministic, Erlang, uniform, truncated-normal, and two-phase Poisson arrivals.
- Exponential, deterministic, Erlang, uniform, and lognormal service times.
- Single and parallel finite servers, infinite-server operation, unlimited queues, finite waiting rooms, and finite total system capacity.
- Batch arrivals and optional customer reneging using exponential, deterministic, or uniform patience.
- Metrics: offered/admitted/completed/blocked/abandoned customers, throughput, effective arrival rate, blocking and abandonment probabilities, Lq, L, Wq, service time, W, P50/P90/P95/P99 waiting and sojourn times, utilization, average busy servers, maximum queue/system size, fraction of time queue is nonempty, and fraction of time at capacity.
- Analytical birth-death results for supported classical M/M/c-family models when assumptions match.
- Charts and CSV exports for metrics and state probabilities.

## Installation
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Usage
1. Select a queue type in the sidebar.
2. Set the arrival and service distributions and their rates.
3. Configure the number of servers and queue/system capacity.
4. Set simulation horizon, warm-up, random seed, and optional patience.
5. Click **Run queueing experiment** and inspect the KPI cards, metrics, charts, and analytical probabilities.
6. Download CSV summaries for further analysis.

## Model interpretation
- `K` is total system capacity, including customers in service and waiting. For M/M/c/K, the waiting-room capacity is `K-c`.
- `λ` and `μ` must use the same time unit. The service rate is per server.
- M/M/c with an unlimited queue has a steady state only when `λ < cμ`.
- Analytical comparisons require Poisson arrivals, exponential service, one-at-a-time arrivals, and a supported queue structure.
- Warm-up is excluded from time-average measures. Customer-level time statistics use post-warm-up arrivals completed within the horizon.
- Patience applies only while waiting; service is not interrupted.
- Simulation results are stochastic estimates. Use longer runs and independent replications for formal comparisons.

## Project structure
```text
Queueing_Model_Lab/
├── app.py
├── requirements.txt
├── README.md
└── docs/Functionality_Guide.docx
```

This is an educational simulator, not a validated production staffing or service-capacity planning system. Add a license before public distribution.
