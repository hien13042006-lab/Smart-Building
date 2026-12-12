# Policy Source Files (`policies/`)

Run commands from the repository root. Each of the 15 versioned source files
is registered in the evaluator under its filename without `.py`.

```powershell
# One policy on all five weather scenarios for building_train_1.
D:\ML_BTL\.venv\Scripts\python.exe -m smart_buildings.evaluate --policies HeatBalanceDispatchPolicy_v06 --buildings building_train_1 --steps 8640 --results-dir smart_buildings/results/v06

# All 15 versioned policies on the same five scenarios (75 full runs).
D:\ML_BTL\.venv\Scripts\python.exe -m smart_buildings.evaluate --policies all --buildings building_train_1 --steps 8640 --results-dir smart_buildings/results/all_policies
```

You can pass multiple policy keys after `--policies`. Results are saved under
`<results-dir>/<building>/<weather>/<policy-key>/` to keep versions separate.
`all` selects the 15 versioned policies; baselines and legacy aliases can be
selected explicitly. Use `--steps 288` for a short test, whose score is not
comparable to a full 8640-step episode.

Standalone Python policy files grouped by policy class lineage and numbered sequentially in chronological order of change (excluding failed/cancelled Kaggle versions `V2, V3, V5, V9, V11, V12, V16`).

## 1. `PIDWorstZonePolicy` (`TransferPolicy(PIDWorstZonePolicy)` — 8 Versions)

| File | Origin | `scriptVersionId` | Lines | `atlanta_2` Total Reward | Public Score | Key Change |
|---|---|---|---:|---:|---:|---|
| [`PIDWorstZonePolicy_v01.py`](./PIDWorstZonePolicy_v01.py) | `smart-buiding` V8 | `374393291` | 320 | `-56.6107` | `0.02331` | Online RLS + 1-step physical HVAC candidate search |
| [`PIDWorstZonePolicy_v02.py`](./PIDWorstZonePolicy_v02.py) | `smart-buiding` V10 | `375090779` | 355 | `-59.6218` | `0.02692` | 3-step open-loop rollout horizon (`PREDICTION_HORIZON = 3`) |
| [`PIDWorstZonePolicy_v03.py`](./PIDWorstZonePolicy_v03.py) | `smart-buiding` V13 (`Them residual`) | `375101476` | 341 | `-43.7441` | `0.02053` | Reverted to 1-step + added fast EMA disturbance residual (`RESIDUAL_RATE = 0.2`) |
| [`PIDWorstZonePolicy_v04.py`](./PIDWorstZonePolicy_v04.py) | `smart-buiding` V14 | `375103043` | 363 | `-43.3370` | `0.02047` | Flow-weighted return-air temperature per candidate (`_return_temperature`) |
| [`PIDWorstZonePolicy_v05.py`](./PIDWorstZonePolicy_v05.py) | `smart-buiding` V15 | `376091752` | 374 | `-42.6188` | `0.01998` | 1-hour linear preconditioning ramp (`PRECONDITION_HOURS = 1.0`) |
| [`PIDWorstZonePolicy_v06.py`](./PIDWorstZonePolicy_v06.py) | `smart-buiding` V19 (`tích hợp 2 bản`) | `376485200` | 394 | `-42.1437` | `0.01329` | 24h climate regime (`TROPICAL_HOT`) + `MIN_PRESSURE` clamp |
| [`PIDWorstZonePolicy_v07.py`](./PIDWorstZonePolicy_v07.py) | `smart-buiding` V20 | `376704679` | 453 | `-33.6039` | `0.01297` | Fine `0.5 K` SAT grid (164 candidates) + dynamic hot-water & pump pressure reset |
| [`PIDWorstZonePolicy_v08.py`](./PIDWorstZonePolicy_v08.py) | `riel-or-fake bản 1.ipynb` (Duy v1) | — | 716 | `-30.6884` | `0.01268` | Extended `TransferPolicy(PIDWorstZonePolicy)` beyond V20 |

## 2. `PIDWaterResetPolicy` (`TransferPolicy(PIDWaterResetPolicy)` — 2 Versions)

| File | Origin | `scriptVersionId` | Lines | `atlanta_2` Total Reward | Public Score | Key Change |
|---|---|---|---:|---:|---:|---|
| [`PIDWaterResetPolicy_v01.py`](./PIDWaterResetPolicy_v01.py) | `smart-buiding` V6 | `373899096` | 15 | `-143.9000` | `0.07364` | Pure `PIDWaterResetPolicy` baseline with `USE_SENSOR_BAND = True` |
| [`PIDWaterResetPolicy_v02.py`](./PIDWaterResetPolicy_v02.py) | `smart-buiding` V7 | `374217721` | 285 | `-163.9004` | `0.05533` | Forecast-driven `PIDWaterResetPolicy` |

## 3. `HeatBalanceDispatchPolicy` (5 Versions)

| File | Origin | Lines | `atlanta_2` Total Reward | Public Score | Key Change |
|---|---|---:|---:|---:|---|
| [`HeatBalanceDispatchPolicy_v01.py`](./HeatBalanceDispatchPolicy_v01.py) | `riel-or-fake ngọc bản 1.ipynb` (Ngọc v1) | 796 | `-23.2414` | `0.00949` | Standalone Heat-Balance Dispatch + physical RLS residual + tariff weighting + safe fallback |
| [`HeatBalanceDispatchPolicy_v02.py`](./HeatBalanceDispatchPolicy_v02.py) | `riel-or-fake duy bản 2.ipynb` (Duy v2) | 1,144 | `-22.4507` | `0.00937` | Heat-Balance Dispatch v3: exact tariff/comfort scaling, echo-free occupancy, analytical `(P, SAT, r)`, 2-pass return air, hydronics, per-AHU lead |
| [`HeatBalanceDispatchPolicy_v03.py`](./HeatBalanceDispatchPolicy_v03.py) | `riel-or-fake hiển bản 1.ipynb` (Hiển v1) | 1,283 | `-22.4429` | `0.00936` | V4 standalone: v3 + model-based morning recovery scheduling + free-economizer TOU pre-cooling |
| [`HeatBalanceDispatchPolicy_v04.py`](./HeatBalanceDispatchPolicy_v04.py) | `riel-or-fake-03718e.ipynb` | 1,313 | `-22.3368` | `0.00934` | V4 tightened comfort margins (`BASE_MARGIN=0.02`, `MARGIN_SIGMA=1.0`, `MAX_MARGIN=0.25`) + `diagnostics()` / `step_diagnostics()` |
| [`HeatBalanceDispatchPolicy_v06.py`](./HeatBalanceDispatchPolicy_v06.py) | `riel-or-fake-hb-v06.ipynb` | 1,356 | `-22.1767` | `0.00924` | Dynamic boiler warmup (`+2.5 K/step`) in `_recovery_hours()`, heating-only late-start convex ramp (`HEAT_RAMP_EXP=1.3`, `LEAD_CUSHION_STEPS=2.5`), lead-synced boiler tank pre-warm (`BOILER_PREWARM_EXTRA_H=0.75`), `PULSE_CHARGE_K=0.20`, `OCC_RELEASE_WARM=8.0` |
