# Policy Source Files (`policies/`)

Standalone Python policy files grouped by policy class lineage and numbered sequentially in chronological order of change (excluding failed/cancelled Kaggle versions `V2, V3, V5, V9, V11, V12, V16`).

## 1. `PIDWorstZonePolicy` (`TransferPolicy(PIDWorstZonePolicy)` — 11 Versions)

| File | Origin | `scriptVersionId` | Lines | `atlanta_2` Total Reward | Key Change |
|---|---|---|---:|---:|---|
| [`PIDWorstZonePolicy_v01.py`](./PIDWorstZonePolicy_v01.py) | `smart-buiding` V1 | `373727880` | 327 | `-56.6107` | Initial online RLS + 1-step physical HVAC search |
| [`PIDWorstZonePolicy_v02.py`](./PIDWorstZonePolicy_v02.py) | `smart-buiding` V8 | `374393291` | 320 | `-56.6107` | Returned to V1 architecture after `PIDWaterResetPolicy` experiments (module docstring removed) |
| [`PIDWorstZonePolicy_v03.py`](./PIDWorstZonePolicy_v03.py) | `smart-buiding` V10 | `375090779` | 355 | `-59.6218` | 3-step open-loop rollout horizon (`PREDICTION_HORIZON = 3`) |
| [`PIDWorstZonePolicy_v04.py`](./PIDWorstZonePolicy_v04.py) | `smart-buiding` V13 (`Them residual`) | `375101476` | 341 | `-43.7441` | Reverted to 1-step + added fast EMA disturbance residual (`RESIDUAL_RATE = 0.2`) |
| [`PIDWorstZonePolicy_v05.py`](./PIDWorstZonePolicy_v05.py) | `smart-buiding` V14 | `375103043` | 363 | `-43.3370` | Flow-weighted return-air temperature per candidate (`_return_temperature`) |
| [`PIDWorstZonePolicy_v06.py`](./PIDWorstZonePolicy_v06.py) | `smart-buiding` V15 | `376091752` | 374 | `-42.6188` | 1-hour linear preconditioning ramp (`PRECONDITION_HOURS = 1.0`) |
| [`PIDWorstZonePolicy_v07.py`](./PIDWorstZonePolicy_v07.py) | `smart-buiding` V17 | `376333518` | 362 | `-42.0308` | Increased reheat cost weight (`0.35 -> 2.0`), removed `diagnostics()` |
| [`PIDWorstZonePolicy_v08.py`](./PIDWorstZonePolicy_v08.py) | `smart-buiding` V18 | `376344941` | 482 | `-41.8888` | Unoccupied eco-band relaxation `±2 K` with recovery rollout (`_can_recover`) |
| [`PIDWorstZonePolicy_v09.py`](./PIDWorstZonePolicy_v09.py) | `smart-buiding` V19 (`tích hợp 2 bản`) | `376485200` | 394 | `-42.1437` | Dropped V18 eco-rollout; added 24h climate regime (`TROPICAL_HOT`) + `MIN_PRESSURE` clamp |
| [`PIDWorstZonePolicy_v10.py`](./PIDWorstZonePolicy_v10.py) | `smart-buiding` V20 | `376704679` | 453 | `-33.6039` | Fine `0.5 K` SAT grid (164 candidates) + dynamic hot-water & pump pressure reset |
| [`PIDWorstZonePolicy_v11.py`](./PIDWorstZonePolicy_v11.py) | `riel-or-fake bản 1.ipynb` (Duy v1) | — | 716 | `-30.6884` | Extended `TransferPolicy(PIDWorstZonePolicy)` beyond V20 |

## 2. `PIDWaterResetPolicy` (`TransferPolicy(PIDWaterResetPolicy)` — 3 Versions)

| File | Origin | `scriptVersionId` | Lines | `atlanta_2` Total Reward | Key Change |
|---|---|---|---:|---:|---|
| [`PIDWaterResetPolicy_v01.py`](./PIDWaterResetPolicy_v01.py) | `smart-buiding` V4 | `373872152` | 447 | `-163.9004` | Forecast-driven `PIDWaterResetPolicy` + `_ResidualQLearner` |
| [`PIDWaterResetPolicy_v02.py`](./PIDWaterResetPolicy_v02.py) | `smart-buiding` V6 | `373899096` | 15 | `-143.9000` | Pure `PIDWaterResetPolicy` baseline with `USE_SENSOR_BAND = True` |
| [`PIDWaterResetPolicy_v03.py`](./PIDWaterResetPolicy_v03.py) | `smart-buiding` V7 | `374217721` | 285 | `-163.9004` | Forecast-driven `PIDWaterResetPolicy` without `_ResidualQLearner` |

## 3. `HeatBalanceDispatchPolicy` (3 Versions)

| File | Origin | Lines | `atlanta_2` Total Reward | Key Change |
|---|---|---:|---:|---|
| [`HeatBalanceDispatchPolicy_v01.py`](./HeatBalanceDispatchPolicy_v01.py) | `riel-or-fake ngọc bản 1.ipynb` (Ngọc v1) | 796 | `-23.2414` | Standalone Heat-Balance Dispatch + physical RLS residual + tariff weighting + safe fallback |
| [`HeatBalanceDispatchPolicy_v02.py`](./HeatBalanceDispatchPolicy_v02.py) | `riel-or-fake duy bản 2.ipynb` (Duy v2) | 1,144 | `-22.4507` | Heat-Balance Dispatch v3: exact tariff/comfort scaling, echo-free occupancy, analytical `(P, SAT, r)`, 2-pass return air, hydronics, per-AHU lead |
| [`HeatBalanceDispatchPolicy_v03.py`](./HeatBalanceDispatchPolicy_v03.py) | `riel-or-fake hiển bản 1.ipynb` (Hiển v1) | 1,283 | `-22.4429` | V4 standalone: v3 + model-based morning recovery scheduling + free-economizer TOU pre-cooling |
