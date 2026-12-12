"""Targeted 10-day native sbsim Optuna optimizer for HB-v06:
  HB-v04 (03718e) + Physics-Accurate Heating Recovery (dynamic boiler warmup +
  late-start heating-only convex ramp + synced tank pre-warm) + Occupancy Guard tuning.

Trains strictly on TRAIN_FAST5 (10 days = 2880 steps) so VAL_HOLDOUT5 (30 days = 8640 steps)
remains a pure unseen hold-out benchmark.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import math
import os
from pathlib import Path
import py_compile
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_POLICY_PATH = ROOT / "policies" / "HeatBalanceDispatchPolicy_v04.py"
BASE_NOTEBOOK_PATH = ROOT / "riel-or-fake-03718e.ipynb"
SCENARIOS_ROOT = ROOT / "smart_buildings" / "training_scenarios"
DEFAULT_DB = HERE / "optuna_hb_v06_10d.db"

TRAIN_FAST5: list[tuple[str, str]] = [
    ("building_train_1", "atlanta_2"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_7", "phoenix_3"),
    ("building_train_4", "singapore_3"),
    ("building_train_1", "denver_7"),
]

VAL_HOLDOUT5: list[tuple[str, str]] = [
    ("building_train_7", "atlanta_8"),
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "phoenix_5"),
    ("building_train_8", "singapore_7"),
    ("building_train_4", "denver_2"),
]

# Known V0_baseline (HB-v04) 10-day TRAIN_FAST5 MeanScore = 0.006999
V0_FAST5_10D_SCORE = 0.006999


def load_base_cls():
    spec = importlib.util.spec_from_file_location("hb_v04_base_v06", BASE_POLICY_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.HeatBalanceDispatchPolicy


def make_hb_v06_cls(params: dict[str, Any]):
    Base = load_base_cls()

    class HeatBalanceDispatchPolicyV06(Base):
        name = "heat_balance_dispatch_v6"
        BOILER_WARMUP_K_PER_STEP = 2.5
        RECOVERY_CUSHION_HOURS = float(params.get("RECOVERY_CUSHION_HOURS", 0.45))
        HEAT_RAMP_EXP = float(params.get("HEAT_RAMP_EXP", 1.2))
        LEAD_CUSHION_STEPS = float(params.get("LEAD_CUSHION_STEPS", 2.5))
        RECOVERY_CORR_MAX = float(params.get("RECOVERY_CORR_MAX", 1.5))
        BOILER_PREWARM_EXTRA_H = float(params.get("BOILER_PREWARM_EXTRA_H", 0.75))
        PULSE_CHARGE_K = float(params.get("PULSE_CHARGE_K", 0.0))
        OCC_MAX_SPREAD = float(params.get("OCC_MAX_SPREAD", 0.26))
        OCC_RELEASE_WARM = float(params.get("OCC_RELEASE_WARM", 5.0))

        def _recovery_hours(self, obs, estimate, low, high):
            outside = np.array([
                self._kelvin(obs[c], "outside_air_temperature_sensor", float("nan"))
                if c is not None else float("nan") for c in self.outside_col
            ])
            water_obs = (
                self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", float("nan"))
                if self.water_col is not None else float("nan")
            )
            heating = estimate < low
            if not np.isfinite(outside).all() or (heating.any() and not np.isfinite(water_obs)):
                return None

            flow = np.full(self.nz, 2.0)
            known = self.flow_col >= 0
            listed = obs[self.flow_col[known]]
            flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)
            pressure = self.act_norm.get("differential_pressure_setpoint", {})
            valve = self.act_norm.get("reheat_valve_percentage_command", {})
            max_pressure = float(np.clip(pressure.get("max_native_value", 20.0), 0.0, 20.0))
            max_valve = float(np.clip(valve.get("max_native_value", 1.0), 0.0, 1.0))

            state = estimate.copy()
            mass = self.mass.copy() if self.mass is not None else state.copy()
            target = np.clip(state, low, high)
            reached = np.abs(state - target) <= 0.02
            steps = int(math.ceil(self.RECOVERY_MAX_HOURS * 3600.0 / self.STEP_SECONDS))
            first = np.where(reached, 0, steps).astype(int)
            # Dynamic boiler warmup (+2.5 K / 5-min step up to 350 K) instead of freezing at idle 310 K
            water_sim = float(water_obs) if np.isfinite(water_obs) else 340.0
            for step in range(1, steps + 1):
                if heating.any():
                    water_sim = min(350.0, water_sim + self.BOILER_WARMUP_K_PER_STEP)
                pull, tie = self._pull_and_tie(state, outside[self.zone_ahu], mass, False)
                conductance = np.zeros(self.nz)
                supply = np.zeros(self.nz)
                coil = np.zeros(self.nz)
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    return_temp = float(np.average(state[group], weights=flow[group]))
                    mixed = self.RECIRCULATION_CAP * return_temp + (1.0 - self.RECIRCULATION_CAP) * outside[a]
                    supply[group] = min(305.0, mixed)
                    key = f"{self.ahus[a]}_supply_air_static_pressure_setpoint"
                    p_max = float(np.clip(self.act_norm.get(key, {}).get("max_native_value", self.DESIGN_PRESSURE), 0.0, self.DESIGN_PRESSURE))
                    full = self.AIR_WK * flow[group] * math.sqrt(p_max / self.DESIGN_PRESSURE)
                    heat = state[group] < target[group]
                    hot = min(self.DISCHARGE_LIMIT, water_sim)
                    water_cap = self.COIL_WK * math.sqrt(max_pressure) * max_valve * np.maximum(water_sim - supply[group], 0.0)
                    heat_flow = np.minimum(full, water_cap / np.maximum(hot - supply[group], 0.5))
                    cool_supply = np.minimum(285.0, mixed)
                    cool = state[group] > target[group]
                    conductance[group] = np.where(heat, heat_flow, np.where(cool, full, 0.0))
                    supply[group] = np.where(cool, cool_supply, supply[group])
                    needed = ((target[group] - state[group]) / self.gain[group]
                              + tie[group] * target[group] - pull[group]
                              + conductance[group] * (target[group] - supply[group]))
                    coil[group] = np.where(heat, np.clip(needed, 0.0, np.minimum(
                        water_cap, conductance[group] * np.maximum(hot - supply[group], 0.0))), 0.0)
                predicted = (state + self.gain * (coil + conductance * supply + pull)) / (
                    1.0 + self.gain * (conductance + tie))
                if not np.isfinite(predicted).all():
                    return None
                state = np.where(heating, np.minimum(predicted, target), np.maximum(predicted, target))
                mass += self.MASS_RATE * (state - mass)
                newly = (~reached) & (np.abs(state - target) <= 0.02)
                first[newly] = step
                reached |= newly
                if reached.all():
                    break
            return first * self.STEP_SECONDS / 3600.0, ~reached

        def _targets(self, obs, estimate, hour, day, outside_mean):
            low, high, weights, now, engaged, closing = super()._targets(
                obs, estimate, hour, day, outside_mean
            )
            self._latest_heat_lead_h = 0.0
            wait = self._hours_to_start(hour, day)
            soon_cancelled = (
                wait <= 1.0 and self.soon_col is not None and not bool(obs[self.soon_col] > 0.5)
            )
            if (
                now or soon_cancelled or self.k < self.RECOVERY_MIN_HISTORY
                or not (0.0 < wait <= self.RECOVERY_MAX_HOURS)
            ):
                return low, high, weights, now, engaged, closing

            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            goal_low = self.comfort[0] + margin
            goal_high = self._precool_high(self.comfort[1] - margin, outside_mean)
            forecast = self._recovery_hours(obs, estimate, goal_low, goal_high)
            if forecast is None:
                return low, high, weights, now, engaged, closing

            hours, _ = forecast
            idle_lo = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            low = low.copy()
            engaged = engaged.copy()

            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                heat_gap = float(np.max(np.maximum(goal_low[group] - estimate[group], 0.0)))
                cool_gap = float(np.max(np.maximum(estimate[group] - goal_high[group], 0.0)))
                # Apply late-start physics recovery ONLY to heating-dominated groups!
                # Cooling-dominated groups keep exact HB-v04 recovery (zero Phoenix/Singapore regression).
                if heat_gap <= 0.0 or cool_gap > heat_gap:
                    continue
                recovery = float(np.max(hours[group]))
                correction = float(np.clip(math.sqrt(self.lead_scale[a]), 1.0, self.RECOVERY_CORR_MAX))
                uncertainty = min(0.45, 0.5 * float(np.max(self.noise[group])))
                lead = min(
                    self.RECOVERY_MAX_HOURS,
                    max(0.25, recovery * correction + self.RECOVERY_CUSHION_HOURS + uncertainty),
                )
                self._latest_heat_lead_h = max(self._latest_heat_lead_h, lead)
                if wait > lead:
                    engaged[a] = False
                    low[group] = idle_lo[group]
                else:
                    engaged[a] = True
                    self.morning_checked[a] = False
                    steps_left = max(1.0, wait * 12.0 - self.LEAD_CUSHION_STEPS)
                    prog_heat = (1.0 / steps_left) ** self.HEAT_RAMP_EXP
                    lz = np.where(
                        estimate[group] < goal_low[group],
                        estimate[group] + prog_heat * (goal_low[group] - estimate[group]),
                        goal_low[group],
                    )
                    low[group] = np.minimum(lz, goal_low[group])

            return low, high, weights, now, engaged, closing

        def _decide(self, obs):
            action = super()._decide(obs)
            if not self.water_slot:
                return action
            obs_arr = np.asarray(obs, dtype=float).reshape(-1)
            hour, day = self._clock(obs_arr)
            now = bool(obs_arr[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
            _, _, delivered, _, _ = self.applied[-1]
            # Sync idle boiler tank pre-warming to physics lead time
            if (not now) and float(np.sum(delivered)) <= 1.0:
                wait_h = self._hours_to_start(hour, day)
                lead_h = float(getattr(self, "_latest_heat_lead_h", 0.0))
                soon_ok = (self.soon_col is None) or bool(obs_arr[self.soon_col] > 0.5) or wait_h > 1.0
                min_est = float(np.min(self.estimate_full))
                if soon_ok and lead_h > 0.0 and wait_h <= lead_h + self.BOILER_PREWARM_EXTRA_H and min_est < self.comfort[0] - 2.0:
                    target_w = float(np.clip(315.0 + 3.0 * (self.comfort[0] - min_est), 310.0, 345.0))
                else:
                    target_w = self.HOT_WATER_IDLE
                self._last_water_target = target_w
                cont = action["continuous_action"].copy()
                cont[self.water_slot[0]] = np.float32(
                    self._encode("supply_water_temperature_setpoint", target_w, 310.0, 350.0)
                )
                action = {
                    "continuous_action": np.clip(cont, -1.0, 1.0),
                    "discrete_action": action["discrete_action"],
                }
            return action

    return HeatBalanceDispatchPolicyV06


def _run_episode(args: tuple[str, str, dict[str, Any] | None, int]) -> dict[str, Any]:
    building, weather, params, steps = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )

    scen_dir = SCENARIOS_ROOT / building / weather
    t0 = time.perf_counter()
    env = load_hybrid_environment(scen_dir / "config.gin")
    meta = create_building_meta_data(env, scen_dir)
    action_spec = env.action_spec()

    cls = load_base_cls() if params is None else make_hb_v06_cls(params)
    policy = cls(meta, action_spec)
    obs, _ = env.reset()

    tot_rew = 0.0
    comf_sum = 0.0
    ec_sum = 0.0
    ec_unocc = 0.0
    n_steps = 0

    for _ in range(steps):
        raw = policy.get_action(obs)
        act = validate_action(raw, action_spec)
        obs, rew, term, trunc, _ = env.step(act)
        _, rresp = env.get_reward_info_and_response()
        n_steps += 1
        tot_rew += float(rew)
        w_sum = max(float(rresp.productivity_weight + rresp.energy_cost_weight + rresp.carbon_emission_weight), 1e-12)
        c_t = float(rresp.normalized_productivity_regret * rresp.productivity_weight) / w_sum
        e_t = -float(rresp.normalized_energy_cost * rresp.energy_cost_weight) / w_sum
        g_t = -float(rresp.normalized_carbon_emission * rresp.carbon_emission_weight) / w_sum
        comf_sum += c_t
        ec_sum += e_t + g_t
        if float(rresp.total_occupancy) <= 1e-6:
            ec_unocc += e_t + g_t
        if term or trunc:
            break

    elapsed = time.perf_counter() - t0
    return {
        "scenario": f"{building}/{weather}",
        "steps": n_steps,
        "total_reward": tot_rew,
        "score": abs(tot_rew / max(n_steps, 1)),
        "comfort_term": comf_sum,
        "ec_term": ec_sum,
        "ec_unocc": ec_unocc,
        "fallback_count": int(getattr(policy, "_fallback_count", 0)),
        "elapsed_s": round(elapsed, 1),
    }


def suggest_params(trial) -> dict[str, float]:
    return {
        "RECOVERY_CUSHION_HOURS": round(trial.suggest_float("RECOVERY_CUSHION_HOURS", 0.15, 0.90, step=0.05), 4),
        "HEAT_RAMP_EXP": round(trial.suggest_float("HEAT_RAMP_EXP", 0.80, 1.80, step=0.10), 4),
        "LEAD_CUSHION_STEPS": round(trial.suggest_float("LEAD_CUSHION_STEPS", 1.0, 4.0, step=0.5), 4),
        "RECOVERY_CORR_MAX": round(trial.suggest_float("RECOVERY_CORR_MAX", 1.0, 1.8, step=0.1), 4),
        "BOILER_PREWARM_EXTRA_H": round(trial.suggest_float("BOILER_PREWARM_EXTRA_H", 0.25, 1.25, step=0.25), 4),
        "PULSE_CHARGE_K": round(trial.suggest_float("PULSE_CHARGE_K", 0.0, 0.40, step=0.20), 4),
        "OCC_MAX_SPREAD": round(trial.suggest_float("OCC_MAX_SPREAD", 0.20, 0.32, step=0.02), 4),
        "OCC_RELEASE_WARM": round(trial.suggest_float("OCC_RELEASE_WARM", 3.0, 10.0, step=1.0), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--steps", type=int, default=2880)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--study", type=str, default="hb_v06_10d_native")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--val-steps", type=int, default=8640)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        cls = make_hb_v06_cls({})
        assert cls.name == "heat_balance_dispatch_v6"
        print("[DRY-RUN OK] HB-v06 class constructed cleanly.")
        return 0

    import optuna

    storage_url = f"sqlite:///{args.db.resolve().as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=5, multivariate=True)
    study = optuna.create_study(
        study_name=args.study,
        storage=storage_url,
        direction="minimize",
        sampler=sampler,
        load_if_exists=True,
    )

    if len(study.trials) == 0:
        # 3 physics-motivated starting seeds spanning balanced / conservative / aggressive recovery
        study.enqueue_trial({
            "RECOVERY_CUSHION_HOURS": 0.45,
            "HEAT_RAMP_EXP": 1.2,
            "LEAD_CUSHION_STEPS": 2.5,
            "RECOVERY_CORR_MAX": 1.5,
            "BOILER_PREWARM_EXTRA_H": 0.75,
            "PULSE_CHARGE_K": 0.0,
            "OCC_MAX_SPREAD": 0.26,
            "OCC_RELEASE_WARM": 5.0,
        }, user_attrs={"tag": "seed_balanced"})
        study.enqueue_trial({
            "RECOVERY_CUSHION_HOURS": 0.65,
            "HEAT_RAMP_EXP": 1.0,
            "LEAD_CUSHION_STEPS": 3.0,
            "RECOVERY_CORR_MAX": 1.6,
            "BOILER_PREWARM_EXTRA_H": 1.0,
            "PULSE_CHARGE_K": 0.0,
            "OCC_MAX_SPREAD": 0.24,
            "OCC_RELEASE_WARM": 4.0,
        }, user_attrs={"tag": "seed_conservative"})
        study.enqueue_trial({
            "RECOVERY_CUSHION_HOURS": 0.30,
            "HEAT_RAMP_EXP": 1.4,
            "LEAD_CUSHION_STEPS": 2.0,
            "RECOVERY_CORR_MAX": 1.4,
            "BOILER_PREWARM_EXTRA_H": 0.5,
            "PULSE_CHARGE_K": 0.0,
            "OCC_MAX_SPREAD": 0.22,
            "OCC_RELEASE_WARM": 3.0,
        }, user_attrs={"tag": "seed_aggressive"})

    if args.trials > 0:
        print(
            f"Starting Optuna HB-v06 study '{args.study}' ({args.trials} trials, {args.steps} steps, "
            f"{args.workers} persistent workers, baseline V0={V0_FAST5_10D_SCORE:.6f})...",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=min(args.workers, len(TRAIN_FAST5))) as pool:
            def objective(trial) -> float:
                params = suggest_params(trial)
                t0 = time.perf_counter()
                tasks = [(b, w, params, args.steps) for b, w in TRAIN_FAST5]
                details = list(pool.map(_run_episode, tasks))
                dt = time.perf_counter() - t0
                mean_score = float(np.mean([r["score"] for r in details]))
                comf_tot = sum(r["comfort_term"] for r in details)
                unocc_tot = sum(r["ec_unocc"] for r in details)
                fb_tot = sum(r["fallback_count"] for r in details)
                delta = 100.0 * (mean_score - V0_FAST5_10D_SCORE) / V0_FAST5_10D_SCORE
                trial.set_user_attr("elapsed_s", round(dt, 1))
                trial.set_user_attr("fallbacks", fb_tot)
                trial.set_user_attr("comfort_total", round(comf_tot, 4))
                trial.set_user_attr("unocc_ec_total", round(unocc_tot, 4))
                trial.set_user_attr("scenario_rewards", {r["scenario"]: round(r["total_reward"], 3) for r in details})
                trial.set_user_attr("scenario_scores", {r["scenario"]: round(r["score"], 6) for r in details})
                per_s = " | ".join(f"{r['scenario'].split('/')[-1]}:{r['total_reward']:.2f}" for r in details)
                print(
                    f"  [Trial {trial.number:>2}] MeanScore={mean_score:.6f} ({delta:+6.2f}% vs V0) "
                    f"Comf={comf_tot:.3f} Unocc={unocc_tot:.2f} FB={fb_tot} ({dt:.1f}s) | {per_s}",
                    flush=True,
                )
                return mean_score

            study.optimize(objective, n_trials=args.trials, gc_after_trial=True)

    best = study.best_trial
    imp = 100.0 * (best.value - V0_FAST5_10D_SCORE) / V0_FAST5_10D_SCORE
    print(f"\n=== Best HB-v06 Trial (#{best.number}) ===")
    print(f"  MeanScore: {best.value:.6f} ({imp:+.2f}% vs V0 {V0_FAST5_10D_SCORE:.6f})")
    print(f"  Comf={best.user_attrs.get('comfort_total')} Unocc={best.user_attrs.get('unocc_ec_total')} FB={best.user_attrs.get('fallbacks')}")
    print(f"  Params: {json.dumps(best.params, indent=2)}")

    summary_path = args.db.with_suffix(".best.json")
    summary_path.write_text(
        json.dumps(
            {
                "study": args.study,
                "best_trial": best.number,
                "best_score": best.value,
                "v0_baseline_score": V0_FAST5_10D_SCORE,
                "delta_pct_vs_v0": imp,
                "best_params": best.params,
                "scenario_rewards": best.user_attrs.get("scenario_rewards", {}),
                "scenario_scores": best.user_attrs.get("scenario_scores", {}),
                "comfort_total": best.user_attrs.get("comfort_total"),
                "unocc_ec_total": best.user_attrs.get("unocc_ec_total"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[OK] Saved {summary_path}")

    if args.validate:
        print(f"\nRunning hold-out validation on VAL_HOLDOUT5 ({args.val_steps} steps, Native sbsim)...", flush=True)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(VAL_HOLDOUT5))) as pool:
            b_res = list(pool.map(_run_episode, [(b, w, None, args.val_steps) for b, w in VAL_HOLDOUT5]))
            t_res = list(pool.map(_run_episode, [(b, w, best.params, args.val_steps) for b, w in VAL_HOLDOUT5]))
        print(f"\n=== Hold-Out Validation ({args.val_steps} steps, Native sbsim) ===")
        print(f"{'Scenario':<28} {'HB-v04':>10} {'HB-v06':>10} {'Delta':>8} {'Comf04':>8} {'Comf06':>8} {'FB':>4}")
        print("-" * 82)
        b_scores, t_scores = [], []
        for rb, rt in zip(b_res, t_res):
            b_scores.append(rb["score"])
            t_scores.append(rt["score"])
            pct = 100.0 * (rt["score"] - rb["score"]) / max(rb["score"], 1e-12)
            print(
                f"{rb['scenario']:<28} {rb['total_reward']:10.3f} {rt['total_reward']:10.3f} "
                f"{pct:+7.2f}% {rb['comfort_term']:8.3f} {rt['comfort_term']:8.3f} {rt['fallback_count']:4d}"
            )
        bm, tm = float(np.mean(b_scores)), float(np.mean(t_scores))
        pct_m = 100.0 * (tm - bm) / max(bm, 1e-12)
        print("-" * 82)
        print(f"{'MEAN SCORE (lower=better)':<28} {bm:10.6f} {tm:10.6f} {pct_m:+7.2f}%")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
