"""Forecast-driven PID with optional learned residual HVAC actions.

A one-step forecast assumes the previous HVAC action is held. The forecast is
fed to PID, then a Q-learning residual adjusts active plant setpoints.

Train with ``policy.train_rl(env, episodes=5)`` using this building's environment.
The Q table is saved beside this module and loaded automatically on subsequent
policy construction. Without a checkpoint, inference preserves the PID action.
No evaluation-runner changes or extra dependencies are required.
"""

from collections import deque
from pathlib import Path
import re

import numpy as np
from scipy import ndimage

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class _ResidualQLearner:
    # Normalized offsets: (fan pressure, supply-air temperature, hot water).
    # Index zero deliberately preserves PID and wins ties/unseen states.
    OFFSETS = np.array([
        [0, 0, 0], [-0.15, 0, 0], [0.15, 0, 0],
        [0, -0.1, 0], [0, 0.1, 0], [0, 0, -0.1], [0, 0, 0.1],
    ])
    SHAPE = (4, 4, 5, 2, len(OFFSETS))

    def __init__(self, training=False, seed=0):
        self.training = training
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros(self.SHAPE)
        self.updates = 0
        self.pending = None

    def reset(self):
        """Discard episode state while retaining learned values."""
        self.pending = None

    def select(self, state):
        if self.training and self.pending is not None:
            raise RuntimeError("Call observe() after each environment step before get_action().")
        if self.training and self.rng.random() < 0.15:
            action = int(self.rng.integers(len(self.OFFSETS)))
        else:
            action = int(np.argmax(self.q[state]))
        self.pending = (state, action) if self.training else None
        return self.OFFSETS[action]

    def observe(self, reward, next_state, terminated=False, truncated=False):
        if not self.training or self.pending is None:
            return
        if not np.isfinite(reward):
            raise ValueError("RL reward must be finite")
        state, action = self.pending
        # A time limit still has a successor value; a true terminal state does not.
        target = float(reward)
        if not terminated:
            target += 0.95 * float(self.q[next_state].max())
        index = state + (action,)
        self.q[index] += 0.1 * (target - self.q[index])
        self.updates += 1
        self.pending = None

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Passing a file handle avoids numpy silently adding a suffix.
        with path.open("wb") as handle:
            np.savez_compressed(handle, version=1, q=self.q, updates=self.updates)

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            q = data["q"]
            updates = int(data["updates"])
            if (int(data["version"]) != 1 or q.shape != self.SHAPE
                    or not np.all(np.isfinite(q)) or updates < 0):
                raise ValueError("Invalid residual Q-learning checkpoint")
            self.q = q.astype(float, copy=True)
            self.updates = updates
        self.reset()


class TransferPolicy(PIDWaterResetPolicy):
    """Forecast-driven PIDWaterResetPolicy with both sensor/worst-zone flags on."""

    USE_WORST_ZONE = True
    USE_SENSOR_BAND = True
    # Use the baseline PID defaults; inherit water-reset defaults unchanged.
    KP = 0.5
    KI = 0.02
    KD = 0.1
    REHEAT_FULL_K = 1.0 / KP
    AIR_CAPACITY = 1.2 * 1006.0
    WATER_CAPACITY = 4180.0 * 1000.0 * 0.108 / 3600.0
    MIN_PRESSURE = 200.0
    DESIGN_PRESSURE = 2000.0
    MIN_DAMPER = 0.1
    MAX_RECIRCULATION = 0.7
    MAX_DISCHARGE_K = 308.15
    OBSERVATION_DELAY = 1
    FORGETTING = 0.995
    MAX_FORECAST_CHANGE_K = 2.0
    RL_CHECKPOINT = Path("transfer_q.npz")

    @property
    def name(self):
        return "transfer"

    def __init__(self, building_meta_data, action_spec,
                 kp: float = KP, ki: float = KI, kd: float = KD,
                 rl_training=False, rl_checkpoint=RL_CHECKPOINT, rl_seed=0, **kwargs):
        if not np.isfinite(kp) or kp <= 0:
            raise ValueError("kp must be finite and positive")
        kwargs.setdefault("zone_damper_full_k", 1.0 / kp)
        self.REHEAT_FULL_K = 1.0 / kp
        super().__init__(building_meta_data, action_spec, kp=kp, ki=ki, kd=kd, **kwargs)
        self._fields = {name: i for i, name in enumerate(self.field_names)}
        self._action_bounds = building_meta_data.get("action_normalization_metadata", {})
        self._zones = [zone for ctrl in self.ahu_controllers for zone in ctrl["zones"]]
        self._zone_count = len(self._zones)
        self._groups = []
        offset = 0
        for ctrl in self.ahu_controllers:
            self._groups.append(np.arange(offset, offset + len(ctrl["zones"])))
            offset += len(ctrl["zones"])
        self._areas = self._zone_areas(building_meta_data.get("zone_map"))
        self._water_sensor = next((i for name, i in self._fields.items()
                                   if name.endswith("supply_water_temperature_sensor")), None)
        self.rl = _ResidualQLearner(training=rl_training, seed=rl_seed)
        if (rl_checkpoint is not None
                and (Path(rl_checkpoint).exists() or Path(rl_checkpoint) != self.RL_CHECKPOINT)):
            self.rl.load(rl_checkpoint)
        self.reset()

    def reset(self):
        super().reset()
        if hasattr(self, "rl"):
            self.rl.reset()
        self._water_integral = 0.0
        n = getattr(self, "_zone_count", 0)
        self._history = deque(maxlen=self.OBSERVATION_DELAY + 1)
        self._mass_temperature = None
        self._last_observed = None
        self._model = np.tile([0.0, 0.05, 0.4, 0.4], (n, 1))
        if n:
            capacity = 7000.0 * self._areas + 15000.0 * np.sqrt(self._areas)
            self._model[:, 3] = np.clip(300000.0 / capacity, 0.05, 1.5)
        self._covariance = np.tile(np.diag([0.2, 0.2, 0.2, 0.02]), (n, 1, 1))
        self.prediction_mae = 0.0
        self.persistence_mae = 0.0
        self.prediction_count = 0
        self.last_prediction = np.zeros(n)
        self.last_current_estimate = np.zeros(n)
        self._step = 0

    def _zone_areas(self, zone_map):
        areas = np.full(self._zone_count, 60.0)
        if zone_map is None or np.asarray(zone_map).ndim != 2:
            return areas
        labels, count = ndimage.label(np.asarray(zone_map) == 0)
        counts = np.bincount(labels.ravel())[1:]
        if count != self._zone_count:
            return areas
        for i, (vav_id, _, _) in enumerate(self._zones):
            match = re.search(r"(\d+)$", vav_id)
            index = int(match.group(1)) - 1 if match else i
            if 0 <= index < count:
                areas[i] = max(1.0, counts[index] * 0.04)
        return areas


    def _read(self, obs, field, fallback):
        index = self._fields.get(field) if isinstance(field, str) else field
        if index is None:
            return float(fallback)
        value = float(obs[index])
        name = self.field_names[index]
        # AHU system fields can bypass exact-name normalization in the simulator.
        if name.endswith("temperature_sensor") and 200.0 <= value <= 360.0:
            return value
        # The normalizer uses measurement names; device identifiers are prefixes.
        matches = [(key, stats) for key, stats in self.observation_normalization_metadata.items()
                   if name == key or name.endswith("_" + key)]
        if matches:
            _, stats = max(matches, key=lambda item: len(item[0]))
            value = value * stats["sample_std"] + stats["sample_mean"]
        return value if np.isfinite(value) else float(fallback)


    @staticmethod
    def _features(temperature, outside, mass):
        return np.column_stack((np.ones_like(temperature),
                                np.clip((outside - temperature) / 20.0, -5, 5),
                                np.clip((mass - temperature) / 5.0, -5, 5)))


    def _drift(self, temperature, outside, mass):
        features = self._features(temperature, outside, mass)
        return np.clip(np.sum(features * self._model[:, :3], axis=1), -5.0, 5.0)


    def _predict(self, temperature, outside, mass, flow, supply, reheat):
        drift = self._drift(temperature, outside, mass)
        gain = self._model[:, 3]
        conductance = self.AIR_CAPACITY * flow / 1000.0
        result = (temperature + drift + gain * (conductance * supply + reheat / 1000.0))
        result /= 1.0 + gain * conductance
        return np.clip(result, temperature - 10.0, temperature + 10.0)


    def _learn(self, observed, valid):
        if len(self._history) <= self.OBSERVATION_DELAY:
            return
        record = self._history[-(self.OBSERVATION_DELAY + 1)]
        # The prior observation is the measured start of the transition once
        # its delayed label arrives. Do not train against our own state estimate.
        state = self._last_observed if self._last_observed is not None else record["temperature"]
        thermal_kw = (self.AIR_CAPACITY * record["flow"] * (record["supply"] - observed)
                      + record["reheat"]) / 1000.0
        features = np.column_stack((self._features(state, record["outside"], record["mass"]),
                                    np.clip(thermal_kw, -100.0, 100.0)))
        delta = observed - state
        valid = valid & record["valid"] & (np.abs(delta) < 15.0)
        if not np.any(valid):
            return
        x, covariance = features[valid], self._covariance[valid]
        px = np.einsum("nij,nj->ni", covariance, x)
        denominator = self.FORGETTING + np.sum(x * px, axis=1)
        weight = px / denominator[:, None]
        error = np.clip(delta[valid] - np.sum(self._model[valid] * x, axis=1), -3.0, 3.0)
        updated = self._model[valid] + weight * error[:, None]
        self._model[valid] = np.clip(updated, [-2, 0, 0, 0.02], [2, 2, 2, 2])
        covariance = (covariance - weight[:, :, None] * px[:, None, :]) / self.FORGETTING
        self._covariance[valid] = (covariance + covariance.transpose(0, 2, 1)) * 0.5
        self._covariance[valid] += np.eye(4) * 1e-8
        # These errors compare forecasts to observations only after labels arrive.
        forecast_error = np.abs(record["prediction"][valid] - observed[valid]).mean()
        persistence = record.get("observation", state)
        persistence_error = np.abs(persistence[valid] - observed[valid]).mean()
        self.prediction_count += 1
        rate = 1.0 / self.prediction_count
        self.prediction_mae += rate * (forecast_error - self.prediction_mae)
        self.persistence_mae += rate * (persistence_error - self.persistence_mae)


    def _native_action(self, continuous, index, field, bounds, fallback):
        if index is None:
            return float(fallback)
        info = self._action_bounds.get(field, {})
        low = info.get("min_native_value", bounds[0])
        high = info.get("max_native_value", bounds[1])
        value = float(continuous[index])
        return low + (np.clip(value, -1.0, 1.0) + 1.0) * 0.5 * (high - low)

    def _effects(self, action, temperature, outside, water, obs):
        """Estimate heat/air from the actual chosen PID action, never a candidate."""
        cont, disc = action["continuous_action"], action["discrete_action"]
        flow = np.zeros(self._zone_count)
        supply = temperature.copy()
        reheat = np.zeros(self._zone_count)
        pump_on = 0 <= self.water_discrete_idx < len(disc) and disc[self.water_discrete_idx] > 0
        water_pressure = self._native_action(cont, self.water_pressure_idx,
            "differential_pressure_setpoint", (0, 20), 0) if pump_on else 0.0
        for ctrl, group in zip(self.ahu_controllers, self._groups):
            if not len(group) or not disc[ctrl["run_discrete_idx"]]:
                continue
            ahu = ctrl["ahu_id"]
            pressure = max(self.MIN_PRESSURE, self._native_action(cont, ctrl["pressure_idx"],
                f"{ahu}_supply_air_static_pressure_setpoint", (0, 2000), 200))
            sat = self._native_action(cont, ctrl["temp_idx"],
                f"{ahu}_supply_air_temperature_setpoint", (285, 305), 295)
            recirc = np.clip(self._native_action(cont, ctrl.get("recirc_idx"),
                f"{ahu}_recirculation_percentage_command", (0, 1), 0.7), 0, self.MAX_RECIRCULATION)
            valves = np.zeros(len(group))
            for j, zone_index in enumerate(group):
                zone, _, indices = self._zones[zone_index]
                capacity = max(0.01, self._read(obs, f"{zone}_supply_air_flowrate_setpoint", 2))
                damper = max(self.MIN_DAMPER, self._native_action(cont,
                    indices.get("supply_air_damper_percentage_command"),
                    f"{zone}_supply_air_damper_percentage_command", (0, 1), 0.1))
                flow[zone_index] = capacity * damper * np.sqrt(pressure / self.DESIGN_PRESSURE)
                valves[j] = self._native_action(cont, indices.get("reheat_valve_percentage_command"),
                    f"{zone}_reheat_valve_percentage_command", (0, 1), 0)
            ahu_max = max(0.01, self._read(obs, f"ahs_{ahu}_supply_air_flowrate_setpoint", flow[group].sum()))
            flow[group] *= min(1.0, ahu_max / max(flow[group].sum(), 1e-9))
            return_air = float(np.average(temperature[group], weights=flow[group]))
            supply[group] = min(sat, recirc * return_air + (1 - recirc) * float(outside[group].mean()))
            coil = self.WATER_CAPACITY * np.sqrt(max(0.0, water_pressure)) * valves * np.maximum(water - supply[group], 0)
            discharge_limit = self.AIR_CAPACITY * flow[group] * np.maximum(
                min(water, self.MAX_DISCHARGE_K) - supply[group], 0)
            reheat[group] = np.minimum(coil, discharge_limit)
        return flow, supply, reheat

    def _recirculation(self, obs, ctrl, u, low, high):
        # The inherited economizer expects native Kelvin in the OAT field.
        index = ctrl.get("oat_idx")
        if index is None:
            return super()._recirculation(obs, ctrl, u, low, high)
        decoded = obs.copy()
        decoded[index] = self._read(obs, index, 295.0)
        return super()._recirculation(decoded, ctrl, u, low, high)

    def _rl_state(self, obs):
        """Aggregate physical features so checkpoints transfer across zone counts."""
        hour, day = self._get_hour_and_day(obs)
        work = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour
        low, high = self.comfort_temp_window if work else self.eco_temp_window
        cold, hot = 0.0, 0.0
        temperatures, outside = [], []
        for ctrl in self.ahu_controllers:
            for zone, index, _ in ctrl["zones"]:
                temperature = self._denormalize_zone_temp(obs[index])
                if not np.isfinite(temperature):
                    continue
                lo, hi = self._zone_band(obs, zone, low, high)
                cold = max(cold, lo - temperature)
                hot = max(hot, temperature - hi)
                temperatures.append(temperature)
            outside.append(self._read(obs, ctrl.get("oat_idx"), 295.0))
        difference = np.mean(outside) - np.mean(temperatures) if temperatures else 0.0
        return (int(np.digitize(cold, [0.1, 1.0, 3.0])),
                int(np.digitize(hot, [0.1, 1.0, 3.0])),
                int(np.digitize(difference, [-15.0, -5.0, 5.0, 15.0])), int(work))

    def _residual_action(self, obs, action):
        pressure, supply, water = self.rl.select(self._rl_state(obs))
        continuous, discrete = action["continuous_action"], action["discrete_action"]
        for ctrl in self.ahu_controllers:
            if discrete[ctrl["run_discrete_idx"]]:
                continuous[ctrl["temp_idx"]] += supply
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] += pressure
        # Never enable an idle plant or open a closed valve through exploration.
        heating = any(continuous[indices["reheat_valve_percentage_command"]] > -1.0
                      for _, _, indices in self._zones
                      if "reheat_valve_percentage_command" in indices)
        if (heating and self.water_temp_idx is not None
                and 0 <= self.water_discrete_idx < len(discrete)
                and discrete[self.water_discrete_idx]):
            continuous[self.water_temp_idx] += water
        np.clip(continuous, -1.0, 1.0, out=continuous)
        return action

    def observe(self, next_obs, reward, terminated=False, truncated=False):
        """Receive the actual simulator reward for the action just returned."""
        self.rl.observe(float(reward) / max(1, self._zone_count),
                        self._rl_state(next_obs), terminated, truncated)

    def save_rl(self, path):
        self.rl.save(path)

    def train_rl(self, env, num_steps=8640, episodes=1, checkpoint=RL_CHECKPOINT):
        """Train directly on this building's environment using real rewards.

        Construct the policy with the metadata/action_spec of ``env``, then:
        ``policy.train_rl(env, episodes=5)``.
        Q values survive episode resets. Evaluation through get_action() is
        greedy once this method returns. The default checkpoint is loaded
        automatically by new policies, including the existing evaluation runner.
        Pass ``rl_checkpoint=None`` to the constructor to start a fresh table.
        """
        if num_steps <= 0 or episodes <= 0:
            raise ValueError("num_steps and episodes must be positive")
        returns = []
        self.rl.training = True
        try:
            for _ in range(episodes):
                obs, _ = env.reset()
                self.reset()
                total_reward = 0.0
                for step in range(num_steps):
                    action = self.get_action(obs)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    self.observe(obs, reward, terminated,
                                 truncated or step == num_steps - 1)
                    total_reward += float(reward)
                    if terminated or truncated:
                        break
                returns.append(total_reward)
                if checkpoint is not None:
                    self.save_rl(checkpoint)
        finally:
            self.rl.training = False
            self.reset()
        return returns

    def get_action(self, obs):
        if not self._zone_count:
            return self._residual_action(obs, super().get_action(obs))
        measured = np.array([self._denormalize_zone_temp(obs[index])
                             for _, index, _ in self._zones], dtype=float)
        valid = np.isfinite(measured) & (measured > 200) & (measured < 360)
        fallback = self._last_observed if self._last_observed is not None else np.full_like(measured, 295.0)
        observed = np.where(valid, measured, fallback)
        if self._mass_temperature is None:
            self._mass_temperature = observed.copy()
        self._learn(observed, valid)
        outside = np.full(self._zone_count, float(observed.mean()))
        for ctrl, group in zip(self.ahu_controllers, self._groups):
            if len(group):
                outside[group] = np.clip(self._read(obs, ctrl.get("oat_idx"), observed[group].mean()), 200, 340)
        water = np.clip(self._read(obs, self._water_sensor, 340), 280, 360)
        current = observed.copy()
        if self._history:
            previous = self._history[-1]
            if self.OBSERVATION_DELAY:
                current = self._predict(observed, previous["outside"], previous["mass"],
                    previous["flow"], previous["supply"], previous["reheat"])
            held_flow, held_supply, held_reheat = self._effects(
                previous["action"], current, outside, water, obs)
        else:
            held_flow, held_supply, held_reheat = np.zeros(self._zone_count), current.copy(), np.zeros(self._zone_count)
        self._mass_temperature = 0.98 * self._mass_temperature + 0.02 * current
        forecast = self._predict(current, outside, self._mass_temperature,
                                 held_flow, held_supply, held_reheat)
        forecast = np.clip(forecast, current - self.MAX_FORECAST_CHANGE_K,
                           current + self.MAX_FORECAST_CHANGE_K)
        self.last_current_estimate = current.copy()
        self.last_prediction = forecast.copy()
        # Change only zone-temperature entries. Setpoints, schedule and other
        # sensor values keep their original meaning for the inherited controller.
        forecast_obs = np.asarray(obs, dtype=float).copy()
        for i, (_, index, _) in enumerate(self._zones):
            forecast_obs[index] = ((forecast[i] - self.zone_air_temperature_sensor_mean)
                                   / self.zone_air_temperature_sensor_std)
        action = self._residual_action(obs, super().get_action(forecast_obs))
        flow, supply, reheat = self._effects(action, current, outside, water, obs)
        selected_prediction = self._predict(current, outside, self._mass_temperature,
                                            flow, supply, reheat)
        self._history.append({"temperature": current.copy(), "observation": observed.copy(),
            "outside": outside.copy(), "mass": self._mass_temperature.copy(),
            "flow": flow, "supply": supply, "reheat": reheat, "prediction": selected_prediction,
            "valid": valid.copy(), "action": {k: v.copy() for k, v in action.items()}})
        self._last_observed = observed.copy()
        self._step += 1
        return action

    def diagnostics(self):
        return {"zones": self._zone_count, "steps": self._step,
            "rl_training": self.rl.training, "rl_updates": self.rl.updates,
            "labeled_predictions": self.prediction_count,
            "forecast_mae_K": float(self.prediction_mae),
            "persistence_mae_K": float(self.persistence_mae),
            "mean_thermal_gain_K_per_kW_step": float(self._model[:, 3].mean()) if self._zone_count else 0.0}
