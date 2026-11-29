from collections import deque
import re

import numpy as np
from scipy import ndimage

from smart_buildings.baselines.pid_plus import PIDWorstZonePolicy


class TransferPolicy(PIDWorstZonePolicy):
    """Minimize energy and one-step band violations with online residual correction."""

    USE_SENSOR_BAND = True
    AIR_CAPACITY = 1.2 * 1006.0  # J/(m3 K)
    WATER_CAPACITY = 4180.0 * 1000.0 * 0.108 / 3600.0  # W/K per valve at 1 bar
    MIN_PRESSURE = 200.0
    DESIGN_PRESSURE = 2000.0
    MIN_DAMPER = 0.1
    MAX_RECIRCULATION = 0.7
    MAX_DISCHARGE_K = 308.15
    COMFORT_WEIGHT = 50000.0
    OBSERVATION_DELAY = 1  # Flexible simulator updates zone sensors before solving.
    FORGETTING = 0.995
    RESIDUAL_RATE = 0.2  # Fast disturbance estimate, separate from RLS.
    RESIDUAL_LIMIT_K = 1.0  # Maximum drift correction in K per step.
    PRECONDITION_HOURS = 1.0
    # Comfort is paid per occupant (reward: s_max = occupancy x productivity), and
    # is linear up to 5 K outside the band, so the objective scales with people.
    OCCUPANCY_WEIGHTING = True
    COMFORT_FLOOR_NOW = 0.4    # in comfort hours, minimum share of the full weight
    COMFORT_FLOOR_SOON = 0.7   # pre-conditioning: people are about to arrive
    COMFORT_FLOOR_OFF = 0.1    # unoccupied hours: only a safety weight
    COMFORT_QUAD = 0.5         # old policy used 2.0; the true shortfall is linear
    USE_CLIMATE_REGIME = True

    @property
    def name(self):
        return "transfer"

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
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
        self.reset()

    def reset(self):
        super().reset()
        n = getattr(self, "_zone_count", 0)
        self._history = deque(maxlen=self.OBSERVATION_DELAY + 1)
        self._mass_temperature = None
        self._last_observed = None
        self._last_observed_valid = None
        self._residual = np.zeros(n)
        self._model = np.tile([0.0, 0.05, 0.4, 0.4], (n, 1))
        if n:
            # Geometric prior for 300 s of effective air/fabric heat capacity.
            capacity = 7000.0 * self._areas + 15000.0 * np.sqrt(self._areas)
            self._model[:, 3] = np.clip(300000.0 / capacity, 0.05, 1.5)
        self._covariance = np.tile(np.diag([0.2, 0.2, 0.2, 0.02]), (n, 1, 1))
        self.prediction_mae = 0.0
        self.persistence_mae = 0.0
        self.prediction_count = 0
        self.last_prediction = np.zeros(n)
        self.last_current_estimate = np.zeros(n)
        self._step = 0
        self._outdoor_history = deque(maxlen=288)
        self._climate_regime = "MILD_SWING"
        self._occ_ref = 10.0
        self._comfort_scale = 1.0
        self._allow_reheat = True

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
        # AHU-system measurement names contain an extra device prefix in some
        # simulator versions. They bypass exact-name normalization even though
        # metadata still lists the base sensor's mean/std. Keep plausible raw
        # Kelvin intact; standardized temperatures are far outside this range.
        if name.endswith("temperature_sensor") and 200.0 <= value <= 360.0:
            return value
        # The normalizer uses measurement names; device identifiers are prefixes.
        matches = [(key, stats) for key, stats in self.observation_normalization_metadata.items()
                   if name == key or name.endswith("_" + key)]
        if matches:
            _, stats = max(matches, key=lambda item: len(item[0]))
            value = value * stats["sample_std"] + stats["sample_mean"]
        return value if np.isfinite(value) else float(fallback)

    def _encode(self, field, value, low, high):
        bounds = self._action_bounds.get(field)
        if bounds:
            low, high = bounds["min_native_value"], bounds["max_native_value"]
        return float(np.clip(2.0 * (value - low) / (high - low) - 1.0, -1.0, 1.0))

    def _detect_climate(self, outside_temp: float) -> str:
        self._outdoor_history.append(float(outside_temp))
        if not self.USE_CLIMATE_REGIME:
            return "MILD_SWING"
        if len(self._outdoor_history) < 24:
            return self._climate_regime
        arr = np.asarray(self._outdoor_history)
        mean_t = float(np.mean(arr))
        min_t = float(np.min(arr))
        if min_t > 291.15 and mean_t > 294.15:
            return "TROPICAL_HOT"
        if min_t < 265.15:
            return "ARCTIC_COLD"
        return "MILD_SWING"

    def _bands(self, obs, mean_outside: float = 290.0):
        hour, day = self._get_hour_and_day(obs)
        scheduled = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour
        now = self._read(obs, "comfort_mode_now", scheduled) > 0.5
        soon = self._read(obs, "comfort_mode_soon", 0.0) > 0.5
        fallback = self.comfort_temp_window if now or soon else self.eco_temp_window
        low, high = [], []
        for vav_id, _, _ in self._zones:
            lo, hi = self._zone_band(obs, vav_id, *fallback)
            if soon or now != scheduled:
                lo, hi = fallback
            low.append(lo)
            high.append(hi)
        low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)

        # Smooth preconditioning before occupied hours instead of a step jump.
        if not now and soon:
            precond_hours = 1.5 if self._climate_regime == "ARCTIC_COLD" else self.PRECONDITION_HOURS
            remaining = max(0.0, (self.morning_start_hour - hour) % 24.0)
            progress = float(np.clip(1.0 - remaining / max(0.1, precond_hours), 0.0, 1.0))
            eco_lo, eco_hi = self.eco_temp_window
            com_lo, com_hi = self.comfort_temp_window
            low = eco_lo + progress * (com_lo - eco_lo) + np.zeros_like(low)
            high = eco_hi + progress * (com_hi - eco_hi) + np.zeros_like(high)

        margin = np.minimum(0.1, (high - low) * 0.2)
        low = low + margin
        high = high - margin

        # Deadband floating when occupied: hug lower bound in winter, upper bound in summer.
        if now:
            c_min, c_max = float(self.comfort_temp_window[0]), float(self.comfort_temp_window[1])
            if mean_outside < 288.15 or self._climate_regime == "ARCTIC_COLD":
                low = np.clip(low, c_min + 0.20, c_min + 0.50)
                high = np.clip(high, c_max - 0.20, c_max)
            elif mean_outside > 294.15 or self._climate_regime == "TROPICAL_HOT":
                low = np.clip(low, c_min, c_min + 0.20)
                high = np.clip(high, c_max - 0.30, c_max - 0.10)

        return low, high

    def _occupancy_scale(self, obs):
        """Share of the full comfort weight to use now (building-level people)."""
        if not self.OCCUPANCY_WEIGHTING or "num_occupants" not in self._fields:
            return 1.0
        occupants = max(0.0, self._read(obs, "num_occupants", 0.0))
        self._occ_ref = max(self._occ_ref, occupants)
        share = min(occupants / self._occ_ref, 1.0)
        hour, day = self._get_hour_and_day(obs)
        scheduled = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour
        now = self._read(obs, "comfort_mode_now", scheduled) > 0.5
        soon = self._read(obs, "comfort_mode_soon", 0.0) > 0.5
        floor = (self.COMFORT_FLOOR_NOW if now else
                 self.COMFORT_FLOOR_SOON if soon else self.COMFORT_FLOOR_OFF)
        return floor + (1.0 - floor) * share

    @staticmethod
    def _features(temperature, outside, mass):
        return np.column_stack((np.ones_like(temperature),
                                np.clip((outside - temperature) / 20.0, -5, 5),
                                np.clip((mass - temperature) / 5.0, -5, 5)))

    def _drift(self, temperature, outside, mass):
        features = self._features(temperature, outside, mass)
        return np.clip(np.sum(features * self._model[:, :3], axis=1)
                       + self._residual, -5.0, 5.0)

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
        if self._last_observed_valid is not None:
            valid &= self._last_observed_valid
        if not np.any(valid):
            return
        x, covariance = features[valid], self._covariance[valid]
        px = np.einsum("nij,nj->ni", covariance, x)
        denominator = self.FORGETTING + np.sum(x * px, axis=1)
        weight = px / denominator[:, None]
        # Score the delayed, measured transition before fitting its label.
        # thermal_kw uses the final observed temperature, so this innovation
        # is a drift correction (K/step) for the implicit thermal equation.
        innovation = delta[valid] - np.sum(self._model[valid] * x, axis=1)
        # Do not make the slow model also fit the disturbance already covered
        # by the previous fast estimate.
        error = np.clip(innovation - self._residual[valid], -3.0, 3.0)
        updated = self._model[valid] + weight * error[:, None]
        self._model[valid] = np.clip(updated, [-2, 0, 0, 0.02], [2, 2, 2, 2])
        covariance = (covariance - weight[:, :, None] * px[:, None, :]) / self.FORGETTING
        self._covariance[valid] = (covariance + covariance.transpose(0, 2, 1)) * 0.5
        self._covariance[valid] += np.eye(4) * 1e-8
        target = np.clip(innovation, -self.RESIDUAL_LIMIT_K, self.RESIDUAL_LIMIT_K)
        self._residual[valid] += self.RESIDUAL_RATE * (target - self._residual[valid])
        # These errors compare forecasts to observations only after labels arrive.
        forecast_error = np.abs(record["prediction"][valid] - observed[valid]).mean()
        persistence = record.get("observation", state)
        persistence_error = np.abs(persistence[valid] - observed[valid]).mean()
        self.prediction_count += 1
        rate = 1.0 / self.prediction_count
        self.prediction_mae += rate * (forecast_error - self.prediction_mae)
        self.persistence_mae += rate * (persistence_error - self.persistence_mae)

    @staticmethod
    def _return_temperature(temperature, flow, areas):
        """Mix extracted zone air by flow; use area weights only with no flow.

        A shared AHU flow cap scales every zone equally, so capped and uncapped
        flows give the same return temperature, as in the simulator.
        """
        total = np.sum(flow, axis=-1)
        fallback = float(np.average(temperature, weights=areas))
        return np.divide(np.sum(flow * temperature, axis=-1), total,
                         out=np.full_like(total, fallback, dtype=float), where=total > 0)

    def _choose_ahu(self, ctrl, group, temperature, outside, water, low, high, max_flow,
                    drift, obs):
        t, free, gain = temperature[group], drift[group], self._model[group, 3]
        reheat_ok = 1.0 if self._allow_reheat else 0.0  # match the suppression applied later
        lo, hi = low[group], high[group]
        # Do not request recovery of a large excursion in a single 5-minute step.
        heating_target = np.minimum(lo, t + 2.0)
        cooling_target = np.maximum(hi, t - 2.0)
        heating_kw = np.maximum(heating_target - t - free, 0.0) / gain
        cooling_kw = np.maximum(t + free - cooling_target, 0.0) / gain
        # Seed allocation with the fully-open flow proportions. Each candidate
        # is evaluated below with its own final damper/pressure-derived flow.
        inside = float(self._return_temperature(t, max_flow, self._areas[group]))
        targets = np.linspace(285.0, 305.0, 6)
        sat = np.repeat(targets, 4)
        optimal_mix = np.clip((targets - outside) / max(inside - outside, 0.01), 0, 0.7)
        recirc = np.column_stack((np.zeros(6), np.full(6, 0.35), np.full(6, 0.7),
                                  optimal_mix)).ravel()
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, sat)
        cool_flow = cooling_kw[None, :] * 1000 / (
            self.AIR_CAPACITY * np.maximum(cooling_target[None, :] - supply[:, None], 0.2))
        warmest = np.minimum(self.MAX_DISCHARGE_K, water)
        heat_flow = heating_kw[None, :] * 1000 / (
            self.AIR_CAPACITY * np.maximum(warmest - heating_target[None, :], 0.2))
        water_capacity = reheat_ok * self.WATER_CAPACITY * np.sqrt(20.0) * np.maximum(water - supply, 0)
        # Beyond this flow the fully open coil cannot lift the stream to its
        # useful discharge temperature: more cold air can reduce net heating.
        useful_heat_flow = water_capacity[:, None] / (
            self.AIR_CAPACITY * np.maximum(warmest - supply[:, None], 0.2))
        heat_flow = np.minimum(heat_flow, useful_heat_flow)
        requested = np.maximum(cool_flow, heat_flow)
        fraction = np.max(requested / max_flow[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * fraction**2,
                           self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        # Heating-dominant static pressure reset: drop fan pressure to 200 Pa floor
        # when no zone in this AHU needs cooling, and open dampers proportionally.
        if not np.any(cooling_kw > 0.0):
            pressure = np.full_like(pressure, self.MIN_PRESSURE)
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        damper = np.clip(requested / (max_flow[None, :] * pressure_ratio[:, None]), 0.1, 1)
        flow = damper * max_flow[None, :] * pressure_ratio[:, None]
        ahu_max = self._read(obs, f"ahs_{ctrl['ahu_id']}_supply_air_flowrate_setpoint",
                             max_flow.sum())
        flow *= np.minimum(1.0, max(0.01, ahu_max) / np.maximum(flow.sum(axis=1), 1e-9))[:, None]
        # Flow depends on the provisional supply used for allocation. Once an
        # actuator candidate exists, recompute its actual mixture and coil
        # limits before predicting comfort and charging cooling/reheat energy.
        returned = self._return_temperature(t, flow, self._areas[group])
        mixed = recirc * returned + (1.0 - recirc) * outside
        supply = np.minimum(mixed, sat)
        water_capacity = reheat_ok * self.WATER_CAPACITY * np.sqrt(20.0) * np.maximum(water - supply, 0)
        conductance = self.AIR_CAPACITY * flow
        wanted = np.maximum(heating_kw[None, :] * 1000
                            + conductance * (heating_target[None, :] - supply[:, None]), 0)
        reheat = np.minimum(wanted, water_capacity[:, None])
        reheat = np.minimum(reheat, conductance * np.maximum(warmest - supply[:, None], 0))
        valve = np.clip(reheat / np.maximum(water_capacity[:, None], 1e-9), 0, 1)
        predicted = (t[None, :] + free[None, :] + gain[None, :] * (
            conductance * supply[:, None] + reheat) / 1000)
        predicted /= 1.0 + gain[None, :] * conductance / 1000
        violation = np.maximum(lo[None, :] - predicted, 0) + np.maximum(predicted - hi[None, :], 0)
        comfort = self.COMFORT_WEIGHT * self._comfort_scale * np.sum(
            violation + self.COMFORT_QUAD * violation**2, axis=1)
        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2 - recirc) / 0.9
        cooling = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0) / 3.5
        cost = comfort + fan + cooling + 0.35 * reheat.sum(axis=1)
        best = int(np.argmin(cost))
        off_prediction = t + free
        off_violation = np.maximum(lo - off_prediction, 0) + np.maximum(off_prediction - hi, 0)
        off_cost = self.COMFORT_WEIGHT * self._comfort_scale * np.sum(
            off_violation + self.COMFORT_QUAD * off_violation**2)
        if off_cost <= cost[best]:
            idle_inside = float(self._return_temperature(t, np.zeros_like(t), self._areas[group]))
            return {"run": False, "flow": np.zeros(len(group)), "supply": idle_inside,
                    "reheat": np.zeros(len(group)), "damper": np.full(len(group), 0.1),
                    "valve": np.zeros(len(group)), "sat": 305.0, "pressure": 0.0,
                    "recirc": 0.7}
        return {"run": True, "flow": flow[best], "supply": supply[best],
                "reheat": reheat[best], "damper": damper[best], "valve": valve[best],
                "sat": sat[best], "pressure": pressure[best], "recirc": recirc[best]}

    def get_action(self, obs):
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        if not self._zone_count:
            return {"continuous_action": continuous, "discrete_action": discrete}
        measured = np.array([self._denormalize_zone_temp(obs[index])
                             for _, index, _ in self._zones])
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
        mean_outside = float(outside.mean())
        self._climate_regime = self._detect_climate(mean_outside)
        temperature = observed.copy()
        if self._history and self.OBSERVATION_DELAY:
            previous = self._history[-1]
            temperature = self._predict(observed, previous["outside"], previous["mass"],
                                        previous["flow"], previous["supply"], previous["reheat"])
        self.last_current_estimate = temperature.copy()
        self._mass_temperature = 0.98 * self._mass_temperature + 0.02 * temperature
        low, high = self._bands(obs, mean_outside)
        self._allow_reheat = self._climate_regime != "TROPICAL_HOT"
        self._comfort_scale = self._occupancy_scale(obs)
        drift = self._drift(temperature, outside, self._mass_temperature)
        water = np.clip(self._read(obs, self._water_sensor, 340.0), 280, 360)
        capacities = np.array([max(0.01, self._read(obs, f"{zone}_supply_air_flowrate_setpoint", 2.0))
                               for zone, _, _ in self._zones])
        flow, supply, reheat = np.zeros(self._zone_count), temperature.copy(), np.zeros(self._zone_count)
        any_heating = False
        for ctrl, group in zip(self.ahu_controllers, self._groups):
            if not len(group):
                continue
            plan = self._choose_ahu(ctrl, group, temperature, float(outside[group].mean()),
                                    water, low, high, capacities[group], drift, obs)
            discrete[ctrl["run_discrete_idx"]] = int(plan["run"])
            flow[group], supply[group], reheat[group] = plan["flow"], plan["supply"], plan["reheat"]
            for key, field, value, bounds in [
                ("temp_idx", "supply_air_temperature_setpoint", plan["sat"], (285, 305)),
                ("pressure_idx", "supply_air_static_pressure_setpoint", plan["pressure"], (0, 2000)),
                ("recirc_idx", "recirculation_percentage_command", plan["recirc"], (0, 1)),
            ]:
                index = ctrl.get(key)
                if index is not None:
                    continuous[index] = self._encode(f"{ctrl['ahu_id']}_{field}", value, *bounds)
            for j, zone_index in enumerate(group):
                zone, _, actions = self._zones[zone_index]
                for field, value in [("supply_air_damper_percentage_command", plan["damper"][j]),
                                     ("reheat_valve_percentage_command", plan["valve"][j])]:
                    index = actions.get(field)
                    if index is not None:
                        continuous[index] = self._encode(f"{zone}_{field}", value, 0, 1)
            # A group can need reheat even when its hottest zone drives cooling.
            any_heating |= bool(plan["run"] and (np.any(plan["valve"] > 1e-6)
                                                 or np.any(temperature[group] + drift[group] < low[group])))

        # Climate-aware heating suppression & minimum pump differential pressure.
        if self._climate_regime == "TROPICAL_HOT":
            any_heating = False
            reheat[:] = 0.0
            pressure_water = 0.0
            valves = np.zeros(self._zone_count)
        elif any_heating:
            valve_need = reheat / (self.WATER_CAPACITY * np.maximum(water - supply, 1.0))
            pressure_water = float(np.clip(np.max(valve_need) ** 2 * 1.05, 0.0, 20.0))
            if pressure_water > 1e-8:
                valves = np.clip(valve_need / np.sqrt(pressure_water), 0.0, 1.0)
            else:
                valves = np.zeros(self._zone_count)
                any_heating = False
        else:
            pressure_water = 0.0
            valves = np.zeros(self._zone_count)

        for zone_index, (zone, _, actions) in enumerate(self._zones):
            index = actions.get("reheat_valve_percentage_command")
            if index is not None:
                continuous[index] = self._encode(f"{zone}_reheat_valve_percentage_command", valves[zone_index], 0, 1)

        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = self._encode("supply_water_temperature_setpoint",
                                                          345.0 if any_heating else 310.0, 310, 350)
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = self._encode("differential_pressure_setpoint",
                                                              pressure_water if any_heating else 0.0, 0, 20)
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = int(any_heating)
        prediction = self._predict(temperature, outside, self._mass_temperature, flow, supply, reheat)
        self.last_prediction = prediction.copy()
        self._history.append({"temperature": temperature.copy(), "observation": observed.copy(),
                              "outside": outside.copy(),
                              "mass": self._mass_temperature.copy(), "flow": flow,
                              "supply": supply, "reheat": reheat, "prediction": prediction,
                              "valid": valid.copy()})
        self._last_observed = observed.copy()
        self._last_observed_valid = valid.copy()
        self._step += 1
        return {"continuous_action": continuous, "discrete_action": discrete}

    def diagnostics(self):
        return {"zones": self._zone_count, "steps": self._step,
                "prediction_horizon_steps": 1,
                "labeled_predictions": self.prediction_count,
                "forecast_mae_K": float(self.prediction_mae), "persistence_mae_K": float(self.persistence_mae),
                "mean_residual_K_per_step": float(self._residual.mean())
                if self._zone_count else 0.0,
                "mean_abs_residual_K_per_step": float(np.abs(self._residual).mean())
                if self._zone_count else 0.0,
                "mean_thermal_gain_K_per_kW_step": float(self._model[:, 3].mean())
                if self._zone_count else 0.0}