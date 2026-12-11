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
    USE_CLIMATE_REGIME = True
    HOT_REHEAT_RESERVE_K = 0.1
    SAT_STEP_K = 0.5
    WATER_TARGET_RESERVE_K = 2.0
    WATER_CAPACITY_HEADROOM = 0.95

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

    def _detect_climate(self, outside_temp):
        """Classify the last day of observations; require two hours of data."""
        self._outdoor_history.append(float(outside_temp))
        if not self.USE_CLIMATE_REGIME:
            return "MILD_SWING"
        if len(self._outdoor_history) < 24:
            return self._climate_regime
        temperatures = np.asarray(self._outdoor_history)
        if temperatures.min() > 291.15 and temperatures.mean() > 294.15:
            return "TROPICAL_HOT"
        if temperatures.min() < 265.15:
            return "ARCTIC_COLD"
        return "MILD_SWING"

    def _reheat_allowed(self, temperature, drift, low):
        """In hot weather, reserve reheat for zones near their lower bound."""
        if self._climate_regime != "TROPICAL_HOT":
            return np.ones_like(temperature, dtype=bool)
        return np.minimum(temperature, temperature + drift) < low + self.HOT_REHEAT_RESERVE_K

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

    def _water_command(self, field, value, low, high):
        """Round upward in float32, then decode the command actually sent."""
        bounds = self._action_bounds.get(field)
        if bounds:
            low, high = bounds["min_native_value"], bounds["max_native_value"]
        encoded = np.float32(self._encode(field, value, low, high))
        decoded = low + (float(encoded) + 1.0) * (high - low) / 2.0
        if decoded < np.clip(value, low, high) and encoded < 1.0:
            encoded = np.nextafter(encoded, np.float32(1.0))
            decoded = low + (float(encoded) + 1.0) * (high - low) / 2.0
        return encoded, decoded

    def _water_allocation(self, water, supply, flow, reheat):
        """Reset pump pressure while preserving each coil's planned water flow."""
        capacity = self.WATER_CAPACITY * np.maximum(water - supply, 0.0)
        product = np.divide(reheat, capacity, out=np.zeros_like(reheat), where=capacity > 0)
        product = np.clip(product, 0.0, np.sqrt(20.0))
        pressure = min(20.0, float(np.max(product)) ** 2 * 1.00001)
        if self.water_pressure_idx is None:
            pressure = 20.0
        pressure_command, pressure = self._water_command(
            "differential_pressure_setpoint", pressure, 0, 20)
        valves = product / np.sqrt(pressure) if pressure > 0 else np.zeros_like(product)
        commands, actual_valves = [], []
        for (zone, _, actions), valve in zip(self._zones, valves):
            if actions.get("reheat_valve_percentage_command") is None:
                valve = 0.0
            command, actual = self._water_command(f"{zone}_reheat_valve_percentage_command", valve, 0, 1)
            commands.append(command)
            actual_valves.append(actual)
        delivered = capacity * np.sqrt(pressure) * np.asarray(actual_valves)
        delivered = np.minimum(delivered, self.AIR_CAPACITY * flow
                               * np.maximum(np.minimum(self.MAX_DISCHARGE_K, water) - supply, 0))
        return pressure_command, np.asarray(commands), delivered

    def _required_water_target(self, temperature, drift, low, flow, supply, reheat, capacities):
        """Include unmet recovery load, rather than only the water-limited heat."""
        allowed = self._reheat_allowed(temperature, drift, low) & (flow > 0)
        target = np.minimum(low, temperature + 2.0)
        need = np.maximum(target - temperature - drift, 0) * 1000 / self._model[:, 3]
        desired_flow = need / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - target, 0.2))
        conductance = self.AIR_CAPACITY * np.maximum(flow, np.minimum(desired_flow, capacities))
        wanted = np.maximum(need + conductance * (target - supply), 0)
        wanted = np.minimum(wanted, conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0))
        wanted = np.where(allowed, np.maximum(wanted, reheat), 0)
        active = wanted > 1e-6
        if not np.any(active):
            return 310.0
        required = supply + wanted / (self.WATER_CAPACITY * np.sqrt(20.0)
                                     * self.WATER_CAPACITY_HEADROOM)
        return float(np.clip(np.max(required[active]) + self.WATER_TARGET_RESERVE_K, 320, 350))

    def _bands(self, obs):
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
        low, high = np.asarray(low), np.asarray(high)
        if soon and not now:
            # Keep minutes: the inherited schedule helper rounds down to hours.
            angle = np.arctan2(obs[self.hod_sin_index], obs[self.hod_cos_index])
            precise_hour = float((24.0 * angle / (2.0 * np.pi)) % 24.0)
            remaining = (self.morning_start_hour - precise_hour) % 24.0
            progress = float(np.clip(1.0 - remaining / self.PRECONDITION_HOURS, 0.0, 1.0))
            eco_low, eco_high = self.eco_temp_window
            comfort_low, comfort_high = self.comfort_temp_window
            low = np.full_like(low, eco_low + progress * (comfort_low - eco_low), dtype=float)
            high = np.full_like(high, eco_high + progress * (comfort_high - eco_high), dtype=float)
        margin = np.minimum(0.1, (high - low) * 0.2)
        return low + margin, high - margin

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
        lo, hi = low[group], high[group]
        reheat_allowed = self._reheat_allowed(t, free, lo)
        # Do not request recovery of a large excursion in a single 5-minute step.
        heating_target = np.minimum(lo, t + 2.0)
        cooling_target = np.maximum(hi, t - 2.0)
        heating_kw = np.maximum(heating_target - t - free, 0.0) / gain
        cooling_kw = np.maximum(t + free - cooling_target, 0.0) / gain
        # Seed allocation with the fully-open flow proportions. Each candidate
        # is evaluated below with its own final damper/pressure-derived flow.
        inside = float(self._return_temperature(t, max_flow, self._areas[group]))
        targets = np.arange(285.0, 305.0 + self.SAT_STEP_K / 2, self.SAT_STEP_K)
        sat = np.repeat(targets, 4)
        optimal_mix = np.clip((targets - outside) / max(inside - outside, 0.01), 0, 0.7)
        recirc = np.column_stack((np.zeros(len(targets)), np.full(len(targets), 0.35), np.full(len(targets), 0.7),
                                  optimal_mix)).ravel()
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, sat)
        cool_flow = cooling_kw[None, :] * 1000 / (
            self.AIR_CAPACITY * np.maximum(cooling_target[None, :] - supply[:, None], 0.2))
        warmest = np.minimum(self.MAX_DISCHARGE_K, water)
        heat_flow = heating_kw[None, :] * 1000 / (
            self.AIR_CAPACITY * np.maximum(warmest - heating_target[None, :], 0.2))
        water_capacity = self.WATER_CAPACITY * np.sqrt(20.0) * np.maximum(water - supply, 0)
        # Beyond this flow the fully open coil cannot lift the stream to its
        # useful discharge temperature: more cold air can reduce net heating.
        useful_heat_flow = water_capacity[:, None] / (
            self.AIR_CAPACITY * np.maximum(warmest - supply[:, None], 0.2))
        heat_flow = np.minimum(heat_flow, useful_heat_flow)
        heat_flow = np.where(reheat_allowed[None, :], heat_flow, 0.0)
        requested = np.maximum(cool_flow, heat_flow)
        fraction = np.max(requested / max_flow[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * fraction**2,
                           self.MIN_PRESSURE, self.DESIGN_PRESSURE)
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
        water_capacity = self.WATER_CAPACITY * np.sqrt(20.0) * np.maximum(water - supply, 0)
        conductance = self.AIR_CAPACITY * flow
        wanted = np.maximum(heating_kw[None, :] * 1000
                            + conductance * (heating_target[None, :] - supply[:, None]), 0)
        wanted = np.where(reheat_allowed[None, :], wanted, 0.0)
        reheat = np.minimum(wanted, water_capacity[:, None])
        reheat = np.minimum(reheat, conductance * np.maximum(warmest - supply[:, None], 0))
        valve = np.clip(reheat / np.maximum(water_capacity[:, None], 1e-9), 0, 1)
        predicted = (t[None, :] + free[None, :] + gain[None, :] * (
            conductance * supply[:, None] + reheat) / 1000)
        predicted /= 1.0 + gain[None, :] * conductance / 1000
        violation = np.maximum(lo[None, :] - predicted, 0) + np.maximum(predicted - hi[None, :], 0)
        comfort = self.COMFORT_WEIGHT * np.sum(violation + 2 * violation**2, axis=1)
        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2 - recirc) / 0.9
        cooling = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0) / 3.5
        cost = comfort + fan + cooling + 2 * reheat.sum(axis=1)
        best = int(np.argmin(cost))
        off_prediction = t + free
        off_violation = np.maximum(lo - off_prediction, 0) + np.maximum(off_prediction - hi, 0)
        off_cost = self.COMFORT_WEIGHT * np.sum(off_violation + 2 * off_violation**2)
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
        self._climate_regime = self._detect_climate(float(outside.mean()))
        temperature = observed.copy()
        if self._history and self.OBSERVATION_DELAY:
            previous = self._history[-1]
            temperature = self._predict(observed, previous["outside"], previous["mass"],
                                        previous["flow"], previous["supply"], previous["reheat"])
        self.last_current_estimate = temperature.copy()
        self._mass_temperature = 0.98 * self._mass_temperature + 0.02 * temperature
        low, high = self._bands(obs)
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
                for field, value in [("supply_air_damper_percentage_command", plan["damper"][j])]:
                    index = actions.get(field)
                    if index is not None:
                        continuous[index] = self._encode(f"{zone}_{field}", value, 0, 1)
            # A group can need reheat even when its hottest zone drives cooling.
            any_heating |= bool(plan["run"] and (np.any(plan["valve"] > 1e-6)
                                                 or np.any(
                                                     self._reheat_allowed(temperature[group], drift[group], low[group])
                                                     & (temperature[group] + drift[group] < low[group]))))
        water_target = self._required_water_target(temperature, drift, low, flow, supply, reheat, capacities)
        pressure_command, valve_commands, reheat = self._water_allocation(water, supply, flow, reheat)
        for (_, _, actions), command in zip(self._zones, valve_commands):
            index = actions.get("reheat_valve_percentage_command")
            if index is not None:
                continuous[index] = command
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = self._encode("supply_water_temperature_setpoint",
                                                          water_target if any_heating else 310.0, 310, 350)
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = pressure_command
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
