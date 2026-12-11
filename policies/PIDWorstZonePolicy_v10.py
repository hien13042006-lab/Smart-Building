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
    COV_MAX_NORM = 10.0
    RESIDUAL_RATE = 0.2  # Fast disturbance estimate, separate from RLS.
    RESIDUAL_LIMIT_K = 1.0  # Maximum drift correction in K per step.
    PRECONDITION_HOURS = 1.0
    USE_CLIMATE_REGIME = True
    HOT_REHEAT_RESERVE_K = 0.1
    SAT_STEP_K = 0.5
    WATER_TARGET_RESERVE_K = 2.0
    WATER_CAPACITY_HEADROOM = 0.95
    EMPTY_CONFIRMATION_HOURS = 2.0
    STABLE_ERROR_THRESHOLD_K = 0.02
    RECIRCULATION_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7)
    REHEAT_WEIGHT = 2.0
    BASE_GAS_COST_RATIO = 0.48

    # Exact sbsim electricity/gas tariff & carbon schedule constants.
    WEEKDAY_ELEC_CENTS = (
        16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
        18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
        20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
        16.0, 16.0, 16.0, 16.0, 16.0,
    )
    WEEKEND_ELEC_CENTS = 16.0
    ELEC_CARBON_KG_PER_MWH = (
        88.19666493, 87.79190866, 87.87607686, 87.83054163,
        88.00279618, 88.19648183, 89.70663283, 93.97947901,
        98.85868291, 100.7853521, 101.3866866, 101.7795612,
        102.5919168, 103.4403736, 104.1380294, 104.7359292,
        102.0714466, 97.04226176, 93.57895651, 92.46355045,
        91.72914657, 90.69209747, 89.76552213, 88.99950995,
    )
    GAS_PRICE_USD_PER_KWH = 7.7 / 293.07107
    GAS_CARBON_KG_PER_MWH = 53.12 / 293.07107 * 1000.0
    MAX_ELEC_PER_AHU = 80000.0
    MAX_GAS_PER_AHU = 205000.0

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
        self._areas, self._ua, self._adjacency = self._extract_geometry(
            building_meta_data.get("zone_map")
        )
        self._water_sensor = next(
            (i for name, i in self._fields.items() if name.endswith("supply_water_temperature_sensor")),
            None,
        )
        self.reset()

    def reset(self):
        super().reset()
        n = getattr(self, "_zone_count", 0)
        self._history = deque(maxlen=self.OBSERVATION_DELAY + 1)
        self._mass_temperature = None
        self._last_observed = None
        self._last_observed_valid = None
        self._residual = np.zeros(n)
        self._gain_prior = np.full(n, 0.4, dtype=float)
        self._model = np.zeros((n, 6), dtype=float)
        if n:
            # Geometric prior for 300 s of effective air/fabric heat capacity.
            capacity = 7000.0 * self._areas + 15000.0 * np.sqrt(self._areas)
            self._gain_prior = np.clip(300000.0 / capacity, 0.05, 1.5)
            self._model[:, 0] = self._gain_prior * self._areas * 2.0 / 1000.0
            self._model[:, 1] = np.clip(self._gain_prior * self._ua * 20.0 / 1000.0, 0.01, 1.5)
            self._model[:, 2] = 0.25
            self._model[:, 3] = 0.08
            self._model[:, 4] = np.clip(self._gain_prior * self._areas * 8.0 / 1000.0, 0.0, 0.5)
            self._model[:, 5] = self._gain_prior.copy()
        self._covariance = np.tile(
            np.diag([0.15, 0.20, 0.15, 0.15, 0.15, 0.02]), (n, 1, 1)
        )
        self.prediction_mae = 0.0
        self.persistence_mae = 0.0
        self.prediction_count = 0
        self.last_prediction = np.zeros(n)
        self.last_current_estimate = np.zeros(n)
        self._step = 0
        self._outdoor_history = deque(maxlen=288)
        self._climate_regime = "MILD_SWING"
        self._zone_error = np.full(n, 0.08)

    def _extract_geometry(self, zone_map):
        """Extract zone areas, exterior UA estimates, and shared-wall adjacency."""
        n = self._zone_count
        areas = np.full(n, 60.0, dtype=float)
        ua = np.full(n, 18.0, dtype=float)
        adj = np.zeros((n, n), dtype=float)

        def _group_fallback():
            mat = np.zeros((n, n), dtype=float)
            for grp in self._groups:
                if len(grp) > 1:
                    w = areas[grp]
                    w_sum = float(np.sum(w))
                    w_norm = w / w_sum if w_sum > 0 else np.full_like(w, 1.0 / len(grp))
                    for idx in grp:
                        mat[idx, grp] = w_norm
                        mat[idx, idx] = 0.0
                        s = mat[idx].sum()
                        if s > 0:
                            mat[idx] /= s
            return mat

        if n == 0 or zone_map is None or np.asarray(zone_map).ndim != 2:
            return areas, ua, _group_fallback()

        grid = np.asarray(zone_map)
        if grid.size > 5_000_000:
            return areas, ua, _group_fallback()

        labels, count = ndimage.label(grid == 0)
        if count != n:
            return areas, ua, _group_fallback()

        counts = np.bincount(labels.ravel())[1:]
        comp_to_zone = np.full(count + 1, -1, dtype=int)
        for i, (vav_id, _, _) in enumerate(self._zones):
            match = re.search(r"(\d+)$", vav_id)
            index = int(match.group(1)) - 1 if match else i
            if 0 <= index < count:
                areas[i] = max(1.0, counts[index] * 0.04)
                comp_to_zone[index + 1] = i

        ext_edges = np.zeros(n, dtype=float)
        zone_grid = comp_to_zone[labels]
        h, w = grid.shape
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r0, r1 = max(0, -dr), min(h, h - dr)
            c0, c1 = max(0, -dc), min(w, w - dc)
            src = zone_grid[r0:r1, c0:c1]
            dst_g = grid[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            valid_src = src >= 0

            ext_hit = valid_src & (dst_g == 2)
            if np.any(ext_hit):
                np.add.at(ext_edges, src[ext_hit], 1.0)

            r0_2, r1_2 = max(0, -2 * dr), min(h, h - 2 * dr)
            c0_2, c1_2 = max(0, -2 * dc), min(w, w - 2 * dc)
            if r1_2 > r0_2 and c1_2 > c0_2:
                src2 = zone_grid[r0_2:r1_2, c0_2:c1_2]
                mid2 = grid[r0_2 + dr:r1_2 + dr, c0_2 + dc:c1_2 + dc]
                far_g = grid[r0_2 + 2 * dr:r1_2 + 2 * dr, c0_2 + 2 * dc:c1_2 + 2 * dc]
                far_z = zone_grid[r0_2 + 2 * dr:r1_2 + 2 * dr, c0_2 + 2 * dc:c1_2 + 2 * dc]

                wall_ext = (src2 >= 0) & (mid2 == 1) & (far_g == 2)
                if np.any(wall_ext):
                    np.add.at(ext_edges, src2[wall_ext], 1.0)

                shared = (src2 >= 0) & (mid2 == 1) & (far_z >= 0) & (src2 != far_z)
                if np.any(shared):
                    np.add.at(adj, (src2[shared], far_z[shared]), 1.0)

        for i in range(n):
            if ext_edges[i] > 0:
                ua[i] = max(0.5, ext_edges[i] * 0.2 * 3.0 * 1.3)
            row_sum = adj[i].sum()
            if row_sum > 0:
                adj[i] /= row_sum

        isolated = adj.sum(axis=1) <= 0
        if np.any(isolated):
            fb = _group_fallback()
            adj[isolated] = fb[isolated]

        return areas, ua, adj

    def _neighbor_temperature(self, temperature):
        if self._zone_count == 0:
            return temperature
        row_has = self._adjacency.sum(axis=1) > 0
        nbr = self._adjacency @ temperature
        return np.where(row_has, nbr, temperature)

    def _gas_cost_ratio(self, obs) -> float:
        hour, day = self._get_hour_and_day(obs)
        h = int(hour) % 24
        elec_price = (self.WEEKDAY_ELEC_CENTS[h] if day < 5 else self.WEEKEND_ELEC_CENTS) / 100.0
        elec_carbon = self.ELEC_CARBON_KG_PER_MWH[h]
        cost_denom = self.MAX_ELEC_PER_AHU * elec_price + self.MAX_GAS_PER_AHU * self.GAS_PRICE_USD_PER_KWH
        carb_denom = self.MAX_ELEC_PER_AHU * elec_carbon + self.MAX_GAS_PER_AHU * self.GAS_CARBON_KG_PER_MWH
        w_elec = elec_price / cost_denom + elec_carbon / carb_denom
        w_gas = self.GAS_PRICE_USD_PER_KWH / cost_denom + self.GAS_CARBON_KG_PER_MWH / carb_denom
        return float(w_gas / max(w_elec, 1e-12))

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
        matches = [
            (key, stats)
            for key, stats in self.observation_normalization_metadata.items()
            if name == key or name.endswith("_" + key)
        ]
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
            "differential_pressure_setpoint", pressure, 0, 20
        )
        valves = product / np.sqrt(pressure) if pressure > 0 else np.zeros_like(product)
        commands, actual_valves = [], []
        for (zone, _, actions), valve in zip(self._zones, valves):
            if actions.get("reheat_valve_percentage_command") is None:
                valve = 0.0
            command, actual = self._water_command(
                f"{zone}_reheat_valve_percentage_command", valve, 0, 1
            )
            commands.append(command)
            actual_valves.append(actual)
        delivered = capacity * np.sqrt(pressure) * np.asarray(actual_valves)
        delivered = np.minimum(
            delivered,
            self.AIR_CAPACITY * flow * np.maximum(np.minimum(self.MAX_DISCHARGE_K, water) - supply, 0),
        )
        return pressure_command, np.asarray(commands), delivered

    def _required_water_target(self, temperature, drift, low, flow, supply, reheat, capacities):
        """Include unmet recovery load, rather than only the water-limited heat."""
        allowed = self._reheat_allowed(temperature, drift, low) & (flow > 0)
        target = np.minimum(low, temperature + 2.0)
        need = np.maximum(target - temperature - drift, 0) * 1000 / self._model[:, 5]
        desired_flow = need / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - target, 0.2))
        conductance = self.AIR_CAPACITY * np.maximum(flow, np.minimum(desired_flow, capacities))
        wanted = np.maximum(need + conductance * (target - supply), 0)
        wanted = np.minimum(wanted, conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0))
        wanted = np.where(allowed, np.maximum(wanted, reheat), 0)
        active = wanted > 1e-6
        if not np.any(active):
            return 310.0
        required = supply + wanted / (
            self.WATER_CAPACITY * np.sqrt(20.0) * self.WATER_CAPACITY_HEADROOM
        )
        return float(np.clip(np.max(required[active]) + self.WATER_TARGET_RESERVE_K, 320, 350))

    def _float_hour(self, obs) -> float:
        """Continuous hour of day in [0, 24) from cyclic sin/cos features."""
        angle = float(np.arctan2(obs[self.hod_sin_index], obs[self.hod_cos_index]))
        if angle < 0.0:
            angle += 2.0 * np.pi
        return 24.0 * angle / (2.0 * np.pi)

    def _detect_climate(self, outside_temp: float) -> str:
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

    def _bands(self, obs):
        hour, day = self._get_hour_and_day(obs)
        f_hour = self._float_hour(obs)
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

        empty_day = False
        if now and "num_occupants" in self._fields:
            occupants = self._read(obs, "num_occupants", 1.0)
            elapsed = (f_hour - self.morning_start_hour) % 24.0
            scheduled_duration = (self.evening_start_hour - self.morning_start_hour) % 24.0
            if np.isfinite(occupants) and occupants == 0.0 and self.EMPTY_CONFIRMATION_HOURS <= elapsed < scheduled_duration:
                eco_lo, eco_hi = self.eco_temp_window
                low = np.full(self._zone_count, float(eco_lo), dtype=float)
                high = np.full(self._zone_count, float(eco_hi), dtype=float)
                empty_day = True

        if soon and not now:
            remaining = max(0.0, (self.morning_start_hour - f_hour) % 24.0)
            progress = float(np.clip(1.0 - remaining / max(0.1, self.PRECONDITION_HOURS), 0.0, 1.0))
            eco_lo, eco_hi = self.eco_temp_window
            com_lo, com_hi = self.comfort_temp_window
            low = np.full_like(low, eco_lo + progress * (com_lo - eco_lo), dtype=float)
            high = np.full_like(high, eco_hi + progress * (com_hi - eco_hi), dtype=float)

        margin = np.minimum(0.1, (high - low) * 0.2)
        if now and not empty_day and self.prediction_count >= 24:
            stable = np.isfinite(self._zone_error) & (self._zone_error <= self.STABLE_ERROR_THRESHOLD_K)
            reserve = np.clip(0.5 * (self._zone_error - 0.08), 0.0, 0.15)
            margin = np.where(stable, margin * 0.5, margin + reserve)
            margin = np.minimum(margin, (high - low) * 0.25)

        return low + margin, high - margin, bool(now)

    def _features(self, temperature, outside, mass, mode):
        nbr = self._neighbor_temperature(temperature)
        return np.column_stack((
            np.ones_like(temperature),
            np.clip((outside - temperature) / 20.0, -5, 5),
            np.clip((mass - temperature) / 5.0, -5, 5),
            np.clip((nbr - temperature) / 5.0, -5, 5),
            np.full_like(temperature, float(mode)),
        ))

    def _drift(self, temperature, outside, mass, mode):
        features = self._features(temperature, outside, mass, mode)
        return np.clip(np.sum(features * self._model[:, :5], axis=1) + self._residual, -5.0, 5.0)

    def _predict(self, temperature, outside, mass, mode, flow, supply, reheat):
        drift = self._drift(temperature, outside, mass, mode)
        gain = self._model[:, 5]
        conductance = self.AIR_CAPACITY * flow / 1000.0
        result = temperature + drift + gain * (conductance * supply + reheat / 1000.0)
        result /= 1.0 + gain * conductance
        return np.clip(result, temperature - 10.0, temperature + 10.0)

    @staticmethod
    def _cap_covariance(cov, max_norm):
        row_norm = np.max(np.sum(np.abs(cov), axis=2), axis=1)
        scale = np.minimum(1.0, max_norm / np.maximum(row_norm, 1e-12))
        return cov * scale[:, None, None]

    def _learn(self, observed, valid):
        if len(self._history) <= self.OBSERVATION_DELAY:
            return
        record = self._history[-(self.OBSERVATION_DELAY + 1)]
        # The prior observation is the measured start of the transition once
        # its delayed label arrives. Do not train against our own state estimate.
        state = self._last_observed if self._last_observed is not None else record["temperature"]
        thermal_kw = (
            self.AIR_CAPACITY * record["flow"] * (record["supply"] - observed) + record["reheat"]
        ) / 1000.0
        features = np.column_stack((
            self._features(state, record["outside"], record["mass"], record["mode"]),
            np.clip(thermal_kw, -100.0, 100.0),
        ))
        delta = observed - state
        valid = valid & record["valid"] & (np.abs(delta) < 15.0)
        if self._last_observed_valid is not None:
            valid &= self._last_observed_valid
        if not np.any(valid):
            return
        x = features[valid]
        covariance = self._cap_covariance(self._covariance[valid], self.COV_MAX_NORM)
        px = np.einsum("nij,nj->ni", covariance, x)
        denominator = self.FORGETTING + np.sum(x * px, axis=1)
        weight = px / np.maximum(denominator[:, None], 1e-9)
        # Score the delayed, measured transition before fitting its label.
        # thermal_kw uses the final observed temperature, so this innovation
        # is a drift correction (K/step) for the implicit thermal equation.
        innovation = delta[valid] - np.sum(self._model[valid] * x, axis=1)
        # Do not make the slow model also fit the disturbance already covered
        # by the previous fast estimate.
        error = np.clip(innovation - self._residual[valid], -3.0, 3.0)
        updated = self._model[valid] + weight * error[:, None]
        lower = np.zeros_like(updated)
        upper = np.ones_like(updated) * np.array([2.0, 4.0, 2.0, 1.5, 2.0, 1.0])
        lower[:, 0] = -2.0
        lower[:, 5] = np.maximum(0.02, 0.35 * self._gain_prior[valid])
        upper[:, 5] = np.minimum(2.0, 2.5 * self._gain_prior[valid])
        self._model[valid] = np.clip(updated, lower, upper)
        covariance = (covariance - weight[:, :, None] * px[:, None, :]) / self.FORGETTING
        self._covariance[valid] = (covariance + covariance.transpose(0, 2, 1)) * 0.5
        self._covariance[valid] += np.eye(6) * 1e-8
        target = np.clip(innovation, -self.RESIDUAL_LIMIT_K, self.RESIDUAL_LIMIT_K)
        self._residual[valid] += self.RESIDUAL_RATE * (target - self._residual[valid])
        # These errors compare forecasts to observations only after labels arrive.
        zone_err = np.abs(record["prediction"][valid] - observed[valid])
        self._zone_error[valid] = 0.94 * self._zone_error[valid] + 0.06 * np.minimum(zone_err, 2.0)
        forecast_error = zone_err.mean()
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
        return np.divide(
            np.sum(flow * temperature, axis=-1),
            total,
            out=np.full_like(total, fallback, dtype=float),
            where=total > 0,
        )

    def _choose_ahu(self, ctrl, group, temperature, outside, water, low, high, max_flow, drift, obs):
        t, free, gain = temperature[group], drift[group], self._model[group, 5]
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
        targets = np.concatenate((
            np.arange(285.0, 305.0 + self.SAT_STEP_K / 2, self.SAT_STEP_K),
            [float(np.clip(np.min(hi) - 1.5, 285.0, 305.0))],
        ))
        n_t = len(targets)
        n_r = len(self.RECIRCULATION_GRID) + 1
        sat = np.repeat(targets, n_r)
        if inside > outside + 0.01:
            optimal_mix = np.clip((targets - outside) / (inside - outside), 0.0, self.MAX_RECIRCULATION)
        else:
            optimal_mix = np.full(n_t, self.MAX_RECIRCULATION)
        recirc_cols = [np.full(n_t, r) for r in self.RECIRCULATION_GRID] + [optimal_mix]
        recirc = np.column_stack(recirc_cols).ravel()
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, sat)
        cool_flow = cooling_kw[None, :] * 1000 / (
            self.AIR_CAPACITY * np.maximum(cooling_target[None, :] - supply[:, None], 0.2)
        )
        warmest = np.minimum(self.MAX_DISCHARGE_K, water)
        heat_flow = heating_kw[None, :] * 1000 / (
            self.AIR_CAPACITY * np.maximum(warmest - heating_target[None, :], 0.2)
        )
        water_capacity = self.WATER_CAPACITY * np.sqrt(20.0) * np.maximum(water - supply, 0)
        # Beyond this flow the fully open coil cannot lift the stream to its
        # useful discharge temperature: more cold air can reduce net heating.
        useful_heat_flow = water_capacity[:, None] / (
            self.AIR_CAPACITY * np.maximum(warmest - supply[:, None], 0.2)
        )
        heat_flow = np.minimum(heat_flow, useful_heat_flow)
        heat_flow = np.where(reheat_allowed[None, :], heat_flow, 0.0)
        requested = np.maximum(cool_flow, heat_flow)
        fraction = np.max(requested / max_flow[None, :], axis=1)
        pressure = np.clip(
            self.DESIGN_PRESSURE * fraction ** 2,
            self.MIN_PRESSURE,
            self.DESIGN_PRESSURE,
        )
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        damper = np.clip(requested / (max_flow[None, :] * pressure_ratio[:, None]), 0.1, 1)
        flow = damper * max_flow[None, :] * pressure_ratio[:, None]
        ahu_max = self._read(obs, f"ahs_{ctrl['ahu_id']}_supply_air_flowrate_setpoint", max_flow.sum())
        flow *= np.minimum(1.0, max(0.01, ahu_max) / np.maximum(flow.sum(axis=1), 1e-9))[:, None]
        # Flow depends on the provisional supply used for allocation. Once an
        # actuator candidate exists, recompute its actual mixture and coil
        # limits before predicting comfort and charging cooling/reheat energy.
        returned = self._return_temperature(t, flow, self._areas[group])
        mixed = recirc * returned + (1.0 - recirc) * outside
        supply = np.minimum(mixed, sat)
        water_capacity = self.WATER_CAPACITY * np.sqrt(20.0) * np.maximum(water - supply, 0)
        conductance = self.AIR_CAPACITY * flow
        wanted = np.maximum(
            heating_kw[None, :] * 1000 + conductance * (heating_target[None, :] - supply[:, None]),
            0,
        )
        wanted = np.where(reheat_allowed[None, :], wanted, 0.0)
        reheat = np.minimum(wanted, water_capacity[:, None])
        reheat = np.minimum(reheat, conductance * np.maximum(warmest - supply[:, None], 0))
        valve = np.clip(reheat / np.maximum(water_capacity[:, None], 1e-9), 0, 1)
        predicted = (
            t[None, :] + free[None, :] + gain[None, :] * (conductance * supply[:, None] + reheat) / 1000
        )
        predicted /= 1.0 + gain[None, :] * conductance / 1000
        violation = np.maximum(lo[None, :] - predicted, 0) + np.maximum(predicted - hi[None, :], 0)
        comfort = self.COMFORT_WEIGHT * np.sum(violation + 2 * violation ** 2, axis=1)
        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2 - recirc) / 0.9
        cooling = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0) / 3.5
        dt_water = np.maximum(water - supply[:, None], 1.0)
        valve_need = reheat / (self.WATER_CAPACITY * dt_water)
        p_bar = np.clip(np.max(valve_need, axis=1) ** 2, 0.0, 20.0)
        water_flow_m3s = np.sum(reheat / (4180.0 * 1000.0 * dt_water), axis=1)
        pump_elec = water_flow_m3s * p_bar * 100000.0 / 0.98
        gas_weight = self.REHEAT_WEIGHT * float(
            np.clip(self._gas_cost_ratio(obs) / self.BASE_GAS_COST_RATIO, 0.85, 1.15)
        )
        cost = comfort + fan + cooling + pump_elec + gas_weight * reheat.sum(axis=1)
        best = int(np.argmin(cost))
        off_prediction = t + free
        off_violation = np.maximum(lo - off_prediction, 0) + np.maximum(off_prediction - hi, 0)
        off_cost = self.COMFORT_WEIGHT * np.sum(off_violation + 2 * off_violation ** 2)
        if off_cost <= cost[best]:
            idle_inside = float(self._return_temperature(t, np.zeros_like(t), self._areas[group]))
            return {
                "run": False,
                "flow": np.zeros(len(group)),
                "supply": idle_inside,
                "reheat": np.zeros(len(group)),
                "damper": np.full(len(group), 0.1),
                "valve": np.zeros(len(group)),
                "sat": 305.0,
                "pressure": 0.0,
                "recirc": 0.7,
            }
        return {
            "run": True,
            "flow": flow[best],
            "supply": supply[best],
            "reheat": reheat[best],
            "damper": damper[best],
            "valve": valve[best],
            "sat": sat[best],
            "pressure": pressure[best],
            "recirc": recirc[best],
        }

    def get_action(self, obs):
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        if not self._zone_count:
            return {"continuous_action": continuous, "discrete_action": discrete}
        measured = np.array([self._denormalize_zone_temp(obs[index]) for _, index, _ in self._zones])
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
            temperature = self._predict(
                observed,
                previous["outside"],
                previous["mass"],
                previous["mode"],
                previous["flow"],
                previous["supply"],
                previous["reheat"],
            )
        self.last_current_estimate = temperature.copy()
        self._mass_temperature = 0.98 * self._mass_temperature + 0.02 * temperature
        low, high, active_mode = self._bands(obs)
        drift = self._drift(temperature, outside, self._mass_temperature, active_mode)
        water = np.clip(self._read(obs, self._water_sensor, 340.0), 280, 360)
        capacities = np.array([
            max(0.01, self._read(obs, f"{zone}_supply_air_flowrate_setpoint", 2.0))
            for zone, _, _ in self._zones
        ])
        flow, supply, reheat = np.zeros(self._zone_count), temperature.copy(), np.zeros(self._zone_count)
        any_heating = False
        for ctrl, group in zip(self.ahu_controllers, self._groups):
            if not len(group):
                continue
            plan = self._choose_ahu(
                ctrl, group, temperature, float(outside[group].mean()),
                water, low, high, capacities[group], drift, obs,
            )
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
                index = actions.get("supply_air_damper_percentage_command")
                if index is not None:
                    continuous[index] = self._encode(
                        f"{zone}_supply_air_damper_percentage_command", plan["damper"][j], 0, 1
                    )
            # A group can need reheat even when its hottest zone drives cooling.
            any_heating |= bool(
                plan["run"]
                and (
                    np.any(plan["valve"] > 1e-6)
                    or np.any(
                        self._reheat_allowed(temperature[group], drift[group], low[group])
                        & (temperature[group] + drift[group] < low[group])
                    )
                )
            )

        water_target = self._required_water_target(
            temperature, drift, low, flow, supply, reheat, capacities
        )
        pressure_command, valve_commands, reheat = self._water_allocation(water, supply, flow, reheat)
        for (_, _, actions), command in zip(self._zones, valve_commands):
            index = actions.get("reheat_valve_percentage_command")
            if index is not None:
                continuous[index] = float(command)
        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = self._encode(
                "supply_water_temperature_setpoint",
                water_target if any_heating else 310.0,
                310,
                350,
            )
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = float(
                pressure_command
                if any_heating
                else self._encode("differential_pressure_setpoint", 0.0, 0, 20)
            )
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = int(any_heating)

        prediction = self._predict(
            temperature, outside, self._mass_temperature, active_mode, flow, supply, reheat
        )
        self.last_prediction = prediction.copy()
        self._history.append({
            "temperature": temperature.copy(),
            "observation": observed.copy(),
            "outside": outside.copy(),
            "mass": self._mass_temperature.copy(),
            "mode": active_mode,
            "flow": flow,
            "supply": supply,
            "reheat": reheat,
            "prediction": prediction,
            "valid": valid.copy(),
        })
        self._last_observed = observed.copy()
        self._last_observed_valid = valid.copy()
        self._step += 1
        continuous = np.clip(np.nan_to_num(continuous, nan=0.0), -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}
