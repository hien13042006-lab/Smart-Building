"""V6 standalone: Heat-Balance Dispatch v4 (03718e) upgraded with physics-accurate
dynamic-boiler-warmup heating recovery, heating-only late-start convex ramp,
lead-synced boiler tank pre-warming, and 10-day native sbsim Optuna tuning.
"""

import math
import re

import numpy as np
from scipy import ndimage


def _natural(text):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


class HeatBalanceDispatchPolicy:
    name = "heat_balance_dispatch_v6"
    RECOVERY_MAX_HOURS = 6.0
    RECOVERY_CUSHION_HOURS = 0.25
    RECOVERY_MIN_HISTORY = 24
    BOILER_WARMUP_K_PER_STEP = 2.5
    RECOVERY_CORR_MAX = 1.5
    BOILER_PREWARM_EXTRA_H = 0.75
    TOU_PRECOOL_MIN_DELTA_K = 1.5

    AIR_WK = 1.2 * 1006.0
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0
    DISCHARGE_LIMIT = 308.15
    DESIGN_PRESSURE = 2000.0
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    COOLING_COP = 3.5
    PUMP_EFFICIENCY = 0.98
    BOILER_UA = 6.251
    STEP_SECONDS = 300.0
    PERSON_W = 70.0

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
    GAS_PRICE_USD_PER_KWH = 7.55 / 293.07107
    GAS_CARBON_KG_PER_MWH = 53.12 / 293.07107 * 1000.0
    MAX_ELEC_PER_AHU = 80000.0
    MAX_GAS_PER_AHU = 205000.0

    ZONE_J_PER_M2K = 3618.0
    MASS_W_PER_M2K = 8.0
    MASS_RATE = 0.022
    GAIN_STEP_W_PER_M2 = 8.0
    STANDBY_GAIN_W_PER_M2 = 2.0
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0
    HOT_WATER_IDLE = 310.0
    EMPTY_CONFIRM_HOURS = 1.0
    LEAD_BASE_HOURS = 0.20
    LEAD_HOURS_PER_K = 0.11
    LEAD_MIN_HOURS = 0.5
    LEAD_MAX_HOURS = 3.0

    BASE_MARGIN = 0.02
    MARGIN_SIGMA = 1.0
    MAX_MARGIN = 0.25
    COMFORT_SCALE = 3.0

    PULSE_CHARGE_K = 0.20
    COAST_DISCOUNT = 0.25
    MAX_COAST_STEPS = 4.0
    TOU_PRECOOL_K = 1.0

    DISTURBANCE_RATE = 0.60
    LOAD_LEAK = 0.0
    MODE_STEP_RATE = 0.25
    GAIN_RATE = 0.04
    DOOR_WALL_RATIO = 12.0

    RLS_FORGETTING = 0.995
    RLS_TRACE_MAX = 1.0e5
    ENV_CLIP_K = 30.0
    NBR_CLIP_K = 10.0
    ENV_MAX_EXTRA = 100.0
    NBR_MAX = 800.0

    OCC_ENABLED = True
    OCC_ALLOW_PARTIAL = True
    OCC_ONE = (0.62, 1.50)
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_MIN_SAMPLES = 4
    OCC_PRIOR_W = 3.0
    OCC_SIGNATURE_RANGE = (0.3, 3.0)
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_WARM = 8.0

    LEAD_CUSHION_STEPS = 2.5
    HEAT_RAMP_EXP = 1.3

    SAT_GRID = np.array([
        285.0, 286.5, 288.0, 289.5, 291.0, 292.5, 294.0,
        295.5, 297.0, 298.5, 300.0, 302.0, 305.0,
    ])

    def __init__(self, building_meta_data, action_spec=None):
        meta = building_meta_data
        self.meta = meta
        self._action_spec = action_spec
        self._pid = None
        self._pid_failed = False
        self._fallback_count = 0
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.n_obs = len(names)
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones], dtype=int)
        self.valve_slot = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones], dtype=int)
        self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones], dtype=int)
        self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones], dtype=int)

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural)
        self.na = len(self.ahus)
        self.members = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col = []
        for a, ahu in enumerate(self.ahus):
            group = np.array([index_of[str(room).replace("room_", "VAV_")] for room in assignments[ahu]
                              if str(room).replace("room_", "VAV_") in index_of], dtype=int)
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(self._find(f"ahs_{ahu}_outside_air_temperature_sensor",
                                               "outside_air_temperature_sensor"))
        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.soon_col = self.col.get("comfort_mode_soon")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._floor_areas(meta.get("zone_map"))
        self._ua, self._adj, self._has_ext, self._nbr_prior = self._geometry(
            meta.get("zone_map"), meta.get("floor_plan")
        )
        self.reset()

    def _find(self, exact, suffix):
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _floor_areas(self, zone_map):
        fallback = np.full(self.nz, 120.0)
        if zone_map is None or self.nz == 0:
            return fallback
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            if len(sizes) != self.nz:
                return fallback
            out = fallback.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    out[i] = max(4.0, 0.04 * sizes[number])
            return out
        except Exception:
            return fallback

    def _geometry(self, zone_map, floor_plan=None):
        n = self.nz
        ua_fb = np.full(n, 18.0)
        has_ext_fb = np.ones(n, dtype=bool)
        nbr_fb = np.full(n, 20.0)

        def fallback():
            mat = np.zeros((n, n))
            for grp in self.members:
                if grp.size > 1:
                    w = self.area[grp]
                    w = w / max(float(w.sum()), 1e-9)
                    for i in grp:
                        mat[i, grp] = w
                        mat[i, i] = 0.0
                        s = mat[i].sum()
                        if s > 0:
                            mat[i] /= s
            return mat

        if n == 0:
            return ua_fb, fallback(), has_ext_fb, nbr_fb

        try:
            if zone_map is None:
                return ua_fb, fallback(), has_ext_fb, nbr_fb
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 5_000_000:
                return ua_fb, fallback(), has_ext_fb, nbr_fb
            labels, count = ndimage.label(grid == 0)
            if count != n:
                return ua_fb, fallback(), has_ext_fb, nbr_fb

            comp_to_zone = np.full(count + 1, -1, dtype=int)
            for i, zone in enumerate(self.zones):
                m = re.search(r"(\d+)$", str(zone))
                idx = int(m.group(1)) - 1 if m else i
                if 0 <= idx < count:
                    comp_to_zone[idx + 1] = i
            zone_grid = comp_to_zone[labels]

            has_fp = False
            fp = None
            if floor_plan is not None:
                fp_arr = np.asarray(floor_plan)
                if fp_arr.shape == grid.shape:
                    has_fp = True
                    fp = fp_arr

            ext_edges = np.zeros(n)
            wall_edges = np.zeros((n, n))
            door_edges = np.zeros((n, n))
            h, w = grid.shape
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                for step in (1, 2, 3):
                    r0, r1 = max(0, -step * dr), min(h, h - step * dr)
                    c0, c1 = max(0, -step * dc), min(w, w - step * dc)
                    if r1 <= r0 or c1 <= c0:
                        continue
                    src = zone_grid[r0:r1, c0:c1]
                    far_g = grid[r0 + step * dr:r1 + step * dr, c0 + step * dc:c1 + step * dc]
                    ok_ext = (src >= 0) & (far_g == 2)
                    for s in range(1, step):
                        mid = grid[r0 + s * dr:r1 + s * dr, c0 + s * dc:c1 + s * dc]
                        ok_ext &= (mid == 1)
                    if np.any(ok_ext):
                        np.add.at(ext_edges, src[ok_ext], 1.0)

                r0b, r1b = max(0, -2 * dr), min(h, h - 2 * dr)
                c0b, c1b = max(0, -2 * dc), min(w, w - 2 * dc)
                if r1b > r0b and c1b > c0b:
                    src2 = zone_grid[r0b:r1b, c0b:c1b]
                    mid = grid[r0b + dr:r1b + dr, c0b + dc:c1b + dc]
                    far_z = zone_grid[r0b + 2 * dr:r1b + 2 * dr, c0b + 2 * dc:c1b + 2 * dc]
                    shared = (src2 >= 0) & (mid == 1) & (far_z >= 0) & (src2 != far_z)
                    if np.any(shared):
                        if has_fp:
                            fp_mid = fp[r0b + dr:r1b + dr, c0b + dc:c1b + dc]
                            is_door = shared & (fp_mid == 0)
                            is_wall = shared & ~is_door
                            if np.any(is_wall):
                                np.add.at(wall_edges, (src2[is_wall], far_z[is_wall]), 1.0)
                            if np.any(is_door):
                                np.add.at(door_edges, (src2[is_door], far_z[is_door]), 1.0)
                        else:
                            np.add.at(wall_edges, (src2[shared], far_z[shared]), 1.0)

            has_ext = ext_edges > 0
            ua = np.where(has_ext, np.maximum(0.5, ext_edges * 0.2 * 3.0 * 1.3), 0.0)
            raw_adj = wall_edges + self.DOOR_WALL_RATIO * door_edges
            row_sums = raw_adj.sum(axis=1)
            adj = np.divide(raw_adj, row_sums[:, None], out=np.zeros_like(raw_adj), where=row_sums[:, None] > 0)
            lonely = row_sums <= 0
            if np.any(lonely):
                adj[lonely] = fallback()[lonely]

            w_sum = wall_edges.sum(axis=1)
            d_sum = door_edges.sum(axis=1)
            nbr_prior = np.where(
                lonely,
                20.0,
                np.clip(0.5 * w_sum + (0.5 * self.DOOR_WALL_RATIO) * d_sum, 5.0, 400.0),
            )
            return ua, adj, has_ext, nbr_prior
        except Exception:
            return ua_fb, fallback(), has_ext_fb, nbr_fb

    def reset(self):
        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = self.gain0.copy()
        self.load = self.STANDBY_GAIN_W_PER_M2 * self.area
        self.occ_load = np.zeros(n)
        self.coupling = self.MASS_W_PER_M2K * self.area
        self.mass = None
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03)
        self.seen = None
        self.applied = []
        self.last_flow = np.full(n, 0.1)
        self.boost_until = -1
        self.lead_scale = np.ones(max(1, self.na))
        self.morning_checked = np.ones(max(1, self.na), dtype=bool)
        self.innovation = None
        self.sensitivity = None
        self.ELECTRIC_WEIGHT = 2.05
        self._alpha_gas = 1.0 / 12000.0
        self.out_ema = None
        self.cool_ema = 0.0

        self._theta = np.column_stack((self._ua.copy(), self._nbr_prior.copy()))
        self._P = np.zeros((n, 2, 2))
        self._P[:, 0, 0] = np.where(self._has_ext, (0.5 * self._ua + 10.0) ** 2, 1e-6)
        self._P[:, 1, 1] = (0.8 * self._nbr_prior + 40.0) ** 2
        self._outside_hist = []
        self._rls_dead = False
        self.rls_updates = 0

        self.count_1 = None
        self.count_2 = None
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples = []
        self._last_water_target = self.HOT_WATER_IDLE
        self._last_w_comfort = 30000.0
        self.stats = {
            "departures_seen": 0, "departures_credited": 0,
            "released_zone_steps": 0, "pulse_steps": 0,
            "ahu_on_steps": 0, "ahu_off_steps": 0, "shortfall_k": 0.0,
        }
        pid = getattr(self, "_pid", None)
        if pid is not None:
            try:
                pid.reset()
            except Exception:
                pass
        self._preheat_trace = {}
        self._step_required_heat_w = 0.0
        self._step_selected_heat_w = 0.0
        self._step_saturated_zones = 0
        self._step_delivered_heat_w = None
        self.recovery_extended_group_steps = 0
        self.recovery_capacity_limited_group_steps = 0
        self.recovery_max_lead_hours = 0.0
        self.precool_active_steps = 0
        self._latest_heat_lead_h = 0.0

    def _kelvin(self, value, key, default):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else default

    def _zone_temperatures(self, obs):
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _clock(self, obs):
        hour = (self.day_start + self.k / 12.0) % 24.0
        day = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]])
                             % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
        return hour, day

    def _hours_to_start(self, hour, day):
        if day is None:
            return (self.day_start - hour) % 24.0
        if day <= 4 and hour < self.day_start:
            return self.day_start - hour
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

    def _encode(self, key, value, low, high):
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        value = np.clip(value, lo, hi)
        return nlo + (value - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    def _water_command(self, key, value, low, high):
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        span = max(hi - lo, 1e-9)
        nspan = max(nhi - nlo, 1e-9)
        target = np.clip(value, lo, hi)
        enc = np.asarray(nlo + (target - lo) * nspan / span, dtype=np.float32)
        dec = lo + (enc.astype(float) - nlo) * span / nspan
        bump = (dec < target) & (enc < np.float32(nhi))
        if np.any(bump):
            enc = np.where(bump, np.nextafter(enc, np.float32(nhi)), enc)
            dec = lo + (enc.astype(float) - nlo) * span / nspan
        return enc, dec

    def _tariff_weights(self, hour, weekday):
        h = int(hour) % 24
        price = (self.WEEKDAY_ELEC_CENTS[h] if weekday else self.WEEKEND_ELEC_CENTS) / 100.0
        carbon = self.ELEC_CARBON_KG_PER_MWH[h]
        cost_den = self.MAX_ELEC_PER_AHU * price + self.MAX_GAS_PER_AHU * self.GAS_PRICE_USD_PER_KWH
        carb_den = self.MAX_ELEC_PER_AHU * carbon + self.MAX_GAS_PER_AHU * self.GAS_CARBON_KG_PER_MWH
        w_elec_ahu = 0.2 * (price / cost_den + carbon / carb_den)
        w_gas_ahu = 0.2 * (self.GAS_PRICE_USD_PER_KWH / cost_den + self.GAS_CARBON_KG_PER_MWH / carb_den)
        elec_w = float(np.clip(w_elec_ahu / max(w_gas_ahu, 1e-12), 1.2, 3.5))
        alpha_gas = float(w_gas_ahu / max(self.na, 1))
        return elec_w, alpha_gas

    def _rls_x(self, temp, outside):
        nbr = self._adj @ temp
        return np.column_stack((
            np.clip(outside - temp, -self.ENV_CLIP_K, self.ENV_CLIP_K),
            np.clip(nbr - temp, -self.NBR_CLIP_K, self.NBR_CLIP_K),
        ))

    def _pull_and_tie(self, temp, outside, mass, mode):
        load_eff = self.load + self.occ_load + (self.mode_step if mode else 0.0)
        if self._rls_dead:
            return load_eff + self.coupling * mass, self.coupling
        ua = self._theta[:, 0]
        kn = self._theta[:, 1]
        nbr = self._adj @ temp
        out_eff = temp + np.clip(outside - temp, -self.ENV_CLIP_K, self.ENV_CLIP_K)
        nbr_eff = temp + np.clip(nbr - temp, -self.NBR_CLIP_K, self.NBR_CLIP_K)
        tie_tot = self.coupling + ua + kn
        pull_tot = load_eff + self.coupling * mass + ua * out_eff + kn * nbr_eff
        return pull_tot, tie_tot

    def _step_model(self, temp, record, outside):
        conductance, supply, coil, mode, mass = record[0], record[1], record[2], record[3], record[4]
        pull_tot, tie_tot = self._pull_and_tie(temp, outside, mass, mode)
        return (temp + self.gain * (coil + conductance * supply + pull_tot)) / (
            1.0 + self.gain * (conductance + tie_tot)
        )

    def _observe_predict(self, reading, outside_trans):
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
        if self.seen is None or len(self.applied) < 2:
            return None
        record = self.applied[-2]
        x = None if self._rls_dead else self._rls_x(self.seen, outside_trans)
        predicted = self._step_model(self.seen, record, outside_trans)
        error = np.clip(reading - predicted, -3.0, 3.0)
        _, tie_tot = self._pull_and_tie(self.seen, outside_trans, record[4], record[3])
        stiffness = (1.0 + self.gain * (record[0] + tie_tot)) / self.gain
        self.innovation = error
        self.sensitivity = 1.0 / stiffness
        self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
        changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
        return record, x, predicted, error, stiffness, changed, tie_tot

    def _learn_residual(self, x, err_w_in, raw_err):
        err_w = (1.0 - self.DISTURBANCE_RATE) * err_w_in
        ok = np.isfinite(err_w) & (np.abs(raw_err) < 2.99)
        if not np.any(ok):
            return
        lam = self.RLS_FORGETTING
        P, xs = self._P[ok], x[ok]
        Px = np.einsum("nij,nj->ni", P, xs)
        den = lam + np.sum(xs * Px, axis=1)
        K = Px / den[:, None]
        theta = self._theta[ok] + K * err_w[ok][:, None]
        P = (P - K[:, :, None] * Px[:, None, :]) / lam
        P = 0.5 * (P + P.transpose(0, 2, 1))
        trace = np.trace(P, axis1=1, axis2=2)
        P = P * np.minimum(1.0, self.RLS_TRACE_MAX / np.maximum(trace, 1e-12))[:, None, None]
        P = P + np.eye(2) * 1e-6
        theta[:, 0] = np.where(
            self._has_ext[ok],
            np.clip(theta[:, 0], 0.0, self._ua[ok] * 5.0 + self.ENV_MAX_EXTRA),
            0.0,
        )
        theta[:, 1] = np.clip(theta[:, 1], 0.0, self.NBR_MAX)
        self._theta[ok] = theta
        self._P[ok] = P
        self.rls_updates += 1

    def _observe_update(self, pred_info, delta_occ_w, outside_trans):
        if pred_info is None:
            return
        record, x, predicted, error, stiffness, changed, tie_tot = pred_info
        if np.any(delta_occ_w != 0.0):
            self.occ_load = np.clip(self.occ_load + delta_occ_w, -4000.0, 4000.0)
        rem_w = error * stiffness - delta_occ_w
        if changed:
            sign = 1.0 if record[3] else -1.0
            step_delta = np.clip(sign * rem_w, -20.0 * self.area, 20.0 * self.area)
            self.mode_step = np.clip(self.mode_step + self.MODE_STEP_RATE * step_delta, 0.0, 40.0 * self.area)
        else:
            standby = self.STANDBY_GAIN_W_PER_M2 * self.area
            self.load = (1.0 - self.LOAD_LEAK) * self.load + self.LOAD_LEAK * standby + self.DISTURBANCE_RATE * rem_w
            if x is not None:
                try:
                    self._learn_residual(x, rem_w, error)
                except Exception:
                    self._rls_dead = True
        pull_tot, _ = self._pull_and_tie(self.seen, outside_trans, record[4], record[3])
        drive = record[2] + record[0] * (record[1] - predicted) + pull_tot - tie_tot * predicted
        reg = (8.0 * self.area) ** 2
        self.gain = np.clip(
            self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + tie_tot)) * drive / (drive * drive + reg),
            0.35 * self.gain0,
            3.0 * self.gain0,
        )

    def _capacity(self):
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _occ_signature(self):
        m = len(self.samples)
        if m == 0:
            return 1.0
        med = float(np.median(self.samples))
        return (self.OCC_PRIOR_W * 1.0 + m * med) / (self.OCC_PRIOR_W + m)

    def _match_people(self, people, eligible, moved, capacity):
        credit = np.zeros(self.nz, dtype=int)
        elig_idx = np.flatnonzero(eligible)
        if elig_idx.size == 0:
            return credit
        vals = people[elig_idx]
        one = (vals >= self.OCC_ONE[0]) & (vals <= self.OCC_ONE[1])
        multi = (vals > self.OCC_ONE[1]) & (np.abs(vals - np.rint(vals)) <= self.OCC_TWO_TOLERANCE)
        gray = (vals > self.OCC_GRAY) & ~(one | multi)
        if not np.any(gray):
            cand = np.where(one, 1, np.where(multi, np.rint(vals).astype(int), 0))
            if int(cand.sum()) == moved:
                credit[elig_idx] = cand
                if np.all(self.departures + credit <= capacity):
                    return credit
                credit[:] = 0

        if not self.OCC_ALLOW_PARTIAL or moved < 2:
            return credit
        spread_elig = 1.4826 * float(np.median(np.abs(vals)))
        if spread_elig > 0.20:
            return credit
        sel = (vals >= 0.80) & (vals <= 1.35)
        n_sel = int(sel.sum())
        if 0 < n_sel < moved:
            min_sel = float(vals[sel].min())
            other = vals[~sel]
            if other.size == 0 or (float(other.max()) <= min(0.40, min_sel - 0.35)):
                sel_idx = elig_idx[sel]
                if np.all(self.departures[sel_idx] + 1 <= capacity):
                    credit[sel_idx] = 1
        return credit

    def _sense(self, obs):
        delta_occ_w = np.zeros(self.nz)
        if not self.OCC_ENABLED or self.sense_dead or self.count_col is None:
            return delta_occ_w
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return delta_occ_w
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return delta_occ_w
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.occ_load[:] = 0.0
            self.leaving = False
            self.day_off = False
            return delta_occ_w
        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return delta_occ_w
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += int(round(-change))
        if self.innovation is None or self.sensitivity is None:
            return delta_occ_w

        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])

        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            low_s, high_s = self.OCC_SIGNATURE_RANGE
            if low_s < best < high_s and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]

        if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
            return delta_occ_w

        sig = self._occ_signature()
        people = surprise / sig
        if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
            return delta_occ_w

        capacity = self._capacity()
        eligible = self.departures < capacity
        credit = self._match_people(people, eligible, moved, capacity)
        c_sum = int(credit.sum())
        if c_sum > 0:
            self.departures += credit
            self.stats["departures_credited"] += c_sum
            delta_occ_w = -credit.astype(float) * (self.PERSON_W * sig)
        self.released |= self.departures >= capacity
        return delta_occ_w

    @staticmethod
    def _shortfall_equiv(d):
        d_pos = np.maximum(d, 0.0)
        return np.where(d_pos <= 5.0, d_pos, 5.0 + ((d_pos - 5.0) ** 2) / 5.0)

    def _base_targets(self, obs, estimate, hour, day, outside_mean):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        soon = bool(obs[self.soon_col] > 0.5) if self.soon_col is not None else None
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0

        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_lo = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_hi = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        w_base_zone = (0.12 / max(self._alpha_gas, 1e-12)) / max(self.nz, 1)

        if now:
            elapsed = (hour - self.day_start) % 24.0
            if elapsed < 0.5:
                for a, group in enumerate(self.members):
                    if group.size and not self.morning_checked[a]:
                        late = float(np.max(np.maximum(self.comfort[0] - estimate[group], estimate[group] - self.comfort[1])))
                        self.lead_scale[a] = float(np.clip(self.lead_scale[a] * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                        self.morning_checked[a] = True

            if self.peak >= 15.0:
                confirm_h = float(np.clip(-math.log(1e-4) / (12.0 * self.peak * math.log(36.0 / 35.0)), 0.30, self.EMPTY_CONFIRM_HOURS))
            else:
                confirm_h = self.EMPTY_CONFIRM_HOURS
            empty = np.isfinite(count) and count == 0.0 and elapsed >= confirm_h
            if empty:
                w_comf = np.full(self.nz, 0.25 * max(30000.0, w_base_zone))
                return idle_lo, idle_hi, w_comf, now, np.zeros(self.na, dtype=bool), 0.0

            low, high = comfort_low.copy(), comfort_high.copy()
            gone = np.zeros(self.nz, dtype=bool)
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.stats["released_zone_steps"] += int(gone.sum())

            n_act = max(1, self.nz - int(gone.sum()))
            w_act = min(500_000.0, max(30_000.0, self.COMFORT_SCALE * (0.12 / max(self._alpha_gas, 1e-12)) / n_act))
            w_rel = max(15_000.0, 0.5 * self.COMFORT_SCALE * w_base_zone)
            w_comf = np.where(gone, w_rel, w_act)
            self._last_w_comfort = float(w_act)
            steps_to_close = max(1.0, (self.day_end - hour) * 12.0)
            return low, high, w_comf, now, np.ones(self.na, dtype=bool), steps_to_close

        wait = self._hours_to_start(hour, day)
        w_pre = max(30_000.0, self.COMFORT_SCALE * w_base_zone)
        w_comf = np.full(self.nz, w_pre)
        if wait <= 1.0 and soon is False:
            return idle_lo, idle_hi, w_comf, now, np.zeros(self.na, dtype=bool), 0.0

        c_lo = comfort_low
        c_hi = comfort_high
        if (
            self.TOU_PRECOOL_K > 0.0 and self.out_ema is not None
            and self.out_ema > self.comfort[0] - 2.0 and self.cool_ema > 0.25
            and outside_mean < self.comfort[1] - 2.5
        ):
            c_hi = np.maximum(self.comfort[0] + 0.8, c_hi - self.TOU_PRECOOL_K)

        engaged_ahu = np.zeros(self.na, dtype=bool)
        low_out = idle_lo.copy()
        high_out = idle_hi.copy()
        steps_left = max(1.0, wait * 12.0 - self.LEAD_CUSHION_STEPS)
        prog_heat = (1.0 / steps_left) ** self.HEAT_RAMP_EXP
        prog_cool = 1.0 / steps_left

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            gap_a = float(np.max(np.maximum(c_lo[group] - estimate[group], estimate[group] - c_hi[group])))
            lead_a = float(np.clip(
                (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap_a, 0.0)) * self.lead_scale[a],
                self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS,
            ))
            if wait <= lead_a:
                engaged_ahu[a] = True
                self.morning_checked[a] = False
                lz = np.where(estimate[group] < c_lo[group], estimate[group] + prog_heat * (c_lo[group] - estimate[group]), c_lo[group])
                hz = np.where(estimate[group] > c_hi[group], estimate[group] - prog_cool * (estimate[group] - c_hi[group]), c_hi[group])
                low_out[group] = np.minimum(lz, c_lo[group])
                high_out[group] = np.maximum(hz, c_hi[group])

        return low_out, high_out, w_comf, now, engaged_ahu, 0.0

    def _recovery_hours(self, obs, estimate, low, high):
        outside = np.array([
            self._kelvin(obs[c], "outside_air_temperature_sensor", float("nan"))
            if c is not None else float("nan") for c in self.outside_col
        ])
        water = (self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", float("nan"))
                 if self.water_col is not None else float("nan"))
        heating = estimate < low
        if not np.isfinite(outside).all() or (heating.any() and not np.isfinite(water)):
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
        water_sim = float(water) if np.isfinite(water) else 340.0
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

    def _precool_high(self, goal_high, outside_mean):
        if (
            self.TOU_PRECOOL_K > 0.0
            and self.out_ema is not None
            and self.out_ema > self.comfort[0] - 2.0
            and self.cool_ema > 0.25
            and outside_mean < self.comfort[1] - 2.5
        ):
            floor_k = np.maximum(self.comfort[0] + 0.8, outside_mean + self.TOU_PRECOOL_MIN_DELTA_K)
            adjusted = np.minimum(goal_high, np.maximum(floor_k, goal_high - self.TOU_PRECOOL_K))
            if np.any(adjusted < goal_high - 1e-6):
                self.precool_active_steps += 1
            return adjusted
        return goal_high

    def _targets(self, obs, estimate, hour, day, outside_mean):
        low, high, weights, now, engaged, closing = self._base_targets(
            obs, estimate, hour, day, outside_mean)
        self._latest_heat_lead_h = 0.0
        wait = self._hours_to_start(hour, day)
        self._preheat_trace = {
            "step": int(self.k), "hour": float(hour), "hours_to_start": float(wait),
            "comfort_now": bool(now), "preheat_groups": int(engaged.sum()) if not now else 0,
            "recovery_hours": 0.0, "lead_hours": 0.0, "capacity_limited_zones": 0,
            "cold_gap_k": float(np.max(np.maximum(self.comfort[0] - estimate, 0.0))),
            "hot_gap_k": float(np.max(np.maximum(estimate - self.comfort[1], 0.0))),
        }
        soon_cancelled = (wait <= 1.0 and self.soon_col is not None
                          and not bool(obs[self.soon_col] > 0.5))
        if (now or soon_cancelled or self.k < self.RECOVERY_MIN_HISTORY
                or not 0.0 < wait <= self.RECOVERY_MAX_HOURS):
            return low, high, weights, now, engaged, closing
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        goal_low = self.comfort[0] + margin
        goal_high = self._precool_high(self.comfort[1] - margin, outside_mean)
        forecast = self._recovery_hours(obs, estimate, goal_low, goal_high)
        if forecast is None:
            return low, high, weights, now, engaged, closing
        hours, limited = forecast
        idle_lo = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        for a, group in enumerate(self.members):
            if not group.size:
                continue
            heat_gap = float(np.max(np.maximum(goal_low[group] - estimate[group], 0.0)))
            cool_gap = float(np.max(np.maximum(estimate[group] - goal_high[group], 0.0)))
            gap = max(heat_gap, cool_gap)
            recovery = float(np.max(hours[group]))
            is_heat_group = (heat_gap > 0.0) and (heat_gap >= cool_gap)
            if is_heat_group:
                correction = float(np.clip(math.sqrt(self.lead_scale[a]), 1.0, self.RECOVERY_CORR_MAX))
                uncertainty = min(0.45, 0.5 * float(np.max(self.noise[group])))
                lead = min(
                    self.RECOVERY_MAX_HOURS,
                    max(0.25, recovery * correction + self.RECOVERY_CUSHION_HOURS + uncertainty),
                )
                self._latest_heat_lead_h = max(self._latest_heat_lead_h, lead)
            else:
                base = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0))
                                     * self.lead_scale[a], self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                correction = float(np.clip(math.sqrt(self.lead_scale[a]), 1.0, 1.5))
                uncertainty = min(0.5, float(np.max(self.noise[group])))
                lead = min(self.RECOVERY_MAX_HOURS, max(base,
                           recovery * correction + self.RECOVERY_CUSHION_HOURS + uncertainty))
            self._preheat_trace[f"ahu_{a}_recovery_hours"] = recovery
            self._preheat_trace[f"ahu_{a}_lead_hours"] = lead
            self._preheat_trace["recovery_hours"] = max(self._preheat_trace["recovery_hours"], recovery)
            self._preheat_trace["lead_hours"] = max(self._preheat_trace["lead_hours"], lead)
            self.recovery_max_lead_hours = max(self.recovery_max_lead_hours, lead)
            if is_heat_group:
                if wait > lead:
                    engaged[a] = False
                    low[group] = idle_lo[group]
                else:
                    self.recovery_extended_group_steps += int(not engaged[a])
                    self.recovery_capacity_limited_group_steps += int(limited[group].any())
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
                continue
            if wait > lead or gap <= 0.0:
                continue
            self.recovery_extended_group_steps += int(not engaged[a])
            self.recovery_capacity_limited_group_steps += int(limited[group].any())
            engaged[a] = True
            self.morning_checked[a] = False
            steps_left = max(1.0, wait * 3600.0 / self.STEP_SECONDS - self.LEAD_CUSHION_STEPS)
            low[group] = np.minimum(goal_low[group], estimate[group] + np.maximum(goal_low[group] - estimate[group], 0.0) / steps_left)
            high[group] = np.maximum(goal_high[group], estimate[group] - np.maximum(estimate[group] - goal_high[group], 0.0) / steps_left)
        self._preheat_trace["preheat_groups"] = int(engaged.sum())
        self._preheat_trace["capacity_limited_zones"] = int(limited.sum())
        return low, high, weights, now, engaged, closing

    def _base_dispatch(
        self, group, temp, low, high, w_comf,
        load, occ_load, mass, outside, water, max_flow, engaged, now, gone, steps_to_close
    ):
        gain = self.gain[group]
        tie_mass = self.coupling[group]
        if self._rls_dead:
            ua = np.zeros(group.size)
            kn = np.zeros(group.size)
        else:
            ua = self._theta[group, 0]
            kn = self._theta[group, 1]
        nbr = (self._adj @ self.estimate_full)[group]
        out_eff = temp + np.clip(outside - temp, -self.ENV_CLIP_K, self.ENV_CLIP_K)
        nbr_eff = temp + np.clip(nbr - temp, -self.NBR_CLIP_K, self.NBR_CLIP_K)
        tie = tie_mass + ua + kn
        pull = load + occ_load + tie_mass * mass + ua * out_eff + kn * nbr_eff

        floating = (temp + gain * pull) / (1.0 + gain * tie)
        d_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        miss_off_vec = self._shortfall_equiv(d_off)
        cost_off = float(np.sum(w_comf * miss_off_vec))
        raw_miss_off = float(d_off.sum())

        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size),
            "miss": raw_miss_off, "need_cool": float(np.max(floating - high)) > 0.0,
        }
        if not engaged or cost_off <= 0.0:
            return off

        weights = self.last_flow[group]
        back_init = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))

        dyn_sat = min(max(float(np.min(high)) - 1.0, 285.0), 305.0)
        sats = np.append(self.SAT_GRID, dyn_sat)
        r1 = np.full(14, self.RECIRCULATION_CAP)
        if back_init > outside + 0.05:
            r2 = np.clip((sats - outside) / (back_init - outside), 0.0, self.RECIRCULATION_CAP)
        else:
            r2 = np.zeros(14)
        base_s = np.concatenate((sats, sats))
        base_r = np.concatenate((r1, r2))
        mixed_b = base_r * back_init + (1.0 - base_r) * outside
        sup_b = np.minimum(base_s, mixed_b)[:, None]

        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        nl_b, nh_b = need_low[None, :], need_high[None, :]
        lo_b, hi_b = low[None, :], high[None, :]

        hot = min(self.DISCHARGE_LIMIT, water)
        full_max = self.AIR_WK * max_flow[None, :]
        least_max = self.DAMPER_FLOOR * full_max

        water_cap_b = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - sup_b, 0.0)
        useful_b = water_cap_b / np.maximum(hot - sup_b, 0.5)
        span = np.maximum(hot - lo_b, 0.5)
        heat_b = least_max * (sup_b - lo_b) < nl_b
        g_heat_req = np.where(
            sup_b > lo_b + 0.5,
            nl_b / np.maximum(sup_b - lo_b, 0.5),
            np.minimum(nl_b / span, useful_b),
        )
        cool_b = least_max * (sup_b - hi_b) > nh_b
        g_cool_req = np.where(sup_b < hi_b - 0.1, -nh_b / np.maximum(hi_b - sup_b, 0.1), full_max)
        g_req = np.clip(np.where(heat_b, g_heat_req, np.where(cool_b, g_cool_req, 0.0)), 0.0, full_max)
        p_req = np.clip(self.DESIGN_PRESSURE * ((g_req / np.maximum(full_max, 1e-9)) ** 2), self.PRESSURE_FLOOR, self.DESIGN_PRESSURE)
        p_opt = np.max(p_req, axis=1)
        p_floor = np.full(28, self.PRESSURE_FLOOR)

        use_batch = bool(now and self.PULSE_CHARGE_K > 0.0 and self.COAST_DISCOUNT > 0.0 and steps_to_close >= 2.0 and np.any(~gone))
        if use_batch:
            p = np.concatenate((p_opt, p_floor, p_floor))
            s = np.concatenate((base_s, base_s, base_s))
            r = np.concatenate((base_r, base_r, base_r))
            batch_mask = np.concatenate((np.zeros(56, dtype=bool), np.ones(28, dtype=bool)))[:, None]
            b_lo = np.where((~gone) & (floating < temp), np.minimum(low + self.PULSE_CHARGE_K, high - 0.35), low)
            b_hi = np.where((~gone) & (floating > temp), np.maximum(high - self.PULSE_CHARGE_K, low + 0.35), high)
            nl_batch = (b_lo - temp) / gain + tie * b_lo - pull
            nh_batch = (b_hi - temp) / gain + tie * b_hi - pull
            lo_eff = np.where(batch_mask, b_lo[None, :], lo_b)
            hi_eff = np.where(batch_mask, b_hi[None, :], hi_b)
            nl = np.where(batch_mask, nl_batch[None, :], nl_b)
            nh = np.where(batch_mask, nh_batch[None, :], nh_b)
        else:
            p = np.concatenate((p_opt, p_floor))
            s = np.concatenate((base_s, base_s))
            r = np.concatenate((base_r, base_r))
            batch_mask = None
            lo_eff, hi_eff, nl, nh = lo_b, hi_b, nl_b, nh_b

        mixed = r * back_init + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full

        heat = least * (supply - lo_eff) < nl
        span_eff = np.maximum(hot - lo_eff, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span_eff), least, np.minimum(full, useful))
        warm_air = supply > lo_eff + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo_eff, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)

        cool = least * (supply - hi_eff) > nh
        g_cool = np.where(
            supply < hi_eff - 0.1,
            np.clip(-nh / np.maximum(hi_eff - supply, 0.1), least, full),
            np.where(supply < temp[None, :], full, least),
        )
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))

        air = conductance.sum(axis=1)
        returned = (conductance @ temp) / np.maximum(air, 1e-9)
        mixed = r * returned + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        heat2 = heat | (conductance * (supply - lo_eff) < nl)
        coil = np.where(
            heat2,
            np.clip(nl + conductance * (lo_eff - supply), 0.0, np.minimum(conductance * np.maximum(hot - supply, 0.0), water_cap)),
            0.0,
        )

        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        d_raw = np.maximum(lo_b - after, 0.0) + np.maximum(after - hi_b, 0.0)
        miss_vec = self._shortfall_equiv(d_raw)
        comfort_cost = (miss_vec * w_comf[None, :]).sum(axis=1)

        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        dt_w = np.maximum(water - supply, 1.0)
        v_need = coil / (self.COIL_WK * dt_w)
        p_bar = np.clip(np.max(v_need, axis=1) ** 2, 0.0, 20.0)
        w_flow = np.sum(coil / (4180.0 * 1000.0 * dt_w), axis=1)
        pump_elec = w_flow * p_bar * 100000.0 / self.PUMP_EFFICIENCY

        energy_cost = self.ELECTRIC_WEIGHT * (fan + chiller + pump_elec) + coil.sum(axis=1)

        if use_batch:
            act = ~gone
            v_drift = floating - temp
            k_neg = np.maximum(0.0, (after[:, act] - low[None, act]) / np.maximum(-v_drift[None, act], 1e-3))
            k_pos = np.maximum(0.0, (high[None, act] - after[:, act]) / np.maximum(v_drift[None, act], 1e-3))
            k_zone = np.where(v_drift[None, act] < -1e-3, k_neg, np.where(v_drift[None, act] > 1e-3, k_pos, 4.0))
            k_off = np.clip(np.min(k_zone, axis=1), 0.0, min(self.MAX_COAST_STEPS, max(0.0, steps_to_close - 1.0)))
            score = energy_cost / (1.0 + self.COAST_DISCOUNT * k_off) + comfort_cost
        else:
            score = energy_cost + comfort_cost

        best = int(np.argmin(score))
        if cost_off <= score[best]:
            return off
        if batch_mask is not None and bool(batch_mask[best, 0]):
            self.stats["pulse_steps"] += 1
        return {
            "run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best], "miss": float(d_raw[best].sum()),
            "need_cool": float(np.max(floating - high)) > 0.0,
        }

    def _dispatch(
        self, group, temp, low, high, w_comf,
        load, occ_load, mass, outside, water, max_flow, engaged, now, gone, steps_to_close
    ):
        choice = self._base_dispatch(
            group, temp, low, high, w_comf, load,
            occ_load, mass, outside, water, max_flow,
            engaged, now, gone, steps_to_close
        )
        full_mass = self.mass.copy()
        full_mass[group] = mass
        pull, tie = self._pull_and_tie(self.estimate_full, np.full(self.nz, outside), full_mass, now)
        required = np.maximum((low - temp) / self.gain[group] + tie[group] * low
                              - pull[group] + choice["conductance"] * (low - choice["supply"]), 0.0)
        cap = np.minimum(choice["conductance"] * np.maximum(self.DISCHARGE_LIMIT - choice["supply"], 0.0),
                         self.COIL_WK * math.sqrt(20.0) * np.maximum(water - choice["supply"], 0.0))
        self._step_required_heat_w += float(required.sum())
        self._step_selected_heat_w += float(choice["coil"].sum())
        self._step_saturated_zones += int(np.count_nonzero(
            (cap > 10.0) & (choice["coil"] >= cap - 0.1) & (required > choice["coil"] + 0.1)))
        return choice

    def _get_pid(self):
        if self._pid is None and not self._pid_failed:
            try:
                from smart_buildings.baselines.pid import PIDPolicy
                pid = PIDPolicy(self.meta, self._action_spec)
                try:
                    pid.eco_temp_window = pid.comfort_temp_window
                except Exception:
                    pass
                self._pid = pid
            except Exception:
                self._pid_failed = True
        return self._pid

    def _base_get_action(self, obs):
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception as exc:
            self._fallback_count += 1
            self.stats["guarded_steps"] = self.stats.get("guarded_steps", 0) + 1
            if self._fallback_count in (1, 100, 1000):
                print("HeatBalance fallback:", repr(exc), "(count", self._fallback_count, ")", flush=True)
            self.k += 1
            pid = self._get_pid()
            if pid is not None:
                try:
                    return pid.get_action(obs)
                except Exception:
                    pass
            if getattr(self, "last_action", None) is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {"continuous_action": continuous, "discrete_action": np.ones(self.n_discrete, dtype=np.int32)}

    def get_action(self, obs):
        self._preheat_trace = {}
        self._step_required_heat_w = 0.0
        self._step_selected_heat_w = 0.0
        self._step_saturated_zones = 0
        before = self._fallback_count
        action = self._base_get_action(obs)
        self._step_delivered_heat_w = (float(np.sum(self.applied[-1][2]))
                                       if self.applied and before == self._fallback_count else None)
        return action

    def _decide(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        outside = np.array([self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                            for c in self.outside_col])
        outside_zone = outside[self.zone_ahu]
        self._outside_hist.append(outside_zone)
        if len(self._outside_hist) > 4:
            del self._outside_hist[0]

        outside_trans = self._outside_hist[-3] if len(self._outside_hist) >= 3 else self._outside_hist[0]
        outside_flight = self._outside_hist[-2] if len(self._outside_hist) >= 2 else self._outside_hist[-1]

        hour, day = self._clock(obs)
        out_mean = float(outside.mean())
        self.out_ema = out_mean if self.out_ema is None else 0.996 * self.out_ema + 0.004 * out_mean

        pred_info = self._observe_predict(reading, outside_trans)
        try:
            delta_occ_w = self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False
            delta_occ_w = np.zeros(self.nz)
        self._observe_update(pred_info, delta_occ_w, outside_trans)
        self.seen = reading.copy()

        try:
            self.ELECTRIC_WEIGHT, self._alpha_gas = self._tariff_weights(hour, day is None or day < 5)
        except Exception:
            self.ELECTRIC_WEIGHT = 2.05
            self._alpha_gas = 1.0 / 12000.0

        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)

        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], outside_flight)
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        self.estimate_full = estimate
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)

        low, high, w_comf, now, engaged_ahu, steps_to_close = self._targets(obs, estimate, hour, day, out_mean)
        load_step = self.load + (self.mode_step if now_flag else 0.0)
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        any_cool_need = False

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(
                group, estimate[group], low[group], high[group], w_comf[group],
                load_step[group], self.occ_load[group], mass_now[group],
                float(outside[a]), water, max_flow[group], bool(engaged_ahu[a]),
                now, self.released[group], steps_to_close,
            )
            any_cool_need |= plan["need_cool"]
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        self.cool_ema = 0.99 * self.cool_ema + 0.01 * (1.0 if any_cool_need else 0.0)

        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        if np.any(coil > 1.0):
            p_raw = float(np.clip(np.max(want) ** 2 * 1.00001, 0.0, 20.0))
            p_enc, p_dec = self._water_command("differential_pressure_setpoint", p_raw, 0.0, 20.0)
            pressure = float(p_dec)
            v_raw = np.clip(want / math.sqrt(max(pressure, 1e-6)), 0.0, 1.0)
            v_enc, v_dec = self._water_command("reheat_valve_percentage_command", v_raw, 0.0, 1.0)
            valve = v_dec
            discrete[-1] = 1
        else:
            p_enc = np.float32(self._encode("differential_pressure_setpoint", 0.0, 0.0, 20.0))
            pressure = 0.0
            v_enc = np.full(self.nz, self._encode("reheat_valve_percentage_command", 0.0, 0.0, 1.0), dtype=np.float32)
            valve = np.zeros(self.nz)

        delivered = np.minimum(
            self.COIL_WK * math.sqrt(max(pressure, 0.0)) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = v_enc

        if self.water_slot:
            if pressure > 0.0:
                q_tot = float(np.sum(coil))
                i_max = int(np.argmax(coil))
                q_max = float(coil[i_max])
                ts_ref = float(supply[i_max])
                dt_econ = ((3.0 * self.ELECTRIC_WEIGHT * 1.55e-6 * q_tot * q_max * q_max) / self.BOILER_UA) ** 0.25
                dt_cap = float(np.max(coil / (self.COIL_WK * 4.0))) + 2.0
                target_w = float(np.clip(ts_ref + max(dt_econ, dt_cap), 310.0, 350.0))
                if pressure > 14.0:
                    self.boost_until = max(self.boost_until, self.k + 4)
                if self.k < self.boost_until:
                    target_w = max(target_w, min(350.0, water + 5.0))
            else:
                target_w = self.HOT_WATER_IDLE
            if (not now) and float(np.sum(delivered)) <= 1.0:
                wait_h = self._hours_to_start(hour, day)
                lead_h = float(getattr(self, "_latest_heat_lead_h", 0.0))
                soon_ok = (self.soon_col is None) or bool(obs[self.soon_col] > 0.5) or wait_h > 1.0
                min_est = float(np.min(estimate))
                if soon_ok and lead_h > 0.0 and wait_h <= lead_h + self.BOILER_PREWARM_EXTRA_H and min_est < self.comfort[0] - 2.0:
                    target_w = float(np.clip(315.0 + 3.0 * (self.comfort[0] - min_est), 310.0, 345.0))
                else:
                    target_w = self.HOT_WATER_IDLE
            self._last_water_target = target_w
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target_w, 310.0, 350.0)

        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = p_enc

        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {
            "continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }

    def diagnostics(self):
        return {
            **{"occupancy_" + key: value for key, value in self.stats.items()},
            "occupancy_signature": self._occ_signature(),
            "occupancy_capacity": self._capacity(),
            "occupancy_day_disabled": float(self.day_off),
            "occupancy_lead_scale": float(np.mean(self.lead_scale)),
            "rls_updates": self.rls_updates,
            "rls_dead": bool(self._rls_dead),
            "env_ua_mean": float(self._theta[:, 0].mean()),
            "env_ua_prior_mean": float(self._ua.mean()),
            "nbr_k_mean": float(self._theta[:, 1].mean()),
            "electric_weight": float(self.ELECTRIC_WEIGHT),
            "comfort_weight_active": float(self._last_w_comfort),
            "water_target": float(self._last_water_target),
            "recovery_extended_group_steps": self.recovery_extended_group_steps,
            "recovery_capacity_limited_group_steps": self.recovery_capacity_limited_group_steps,
            "recovery_max_lead_hours": self.recovery_max_lead_hours,
            "precool_active_steps": self.precool_active_steps,
            "fallback_count": int(self._fallback_count),
        }

    def step_diagnostics(self):
        return {**self._preheat_trace, "fallback_count": int(self._fallback_count),
                "water_target_k": float(self._last_water_target),
                "required_heat_w": self._step_required_heat_w,
                "selected_heat_w": self._step_selected_heat_w,
                "delivered_heat_w": self._step_delivered_heat_w,
                "saturated_zones": self._step_saturated_zones}
