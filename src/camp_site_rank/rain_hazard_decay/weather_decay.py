"""Exponential half-life rainfall/wind hazard decay and near-term vacant pitch boost curves.

Risk windows are aligned to the actual on-site stay period: forecast steps at or after the
check-in hour drive both hazard penalties and urgency gating, so a storm that fully clears
before arrival no longer depresses a campsite. When the forecast ends before check-in, the
step closest to check-in is conservatively carried forward as a singleton stay proxy.
"""

from __future__ import annotations

import math
from typing import Any

from camp_site_rank.campsite_attr_pack.contracts import BatchPackSummary, PackedCampsiteVector
from camp_site_rank.pitch_vacancy_guard.contracts import (
    InventoryEditionSnapshot,
    PitchHazardSnapshot,
)
from camp_site_rank.rain_hazard_decay.contracts import (
    HazardDecayReport,
    WeatherVacancyAdjustment,
)

ALERT_PENALTY_TABLE: dict[str, float] = {
    "CLEAR": 0.0,
    "YELLOW": 0.14,
    "ORANGE": 0.45,
    "RED": 1.0,
    "SOLDOUT": 1.0,
}


class WeatherDecayCurveEngine:
    """Computes stay-window-decayed rain/wind penalties and gated near-term open-pitch boosts."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self._rain_half_life = max(1.0, float(cfg.get("rain_half_life_hours", 14.0)))
        self._wind_half_life = max(1.0, float(cfg.get("wind_half_life_hours", 10.0)))
        self._severe_rain_mm = max(1.0, float(cfg.get("severe_rain_mm_per_hr", 18.0)))
        self._severe_wind_mps = max(1.0, float(cfg.get("severe_wind_mps", 15.5)))
        self._near_term_horizon = max(1.0, float(cfg.get("near_term_horizon_hours", 48.0)))
        self._boost_cap = max(0.0, float(cfg.get("near_term_urgency_boost_cap", 0.36)))
        # Borderline-forecast policy: conservative suppression that still preserves a partial boost
        self._wind_gate_coef = max(0.1, float(cfg.get("near_term_boost_wind_gate_coefficient", 1.30)))
        self._boost_gate_floor = min(1.0, max(0.0, float(cfg.get("near_term_boost_gate_floor", 0.10))))
        self._yellow_cap_ratio = min(1.0, max(0.0, float(cfg.get("near_term_boost_yellow_alert_cap_ratio", 0.45))))
        self._wind_overflow_cap_ratio = min(
            1.0, max(0.0, float(cfg.get("near_term_boost_wind_overflow_cap_ratio", 0.50)))
        )
        self._scarcity_floor = int(cfg.get("low_vacancy_scarcity_floor", 1))
        self._scarcity_ceil = max(self._scarcity_floor, int(cfg.get("low_vacancy_scarcity_ceil", 6)))

    @property
    def severe_wind_mps(self) -> float:
        """Stay-window gust threshold above which the urgency boost is capped conservatively."""
        return self._severe_wind_mps

    def _half_life_weight(self, hour_offset: float, half_life_hours: float) -> float:
        """Compute exponential decay weight 2^(-t / half_life)."""
        return math.exp(-math.log(2.0) * max(0.0, hour_offset) / half_life_hours)

    def _stay_window_series(self, hourly_values: tuple[float, ...], hours_to_checkin: float) -> tuple[float, ...]:
        """Slice the forecast to the on-site stay window starting at the check-in hour.

        Forecast step ``k`` covers hour offset ``k`` from "now". Steps with
        ``k >= hours_to_checkin`` overlap the actual stay; decay offsets are later re-based to
        zero at check-in. If the forecast horizon ends before arrival, the closest pre-arrival
        step is carried forward as a conservative singleton proxy instead of pretending the
        hazard has vanished.
        """
        if not hourly_values:
            return ()
        start_idx = max(0, int(math.floor(max(0.0, hours_to_checkin))))
        if start_idx < len(hourly_values):
            return tuple(float(v) for v in hourly_values[start_idx:])
        # Forecast ends before check-in: keep the last available step as the stay proxy
        return (float(hourly_values[-1]),)

    def stay_window_peak(self, hourly_values: tuple[float, ...], hours_to_checkin: float) -> float:
        """Return the maximum forecast value inside the on-site stay window (0.0 when empty)."""
        stay_series = self._stay_window_series(hourly_values, hours_to_checkin)
        return max(stay_series) if stay_series else 0.0

    def decayed_rain_risk(self, hourly_rain_mm: tuple[float, ...], hours_to_checkin: float) -> float:
        """Aggregate stay-window rainfall risk with half-life decay re-based at check-in."""
        stay_rain = self._stay_window_series(hourly_rain_mm, hours_to_checkin)
        if not stay_rain:
            return 0.04
        weighted_risk = 0.0
        weight_sum = 0.0
        for hour_idx, rain_mm in enumerate(stay_rain):
            step_w = self._half_life_weight(float(hour_idx), self._rain_half_life)
            base_norm = min(1.0, max(0.0, rain_mm) / self._severe_rain_mm)
            # Convex ramp penalizes downpours disproportionately over drizzle
            convex_risk = 0.60 * base_norm + 0.40 * (base_norm ** 1.65)
            weighted_risk += step_w * convex_risk
            weight_sum += step_w
        mean_risk = (weighted_risk / weight_sum) if weight_sum > 0.0 else 0.0
        return round(max(0.0, min(1.0, mean_risk)), 6)

    def decayed_wind_risk(self, hourly_wind_mps: tuple[float, ...], hours_to_checkin: float) -> float:
        """Aggregate stay-window wind gust hazard over the tent-stability threshold with decay."""
        stay_wind = self._stay_window_series(hourly_wind_mps, hours_to_checkin)
        if not stay_wind:
            return 0.03
        weighted_risk = 0.0
        weight_sum = 0.0
        calm_threshold = 4.5
        span = max(1.0, self._severe_wind_mps - calm_threshold)
        for hour_idx, wind_mps in enumerate(stay_wind):
            step_w = self._half_life_weight(float(hour_idx), self._wind_half_life)
            excess = max(0.0, wind_mps - calm_threshold)
            norm = min(1.0, excess / span)
            step_risk = 0.50 * norm + 0.50 * (norm ** 1.5)
            weighted_risk += step_w * step_risk
            weight_sum += step_w
        mean_risk = (weighted_risk / weight_sum) if weight_sum > 0.0 else 0.0
        return round(max(0.0, min(1.0, mean_risk)), 6)

    def near_term_vacancy_boost(
        self,
        vacant_pitches: int,
        total_pitches: int,
        hours_to_checkin: float,
        rain_penalty: float,
        wind_penalty: float,
        hard_blocked: bool,
        alert_level: str = "CLEAR",
        wind_overflow_limit: bool = False,
    ) -> tuple[float, float, float]:
        """Compute gated urgency boost for scarce near-term open pitches.

        Returns ``(boost, effective_gate, cap_ratio)``. The rain-only gate of the original
        curve is extended with a wind gate and an alert gate:

        * hard-blocked / ORANGE / RED / SOLDOUT sites receive zero boost;
        * a YELLOW advisory may keep at most ``yellow_alert_cap_ratio`` of the full cap;
        * stay-window gusts at or above the severe-wind limit may keep at most
          ``wind_overflow_cap_ratio`` of the full cap;
        * borderline rain/wind forecasts are conservatively damped but never fully zeroed by
          the continuous gates, so a partial boost survives uncertain weather.
        """
        if hard_blocked or vacant_pitches < self._scarcity_floor:
            return 0.0, 0.0, 0.0
        normalized_alert = alert_level.strip().upper()
        if normalized_alert in {"ORANGE", "RED", "SOLDOUT"}:
            return 0.0, 0.0, 0.0
        if hours_to_checkin > self._near_term_horizon:
            return 0.0, 0.0, 0.0

        # Urgency increases as check-in approaches within the near-term window
        time_urgency = math.exp(-max(0.0, hours_to_checkin) / (self._near_term_horizon * 0.55))
        # Scarce open inventory (1..scarcity_ceil pitches) receives higher urgency than abundant lots
        if vacant_pitches <= self._scarcity_ceil:
            scarcity = 1.0 - 0.11 * float(vacant_pitches - self._scarcity_floor)
        else:
            ratio = vacant_pitches / float(max(1, total_pitches))
            scarcity = max(0.12, 0.35 * (1.0 - min(1.0, ratio)))

        # Continuous weather gates: conservative damping with a non-zero retention floor so
        # borderline forecasts suppress most of the urgency boost but never erase it entirely.
        # Hard safety is enforced separately through the cap ratio (yellow / wind overflow).
        rain_gate = max(0.0, 1.0 - 1.45 * rain_penalty)
        wind_gate = max(self._boost_gate_floor, 1.0 - self._wind_gate_coef * wind_penalty)
        effective_gate = rain_gate * wind_gate

        # Hard ceiling so wind-over-limit / yellow-advisory campsites can never reach full boost.
        # When the ceiling binds it replaces (rather than relaxes) the continuous gate, ensuring
        # the retention floor cannot lift a capped site back above its configured ratio.
        cap_ratio = 1.0
        if normalized_alert == "YELLOW":
            cap_ratio = min(cap_ratio, self._yellow_cap_ratio)
        if wind_overflow_limit:
            cap_ratio = min(cap_ratio, self._wind_overflow_cap_ratio)

        base_urgency = self._boost_cap * time_urgency * max(0.0, scarcity)
        if cap_ratio < 1.0:
            boost = base_urgency * cap_ratio
            effective_gate = cap_ratio
        else:
            boost = base_urgency * effective_gate
        return round(max(0.0, boost), 6), round(effective_gate, 6), round(cap_ratio, 6)

    def evaluate_site(
        self,
        vec: PackedCampsiteVector,
        wal_snap: PitchHazardSnapshot | None,
        state_edition: int,
    ) -> WeatherVacancyAdjustment:
        """Evaluate combined weather decay and WAL-synced vacancy urgency for a single site."""
        eff_vacant = wal_snap.vacant_pitches if wal_snap is not None else vec.vacant_pitches
        alert_level = wal_snap.alert_level if wal_snap is not None else "CLEAR"
        hard_blocked = wal_snap.hard_blocked if wal_snap is not None else (eff_vacant <= 0)
        promo_delta = wal_snap.promo_delta if wal_snap is not None else 0.0

        rain_pen = self.decayed_rain_risk(vec.hourly_rain_mm, vec.hours_to_checkin)
        wind_pen = self.decayed_wind_risk(vec.hourly_wind_mps, vec.hours_to_checkin)
        alert_pen = ALERT_PENALTY_TABLE.get(alert_level.upper(), 0.25)

        # Wind-over-limit judgment uses only the actual stay window, not pre-arrival gusts
        stay_peak_wind = self.stay_window_peak(vec.hourly_wind_mps, vec.hours_to_checkin)
        wind_overflow = stay_peak_wind >= self._severe_wind_mps

        vacancy_boost, boost_gate, boost_cap_ratio = self.near_term_vacancy_boost(
            vacant_pitches=eff_vacant,
            total_pitches=vec.total_pitches,
            hours_to_checkin=vec.hours_to_checkin,
            rain_penalty=rain_pen,
            wind_penalty=wind_pen,
            hard_blocked=hard_blocked,
            alert_level=alert_level,
            wind_overflow_limit=wind_overflow,
        )

        if hard_blocked:
            net_score = -1.0
            reason = f"blocked_by_{alert_level.lower()}_edition_{state_edition}"
        else:
            net_score = (
                0.50
                + vacancy_boost
                + promo_delta
                - 0.58 * rain_pen
                - 0.32 * wind_pen
                - 0.45 * alert_pen
            )
            net_score = max(-0.95, min(1.0, net_score))
            reason = (
                f"rain_pen={rain_pen:.3f},wind_pen={wind_pen:.3f},"
                f"near_term_boost={vacancy_boost:.3f},boost_gate={boost_gate:.3f},"
                f"boost_cap_ratio={boost_cap_ratio:.3f},vacant={eff_vacant}"
            )

        stay_peak_rain = self.stay_window_peak(vec.hourly_rain_mm, vec.hours_to_checkin)

        return WeatherVacancyAdjustment(
            site_id=vec.site_id,
            terrain=vec.terrain,
            state_edition=state_edition,
            effective_vacant_pitches=eff_vacant,
            alert_level=alert_level,
            hard_blocked=hard_blocked,
            decayed_rain_penalty=rain_pen,
            decayed_wind_penalty=wind_pen,
            alert_severity_penalty=round(alert_pen, 6),
            near_term_vacancy_boost=vacancy_boost,
            boost_weather_gate=boost_gate,
            boost_cap_ratio=boost_cap_ratio,
            promo_delta=round(promo_delta, 6),
            net_weather_vacancy_score=round(net_score, 6),
            stay_window_peak_rain_mm=round(stay_peak_rain, 3),
            stay_window_peak_wind_mps=round(stay_peak_wind, 3),
            explanation=reason,
        )

    def evaluate_batch(
        self,
        pack_summary: BatchPackSummary,
        edition_snapshot: InventoryEditionSnapshot,
    ) -> HazardDecayReport:
        """Compute stay-window hazard penalties and gated vacancy boosts across the entire batch."""
        if pack_summary.empty_batch or not pack_summary.vectors:
            return HazardDecayReport(
                request_id=pack_summary.request_id,
                state_edition=edition_snapshot.state_edition,
                adjustments=(),
                blocked_count=0,
                boosted_near_term_count=0,
                mean_rain_penalty=0.0,
            )

        results: list[WeatherVacancyAdjustment] = []
        blocked_count = 0
        boosted_count = 0

        for vec in pack_summary.vectors:
            wal_snap = edition_snapshot.snapshots.get(vec.site_id)
            adj = self.evaluate_site(vec, wal_snap, edition_snapshot.state_edition)
            results.append(adj)
            if adj.hard_blocked:
                blocked_count += 1
            if adj.near_term_vacancy_boost >= 0.05:
                boosted_count += 1

        mean_rain = sum(item.decayed_rain_penalty for item in results) / float(len(results))
        return HazardDecayReport(
            request_id=pack_summary.request_id,
            state_edition=edition_snapshot.state_edition,
            adjustments=tuple(results),
            blocked_count=blocked_count,
            boosted_near_term_count=boosted_count,
            mean_rain_penalty=round(mean_rain, 6),
        )
