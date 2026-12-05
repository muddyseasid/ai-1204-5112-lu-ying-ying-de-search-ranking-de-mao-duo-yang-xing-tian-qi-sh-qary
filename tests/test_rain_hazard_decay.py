"""Unit tests for M3 rain_hazard_decay covering half-life decay and WAL edition propagation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from camp_site_rank.campsite_attr_pack import CampsiteAttrPackService
from camp_site_rank.core.camp_wal_store import CampWalStore, load_policy_config
from camp_site_rank.pitch_vacancy_guard import PitchVacancyGuardService
from camp_site_rank.rain_hazard_decay import RainHazardDecayService


class TestRainHazardDecay(unittest.TestCase):
    """Tests for rainfall/wind temporal decay curves, near-term pitch urgency, and WAL propagation."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="camp_m3_")
        self.policy = load_policy_config()
        self.store = CampWalStore(Path(self._tmp.name) / "state.db")
        self.packer = CampsiteAttrPackService(self.policy)
        self.guard = PitchVacancyGuardService(self.store, self.policy)
        self.decay = RainHazardDecayService(self.policy)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _base_candidate(self, site_id: str, **overrides) -> dict:
        base = {
            "site_id": site_id,
            "name": f"营地-{site_id}",
            "terrain": "valley",
            "altitude_m": 900.0,
            "has_potable_water": True,
            "has_power_hookup": True,
            "total_pitches": 20,
            "vacant_pitches": 3,
            "hours_to_checkin": 14.0,
            "historic_booking_rate": 0.75,
            "review_score": 4.8,
            "review_count": 200,
            "weekend_impressions": 240,
            "editorial_scenic_raw": 84.0,
            "nearby_drive_affinity_raw": 5.0,
            "amenity_tags": ["power_hookup", "potable_water"],
            "hourly_rain_mm": [0.0, 0.0, 0.0, 0.0],
            "hourly_wind_mps": [2.5, 2.5, 2.5, 2.5],
            "hazard_signals": [],
        }
        base.update(overrides)
        return base

    def test_early_stay_window_rain_penalized_more_heavily_than_late_stay_rain(self) -> None:
        """Within the on-site stay window, rain right at check-in outweighs later storm hours."""
        early_rain = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 15.0, 12.0, 0.0, 0.0],
            hourly_wind_mps=[3.0] * 6,
            hours_to_checkin=2.0,
            vacant_pitches=3,
        )
        late_rain = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 0.0, 0.0, 12.0, 15.0],
            hourly_wind_mps=[3.0] * 6,
            hours_to_checkin=2.0,
            vacant_pitches=3,
        )
        self.assertGreater(early_rain["decayed_rain_penalty"], late_rain["decayed_rain_penalty"])

    def test_rain_stopped_before_checkin_does_not_depress_campsite(self) -> None:
        """A storm fully cleared before arrival contributes zero stay-window rainfall penalty."""
        cleared = self.decay.preview_decay_curve(
            hourly_rain_mm=[18.0, 16.0, 0.0, 0.0, 0.0, 0.0],
            hourly_wind_mps=[3.0] * 6,
            hours_to_checkin=2.0,
            vacant_pitches=3,
        )
        sunny = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0] * 6,
            hourly_wind_mps=[3.0] * 6,
            hours_to_checkin=2.0,
            vacant_pitches=3,
        )
        self.assertEqual(cleared["decayed_rain_penalty"], 0.0)
        self.assertEqual(cleared["decayed_rain_penalty"], sunny["decayed_rain_penalty"])

    def test_near_term_scarce_pitches_receive_higher_urgency_boost(self) -> None:
        """A fair-weather site 10h away with 2 open pitches outranks one 42h away with 15 open pitches."""
        urgent = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 0.0],
            hourly_wind_mps=[2.0, 2.0, 2.0],
            hours_to_checkin=10.0,
            vacant_pitches=2,
            total_pitches=20,
        )
        relaxed = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 0.0],
            hourly_wind_mps=[2.0, 2.0, 2.0],
            hours_to_checkin=42.0,
            vacant_pitches=15,
            total_pitches=20,
        )
        self.assertGreater(urgent["near_term_vacancy_boost"], relaxed["near_term_vacancy_boost"])

    def test_heavy_rain_suppresses_near_term_urgency_boost(self) -> None:
        """Even with 1 remaining pitch close to check-in, heavy rain suppresses the urgency boost."""
        clear_boost = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 0.0],
            hourly_wind_mps=[2.0, 2.0, 2.0],
            hours_to_checkin=8.0,
            vacant_pitches=1,
        )["near_term_vacancy_boost"]
        storm_boost = self.decay.preview_decay_curve(
            hourly_rain_mm=[16.0, 18.0, 14.0],
            hourly_wind_mps=[12.0, 14.0, 11.0],
            hours_to_checkin=8.0,
            vacant_pitches=1,
        )["near_term_vacancy_boost"]
        self.assertGreater(clear_boost, storm_boost)

    def test_horizon_beyond_near_term_cutoff_has_zero_boost(self) -> None:
        """Check-in windows beyond 48 hours receive zero near-term urgency boost."""
        far = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0],
            hourly_wind_mps=[2.0, 2.0],
            hours_to_checkin=72.0,
            vacant_pitches=2,
        )
        self.assertEqual(far["near_term_vacancy_boost"], 0.0)

    def test_yellow_alert_campsite_cannot_reach_full_near_term_boost(self) -> None:
        """A YELLOW advisory keeps a partial boost but never the full cap, unlike a CLEAR site."""
        common = dict(
            hourly_rain_mm=[0.0, 0.0, 0.0],
            hourly_wind_mps=[2.0, 2.0, 2.0],
            hours_to_checkin=8.0,
            vacant_pitches=1,
        )
        clear = self.decay.preview_decay_curve(**common, alert_level="CLEAR")
        yellow = self.decay.preview_decay_curve(**common, alert_level="YELLOW")
        self.assertGreater(clear["near_term_vacancy_boost"], 0.0)
        self.assertGreater(yellow["near_term_vacancy_boost"], 0.0)
        self.assertEqual(yellow["boost_cap_ratio"], 0.45)
        self.assertLess(
            yellow["near_term_vacancy_boost"],
            clear["near_term_vacancy_boost"] * 0.45 + 1e-6,
        )

    def test_stay_window_gust_over_limit_caps_boost_but_keeps_partial(self) -> None:
        """Gusts at/above the severe-wind limit during the stay cap the boost at the wind ratio."""
        calm = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 0.0],
            hourly_wind_mps=[2.0, 2.5, 2.2],
            hours_to_checkin=1.0,
            vacant_pitches=1,
        )
        # Borderline-over-limit gusts: trip the hard cap while the continuous gate stays positive
        gale = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 0.0],
            hourly_wind_mps=[2.0, 15.6, 15.8],
            hours_to_checkin=1.0,
            vacant_pitches=1,
        )
        self.assertTrue(gale["wind_overflow_limit"])
        self.assertEqual(gale["boost_cap_ratio"], 0.50)
        self.assertGreater(gale["near_term_vacancy_boost"], 0.0)
        self.assertLess(gale["near_term_vacancy_boost"], calm["near_term_vacancy_boost"])
        self.assertLess(
            gale["near_term_vacancy_boost"],
            calm["near_term_vacancy_boost"] * 0.50 + 1e-6,
        )

    def test_pre_arrival_gale_does_not_trigger_wind_overflow_gate(self) -> None:
        """Gusts that end before check-in must not count as a stay-window wind overflow."""
        pre_arrival = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 0.0],
            hourly_wind_mps=[17.0, 2.5, 2.2],
            hours_to_checkin=1.0,
            vacant_pitches=1,
        )
        self.assertFalse(pre_arrival["wind_overflow_limit"])
        self.assertEqual(pre_arrival["boost_cap_ratio"], 1.0)

    def test_yellow_alert_plus_wind_overflow_uses_stricter_combined_cap(self) -> None:
        """When both gates fire, the minimum cap ratio wins and a partial boost still survives."""
        combined = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 0.0],
            hourly_wind_mps=[2.0, 15.6, 15.8],
            hours_to_checkin=1.0,
            vacant_pitches=1,
            alert_level="YELLOW",
        )
        self.assertTrue(combined["wind_overflow_limit"])
        self.assertEqual(combined["boost_cap_ratio"], 0.45)
        self.assertGreater(combined["near_term_vacancy_boost"], 0.0)

    def test_orange_and_red_alerts_receive_zero_near_term_boost(self) -> None:
        """Hard hazard alerts suppress near-term urgency entirely regardless of fair-weather gates."""
        for level in ("ORANGE", "RED"):
            preview = self.decay.preview_decay_curve(
                hourly_rain_mm=[0.0, 0.0],
                hourly_wind_mps=[2.0, 2.0],
                hours_to_checkin=6.0,
                vacant_pitches=1,
                alert_level=level,
            )
            self.assertEqual(preview["near_term_vacancy_boost"], 0.0, msg=level)
            self.assertEqual(preview["boost_cap_ratio"], 0.0)

    def test_borderline_forecast_conservatively_damps_but_retains_partial_boost(self) -> None:
        """A borderline rainy/windy stay keeps part of the urgency boost instead of all-or-nothing."""
        fair = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 0.0],
            hourly_wind_mps=[2.0, 2.0, 2.0],
            hours_to_checkin=8.0,
            vacant_pitches=1,
        )
        borderline = self.decay.preview_decay_curve(
            hourly_rain_mm=[4.0, 5.0, 4.5],
            hourly_wind_mps=[9.0, 10.0, 9.5],
            hours_to_checkin=1.0,
            vacant_pitches=1,
        )
        self.assertGreater(borderline["near_term_vacancy_boost"], 0.0)
        self.assertLess(borderline["near_term_vacancy_boost"], fair["near_term_vacancy_boost"])
        self.assertGreater(borderline["boost_weather_gate"], 0.0)

    def test_forecast_ending_before_checkin_conservatively_uses_last_step(self) -> None:
        """When the forecast horizon ends pre-arrival, the closest step carries forward as proxy."""
        carried = self.decay.preview_decay_curve(
            hourly_rain_mm=[0.0, 0.0, 9.0],
            hourly_wind_mps=[2.0, 2.0, 12.0],
            hours_to_checkin=10.0,
            vacant_pitches=3,
        )
        self.assertGreater(carried["decayed_rain_penalty"], 0.0)
        self.assertGreater(carried["decayed_wind_penalty"], 0.0)

    def test_wal_hazard_update_propagates_to_decay_score_and_edition(self) -> None:
        """Updating a site's alert level to RED in M5 WAL immediately flips M3 output to hard_blocked."""
        cand = self._base_candidate("camp-prop-01")
        pack = self.packer.pack_batch("req-prop-1", [cand])
        snap_v1 = self.guard.sync_candidates(pack.vectors)
        rep_v1 = self.decay.compute_decay_adjustments(pack, snap_v1)
        adj_v1 = rep_v1.adjustment_map()["camp-prop-01"]
        self.assertFalse(adj_v1.hard_blocked)
        self.assertGreater(adj_v1.net_weather_vacancy_score, 0.4)

        # Escalate alert to RED in M5 WAL
        site_ver = snap_v1.snapshots["camp-prop-01"].version
        self.guard.update_site_hazard_and_vacancy(
            site_id="camp-prop-01",
            expected_version=site_ver,
            vacant_pitches=3,
            alert_level="RED",
            alert_reason="sudden_mountain_flash_flood",
        )
        snap_v2 = self.guard.sync_candidates(pack.vectors)
        rep_v2 = self.decay.compute_decay_adjustments(pack, snap_v2)
        adj_v2 = rep_v2.adjustment_map()["camp-prop-01"]

        self.assertGreater(rep_v2.state_edition, rep_v1.state_edition)
        self.assertTrue(adj_v2.hard_blocked)
        self.assertEqual(adj_v2.net_weather_vacancy_score, -1.0)
        self.assertEqual(rep_v2.blocked_count, 1)

    def test_wind_gust_decay_scales_monotonically_above_calm_threshold(self) -> None:
        """Strong wind gusts above calm threshold monotonically increase decayed wind penalty."""
        calm = self.decay.preview_decay_curve([0.0, 0.0], [3.0, 3.5], 12.0, 3)
        gale = self.decay.preview_decay_curve([0.0, 0.0], [15.0, 16.0], 12.0, 3)
        self.assertEqual(calm["decayed_wind_penalty"], 0.0)
        self.assertGreater(gale["decayed_wind_penalty"], 0.5)

    def test_empty_batch_decay_report_is_safe(self) -> None:
        """Empty candidate packs produce a clean zero-count HazardDecayReport."""
        empty_pack = self.packer.pack_batch("req-empty-m3", [])
        snap = self.guard.get_edition_snapshot()
        report = self.decay.compute_decay_adjustments(empty_pack, snap)
        self.assertEqual(len(report.adjustments), 0)
        self.assertEqual(report.blocked_count, 0)


if __name__ == "__main__":
    unittest.main()
