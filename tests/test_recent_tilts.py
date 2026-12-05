"""
test_recent_tilts.py
====================
Suíte de testes unitários e de integração (com mocks, via unittest padrão) para:
- Rate limiter deslizante, retry HTTP 429 e Smart Pruning do RiotCollector.
- Engenharia de atributos com reference_stats (zero training-serving skew).
- Cálculo do ranking Top 25 das últimas 24h (janela de contexto 28h, desempate e lane principal).
- Renderização HTML/SVG 8-bit do pódio, medalhas e tabela Top 25.
"""

import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.collector import RiotCollector
from src.features import TiltFeatureEngineer
from src.model import FEATURE_COLUMNS
from src.recent_tilts import compute_champion_tilt_ranking
from src.ui_recent_tilts import (
    WARNING_MESSAGE,
    get_8bit_medal_svg,
    render_podium_html,
    render_ranking_table_html,
)


def _make_match_row(
    match_id: str,
    puuid: str,
    start_ms: int,
    champion: str = "Ahri",
    team_position: str = "MIDDLE",
    win: int = 0,
    duration_min: float = 25.0,
    deaths: int = 8,
    kills: int = 2,
    assists: int = 3,
    surrender: int = 1,
    spell1: int = 4,
    spell2: int = 14,
) -> dict:
    return {
        "match_id": match_id,
        "puuid": puuid,
        "queue_id": 420,
        "game_start_ms": start_ms,
        "game_end_ms": int(start_ms + duration_min * 60 * 1000),
        "duration_min": duration_min,
        "win": win,
        "surrender": surrender,
        "early_surrender": 0,
        "champion": champion,
        "team_position": team_position,
        "spell1_id": spell1,
        "spell2_id": spell2,
        "kills": kills,
        "deaths": deaths,
        "assists": assists,
        "deaths_per_min": round(deaths / duration_min, 4),
        "kda": round((kills + assists) / max(1, deaths), 2),
        "cs_per_min": 6.5,
        "gold_per_min": 380.0,
        "pink_wards": 0,
        "wards_placed": 6,
        "vision_score_per_min": 0.6,
        "enemy_missing_pings": 12,
        "danger_pings": 4,
        "bait_pings": 2,
    }


class _DummyModel:
    """Classificador determinístico para testar regras de limiar e ranking."""

    def __init__(self, fixed_prob: float | None = None):
        self.fixed_prob = fixed_prob

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.fixed_prob is not None:
            p1 = np.full(len(X), self.fixed_prob, dtype=float)
        else:
            p1 = np.where(X["losses_last_3"].to_numpy() >= 3, 0.82, 0.30)
        return np.column_stack([1.0 - p1, p1])


class TestRecentTiltsPipeline(unittest.TestCase):
    def test_collector_handles_429_retry_and_counts_requests(self):
        collector = RiotCollector(api_key="RGAPI-test-key", region="americas")
        resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0"})
        resp_200 = MagicMock(status_code=200)
        resp_200.json.return_value = {"puuid": "abc-123"}

        with patch.object(collector.session, "get", side_effect=[resp_429, resp_200]), patch("time.sleep"):
            result = collector.get_puuid_by_riot_id("Test", "BR1")

        self.assertEqual(result, "abc-123")
        self.assertEqual(collector.rate_limit_hits, 1)
        self.assertEqual(collector.requests_made, 2)

    def test_collector_smart_pruning_skips_low_activity_players(self):
        collector = RiotCollector(api_key="RGAPI-test-key", region="americas")

        def fake_match_ids(puuid, count=16, start_time=None, end_time=None, start=0):
            collector.requests_made += 1
            if puuid == "casual_player":
                return ["BR1_1", "BR1_2"]  # < 4 jogos -> deve ser ignorado
            return ["BR1_10", "BR1_11", "BR1_12", "BR1_13"]

        downloaded_ids = []

        def fake_match_details(match_id):
            collector.requests_made += 1
            downloaded_ids.append(match_id)
            now_ms = int(time.time() * 1000)
            return {
                "metadata": {"matchId": match_id},
                "info": {
                    "gameDuration": 1500,
                    "gameCreation": now_ms - 3600 * 1000,
                    "gameEndTimestamp": now_ms - 2100 * 1000,
                    "queueId": 420,
                    "participants": [
                        {
                            "puuid": "marathon_player",
                            "win": False,
                            "gameEndedInSurrender": True,
                            "gameEndedInEarlySurrender": False,
                            "championName": "Yasuo",
                            "teamPosition": "MIDDLE",
                            "summoner1Id": 4,
                            "summoner2Id": 14,
                            "kills": 1,
                            "deaths": 9,
                            "assists": 2,
                            "totalMinionsKilled": 150,
                            "neutralMinionsKilled": 5,
                            "goldEarned": 9000,
                            "visionWardsBoughtInGame": 0,
                            "wardsPlaced": 5,
                            "visionScore": 12,
                            "enemyMissingPings": 8,
                            "dangerPings": 3,
                            "bait_pings": 1,
                        }
                    ],
                },
            }

        with (
            patch.object(collector, "get_active_seed_puuids", return_value=["casual_player", "marathon_player"]),
            patch.object(collector, "get_ranked_match_ids", side_effect=fake_match_ids),
            patch.object(collector, "get_match_details", side_effect=fake_match_details),
        ):
            df, stats = collector.collect_recent_24h_matches(platform="BR1", max_requests=20)

        self.assertNotIn("BR1_1", downloaded_ids)
        self.assertNotIn("BR1_2", downloaded_ids)
        self.assertEqual(downloaded_ids, ["BR1_10", "BR1_11", "BR1_12", "BR1_13"])
        self.assertEqual(stats["players_scanned"], 2)
        self.assertEqual(stats["players_qualified"], 1)
        self.assertEqual(stats["matches_collected"], 4)
        self.assertEqual(len(df), 4)

    def test_feature_engineer_uses_reference_stats_for_off_meta_detection(self):
        base_ms = 1_700_000_000_000
        train_rows = [
            _make_match_row(f"T_{i}", f"p_{i}", base_ms + i * 1000, champion="Lulu", team_position="UTILITY")
            for i in range(15)
        ]
        ref_stats = TiltFeatureEngineer.fit_reference_stats(pd.DataFrame(train_rows))
        self.assertEqual(ref_stats["champ_main_lane"]["Lulu"], "UTILITY")
        self.assertEqual(ref_stats["champ_totals"]["Lulu"], 15)

        infer_rows = [
            _make_match_row("M1", "p_live", base_ms, champion="LeeSin", team_position="JUNGLE", spell1=11),
            _make_match_row("M2", "p_live", base_ms + 30 * 60_000, champion="LeeSin", team_position="JUNGLE", spell1=11),
            _make_match_row("M3", "p_live", base_ms + 60 * 60_000, champion="Lulu", team_position="JUNGLE", spell1=11),
            _make_match_row("M4", "p_live", base_ms + 90 * 60_000, champion="LeeSin", team_position="JUNGLE", spell1=11),
        ]
        engineer = TiltFeatureEngineer(max_session_gap_min=15.0, reference_stats=ref_stats)
        df_feat = engineer.build_features(pd.DataFrame(infer_rows))

        self.assertEqual(len(df_feat), 1)
        self.assertEqual(int(df_feat.iloc[0]["troll_signals_last_3"]), 1)

    def test_ranking_respects_24h_cutoff_context_buffer_and_top25_tiebreak(self):
        now_ms = int(time.time() * 1000)
        cutoff_24h_ms = now_ms - 24 * 3600 * 1000

        rows = []
        # Jogador A: 3 jogos de contexto antes do corte (-85m, -55m, -25m) + 2 jogos dentro das últimas 24h (+5m, +35m) com Yasuo
        t0 = cutoff_24h_ms - int(85 * 60 * 1000)
        for idx in range(5):
            rows.append(
                _make_match_row(
                    f"A_{idx}",
                    "player_A",
                    t0 + idx * 30 * 60_000,
                    champion="Yasuo",
                    team_position="MIDDLE",
                    win=0,
                )
            )

        # Jogador B: sessão inteira ANTES das últimas 24h (excluída do ranking)
        old_t0 = cutoff_24h_ms - int(300 * 60 * 1000)
        for idx in range(4):
            rows.append(
                _make_match_row(
                    f"OLD_{idx}",
                    "player_OLD",
                    old_t0 + idx * 30 * 60_000,
                    champion="Teemo",
                    team_position="TOP",
                    win=0,
                )
            )

        # 30 campeões distintos com 1 tilt nas últimas 24h para validar corte Top 25
        for c_idx in range(30):
            champ_name = f"Champ{c_idx:02d}"
            p_id = f"player_c_{c_idx}"
            base = now_ms - 5 * 3600 * 1000
            for g in range(4):
                rows.append(
                    _make_match_row(
                        f"C_{c_idx}_{g}",
                        p_id,
                        base + g * 30 * 60_000,
                        champion=champ_name,
                        team_position="BOTTOM",
                        win=0,
                    )
                )

        artifact = {
            "model": _DummyModel(),
            "feature_columns": FEATURE_COLUMNS,
            "alert_threshold": 0.65,
            "model_version": "2.0.0",
            "reference_stats": {
                "champ_totals": {"Yasuo": 50},
                "champ_role_probs": {"Yasuo::MIDDLE": 0.85, "Yasuo::TOP": 0.15},
                "champ_main_lane": {"Yasuo": "MIDDLE"},
            },
        }

        res = compute_champion_tilt_ranking(
            df_raw=pd.DataFrame(rows),
            artifact=artifact,
            cutoff_ms=cutoff_24h_ms,
            top_n=25,
        )

        ranking = res["ranking"]
        summary = res["summary"]

        self.assertEqual(len(ranking), 25)
        self.assertEqual(summary["unique_tilted_champions"], 31)
        self.assertTrue(all(r["champion"] != "Teemo" for r in ranking))
        self.assertEqual(ranking[0]["champion"], "Yasuo")
        self.assertEqual(ranking[0]["tilted_matches"], 2)
        self.assertEqual(ranking[0]["main_lane"], "MID")
        self.assertEqual(ranking[0]["rank"], 1)
        self.assertEqual(ranking[-1]["rank"], 25)

    def test_ranking_empty_and_zero_tilts_edge_cases(self):
        artifact = {
            "model": _DummyModel(fixed_prob=0.10),
            "feature_columns": FEATURE_COLUMNS,
            "alert_threshold": 0.65,
            "model_version": "2.0.0",
        }
        empty_res = compute_champion_tilt_ranking(pd.DataFrame(), artifact)
        self.assertEqual(empty_res["ranking"], [])
        self.assertEqual(empty_res["summary"]["total_tilts_detected"], 0)

        now_ms = int(time.time() * 1000)
        rows = [
            _make_match_row(f"C_{i}", "calm_p", now_ms - (5 - i) * 30 * 60_000, win=1)
            for i in range(4)
        ]
        calm_res = compute_champion_tilt_ranking(pd.DataFrame(rows), artifact)
        self.assertEqual(calm_res["ranking"], [])
        self.assertEqual(calm_res["summary"]["sequences_evaluated_24h"], 1)
        self.assertEqual(calm_res["summary"]["total_tilts_detected"], 0)

    def test_ui_8bit_podium_medals_and_table_rendering(self):
        for rank in (1, 2, 3):
            svg = get_8bit_medal_svg(rank)
            self.assertIn("<svg", svg)
            self.assertIn('shape-rendering="crispEdges"', svg)

        sample_ranking = [
            {
                "rank": 1,
                "champion": "Yasuo",
                "main_lane_code": "MIDDLE",
                "main_lane": "MID",
                "main_lane_full": "Meio",
                "tilted_matches": 9,
                "evaluated_matches": 12,
                "tilt_rate": 0.75,
            },
            {
                "rank": 2,
                "champion": "Draven",
                "main_lane_code": "BOTTOM",
                "main_lane": "ADC",
                "main_lane_full": "Atirador",
                "tilted_matches": 7,
                "evaluated_matches": 10,
                "tilt_rate": 0.70,
            },
            {
                "rank": 3,
                "champion": "Viego",
                "main_lane_code": "JUNGLE",
                "main_lane": "JUNGLE",
                "main_lane_full": "Selva",
                "tilted_matches": 5,
                "evaluated_matches": 9,
                "tilt_rate": 0.56,
            },
        ]

        podium_html = render_podium_html(sample_ranking)
        self.assertIn(WARNING_MESSAGE, podium_html)
        self.assertLess(podium_html.index("Draven"), podium_html.index("Yasuo"))
        self.assertLess(podium_html.index("Yasuo"), podium_html.index("Viego"))

        # Edge cases com 0, 1 e 2 campeões não devem quebrar
        self.assertIn(WARNING_MESSAGE, render_podium_html([]))
        self.assertIn("Yasuo", render_podium_html(sample_ranking[:1]))
        self.assertIn("Draven", render_podium_html(sample_ranking[:2]))

        table_html = render_ranking_table_html(sample_ranking)
        for token in ("Yasuo", "Draven", "Viego", "MID", "ADC", "JUNGLE"):
            self.assertIn(token, table_html)

    def test_streamlit_app_e2e_navigation_and_recent_tilts_view(self):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"Erro na Home: {at.exception}")

        home_buttons = [b.label for b in at.button]
        self.assertTrue(any("Analisar os tilts mais recentes" in lbl for lbl in home_buttons))

        # Abre a nova aba de tilts mais recentes
        btn = next(b for b in at.button if "Analisar os tilts mais recentes" in b.label)
        btn.click().run()
        self.assertFalse(at.exception, f"Erro na aba recent_tilts: {at.exception}")

        md_all = "\n".join(m.value for m in at.markdown)
        self.assertIn(WARNING_MESSAGE, md_all)
        self.assertIn('shape-rendering="crispEdges"', md_all)
        self.assertIn("podium-stage", md_all)
        self.assertIn("arcade-table", md_all)
        self.assertEqual(len(at.metric), 4)

        # Retorna à Landing Page
        back_btn = next(b for b in at.button if "Voltar ao Início" in b.label)
        back_btn.click().run()
        self.assertFalse(at.exception, f"Erro ao voltar para Home: {at.exception}")


if __name__ == "__main__":
    unittest.main()
