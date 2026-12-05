"""
train_production_model.py
=========================
Script de coleta ampliada (sem vazamento temporal com as últimas 24h) e treinamento
do artefato de produção `models/tilt_model_prod.joblib`.

Uso:
    python -m src.train_production_model --region americas --max-requests 270
"""

import argparse
import logging
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.collector import REGION_DEFAULT_PLATFORM, RiotCollector
from src.features import TiltFeatureEngineer
from src.model import PROD_MODEL_PATH, TiltModelTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def collect_historical_training_matches(
    api_key: str,
    region: str = "americas",
    max_requests: int = 270,
    days_back: int = 7,
    exclude_last_hours: int = 24,
    min_matches_per_player: int = 8,
    matches_per_player: int = 25,
) -> pd.DataFrame:
    """
    Coleta partidas ranqueadas históricas estritamente anteriores às últimas `exclude_last_hours`
    horas, priorizando jogadores com alta densidade de sessões (Smart Pruning >= 8 jogos).
    """
    collector = RiotCollector(api_key=api_key, region=region)
    platform = REGION_DEFAULT_PLATFORM.get(region.lower(), "BR1")

    now_epoch = int(time.time())
    end_time = now_epoch - exclude_last_hours * 3600
    start_time = now_epoch - days_back * 24 * 3600

    start_reqs = collector.requests_made
    seed_puuids = collector.get_active_seed_puuids(
        platform=platform,
        include_mid_elo=True,
        max_seeds=max(150, max_requests),
    )

    processed_matches: set[str] = set()
    all_rows: list[dict] = []
    players_qualified = 0

    for puuid in seed_puuids:
        remaining = max_requests - (collector.requests_made - start_reqs)
        if remaining <= 1:
            break

        match_ids = collector.get_ranked_match_ids(
            puuid=puuid,
            count=matches_per_player,
            start_time=start_time,
            end_time=end_time,
        )
        if len(match_ids) < min_matches_per_player:
            continue

        new_ids = [m_id for m_id in match_ids if m_id not in processed_matches]
        already_have = len(match_ids) - len(new_ids)
        remaining = max_requests - (collector.requests_made - start_reqs)
        if already_have + remaining < 4:
            if remaining < 4:
                break
            continue

        players_qualified += 1
        for m_id in new_ids:
            if (collector.requests_made - start_reqs) >= max_requests:
                break
            processed_matches.add(m_id)
            m_data = collector.get_match_details(m_id)
            if not m_data:
                continue
            all_rows.extend(collector.parse_match_participants(m_data))

        if players_qualified % 3 == 0:
            logger.info(
                f"📊 Coleta de treino: {len(processed_matches)} partidas únicas | "
                f"{players_qualified} jogadores | {collector.requests_made - start_reqs}/{max_requests} reqs."
            )

    if not all_rows:
        return pd.DataFrame()
    return pd.DataFrame(all_rows).drop_duplicates(subset=["match_id", "puuid"]).reset_index(drop=True)


def train_production_artifact(
    raw_path: Path = Path("data/raw/matches_raw.parquet"),
    model_path: Path = PROD_MODEL_PATH,
    alert_threshold: float = 0.65,
) -> dict:
    """Treina e salva o artefato de produção com reference_stats embutidos."""
    if not raw_path.exists():
        raise FileNotFoundError(f"❌ Base bruta não encontrada em '{raw_path}'.")

    df_raw = pd.read_parquet(raw_path)
    logger.info(
        f"📦 Base de treino consolidada: {len(df_raw)} linhas | "
        f"{df_raw['match_id'].nunique()} partidas | {df_raw['puuid'].nunique()} jogadores."
    )

    ref_stats = TiltFeatureEngineer.fit_reference_stats(df_raw)
    engineer = TiltFeatureEngineer(max_session_gap_min=15.0)
    df_feat = engineer.build_features(df_raw)

    features_out = Path("data/processed/features.parquet")
    features_out.parent.mkdir(parents=True, exist_ok=True)
    df_feat.to_parquet(features_out, index=False)

    trainer = TiltModelTrainer(alert_threshold=alert_threshold, n_splits=5)
    artifact = trainer.fit_and_save(
        df_feat,
        model_path=str(model_path),
        reference_stats=ref_stats,
    )
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Coleta histórico e treina o modelo de produção.")
    parser.add_argument("--region", type=str, default="americas", choices=["americas", "europe", "asia", "sea"])
    parser.add_argument("--max-requests", type=int, default=270)
    parser.add_argument("--skip-collect", action="store_true", help="Apenas re-treina usando data/raw/matches_raw.parquet")
    args = parser.parse_args()

    raw_file = Path("data/raw/matches_raw.parquet")

    if not args.skip_collect:
        load_dotenv()
        api_key = os.getenv("RIOT_API_KEY", "").strip()
        if not api_key:
            raise ValueError("❌ RIOT_API_KEY não configurada no .env.")

        df_new = collect_historical_training_matches(
            api_key=api_key,
            region=args.region,
            max_requests=args.max_requests,
        )
        if not df_new.empty:
            if raw_file.exists():
                df_old = pd.read_parquet(raw_file)
                df_merged = (
                    pd.concat([df_old, df_new], ignore_index=True)
                    .drop_duplicates(subset=["match_id", "puuid"])
                    .reset_index(drop=True)
                )
            else:
                df_merged = df_new
            raw_file.parent.mkdir(parents=True, exist_ok=True)
            df_merged.to_parquet(raw_file, index=False)
            logger.info(f"💾 Base bruta atualizada em '{raw_file}' ({len(df_merged)} linhas).")

    artifact = train_production_artifact(raw_path=raw_file, model_path=PROD_MODEL_PATH)
    m = artifact["metrics"]
    print("\n" + "=" * 58)
    print("🚀 MODELO DE PRODUÇÃO TREINADO E SALVO")
    print("=" * 58)
    print(f"• Artefato             : {PROD_MODEL_PATH}")
    print(f"• Versão               : {artifact['model_version']}")
    print(f"• Sequências válidas   : {m['total_samples']} ({m['unique_players']} jogadores)")
    print(f"• Campeões com priors  : {len(artifact['reference_stats'].get('champ_main_lane', {}))}")
    print(f"• ROC-AUC (GroupKFold) : {m['roc_auc']:.4f}")
    print(f"• PR-AUC  (GroupKFold) : {m['pr_auc']:.4f}")
    print(f"• Threshold            : >= {m['alert_threshold']:.0%}")
    print(f"• Precisão no Alerta   : {m['precision_at_threshold']:.1%} ({m['alerts_triggered']} alertas)")
    print("=" * 58 + "\n")
