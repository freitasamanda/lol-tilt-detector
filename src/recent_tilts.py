"""
recent_tilts.py
===============
Motor de análise em produção para a aba "Analisar os tilts mais recentes".

Responsabilidades:
- Orquestrar a coleta otimizada das últimas 24h (com buffer de +4h para contexto t-3..t-1).
- Executar engenharia de atributos (usando reference_stats do modelo em produção)
  e inferência vetorizada LightGBM em todos os jogadores elegíveis coletados.
- Consolidar o ranking Top 25 de personagens mais tiltados nas últimas 24h
  (nome do campeão, lane principal e número de partidas acima do threshold).
- Persistir e ler snapshots agregados 100% anonimizados (zero PII/PUUID/Match ID).
- Expor interface CLI para atualização agendada via GitHub Actions ou terminal local.
"""

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import joblib
import pandas as pd

from src.collector import REGION_DEFAULT_PLATFORM, RiotCollector
from src.features import TiltFeatureEngineer, VALID_POSITIONS
from src.model import PROD_MODEL_PATH, predict_tilt_batch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SNAPSHOT_DIR = Path("data/snapshots")

LANE_DISPLAY: dict[str, dict[str, str]] = {
    "TOP": {"label": "TOP", "full": "Topo", "color": "#e76f51"},
    "JUNGLE": {"label": "JUNGLE", "full": "Selva", "color": "#2a9d8f"},
    "MIDDLE": {"label": "MID", "full": "Meio", "color": "#e9c46a"},
    "BOTTOM": {"label": "ADC", "full": "Atirador", "color": "#4cc9f0"},
    "UTILITY": {"label": "SUP", "full": "Suporte", "color": "#b5838d"},
    "UNKNOWN": {"label": "FLEX", "full": "Indefinida", "color": "#94a3b8"},
}


def get_snapshot_path(region: str) -> Path:
    """Retorna o caminho padronizado do snapshot agregado anonimizado por região."""
    return SNAPSHOT_DIR / f"recent_tilts_{region.lower()}.json"


def save_snapshot(payload: dict, region: str) -> Path:
    """Salva o snapshot agregado (sem PUUIDs ou Match IDs) em JSON."""
    path = get_snapshot_path(region)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info(f"💾 Snapshot salvo em '{path}' ({len(payload.get('ranking', []))} campeões).")
    return path


def load_snapshot(region: str) -> Optional[dict]:
    """Carrega o snapshot agregado mais recente da região, caso exista."""
    path = get_snapshot_path(region)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "ranking" in data and "summary" in data:
            return data
    except Exception as exc:
        logger.warning(f"⚠️ Falha ao ler snapshot '{path}': {exc}")
    return None


def get_snapshot_age_hours(payload: Optional[dict]) -> Optional[float]:
    """Retorna a idade do snapshot em horas a partir de `collected_at_utc`."""
    if not payload:
        return None
    ts_str = payload.get("summary", {}).get("collected_at_utc")
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - dt
        return max(0.0, delta.total_seconds() / 3600.0)
    except Exception:
        return None


def resolve_main_lanes(
    df_raw: pd.DataFrame,
    reference_stats: Optional[dict] = None,
) -> dict[str, str]:
    """
    Determina a lane principal (modal) de cada campeão combinando:
    1) Contagens históricas reconstruídas dos priors do modelo (`reference_stats`);
    2) Contagens observadas no lote atual das últimas 24h.
    Garante resultado estável mesmo para campeões com poucos jogos no lote atual
    ou campeões recém-lançados ausentes no treino.
    """
    combined_counts: dict[str, dict[str, float]] = {}

    if reference_stats:
        ref_totals = reference_stats.get("champ_totals", {})
        ref_probs = reference_stats.get("champ_role_probs", {})
        for key, prob in ref_probs.items():
            if "::" not in key:
                continue
            champ, role = key.split("::", 1)
            if role not in VALID_POSITIONS:
                continue
            approx_cnt = float(ref_totals.get(champ, 0)) * float(prob)
            if approx_cnt > 0:
                combined_counts.setdefault(champ, {})
                combined_counts[champ][role] = combined_counts[champ].get(role, 0.0) + approx_cnt

        # Caso existam campeões em champ_main_lane sem entrada detalhada
        for champ, role in reference_stats.get("champ_main_lane", {}).items():
            if role in VALID_POSITIONS and champ not in combined_counts:
                combined_counts[champ] = {role: 1.0}

    if not df_raw.empty and {"champion", "team_position"}.issubset(df_raw.columns):
        df_valid = df_raw[df_raw["team_position"].isin(VALID_POSITIONS)]
        if not df_valid.empty:
            live_counts = df_valid.groupby(["champion", "team_position"]).size()
            for (champ, role), cnt in live_counts.items():
                champ_str = str(champ)
                role_str = str(role)
                combined_counts.setdefault(champ_str, {})
                combined_counts[champ_str][role_str] = (
                    combined_counts[champ_str].get(role_str, 0.0) + float(cnt)
                )

    main_lanes: dict[str, str] = {}
    for champ, role_map in combined_counts.items():
        # Maior contagem, com desempate determinístico alfabético
        best_role = sorted(role_map.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        main_lanes[champ] = best_role

    return main_lanes


def compute_champion_tilt_ranking(
    df_raw: pd.DataFrame,
    artifact: dict,
    cutoff_ms: Optional[int] = None,
    top_n: int = 25,
    collection_stats: Optional[dict] = None,
    source: str = "live_api",
) -> dict:
    """
    Executa engenharia de atributos + inferência LightGBM sobre todas as partidas coletadas,
    filtra estritamente as últimas 24h (`game_start_ms >= cutoff_ms`) e retorna o ranking
    Top N de personagens mais tiltados e metadados resumidos.
    """
    stats = dict(collection_stats or {})
    if cutoff_ms is None:
        cutoff_ms = int(stats.get("cutoff_24h_ms") or (time.time() - 24 * 3600) * 1000)

    threshold = float(artifact.get("alert_threshold", 0.65))
    reference_stats = artifact.get("reference_stats") or {}

    base_summary = {
        "region": stats.get("region", "americas"),
        "platform": stats.get("platform", REGION_DEFAULT_PLATFORM.get(stats.get("region", "americas"), "BR1")),
        "lookback_hours": int(stats.get("lookback_hours", 24)),
        "collected_at_utc": stats.get("collected_at_utc", datetime.now(timezone.utc).isoformat()),
        "alert_threshold": threshold,
        "model_version": artifact.get("model_version", "1.0.0"),
        "requests_used": int(stats.get("requests_used", 0)),
        "max_requests": int(stats.get("max_requests", 0)),
        "rate_limit_hits": int(stats.get("rate_limit_hits", 0)),
        "players_scanned": int(stats.get("players_scanned", 0)),
        "players_qualified": int(stats.get("players_qualified", 0)),
        "matches_collected": int(
            stats.get("matches_collected")
            or (df_raw["match_id"].nunique() if not df_raw.empty else 0)
        ),
        "unique_players_collected": int(
            stats.get("unique_players_in_matches")
            or (df_raw["puuid"].nunique() if not df_raw.empty else 0)
        ),
        "elapsed_sec": float(stats.get("elapsed_sec", 0.0)),
        "source": source,
    }

    if df_raw.empty:
        base_summary.update({
            "sequences_evaluated_24h": 0,
            "players_evaluated_24h": 0,
            "total_tilts_detected": 0,
            "unique_tilted_champions": 0,
            "ranking_count": 0,
        })
        return {"ranking": [], "summary": base_summary}

    engineer = TiltFeatureEngineer(
        max_session_gap_min=15.0,
        reference_stats=reference_stats if reference_stats else None,
    )
    df_feat = engineer.build_features(df_raw)

    if df_feat.empty:
        base_summary.update({
            "sequences_evaluated_24h": 0,
            "players_evaluated_24h": 0,
            "total_tilts_detected": 0,
            "unique_tilted_champions": 0,
            "ranking_count": 0,
        })
        return {"ranking": [], "summary": base_summary}

    df_scored = predict_tilt_batch(df_feat, artifact)

    # Filtra estritamente as partidas iniciadas dentro da janela de 24h
    df_24h = df_scored[df_scored["game_start_ms"] >= cutoff_ms].copy()

    if df_24h.empty:
        base_summary.update({
            "sequences_evaluated_24h": 0,
            "players_evaluated_24h": 0,
            "total_tilts_detected": 0,
            "unique_tilted_champions": 0,
            "ranking_count": 0,
        })
        return {"ranking": [], "summary": base_summary}

    main_lanes = resolve_main_lanes(df_raw, reference_stats=reference_stats)

    agg_rows: list[dict] = []
    for champ, grp in df_24h.groupby("champion"):
        tilted_count = int(grp["is_tilted"].sum())
        if tilted_count <= 0:
            continue

        evaluated_count = int(len(grp))
        tilt_rate = round(tilted_count / max(1, evaluated_count), 4)
        avg_prob = round(float(grp["prob_tilt"].mean()), 4)
        max_prob = round(float(grp["prob_tilt"].max()), 4)

        lane_code = main_lanes.get(str(champ), "UNKNOWN")
        lane_meta = LANE_DISPLAY.get(lane_code, LANE_DISPLAY["UNKNOWN"])

        agg_rows.append({
            "champion": str(champ),
            "main_lane_code": lane_code,
            "main_lane": lane_meta["label"],
            "main_lane_full": lane_meta["full"],
            "tilted_matches": tilted_count,
            "evaluated_matches": evaluated_count,
            "tilt_rate": tilt_rate,
            "avg_tilt_prob": avg_prob,
            "max_tilt_prob": max_prob,
        })

    # Ordenação determinística: mais tilts -> maior taxa de tilt -> maior prob média -> ordem alfabética
    agg_rows.sort(
        key=lambda r: (
            -r["tilted_matches"],
            -r["tilt_rate"],
            -r["avg_tilt_prob"],
            r["champion"].lower(),
        )
    )

    total_tilted_champs = len(agg_rows)
    top_rows = agg_rows[:top_n]
    for idx, row in enumerate(top_rows, start=1):
        row["rank"] = idx

    base_summary.update({
        "sequences_evaluated_24h": int(len(df_24h)),
        "players_evaluated_24h": int(df_24h["puuid"].nunique()),
        "total_tilts_detected": int(df_24h["is_tilted"].sum()),
        "unique_tilted_champions": total_tilted_champs,
        "ranking_count": len(top_rows),
    })

    return {"ranking": top_rows, "summary": base_summary}


def run_recent_tilts_analysis(
    region: str,
    api_key: str,
    artifact: dict,
    max_requests: int = 85,
    lookback_hours: int = 24,
    include_mid_elo: bool = True,
    progress_callback: Optional[Callable[[dict], None]] = None,
    save_as_snapshot: bool = False,
) -> dict:
    """
    Executa o pipeline completo de ponta a ponta (Coleta 24h -> Features -> LightGBM -> Ranking Top 25).
    """
    platform = REGION_DEFAULT_PLATFORM.get(region.lower(), "BR1")
    collector = RiotCollector(api_key=api_key, region=region.lower())
    df_raw, stats = collector.collect_recent_24h_matches(
        platform=platform,
        max_requests=max_requests,
        lookback_hours=lookback_hours,
        context_buffer_hours=4,
        min_matches_per_player=4,
        matches_per_player=16,
        include_mid_elo=include_mid_elo,
        progress_callback=progress_callback,
    )

    payload = compute_champion_tilt_ranking(
        df_raw=df_raw,
        artifact=artifact,
        cutoff_ms=stats["cutoff_24h_ms"],
        top_n=25,
        collection_stats=stats,
        source="snapshot" if save_as_snapshot else "live_api",
    )

    if save_as_snapshot and payload["ranking"]:
        save_snapshot(payload, region=region.lower())

    return payload


def _load_artifact_for_cli(model_path: Optional[str] = None) -> dict:
    candidates = [
        Path(model_path) if model_path else PROD_MODEL_PATH,
        PROD_MODEL_PATH,
        Path("models/tilt_model.joblib"),
    ]
    for path in candidates:
        if path.exists():
            return joblib.load(path)
    raise FileNotFoundError(
        "❌ Nenhum artefato de modelo encontrado em 'models/tilt_model_prod.joblib' ou 'models/tilt_model.joblib'."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Coleta partidas das últimas 24h na Riot API e gera o ranking Top 25 de campeões tiltados."
    )
    parser.add_argument(
        "--region",
        type=str,
        default="americas",
        choices=["americas", "europe", "asia", "sea"],
        help="Região de roteamento da Riot API (padrão: americas).",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=400,
        help="Orçamento máximo de requisições na API (padrão: 400).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Caminho opcional para o arquivo .joblib do modelo.",
    )
    parser.add_argument(
        "--save-snapshot",
        action="store_true",
        help="Salva o resultado agregado anonimizado em data/snapshots/recent_tilts_<region>.json.",
    )
    args = parser.parse_args()

    import os
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("RIOT_API_KEY", "").strip()
    if not api_key:
        raise ValueError("❌ RIOT_API_KEY não encontrada no ambiente (.env ou variável de ambiente).")

    artifact = _load_artifact_for_cli(args.model_path)
    result = run_recent_tilts_analysis(
        region=args.region,
        api_key=api_key,
        artifact=artifact,
        max_requests=args.max_requests,
        save_as_snapshot=args.save_snapshot,
    )

    summary = result["summary"]
    print("\n" + "=" * 62)
    print(f"🔥 RANKING DE TILTS 24H — {summary['region'].upper()} ({summary['platform']})")
    print("=" * 62)
    print(
        f"Partidas: {summary['matches_collected']} | "
        f"Jogadores coletados: {summary['unique_players_collected']} | "
        f"Sequências 24h: {summary['sequences_evaluated_24h']} | "
        f"Tilts: {summary['total_tilts_detected']}"
    )
    print("-" * 62)
    for row in result["ranking"][:10]:
        print(
            f"#{row['rank']:02d}  {row['champion']:<16} "
            f"[{row['main_lane']:<6}]  "
            f"{row['tilted_matches']:>3} tilt(s)  "
            f"({row['tilt_rate']:.0%} de {row['evaluated_matches']} jogos)"
        )
    print("=" * 62 + "\n")
