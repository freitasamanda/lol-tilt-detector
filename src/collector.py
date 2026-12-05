"""
collector.py
============
Módulo responsável pela coleta resiliente de dados de partidas ranqueadas
da API oficial da Riot Games (Endpoints: Account-v1, League-v4 e Match-v5).

Funcionalidades principais:
- Conversão de Riot ID (GameName#TagLine) para PUUID global ou busca automática
  de jogadores ativos no Challenger.
- Controle automático de Rate Limit (HTTP 429) respeitando o header 'Retry-After'.
- Coleta em grafo (BFS - Breadth-First Search) a partir de um jogador semente,
  permitindo escalar a base de dados para centenas de invocadores.
- Extração de telemetria relevante para detecção de tilt (mortes, visão, pings,
  rendições, feitiços e posição jogada).
- Armazenamento eficiente em formato colunar Parquet.
"""

import os
import random
import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from collections import deque
from typing import Callable, Optional

import requests
import pandas as pd
from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# Mapeamento oficial entre roteamento regional (Match-v5 / Account-v1)
# e plataformas de servidor (League-v4).
REGION_DEFAULT_PLATFORM: dict[str, str] = {
    "americas": "BR1",
    "europe": "EUW1",
    "asia": "KR",
    "sea": "OC1",
}

REGION_PLATFORMS: dict[str, list[str]] = {
    "americas": ["BR1", "NA1", "LA1", "LA2"],
    "europe": ["EUW1", "EUN1", "TR1", "RU"],
    "asia": ["KR", "JP1"],
    "sea": ["OC1", "SG2", "TW2", "VN2"],
}


class RiotCollector:
    """
    Cliente para comunicação com a Riot Games API com suporte a rate limiting
    em janela deslizante (20 req/1s e 100 req/2min) e extração estruturada de partidas.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        region: str = "americas",
        max_req_per_1s: int = 18,
        max_req_per_120s: int = 92,
    ):
        load_dotenv()
        self.api_key = api_key or os.getenv("RIOT_API_KEY")
        self.region = (region or os.getenv("RIOT_REGION", "americas")).lower()

        if not self.api_key or "sua-chave-aqui" in self.api_key:
            raise ValueError(
                "❌ RIOT_API_KEY não encontrada ou inválida! "
                "Configure o arquivo .env ou passe a chave diretamente."
            )

        self.headers = {"X-Riot-Token": self.api_key}
        self.base_url = f"https://{self.region}.api.riotgames.com"
        self.session = requests.Session()
        self.session.headers.update(self.headers)

        # Limites conservadores para Personal/Development Key (margem abaixo de 20/1s e 100/120s)
        self.max_req_per_1s = max_req_per_1s
        self.max_req_per_120s = max_req_per_120s
        self._req_timestamps_1s: deque[float] = deque()
        self._req_timestamps_120s: deque[float] = deque()
        self.requests_made: int = 0
        self.rate_limit_hits: int = 0

    def _throttle(self) -> None:
        """Aplica rate limiting adaptativo por janela deslizante (1s e 120s)."""
        while True:
            now = time.monotonic()

            while self._req_timestamps_1s and (now - self._req_timestamps_1s[0]) >= 1.05:
                self._req_timestamps_1s.popleft()

            while self._req_timestamps_120s and (now - self._req_timestamps_120s[0]) >= 121.0:
                self._req_timestamps_120s.popleft()

            wait_1s = 0.0
            if len(self._req_timestamps_1s) >= self.max_req_per_1s:
                wait_1s = 1.05 - (now - self._req_timestamps_1s[0])

            wait_120s = 0.0
            if len(self._req_timestamps_120s) >= self.max_req_per_120s:
                wait_120s = 121.0 - (now - self._req_timestamps_120s[0])

            wait_time = max(wait_1s, wait_120s)
            if wait_time > 0:
                if wait_time >= 5.0:
                    logger.info(f"⏳ Aguardando liberação da janela da Riot API ({wait_time:.1f}s)...")
                time.sleep(min(wait_time + 0.05, 125.0))
                continue

            ts = time.monotonic()
            self._req_timestamps_1s.append(ts)
            self._req_timestamps_120s.append(ts)
            break

    def _make_request(
        self,
        url: str,
        params: Optional[dict] = None,
        max_retries: int = 4,
    ) -> Optional[dict | list]:
        """Executa uma requisição GET com tratamento automático de Rate Limit (429) e erros 5xx."""
        attempts = 0
        while attempts <= max_retries:
            self._throttle()
            self.requests_made += 1
            try:
                response = self.session.get(url, params=params, timeout=15)
            except requests.RequestException as exc:
                attempts += 1
                logger.warning(f"🌐 Erro de conexão com a Riot API ({exc}). Tentativa {attempts}/{max_retries}...")
                if attempts > max_retries:
                    return None
                time.sleep(2 * attempts)
                continue

            if response.status_code == 200:
                return response.json()

            elif response.status_code == 429:
                self.rate_limit_hits += 1
                attempts += 1
                retry_after = int(response.headers.get("Retry-After", 10))
                logger.warning(f"⏳ Rate limit atingido (429). Aguardando {retry_after}s...")
                if attempts > max_retries:
                    return None
                time.sleep(retry_after + 1)
                continue

            elif response.status_code == 404:
                logger.warning(f"⚠️ Recurso não encontrado (404): {url}")
                return None

            elif response.status_code in (401, 403):
                raise PermissionError(
                    "🔑 Chave da Riot expirada ou sem permissão (401/403). "
                    "Gere uma nova chave em https://developer.riotgames.com/"
                )

            elif response.status_code >= 500:
                attempts += 1
                logger.warning(f"🔧 Erro interno na Riot ({response.status_code}). Tentando em 5s...")
                if attempts > max_retries:
                    return None
                time.sleep(5)
                continue

            else:
                logger.error(f"❌ Erro inesperado {response.status_code}: {response.text}")
                return None

        return None

    def get_puuid_by_riot_id(self, game_name: str, tag_line: str) -> Optional[str]:
        """Converte um Riot ID (ex: 'Nick', 'BR1') no identificador único global (PUUID)."""
        url = f"{self.base_url}/riot/account/v1/accounts/by-riot-id/{game_name}/{tag_line}"
        data = self._make_request(url)
        return data.get("puuid") if data else None

    def get_active_challenger_puuid(self, platform: str = "BR1") -> Optional[str]:
        """Busca automaticamente o PUUID de um jogador ativo no topo do Challenger."""
        url = f"https://{platform.lower()}.api.riotgames.com/lol/league/v4/challengerleagues/by-queue/RANKED_SOLO_5x5"
        data = self._make_request(url)

        if not data or not data.get("entries"):
            return None

        top_player = data["entries"][0]
        if "puuid" in top_player:
            return top_player["puuid"]

        summoner_id = top_player.get("summonerId")
        if summoner_id:
            sum_url = f"https://{platform.lower()}.api.riotgames.com/lol/summoner/v4/summoners/{summoner_id}"
            sum_data = self._make_request(sum_url)
            return sum_data.get("puuid") if sum_data else None

        return None

    def get_active_seed_puuids(
        self,
        platform: Optional[str] = None,
        include_mid_elo: bool = True,
        max_seeds: int = 300,
    ) -> list[str]:
        """
        Retorna um pool diversificado de PUUIDs ativos usando apenas 1 a 2 requisições:
        - Master League (alta densidade de jogos/sessões) com fallback para Challenger;
        - Opcionalmente 1 página de Emerald I / Diamond IV (maior diversidade de campeões da SoloQ).
        """
        resolved_platform = (platform or REGION_DEFAULT_PLATFORM.get(self.region, "BR1")).upper()
        plat_base = f"https://{resolved_platform.lower()}.api.riotgames.com"

        high_elo_puuids: list[str] = []
        master_url = f"{plat_base}/lol/league/v4/masterleagues/by-queue/RANKED_SOLO_5x5"
        master_data = self._make_request(master_url)
        entries = master_data.get("entries", []) if isinstance(master_data, dict) else []

        if not entries:
            chal_url = f"{plat_base}/lol/league/v4/challengerleagues/by-queue/RANKED_SOLO_5x5"
            chal_data = self._make_request(chal_url)
            entries = chal_data.get("entries", []) if isinstance(chal_data, dict) else []

        # Prioriza jogadores mais ativos (mais partidas jogadas = maior chance de sessão 4+ jogos)
        entries_sorted = sorted(
            entries,
            key=lambda e: int(e.get("wins", 0)) + int(e.get("losses", 0)),
            reverse=True,
        )
        for entry in entries_sorted:
            p = entry.get("puuid")
            if p:
                high_elo_puuids.append(p)

        mid_elo_puuids: list[str] = []
        if include_mid_elo:
            for tier, div in (("EMERALD", "I"), ("DIAMOND", "IV")):
                mid_url = f"{plat_base}/lol/league/v4/entries/RANKED_SOLO_5x5/{tier}/{div}"
                mid_data = self._make_request(mid_url, params={"page": 1})
                if isinstance(mid_data, list) and mid_data:
                    mid_sorted = sorted(
                        mid_data,
                        key=lambda e: int(e.get("wins", 0)) + int(e.get("losses", 0)),
                        reverse=True,
                    )
                    for entry in mid_sorted:
                        p = entry.get("puuid")
                        if p:
                            mid_elo_puuids.append(p)
                    if mid_elo_puuids:
                        break

        # Embaralha separadamente com seed por hora para variar a amostra mantendo reprodutibilidade na janela
        rng = random.Random(int(time.time() // 3600))
        top_high = high_elo_puuids[: min(len(high_elo_puuids), max_seeds)]
        top_mid = mid_elo_puuids[: min(len(mid_elo_puuids), max_seeds)]
        rng.shuffle(top_high)
        rng.shuffle(top_mid)

        # Intercala ~60% Master (densidade de maratonas) + ~40% Emerald/Diamond (diversidade de campeões)
        combined: list[str] = []
        seen: set[str] = set()
        idx_h, idx_m = 0, 0
        while len(combined) < max_seeds and (idx_h < len(top_high) or idx_m < len(top_mid)):
            for _ in range(3):
                if idx_h < len(top_high) and len(combined) < max_seeds:
                    p = top_high[idx_h]
                    idx_h += 1
                    if p not in seen:
                        seen.add(p)
                        combined.append(p)
            for _ in range(2):
                if idx_m < len(top_mid) and len(combined) < max_seeds:
                    p = top_mid[idx_m]
                    idx_m += 1
                    if p not in seen:
                        seen.add(p)
                        combined.append(p)

        logger.info(
            f"🎯 Sementes coletadas em {resolved_platform}: {len(combined)} PUUIDs "
            f"(High Elo: {len(top_high)}, Mid Elo: {len(top_mid)})."
        )
        return combined

    def get_ranked_match_ids(
        self,
        puuid: str,
        count: int = 50,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
        start: int = 0,
    ) -> list[str]:
        """Retorna a lista de IDs das últimas partidas ranqueadas de um jogador."""
        url = f"{self.base_url}/lol/match/v5/matches/by-puuid/{puuid}/ids"
        params: dict[str, int | str] = {
            "type": "ranked",
            "start": max(0, start),
            "count": min(count, 100),
        }
        if start_time is not None:
            params["startTime"] = int(start_time)
        if end_time is not None:
            params["endTime"] = int(end_time)

        data = self._make_request(url, params=params)
        return data if isinstance(data, list) else []

    def get_match_details(self, match_id: str) -> Optional[dict]:
        """Baixa o JSON completo com a telemetria de uma partida específica."""
        url = f"{self.base_url}/lol/match/v5/matches/{match_id}"
        return self._make_request(url)

    @staticmethod
    def parse_match_participants(match_data: dict) -> list[dict]:
        """Extrai as métricas relevantes de TODOS os 10 participantes de uma partida."""
        info = match_data.get("info", {})
        metadata = match_data.get("metadata", {})
        match_id = metadata.get("matchId")

        duration_sec = info.get("gameDuration", 0)
        if duration_sec < 300:  # Ignora remakes (< 5 min)
            return []

        duration_min = duration_sec / 60.0
        game_start = info.get("gameCreation")
        game_end = info.get("gameEndTimestamp") or (game_start + (duration_sec * 1000))
        queue_id = info.get("queueId")

        rows = []
        for p in info.get("participants", []):
            puuid = p.get("puuid")
            if not puuid or puuid == "BOT":
                continue

            kills = p.get("kills", 0)
            deaths = p.get("deaths", 0)
            assists = p.get("assists", 0)
            total_cs = p.get("totalMinionsKilled", 0) + p.get("neutralMinionsKilled", 0)

            rows.append({
                "match_id": match_id,
                "puuid": puuid,
                "queue_id": queue_id,
                "game_start_ms": game_start,
                "game_end_ms": game_end,
                "duration_min": round(duration_min, 2),
                "win": int(p.get("win", False)),
                "surrender": int(p.get("gameEndedInSurrender", False)),
                "early_surrender": int(p.get("gameEndedInEarlySurrender", False)),
                "champion": p.get("championName"),
                "team_position": p.get("teamPosition") or "UNKNOWN",
                "spell1_id": p.get("summoner1Id"),
                "spell2_id": p.get("summoner2Id"),
                "kills": kills,
                "deaths": deaths,
                "assists": assists,
                "deaths_per_min": round(deaths / duration_min, 4),
                "kda": round((kills + assists) / max(1, deaths), 2),
                "cs_per_min": round(total_cs / duration_min, 2),
                "gold_per_min": round(p.get("goldEarned", 0) / duration_min, 2),
                "pink_wards": p.get("visionWardsBoughtInGame", 0),
                "wards_placed": p.get("wardsPlaced", 0),
                "vision_score_per_min": round(p.get("visionScore", 0) / duration_min, 2),
                "enemy_missing_pings": p.get("enemyMissingPings", 0),
                "danger_pings": p.get("dangerPings", 0),
                "bait_pings": p.get("baitPings", 0),
            })

        return rows

    def crawl_from_seed(
        self,
        seed_game_name: Optional[str] = None,
        seed_tag_line: Optional[str] = None,
        seed_puuid: Optional[str] = None,
        max_players: int = 15,
        matches_per_player: int = 40,
        output_path: str = "data/raw/matches_raw.parquet"
    ) -> pd.DataFrame:
        """Realiza a coleta em largura (BFS) partindo de um Riot ID ou PUUID."""
        if not seed_puuid:
            logger.info(f"🚀 Iniciando coleta a partir de {seed_game_name}#{seed_tag_line}...")
            seed_puuid = self.get_puuid_by_riot_id(seed_game_name, seed_tag_line)

        if not seed_puuid:
            raise ValueError(f"Jogador {seed_game_name}#{seed_tag_line} não encontrado.")

        players_queue = deque([seed_puuid])
        visited_players = set()
        processed_matches = set()
        all_rows = []

        while players_queue and len(visited_players) < max_players:
            current_puuid = players_queue.popleft()
            if current_puuid in visited_players:
                continue

            visited_players.add(current_puuid)
            logger.info(
                f"👤 Jogador {len(visited_players)}/{max_players} | "
                f"Buscando últimas {matches_per_player} partidas..."
            )

            match_ids = self.get_ranked_match_ids(current_puuid, count=matches_per_player)

            for match_id in match_ids:
                if match_id in processed_matches:
                    continue

                processed_matches.add(match_id)
                match_data = self.get_match_details(match_id)

                if not match_data:
                    continue

                parsed_rows = self.parse_match_participants(match_data)
                all_rows.extend(parsed_rows)

                if len(visited_players) + len(players_queue) < max_players * 2:
                    for row in parsed_rows:
                        p_id = row["puuid"]
                        if p_id not in visited_players:
                            players_queue.append(p_id)

            logger.info(
                f"📊 Progresso parcial: {len(processed_matches)} partidas únicas | "
                f"{len(all_rows)} registros coletados."
            )

        if not all_rows:
            logger.warning("⚠️ Nenhuma partida ranqueada válida encontrada.")
            return pd.DataFrame()

        df = pd.DataFrame(all_rows).drop_duplicates(subset=["match_id", "puuid"])

        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_file, index=False)

        logger.info(f"✅ Coleta finalizada! {len(df)} linhas salvas em '{out_file}'.")
        return df

    def collect_recent_24h_matches(
        self,
        platform: Optional[str] = None,
        max_requests: int = 85,
        lookback_hours: int = 24,
        context_buffer_hours: int = 4,
        min_matches_per_player: int = 4,
        matches_per_player: int = 16,
        include_mid_elo: bool = True,
        progress_callback: Optional[Callable[[dict], None]] = None,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Coleta otimizada de partidas ranqueadas das últimas N horas (padrão 24h)
        com janela de contexto adicional (padrão +4h) para completar sessões (t-3..t-1).

        Otimizações aplicadas:
        - Mistura sementes de Master + Emerald/Diamond (2 requisições para centenas de PUUIDs).
        - Smart Pruning: ignora jogadores com menos de `min_matches_per_player` jogos na janela
          antes de gastar requisições em `/matches/{matchId}`.
        - Reaproveita partidas já baixadas (`processed_matches`) entre jogadores da mesma fila.
        - Respeita estritamente o teto `max_requests` para proteger o Rate Limit da API Key.
        """
        resolved_platform = (platform or REGION_DEFAULT_PLATFORM.get(self.region, "BR1")).upper()
        t0 = time.monotonic()
        start_req_count = self.requests_made
        start_429_count = self.rate_limit_hits

        now_epoch = int(time.time())
        cutoff_24h_ms = (now_epoch - lookback_hours * 3600) * 1000
        window_start_epoch = now_epoch - (lookback_hours + context_buffer_hours) * 3600

        def _budget_used() -> int:
            return self.requests_made - start_req_count

        def _emit(stage: str) -> None:
            if progress_callback is None:
                return
            used = _budget_used()
            progress_callback({
                "stage": stage,
                "requests_used": used,
                "max_requests": max_requests,
                "progress": min(1.0, used / max(1, max_requests)),
                "matches_collected": len(processed_matches),
                "players_scanned": players_scanned,
                "players_qualified": players_qualified,
                "elapsed_sec": round(time.monotonic() - t0, 1),
            })

        processed_matches: set[str] = set()
        all_rows: list[dict] = []
        players_scanned = 0
        players_qualified = 0

        _emit("Buscando jogadores ativos na liga...")
        seed_puuids = self.get_active_seed_puuids(
            platform=resolved_platform,
            include_mid_elo=include_mid_elo,
            max_seeds=max(120, max_requests * 2),
        )
        _emit(f"{len(seed_puuids)} jogadores semente encontrados em {resolved_platform}.")

        for puuid in seed_puuids:
            remaining = max_requests - _budget_used()
            if remaining <= 1:
                break

            match_ids = self.get_ranked_match_ids(
                puuid=puuid,
                count=matches_per_player,
                start_time=window_start_epoch,
            )
            players_scanned += 1

            # Smart Pruning: jogador precisa ter ao menos 4 partidas para formar uma sessão avaliável
            if len(match_ids) < min_matches_per_player:
                _emit(f"Escaneando jogadores ativos ({players_scanned} verificados)...")
                continue

            new_ids = [m_id for m_id in match_ids if m_id not in processed_matches]
            already_cached = len(match_ids) - len(new_ids)
            remaining = max_requests - _budget_used()

            # Evita gastar orçamento final em um jogador cujas partidas não atingirão 4 jogos
            if already_cached + remaining < min_matches_per_player:
                if remaining < min_matches_per_player:
                    break
                continue

            players_qualified += 1
            for m_id in new_ids:
                if _budget_used() >= max_requests:
                    break
                processed_matches.add(m_id)
                match_data = self.get_match_details(m_id)
                if not match_data:
                    continue
                parsed_rows = self.parse_match_participants(match_data)
                all_rows.extend(parsed_rows)
                _emit(
                    f"Coletando partidas ({len(processed_matches)} únicas | "
                    f"{players_qualified} jogadores com maratona)..."
                )

        if all_rows:
            df = pd.DataFrame(all_rows).drop_duplicates(subset=["match_id", "puuid"]).reset_index(drop=True)
        else:
            df = pd.DataFrame()

        stats = {
            "region": self.region,
            "platform": resolved_platform,
            "lookback_hours": lookback_hours,
            "context_buffer_hours": context_buffer_hours,
            "cutoff_24h_ms": cutoff_24h_ms,
            "requests_used": _budget_used(),
            "max_requests": max_requests,
            "rate_limit_hits": self.rate_limit_hits - start_429_count,
            "players_scanned": players_scanned,
            "players_qualified": players_qualified,
            "matches_collected": len(processed_matches),
            "unique_players_in_matches": int(df["puuid"].nunique()) if not df.empty else 0,
            "total_rows": len(df),
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _emit("Coleta concluída!")
        logger.info(
            f"✅ Coleta {lookback_hours}h ({self.region}/{resolved_platform}) concluída em {stats['elapsed_sec']}s: "
            f"{stats['matches_collected']} partidas | {stats['unique_players_in_matches']} jogadores | "
            f"{stats['requests_used']}/{max_requests} reqs."
        )
        return df, stats


# ==============================================================================
# EXECUÇÃO INTERATIVA PELO TERMINAL
# ==============================================================================
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("🎮 COLETOR DE DADOS - DETECTOR DE TILT (LOL)")
    print("=" * 55)

    riot_id = input(
        "👉 Digite o Riot ID (ex: Nick#BR1) ou aperte ENTER para buscar\n"
        "   automaticamente um jogador ativo do Challenger BR1: "
    ).strip()

    region_input = input("🌎 Região [americas / europe / asia / sea] (Enter = americas): ").strip().lower()
    region = region_input if region_input else "americas"

    players_input = input("👥 Quantos jogadores explorar na rede? (Enter = 10): ").strip()
    max_players = int(players_input) if players_input.isdigit() else 10

    matches_input = input("⚔️  Quantas partidas recentes por jogador? (Enter = 30): ").strip()
    matches_per_player = int(matches_input) if matches_input.isdigit() else 30

    print("-" * 55 + "\n")

    collector = RiotCollector(region=region)

    if not riot_id:
        logger.info("🔍 Buscando um jogador ativo no Challenger BR1...")
        seed_puuid = collector.get_active_challenger_puuid(platform="BR1")
        if not seed_puuid:
            raise RuntimeError("❌ Não foi possível obter um jogador do Challenger. Verifique sua RIOT_API_KEY.")
        
        logger.info(f"✅ Jogador ativo encontrado! PUUID: {seed_puuid[:12]}...")
        df_coletado = collector.crawl_from_seed(
            seed_puuid=seed_puuid,
            max_players=max_players,
            matches_per_player=matches_per_player
        )
    else:
        if "#" not in riot_id:
            raise ValueError("❌ Formato inválido! Use 'Nome#TAG'.")
        game_name, tag_line = [part.strip() for part in riot_id.split("#", 1)]
        df_coletado = collector.crawl_from_seed(
            seed_game_name=game_name,
            seed_tag_line=tag_line,
            max_players=max_players,
            matches_per_player=matches_per_player
        )

    if not df_coletado.empty:
        print("\n📊 Resumo dos dados coletados:")
        print(df_coletado[["match_id", "champion", "team_position", "win", "deaths_per_min"]].head(10))