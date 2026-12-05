"""
ui_recent_tilts.py
==================
Componentes visuais em estilo 8-bit / Arcade para a aba "Analisar os tilts mais recentes":
- CSS dedicado para o pódio, medalhas pixel-art e placar Top 25.
- Medalhas 8-bit em SVG inline (Ouro, Prata e Bronze) com `shape-rendering="crispEdges"`.
- Pódio 8-bit com a mensagem de aviso para o Top 3.
- Tabela estilo placar retro Top 25 com badges coloridos por lane e barras pixeladas.
"""

import html
from datetime import datetime, timezone
from typing import Optional

from src.recent_tilts import LANE_DISPLAY

WARNING_MESSAGE = "Se você não quer passar estresse, eu não pegaria esses personagens!"


def get_recent_tilts_css() -> str:
    """Retorna o bloco <style> complementar em estética 8-bit para o pódio e a tabela Top 25."""
    return """
<style>
.tilt-warning-banner {
    background-color: rgba(127, 29, 29, 0.94);
    border: 4px solid #ffd166;
    box-shadow: 0 0 0 4px #000000, 8px 8px 0px rgba(0, 0, 0, 0.85);
    padding: 16px 22px;
    max-width: 820px;
    margin: 18px auto 24px auto;
    text-align: center;
}
.tilt-warning-text {
    font-family: 'Press Start 2P', monospace;
    color: #fff3b0;
    font-size: 0.88rem;
    line-height: 1.65;
    text-shadow: 3px 3px 0px #000000;
}

.podium-stage {
    display: flex;
    align-items: flex-end;
    justify-content: center;
    gap: 18px;
    max-width: 860px;
    margin: 10px auto 30px auto;
    padding: 12px 8px 0 8px;
    flex-wrap: wrap;
}
.podium-slot {
    flex: 1 1 210px;
    max-width: 260px;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
}
.podium-medal {
    margin-bottom: 8px;
    filter: drop-shadow(4px 4px 0px #000000);
}
.podium-champ-name {
    font-family: 'Press Start 2P', monospace;
    font-size: 0.92rem;
    color: #ffffff;
    text-shadow: 3px 3px 0px #000000;
    margin-bottom: 6px;
    word-break: break-word;
}
.podium-champ-name.rank-1 {
    font-size: 1.05rem;
    color: #ffd166;
}
.podium-lane-wrap {
    margin-bottom: 10px;
}
.podium-block {
    width: 100%;
    border: 4px solid #000000;
    box-shadow: 6px 6px 0px rgba(0, 0, 0, 0.85);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 12px 10px;
    box-sizing: border-box;
}
.podium-block.rank-1 {
    min-height: 146px;
    background: linear-gradient(180deg, #ffd166 0%, #e9a825 100%);
    color: #111827;
}
.podium-block.rank-2 {
    min-height: 112px;
    background: linear-gradient(180deg, #e2e8f0 0%, #94a3b8 100%);
    color: #0f172a;
}
.podium-block.rank-3 {
    min-height: 88px;
    background: linear-gradient(180deg, #e09f67 0%, #a95c26 100%);
    color: #111827;
}
.podium-place {
    font-family: 'Press Start 2P', monospace;
    font-size: 0.86rem;
    margin-bottom: 8px;
}
.podium-tilts {
    font-family: 'VT323', monospace;
    font-size: 1.55rem;
    font-weight: bold;
    line-height: 1.1;
}
.podium-sub {
    font-family: 'VT323', monospace;
    font-size: 1.15rem;
    opacity: 0.9;
}

.lane-badge {
    display: inline-block;
    font-family: 'Press Start 2P', monospace;
    font-size: 0.62rem;
    padding: 4px 8px;
    border: 2px solid #000000;
    box-shadow: 2px 2px 0px #000000;
    color: #0f172a;
    letter-spacing: 0.4px;
    white-space: nowrap;
}

.arcade-table-wrap {
    max-width: 960px;
    margin: 0 auto 24px auto;
    background-color: rgba(15, 23, 42, 0.95);
    border: 4px solid #f4a261;
    box-shadow: 0 0 0 4px #000000, 8px 8px 0px rgba(0, 0, 0, 0.85);
    overflow-x: auto;
}
.arcade-table-header {
    background-color: #1e293b;
    border-bottom: 4px solid #f4a261;
    padding: 14px 18px;
    text-align: center;
    font-family: 'Press Start 2P', monospace;
    font-size: 0.85rem;
    color: #ffd166;
    text-shadow: 2px 2px 0px #000000;
}
.arcade-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'VT323', monospace;
    color: #f8fafc;
}
.arcade-table th {
    font-family: 'Press Start 2P', monospace;
    font-size: 0.62rem;
    color: #ffd166;
    background-color: rgba(10, 15, 28, 0.96);
    padding: 12px 12px;
    text-align: left;
    border-bottom: 3px solid #334155;
    white-space: nowrap;
}
.arcade-table td {
    padding: 10px 12px;
    font-size: 1.38rem;
    border-bottom: 2px solid rgba(148, 163, 184, 0.16);
    vertical-align: middle;
}
.arcade-table tbody tr:nth-child(even) {
    background-color: rgba(30, 41, 59, 0.45);
}
.arcade-table tbody tr:hover {
    background-color: rgba(255, 209, 102, 0.14);
}
.rank-cell {
    font-family: 'Press Start 2P', monospace;
    font-size: 0.72rem;
    color: #94a3b8;
    white-space: nowrap;
}
.rank-cell.top-1 { color: #ffd166; }
.rank-cell.top-2 { color: #e2e8f0; }
.rank-cell.top-3 { color: #f4a261; }
.champ-cell {
    font-family: 'Press Start 2P', monospace;
    font-size: 0.74rem;
    color: #f8fafc;
    text-shadow: 2px 2px 0px #000000;
}
.tilt-bar-row {
    display: flex;
    align-items: center;
    gap: 10px;
}
.tilt-count-num {
    font-family: 'Press Start 2P', monospace;
    font-size: 0.78rem;
    color: #ff6b6b;
    min-width: 38px;
}
.pixel-bar-bg {
    flex: 1;
    min-width: 72px;
    max-width: 150px;
    height: 14px;
    background-color: #0b1120;
    border: 2px solid #000000;
    padding: 1px;
}
.pixel-bar-fill {
    height: 100%;
    background: repeating-linear-gradient(
        90deg,
        #e63946 0px,
        #e63946 8px,
        #ff6b6b 8px,
        #ff6b6b 10px
    );
}
.source-pill {
    max-width: 820px;
    margin: 0 auto 14px auto;
    padding: 8px 14px;
    background-color: rgba(15, 23, 42, 0.88);
    border: 2px solid #52b788;
    font-family: 'VT323', monospace;
    font-size: 1.22rem;
    color: #d8f3dc;
    text-align: center;
    box-shadow: 4px 4px 0px #000000;
}
</style>
""".strip()


def get_8bit_medal_svg(rank: int) -> str:
    """
    Gera uma medalha 8-bit em SVG pixel-art (grade 16x18) para 1º, 2º ou 3º lugar.
    Totalmente inline e nítida (`shape-rendering="crispEdges"`).
    """
    palettes = {
        1: {
            "ribbon": "#d62828",
            "ribbon_dark": "#9b2226",
            "outer": "#d4a017",
            "main": "#ffd166",
            "shine": "#fff3b0",
            "digit": "#5c3d00",
            "size": (68, 76),
            "digit_pixels": [
                (7, 9), (8, 9),
                (6, 10), (8, 10),
                (8, 11),
                (8, 12),
                (8, 13),
                (6, 14), (7, 14), (8, 14), (9, 14),
            ],
        },
        2: {
            "ribbon": "#1d4ed8",
            "ribbon_dark": "#1e3a8a",
            "outer": "#94a3b8",
            "main": "#e2e8f0",
            "shine": "#ffffff",
            "digit": "#1e293b",
            "size": (58, 66),
            "digit_pixels": [
                (6, 9), (7, 9), (8, 9), (9, 9),
                (9, 10),
                (7, 11), (8, 11), (9, 11),
                (6, 12),
                (6, 13),
                (6, 14), (7, 14), (8, 14), (9, 14),
            ],
        },
        3: {
            "ribbon": "#2d6a4f",
            "ribbon_dark": "#1b4332",
            "outer": "#9c4a1a",
            "main": "#e09f67",
            "shine": "#f4c095",
            "digit": "#431407",
            "size": (54, 61),
            "digit_pixels": [
                (6, 9), (7, 9), (8, 9), (9, 9),
                (9, 10),
                (7, 11), (8, 11), (9, 11),
                (9, 12),
                (9, 13),
                (6, 14), (7, 14), (8, 14), (9, 14),
            ],
        },
    }
    p = palettes.get(rank, palettes[3])
    w, h = p["size"]
    digit_rects = "".join(
        f'<rect x="{x}" y="{y}" width="1" height="1" fill="{p["digit"]}"/>'
        for x, y in p["digit_pixels"]
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 18" width="{w}" height="{h}" '
        f'shape-rendering="crispEdges" role="img" aria-label="Medalha {rank}o lugar">'
        # Fita pixel-art (topo)
        f'<rect x="3" y="0" width="4" height="5" fill="{p["ribbon"]}"/>'
        f'<rect x="9" y="0" width="4" height="5" fill="{p["ribbon"]}"/>'
        f'<rect x="4" y="1" width="2" height="4" fill="{p["ribbon_dark"]}"/>'
        f'<rect x="10" y="1" width="2" height="4" fill="{p["ribbon_dark"]}"/>'
        f'<rect x="5" y="4" width="6" height="2" fill="{p["ribbon"]}"/>'
        # Contorno preto do disco
        f'<rect x="5" y="6" width="6" height="1" fill="#000000"/>'
        f'<rect x="3" y="7" width="10" height="1" fill="#000000"/>'
        f'<rect x="2" y="8" width="12" height="7" fill="#000000"/>'
        f'<rect x="3" y="15" width="10" height="1" fill="#000000"/>'
        f'<rect x="5" y="16" width="6" height="1" fill="#000000"/>'
        # Borda sombreada do disco
        f'<rect x="5" y="7" width="6" height="1" fill="{p["outer"]}"/>'
        f'<rect x="3" y="8" width="10" height="7" fill="{p["outer"]}"/>'
        f'<rect x="5" y="15" width="6" height="1" fill="{p["outer"]}"/>'
        # Face principal da medalha
        f'<rect x="5" y="8" width="6" height="7" fill="{p["main"]}"/>'
        f'<rect x="4" y="9" width="8" height="5" fill="{p["main"]}"/>'
        # Brilho pixel-art no canto superior esquerdo
        f'<rect x="4" y="9" width="2" height="1" fill="{p["shine"]}"/>'
        f'<rect x="4" y="10" width="1" height="2" fill="{p["shine"]}"/>'
        # Número da colocação
        f"{digit_rects}"
        f"</svg>"
    )


def _render_lane_badge(lane_code: str, full_text: bool = False) -> str:
    meta = LANE_DISPLAY.get(lane_code, LANE_DISPLAY["UNKNOWN"])
    text = f"{meta['label']} · {meta['full']}" if full_text else meta["label"]
    color = meta["color"]
    return f'<span class="lane-badge" style="background-color: {color};">{html.escape(text)}</span>'


def render_podium_html(top_rows: list[dict]) -> str:
    """
    Constrói o HTML completo do banner de alerta + pódio 8-bit para o 1º, 2º e 3º colocados.
    """
    banner_html = (
        '<div class="tilt-warning-banner">'
        f'<div class="tilt-warning-text">⚠️ {html.escape(WARNING_MESSAGE)} ⚠️</div>'
        "</div>"
    )

    top3 = top_rows[:3]
    if not top3:
        return banner_html

    # Ordem visual clássica de pódio: 2º (esquerda), 1º (centro alto), 3º (direita)
    if len(top3) >= 3:
        ordered = [top3[1], top3[0], top3[2]]
    elif len(top3) == 2:
        ordered = [top3[1], top3[0]]
    else:
        ordered = [top3[0]]

    slots_html: list[str] = []
    place_labels = {1: "1º LUGAR", 2: "2º LUGAR", 3: "3º LUGAR"}

    for item in ordered:
        rank = int(item["rank"])
        champ = html.escape(str(item["champion"]))
        lane_badge = _render_lane_badge(str(item.get("main_lane_code", "UNKNOWN")), full_text=False)
        tilted = int(item["tilted_matches"])
        evaluated = int(item.get("evaluated_matches", tilted))
        tilt_word = "partida com tilt" if tilted == 1 else "partidas com tilt"
        medal_svg = get_8bit_medal_svg(rank)
        place_txt = place_labels.get(rank, f"{rank}º LUGAR")

        slot = (
            '<div class="podium-slot">'
            f'<div class="podium-medal">{medal_svg}</div>'
            f'<div class="podium-champ-name rank-{rank}">{champ}</div>'
            f'<div class="podium-lane-wrap">{lane_badge}</div>'
            f'<div class="podium-block rank-{rank}">'
            f'<div class="podium-place">{place_txt}</div>'
            f'<div class="podium-tilts">{tilted} {tilt_word}</div>'
            f'<div class="podium-sub">({evaluated} avaliadas em 24h)</div>'
            "</div>"
            "</div>"
        )
        slots_html.append(slot)

    return banner_html + '<div class="podium-stage">' + "".join(slots_html) + "</div>"


def render_ranking_table_html(ranking: list[dict], title: Optional[str] = None) -> str:
    """
    Constrói a tabela HTML estilo placar Arcade 8-bit para o Top 25 de personagens mais tiltados.
    """
    if not ranking:
        return ""

    max_tilts = max(1, max(int(r["tilted_matches"]) for r in ranking))
    header_title = title or f"🏆 TOP {len(ranking[:25])} PERSONAGENS MAIS TILTADOS NAS ÚLTIMAS 24 HORAS 🏆"
    rows_html: list[str] = []

    for item in ranking[:25]:
        rank = int(item["rank"])
        champ = html.escape(str(item["champion"]))
        lane_badge = _render_lane_badge(str(item.get("main_lane_code", "UNKNOWN")), full_text=True)
        tilted = int(item["tilted_matches"])
        evaluated = int(item.get("evaluated_matches", tilted))
        tilt_rate = float(item.get("tilt_rate", 0.0))
        bar_pct = max(8, int(round((tilted / max_tilts) * 100)))

        top_cls = f" top-{rank}" if rank in (1, 2, 3) else ""
        row_html = (
            "<tr>"
            f'<td class="rank-cell{top_cls}">#{rank:02d}</td>'
            f'<td class="champ-cell">{champ}</td>'
            f"<td>{lane_badge}</td>"
            "<td>"
            '<div class="tilt-bar-row">'
            f'<span class="tilt-count-num">{tilted}</span>'
            '<div class="pixel-bar-bg">'
            f'<div class="pixel-bar-fill" style="width: {bar_pct}%;"></div>'
            "</div>"
            "</div>"
            "</td>"
            f"<td>{tilt_rate:.0%} ({tilted}/{evaluated} jogos)</td>"
            "</tr>"
        )
        rows_html.append(row_html)

    return (
        '<div class="arcade-table-wrap">'
        f'<div class="arcade-table-header">{html.escape(header_title)}</div>'
        '<table class="arcade-table">'
        "<thead>"
        "<tr>"
        "<th>POS</th>"
        "<th>PERSONAGEM</th>"
        "<th>LANE PRINCIPAL</th>"
        "<th>PARTIDAS COM TILT</th>"
        "<th>TAXA (24H)</th>"
        "</tr>"
        "</thead>"
        "<tbody>"
        + "".join(rows_html)
        + "</tbody>"
        "</table>"
        "</div>"
    )


def format_collection_timestamp(ts_iso: Optional[str]) -> str:
    """Formata o timestamp UTC da coleta em texto amigável (há X min / há Xh)."""
    if not ts_iso:
        return "agora"
    try:
        dt = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        mins = max(0, int((datetime.now(timezone.utc) - dt).total_seconds() // 60))
        if mins < 1:
            return "agora mesmo"
        if mins < 60:
            return f"há {mins} min"
        hours = mins // 60
        rem_mins = mins % 60
        return f"há {hours}h {rem_mins:02d}min"
    except Exception:
        return ts_iso
