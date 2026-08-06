#!/usr/bin/env python3
"""Gera PDF didático consolidando resultados do pipeline TRNG."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SUMMARY_PATH = OUT / "summary.json"
PDF_PATH = OUT / "relatorio_resultados.pdf"


def load_summary() -> dict:
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        return json.load(f)


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TTitle",
            parent=base["Title"],
            fontSize=18,
            leading=22,
            spaceAfter=12,
            alignment=TA_CENTER,
        ),
        "h1": ParagraphStyle(
            "TH1",
            parent=base["Heading1"],
            fontSize=14,
            leading=18,
            spaceBefore=14,
            spaceAfter=8,
            textColor=colors.HexColor("#1a365d"),
        ),
        "h2": ParagraphStyle(
            "TH2",
            parent=base["Heading2"],
            fontSize=12,
            leading=15,
            spaceBefore=10,
            spaceAfter=6,
            textColor=colors.HexColor("#2c5282"),
        ),
        "body": ParagraphStyle(
            "TBody",
            parent=base["BodyText"],
            fontSize=10,
            leading=14,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "note": ParagraphStyle(
            "TNote",
            parent=base["BodyText"],
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#744210"),
            backColor=colors.HexColor("#fefcbf"),
            borderPadding=6,
            spaceBefore=6,
            spaceAfter=8,
            alignment=TA_LEFT,
        ),
        "formula": ParagraphStyle(
            "TFormula",
            parent=base["Code"],
            fontSize=10,
            leading=14,
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=8,
            textColor=colors.HexColor("#1a202c"),
        ),
        "caption": ParagraphStyle(
            "TCap",
            parent=base["Normal"],
            fontSize=8,
            leading=10,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#4a5568"),
            spaceAfter=10,
        ),
        "bullet": ParagraphStyle(
            "TBullet",
            parent=base["BodyText"],
            fontSize=10,
            leading=13,
            leftIndent=10,
            spaceAfter=3,
        ),
    }


def fmt(x, digits=6):
    if isinstance(x, bool) or x in (0, 1) and not isinstance(x, float):
        # JSON may store bools as 0/1
        pass
    try:
        return f"{float(x):.{digits}f}".rstrip("0").rstrip(".") if abs(float(x)) < 1e6 else f"{float(x):.4g}"
    except (TypeError, ValueError):
        return str(x)


def add_image(story, path: Path, caption: str, sty, width=15.5 * cm):
    if not path.exists():
        story.append(Paragraph(f"[Figura não encontrada: {path.name}]", sty["caption"]))
        return
    img = Image(str(path))
    aspect = img.imageHeight / float(img.imageWidth)
    img.drawWidth = width
    img.drawHeight = width * aspect
    if img.drawHeight > 10 * cm:
        scale = (10 * cm) / img.drawHeight
        img.drawWidth *= scale
        img.drawHeight *= scale
    story.append(KeepTogether([img, Paragraph(caption, sty["caption"])]))


def kv_table(rows, col_widths=None):
    data = [[Paragraph(f"<b>{k}</b>", ParagraphStyle("k", fontSize=9, leading=11)),
             Paragraph(str(v), ParagraphStyle("v", fontSize=9, leading=11))] for k, v in rows]
    t = Table(data, colWidths=col_widths or [6.5 * cm, 10 * cm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#edf2f7")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def build_pdf():
    data = load_summary()
    s = data["summary"]
    src = data["source"]
    mask = data["mask"]
    vn = data["von_neumann"]
    z = data["z_test"]
    tost = data["tost"]
    sty = styles()

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="Relatório TRNG — Resultados e interpretação",
        author="Pipeline gerador_aleatorio",
    )

    story = []
    story.append(Paragraph("Relatório didático: TRNG via ruído CMOS", sty["title"]))
    story.append(
        Paragraph(
            "Consolidação dos resultados do pipeline (dark frames DNG) e explicação "
            "do que cada métrica significa, como se relaciona com o método e como "
            "ler o Z-score sem confusão.",
            sty["body"],
        )
    )

    # --- 1 Visão geral ---
    story.append(Paragraph("1. O que este experimento faz (em uma frase)", sty["h1"]))
    story.append(
        Paragraph(
            "Pegamos fotos <b>RAW/DNG</b> com a lente no escuro, transformamos o ruído "
            "do sensor em uma sequência de bits, removemos viés com o extrator de "
            "<b>Von Neumann</b> e perguntamos: <i>essa sequência parece justa "
            "(próxima de cara-ou-coroa perfeita) e espacialmente homogênea?</i>",
            sty["body"],
        )
    )
    story.append(Paragraph("Fluxo resumido", sty["h2"]))
    story.append(
        Paragraph(
            "1) Calibração → máscara de pixels defeituosos &nbsp;&nbsp; "
            "2) Geração → binarização pela mediana (empates descartados) &nbsp;&nbsp; "
            "3) Von Neumann → bits condicionados &nbsp;&nbsp; "
            "4) Entropia, Z-test, TOST, Welch (+ versão detrended)",
            sty["body"],
        )
    )

    # --- 2 Dados ---
    story.append(Paragraph("2. Dados usados nesta rodada", sty["h1"]))
    story.append(
        kv_table(
            [
                ("Fonte", f"{src.get('source')} — pasta data/raw (mode dng_split)"),
                ("Frames totais", f"{src.get('n_frames')} DNG"),
                ("Split calibração / geração", f"{s['n_calibration']} / {s['n_generation']} (fração 20%)"),
                ("Canal", f"{src.get('channel')} (Bayer, sem demosaic)"),
                ("Resolução efetiva", f"{src.get('height')} × {src.get('width')}"),
                ("Profundidade / max ADU", f"{src.get('bit_depth')} bits / {src.get('max_adu')}"),
                ("Black level (médio)", f"{src.get('black_level')}"),
            ]
        )
    )
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        Paragraph(
            "<b>Por que separar calibração e geração?</b> A máscara de outliers deve "
            "ser aprendida em um conjunto e <b>aplicada</b> em outro, para não "
            "“mascarar o próprio teste” com a mesma amostra que usamos para gerar bits.",
            sty["body"],
        )
    )

    # --- 3 Máscara ---
    story.append(Paragraph("3. Máscara de exclusão (outliers)", sty["h1"]))
    story.append(
        Paragraph(
            "Pixels físicos com defeito (hot/dead) geram valores quase determinísticos "
            "e <b>destroem entropia</b>. Por isso excluimos, na calibração, pixels que:",
            sty["body"],
        )
    )
    story.append(
        ListFlowable(
            [
                ListItem(Paragraph("estão <b>stuck</b> no piso ou no teto do sensor;", sty["bullet"])),
                ListItem(Paragraph("têm média temporal alta (<b>hot</b>: μ &gt; mediana + k·MAD);", sty["bullet"])),
                ListItem(Paragraph("têm variância temporal muito baixa (quase constantes).", sty["bullet"])),
            ],
            bulletType="bullet",
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        kv_table(
            [
                ("Pixels totais", f"{mask['n_total']:,}".replace(",", ".")),
                ("Excluídos", f"{mask['n_invalid']:,} ({mask['pct_masked']:.3f}%)".replace(",", ".")),
                ("Hot / low-var / stuck", f"{mask['n_hot']} / {mask['n_low_var']} / {mask['n_stuck_low']+mask['n_stuck_high']}"),
                ("Limiar hot (μ)", f"{mask['hot_threshold']:.3f} ADU"),
            ]
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    add_image(
        story,
        OUT / "heatmap_mu_calibration.png",
        "Figura 1 — Média temporal na calibração. Fundo uniforme com pontos brilhantes = hot pixels.",
        sty,
    )
    add_image(
        story,
        OUT / "mask_valid.png",
        "Figura 2 — Máscara de validade (branco/claro = mantido; escuro = excluído).",
        sty,
    )

    # --- 4 Bits ---
    story.append(Paragraph("4. Da imagem aos bits", sty["h1"]))
    story.append(Paragraph("4.1 Binarização por mediana (por frame)", sty["h2"]))
    story.append(
        Paragraph(
            "Para cada foto de geração, calculamos a mediana dos pixels válidos. "
            "Regra: intensidade &gt; mediana → bit 1; &lt; mediana → bit 0; "
            "<b>igual à mediana → descartamos</b> (não forçamos um lado e evitamos viés artificial).",
            sty["body"],
        )
    )
    story.append(Paragraph("4.2 Extrator de Von Neumann", sty["h2"]))
    story.append(
        Paragraph(
            "Lemos o fluxo em pares não sobrepostos: <b>01 → 0</b>, <b>10 → 1</b>, "
            "<b>00 e 11 → descartados</b>. Isso remove viés residual do tipo "
            "P(1) ≠ 0,5 <i>desde que os bits de entrada sejam independentes</i>. "
            "Não remove correlação espacial ou temporal — por isso ainda fazemos Welch.",
            sty["body"],
        )
    )
    story.append(
        kv_table(
            [
                ("Bits brutos", f"{s['n_raw_bits']:,}".replace(",", ".")),
                ("Bits após Von Neumann", f"{s['n_conditioned_bits']:,}".replace(",", ".")),
                ("Yield (pares mantidos)", f"{vn['yield']:.3f} ({100*vn['yield']:.1f}%)"),
                ("P(bit=1) condicionado", f"{vn['p_conditioned']:.6f}"),
            ]
        )
    )
    story.append(
        Paragraph(
            "<b>Nota:</b> com moeda justa, espera-se manter ~50% dos pares "
            "(cerca de 25% dos bits de entrada). Yield ~40,5% dos pares sugere "
            "alguma estrutura residual nos bits brutos — normal em sensores reais.",
            sty["note"],
        )
    )

    # --- 5 Entropia ---
    story.append(Paragraph("5. Entropia de Shannon (H)", sty["h1"]))
    story.append(
        Paragraph(
            "Para bits com probabilidade p = P(bit=1):",
            sty["body"],
        )
    )
    story.append(
        Paragraph("H = −p log₂(p) − (1−p) log₂(1−p)   (máximo = 1 quando p = 0,5)", sty["formula"])
    )
    story.append(
        Paragraph(
            f"Resultado: <b>H = {s['H']:.6f}</b> com <b>p̂ = {s['p']:.6f}</b>. "
            "Isso diz que, olhando só a frequência de 0s e 1s, a sequência está "
            "quase no máximo teórico de incerteza por bit. <b>H alto não prova "
            "independência</b> entre bits consecutivos — só equilíbrio de frequência.",
            sty["body"],
        )
    )

    story.append(PageBreak())

    # --- 6 Z-score (didático, foco) ---
    story.append(Paragraph("6. Z-score / Z-test — a parte que mais confunde", sty["h1"]))
    story.append(Paragraph("6.1 Pergunta que o teste faz", sty["h2"]))
    story.append(
        Paragraph(
            "Imagine que cada bit é o resultado de uma moeda. A hipótese nula é:",
            sty["body"],
        )
    )
    story.append(Paragraph("H₀: p = 0,5 &nbsp;&nbsp;&nbsp; (moeda justa)", sty["formula"]))
    story.append(Paragraph("H₁: p ≠ 0,5 &nbsp;&nbsp;&nbsp; (há viés)", sty["formula"]))
    story.append(
        Paragraph(
            "O teste <b>não pergunta</b> “a sequência é aleatória?”. "
            "Ele pergunta só: <b>“a proporção de 1s é compatível com exatamente 50%?”</b>",
            sty["note"],
        )
    )

    story.append(Paragraph("6.2 Como o z é calculado (passo a passo)", sty["h2"]))
    story.append(
        Paragraph(
            "1. Contamos n bits e a fração observada p̂ = (número de 1s) / n.<br/>"
            "2. Sob H₀, o erro padrão da média de uma moeda justa é "
            "SE = √(0,5·0,5 / n) = 0,5 / √n.<br/>"
            "3. O escore padronizado é:",
            sty["body"],
        )
    )
    story.append(Paragraph("z = (p̂ − 0,5) / SE = (p̂ − 0,5) / (0,5 / √n)", sty["formula"]))
    story.append(
        Paragraph(
            "Intuição: z mede <b>quantos erros-padrão</b> a nossa p̂ está longe de 0,5. "
            "Se |z| &lt; 1,96, o desvio ainda é “comum” sob H₀ (nível α = 5%). "
            "Se |z| ≥ 1,96, rejeitamos H₀.",
            sty["body"],
        )
    )

    story.append(Paragraph("6.3 O truque do n grande (por que z “grita” sem motivo prático)", sty["h2"]))
    story.append(
        Paragraph(
            "Olhe a fórmula: SE diminui quando n cresce. Com milhões de bits, "
            "SE fica minúsculo. Aí <b>qualquer</b> desvio pequenininho de 0,5 "
            "vira um |z| grande.",
            sty["body"],
        )
    )
    story.append(
        Paragraph(
            f"Nos nossos dados: n = {z['n']:,}, p̂ = {z['p_hat']:.6f}, "
            f"|p̂ − 0,5| = {z['effect_abs']:.6g}. "
            f"Isso é um desvio de apenas <b>{100*z['effect_abs']:.4f} pontos percentuais</b> "
            f"(cerca de 1 bit “a mais” a cada {int(round(1/z['effect_abs'])):,} bits). "
            f"Mesmo assim, z = {z['z']:.3f} e o p-valor = {z['p_value']:.4f}, "
            f"então <b>rejeitamos H₀</b> no critério clássico |z| &lt; 1,96.".replace(",", "."),
            sty["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Analogia:</b> se você pesar um grão de arroz com uma balança de laboratório "
            "ultrasensível, vai “detectar” diferença de miligramas que na cozinha "
            "não importam. O Z-test com n = 40 milhões é essa balança: "
            "estatisticamente sensível, mas o efeito pode ser irrelevante na prática.",
            sty["note"],
        )
    )

    story.append(Paragraph("6.4 Números desta rodada (Z-test)", sty["h2"]))
    story.append(
        kv_table(
            [
                ("n (bits condicionados)", f"{z['n']:,}".replace(",", ".")),
                ("p̂", f"{z['p_hat']:.6f}"),
                ("|p̂ − 0,5| (tamanho do efeito)", f"{z['effect_abs']:.6g}"),
                ("IC 95% de p̂", f"[{z['ci_low']:.6f}, {z['ci_high']:.6f}]"),
                ("z", f"{z['z']:.4f}"),
                ("p-valor (bilateral)", f"{z['p_value']:.4g}"),
                ("Decisão clássica (α=5%)", "Rejeita H₀" if z["reject_H0"] else "Não rejeita H₀"),
            ]
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "<b>Como ler o IC:</b> com 95% de confiança, a proporção verdadeira "
            "está nesse intervalo. Nosso IC fica inteiro acima de 0,5, mas "
            f"muito perto: vai só até {z['ci_high']:.6f}. Ou seja, há evidência "
            "de um viés <i>microscópico</i>, não de uma moeda “viciada” de forma grosseira.",
            sty["body"],
        )
    )

    story.append(Paragraph("6.5 TOST — equivalência prática (o antídoto ao n grande)", sty["h2"]))
    story.append(
        Paragraph(
            "Em vez de perguntar “p é exatamente 0,5?”, o TOST pergunta: "
            f"<b>“p está dentro de uma faixa aceitável 0,5 ± δ?”</b> "
            f"(aqui δ = {tost['delta']}, ou seja, entre {tost['low_bound']} e {tost['high_bound']}).",
            sty["body"],
        )
    )
    story.append(
        Paragraph(
            "Fazemos dois testes unilaterais. Só declaramos <b>equivalência</b> "
            "se conseguirmos rejeitar “p está ≤ 0,5−δ” <b>e</b> “p está ≥ 0,5+δ”. "
            "É um critério de <i>qualidade prática</i> escolhido a priori no config "
            "(<font face='Courier'>stats.tost_delta</font>).",
            sty["body"],
        )
    )
    story.append(
        kv_table(
            [
                ("δ (tost_delta)", f"{tost['delta']}"),
                ("Faixa de equivalência", f"({tost['low_bound']}, {tost['high_bound']})"),
                ("p_lower / p_upper", f"{tost['p_lower']:.3g} / {tost['p_upper']:.3g}"),
                ("Conclusão TOST", "Equivalente na prática" if tost["equivalent"] else "Não equivalente"),
            ]
        )
    )
    story.append(
        Paragraph(
            "<b>Mensagem para o grupo:</b> Z-test clássico e TOST respondem perguntas "
            "diferentes. Nesta rodada: Z rejeita “exatamente 0,5”; TOST aceita "
            "“dentro de ±0,001”. As duas frases podem (e devem) aparecer juntas no relatório — "
            "não são contraditórias.",
            sty["note"],
        )
    )
    add_image(
        story,
        OUT / "bit_balance.png",
        "Figura 3 — Balanço de bits com IC e faixa TOST. Visualmente p≈0,5; o Z rejeita, o TOST aceita.",
        sty,
    )

    story.append(PageBreak())

    # --- 7 Welch ---
    story.append(Paragraph("7. Welch e homogeneidade espacial", sty["h1"]))
    story.append(Paragraph("7.1 O que o teste pergunta", sty["h2"]))
    story.append(
        Paragraph(
            "Dividimos o sensor em 4 quadrantes (NW, NE, SW, SE) e comparamos as "
            "médias com o <b>teste t de Welch</b> (não assume variâncias iguais). "
            "H₀: as duas regiões têm a mesma média. Isso valida se o ruído é "
            "espacialmente homogêneo ou se há vazamento de luz / gradiente térmico / FPN.",
            sty["body"],
        )
    )
    story.append(
        Paragraph(
            "Além do p-valor, reportamos <b>Δμ</b> (diferença de médias) e "
            "<b>Cohen’s d</b> (tamanho do efeito padronizado). Regra de bolso: "
            "|d| ≈ 0,2 pequeno, 0,5 médio, 0,8 grande. Com milhões de pixels, "
            "p≈0 é comum mesmo para Δμ minúsculo — por isso d importa mais que o p.",
            sty["body"],
        )
    )

    story.append(Paragraph("7.2 Intensidade RAW (geração)", sty["h2"]))
    story.append(
        Paragraph(
            "Há um gradiente claro <b>topo × base</b>: NW/NE ≈ 63,1 ADU vs SW/SE ≈ 63,6 ADU "
            "(Δ ≈ 0,5 ADU). Cohen’s d ≈ 0,8 entre metades — efeito <b>grande</b>. "
            "Conclusão: o sensor <b>não</b> é perfeitamente homogêneo em nível de intensidade "
            "(possível aquecimento, vinheta residual ou vazamento).",
            sty["body"],
        )
    )
    add_image(
        story,
        OUT / "welch_intensity_overlay.png",
        "Figura 4 — Heatmap de intensidade média (geração) com p-valores e d de Welch.",
        sty,
    )

    story.append(Paragraph("7.3 Versão detrended (μ_geração − μ_calibração)", sty["h2"]))
    story.append(
        Paragraph(
            "Subtraímos o mapa médio da calibração para remover o <b>padrão fixo espacial</b>. "
            "Depois disso, Δμ e |d| caem para ~0 (ordem 10⁻² ou menor). "
            "Interpretação: a não-homogeneidade vista no RAW é em grande parte "
            "<b>estrutura fixa do sensor</b>, não um caos espacial novo a cada foto. "
            "Alguns p-valores ainda saem pequenos por causa do n enorme de pixels — "
            "de novo: olhe o d, não só o p.",
            sty["body"],
        )
    )
    add_image(
        story,
        OUT / "welch_intensity_detrended_overlay.png",
        "Figura 5 — Mesma análise após remover μ da calibração (efeito espacial residual pequeno).",
        sty,
    )
    add_image(
        story,
        OUT / "welch_intensity_detrended_table.png",
        "Figura 6 — Tabela Welch detrended (Δμ e Cohen’s d).",
        sty,
        width=14 * cm,
    )

    story.append(Paragraph("7.4 Taxa espacial de bit 1", sty["h2"]))
    story.append(
        Paragraph(
            "Também mapeamos, por pixel, a fração de vezes em que ele gerou bit 1 "
            "(antes do Von Neumann). Diferenças entre quadrantes reforçam que a "
            "estrutura espacial da intensidade se reflete na binarização. "
            "Von Neumann opera no fluxo <b>global</b> de bits e corrige viés de frequência, "
            "mas <b>não apaga</b> correlação espacial — por isso essa análise permanece útil.",
            sty["body"],
        )
    )
    add_image(
        story,
        OUT / "welch_bit_rate_overlay.png",
        "Figura 7 — Homogeneidade da taxa de bit 1 por região.",
        sty,
    )

    # --- 8 Frame / block Z discourse ---
    story.append(Paragraph("8. Fechando o discurso do Z: por frame e por bloco", sty["h1"]))
    story.append(
        Paragraph(
            "O Z global usa dezenas de milhões de bits e fica hipersensível. "
            "Duas análises complementares usam o <b>mesmo método</b>, mas com "
            "<b>n menor e interpretável</b>:",
            sty["body"],
        )
    )
    story.append(
        ListFlowable(
            [
                ListItem(
                    Paragraph(
                        "<b>Por frame:</b> Von Neumann em cada imagem → Z/TOST com n ≈ bits daquela foto.",
                        sty["bullet"],
                    )
                ),
                ListItem(
                    Paragraph(
                        f"<b>Por bloco:</b> fatia o fluxo global em blocos de "
                        f"{data.get('blocks_summary', {}).get('block_size', s.get('block_size', '—'))} bits.",
                        sty["bullet"],
                    )
                ),
            ],
            bulletType="bullet",
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        kv_table(
            [
                (
                    "Fraç. frames com Z aceitando H₀",
                    f"{100 * s.get('frac_frames_accept_z', float('nan')):.1f}%",
                ),
                (
                    "Fraç. frames com TOST ok",
                    f"{100 * s.get('frac_frames_tost_ok', float('nan')):.1f}%",
                ),
                (
                    "Fraç. blocos com Z aceitando H₀",
                    f"{100 * s.get('frac_blocks_accept_z', float('nan')):.1f}%",
                ),
                (
                    "Fraç. blocos com TOST ok",
                    f"{100 * s.get('frac_blocks_tost_ok', float('nan')):.1f}%",
                ),
            ]
        )
    )
    story.append(
        Paragraph(
            "<b>Como ler:</b> se o Z global rejeita mas a maioria dos frames/blocos "
            "aceita H₀ (ou passa no TOST), o “problema” era o <b>tamanho amostral</b>, "
            "não um viés grosseiro por foto.",
            sty["note"],
        )
    )
    add_image(
        story,
        OUT / "frame_fairness.png",
        "Figura 8 — p̂, H e z ao longo das imagens de geração (verde = Z aceita H₀).",
        sty,
    )
    add_image(
        story,
        OUT / "block_fairness.png",
        "Figura 9 — p̂ e z por bloco do fluxo condicionado.",
        sty,
    )

    # --- 9 Independence ---
    story.append(Paragraph("9. Independência e estrutura", sty["h1"]))
    story.append(
        Paragraph(
            "Shannon e o Z-test olham só a <b>frequência</b> de 0/1. "
            "Independência pergunta se bits vizinhos no fluxo (ou no espaço) "
            "ainda se “grudam”. Von Neumann <b>não remove correlação</b>.",
            sty["body"],
        )
    )
    indep = data.get("independence", {})
    runs = indep.get("runs_test", {})
    ac = indep.get("autocorrelation", {})
    spat = indep.get("spatial_bit_rate", {})
    story.append(
        kv_table(
            [
                ("Autocorr. lag-1 (r)", f"{ac.get('lag_1', {}).get('r', float('nan')):.6g}"),
                ("Autocorr. lag-1 p-valor", f"{ac.get('lag_1', {}).get('p_value', float('nan')):.4g}"),
                ("Runs test z", f"{runs.get('z', float('nan')):.4f}"),
                ("Runs test p-valor", f"{runs.get('p_value', float('nan')):.4g}"),
                (
                    "Runs: rejeita independência?",
                    "Sim" if runs.get("reject_independence_H0") else "Não",
                ),
                (
                    "Corr. espacial horizontal (taxa de bit)",
                    f"{spat.get('horizontal', {}).get('r', float('nan')):.4g}",
                ),
                (
                    "Corr. espacial vertical (taxa de bit)",
                    f"{spat.get('vertical', {}).get('r', float('nan')):.4g}",
                ),
            ]
        )
    )
    story.append(
        Paragraph(
            "Correlação espacial alta na <b>taxa de bit</b> reforça o que o Welch já mostrou: "
            "há estrutura no sensor. Isso convive com p̂≈0,5 no fluxo global.",
            sty["body"],
        )
    )
    add_image(
        story,
        OUT / "autocorrelation.png",
        "Figura 10 — Autocorrelação do fluxo de bits em vários lags.",
        sty,
        width=12 * cm,
    )

    # --- 10 Product ---
    story.append(Paragraph("10. Produto do gerador (inteiros aleatórios)", sty["h1"]))
    story.append(
        Paragraph(
            "A validação científica permanece no nível de <b>bits</b>. "
            "Como camada de aplicação, empacotamos o fluxo condicionado em "
            "inteiros uint32/uint64 (MSB first). Isso demonstra uso prático "
            "sem substituir H, Z, TOST ou testes de independência.",
            sty["body"],
        )
    )
    prod = data.get("product") or {}
    widths = prod.get("widths", {})
    w32 = widths.get("32", {})
    w64 = widths.get("64", {})
    story.append(
        kv_table(
            [
                ("uint32 gerados", f"{w32.get('n_integers', s.get('n_uint32', 0)):,}".replace(",", ".")),
                ("uint64 gerados", f"{w64.get('n_integers', s.get('n_uint64', 0)):,}".replace(",", ".")),
                ("χ² (8 bits altos) uint32 — p", f"{w32.get('chi2_high8_p_value', float('nan')):.4g}"),
                ("χ² (8 bits altos) uint64 — p", f"{w64.get('chi2_high8_p_value', float('nan')):.4g}"),
                (
                    "Amostra uint32",
                    ", ".join(str(x) for x in (prod.get("sample_preview") or {}).get("32", [])[:8]) or "—",
                ),
            ]
        )
    )
    add_image(
        story,
        OUT / "product_uint32_hist.png",
        "Figura 11 — Histograma de uint32 normalizados (produto do TRNG).",
        sty,
        width=12 * cm,
    )

    # --- 11 Síntese ---
    story.append(Paragraph("11. Síntese para validação do grupo", sty["h1"]))
    story.append(
        ListFlowable(
            [
                ListItem(
                    Paragraph(
                        "<b>Pipeline coerente com o método:</b> RAW → máscara → mediana → "
                        "Von Neumann → métricas. Poucos pixels mascarados (~0,18%), majoritariamente hot.",
                        sty["bullet"],
                    )
                ),
                ListItem(
                    Paragraph(
                        "<b>Entropia H≈1 e p̂≈0,50016:</b> frequência de bits excelente.",
                        sty["bullet"],
                    )
                ),
                ListItem(
                    Paragraph(
                        "<b>Z-test rejeita H₀</b> por sensibilidade ao n (efeito |p̂−0,5|≈1,6×10⁻⁴). "
                        "Não significa “gerador péssimo”.",
                        sty["bullet"],
                    )
                ),
                ListItem(
                    Paragraph(
                        "<b>TOST (±0,001) aceita equivalência prática.</b> Use isso no texto "
                        "quando discutir “justiça” do gerador.",
                        sty["bullet"],
                    )
                ),
                ListItem(
                    Paragraph(
                        "<b>Welch RAW:</b> gradiente vertical real (~0,5 ADU, d≈0,8). "
                        "<b>Welch detrended:</b> efeito residual desprezível — padrão fixo removível.",
                        sty["bullet"],
                    )
                ),
                ListItem(
                    Paragraph(
                        "<b>Por frame / por bloco:</b> veja se a rejeição do Z global "
                        "desaparece com n menor — isso fecha o discurso do tamanho amostral.",
                        sty["bullet"],
                    )
                ),
                ListItem(
                    Paragraph(
                        "<b>Independência:</b> autocorrelação e runs test; estrutura espacial "
                        "na taxa de bit amarra com Welch.",
                        sty["bullet"],
                    )
                ),
                ListItem(
                    Paragraph(
                        "<b>Produto:</b> uint32/uint64 são demonstração de uso; a ciência "
                        "continua no fluxo de bits.",
                        sty["bullet"],
                    )
                ),
                ListItem(
                    Paragraph(
                        "<b>Limitação honesta:</b> estes testes não substituem baterias tipo NIST "
                        "nem conditioning criptográfico. São o escopo estatístico "
                        "do context.md (+ extensões IC/TOST/d/frame/bloco/indep/produto).",
                        sty["bullet"],
                    )
                ),
            ],
            bulletType="bullet",
        )
    )

    story.append(Paragraph("12. Mini-glossário", sty["h1"]))
    story.append(
        kv_table(
            [
                ("p̂", "Fração de bits iguais a 1 na sequência analisada"),
                ("H (Shannon)", "Incerteza média por bit; 1 = máximo para bit binário"),
                ("z / Z-test", "Distância padronizada de p̂ até 0,5; sensível a n"),
                ("IC 95%", "Intervalo plausível para o p verdadeiro"),
                ("TOST", "Teste de equivalência prática em uma faixa ±δ"),
                ("Z por frame/bloco", "Mesmo Z, com n menor — lê sensibilidade amostral"),
                ("Runs test", "Testa se a sequência de corridas 0/1 parece independente"),
                ("Autocorrelação", "Dependência linear entre bits separados por um lag"),
                ("uint32/64", "Produto: bits empacotados em inteiros para uso"),
                ("Von Neumann", "Extrator que remove viés de probabilidade em pares"),
                ("Welch", "Compara médias de duas regiões sem exigir σ iguais"),
                ("Cohen’s d", "Tamanho do efeito (diferença / dispersão)"),
                ("Detrend", "Subtrair μ de calibração para isolar residual espacial"),
            ]
        )
    )

    story.append(Spacer(1, 0.5 * cm))
    story.append(
        Paragraph(
            f"Arquivo gerado automaticamente a partir de <font face='Courier'>{SUMMARY_PATH.name}</font> "
            f"e figuras em <font face='Courier'>outputs/</font>. "
            "Para regenerar: <font face='Courier'>python scripts/generate_report.py</font>.",
            sty["caption"],
        )
    )

    doc.build(story)
    return PDF_PATH


if __name__ == "__main__":
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    path = build_pdf()
    print(f"PDF gerado: {path}")
