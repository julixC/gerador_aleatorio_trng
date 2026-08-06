# TRNG a partir do ruído de câmera CMOS

Pipeline em Python para **geração e validação acadêmica** de números verdadeiramente aleatórios (*True Random Number Generator*, TRNG) a partir do ruído físico de um sensor CMOS em escuro absoluto (*dark frames*).

Fluxo: **máscara de outliers → binarização por mediana → extrator de Von Neumann → entropia de Shannon, teste Z, TOST e controle espacial (Welch)**.

Projeto da disciplina **ESTO017-17 — Métodos Experimentais em Engenharia** (UFABC).

## Resultados em destaque

A partir de 89 frames DNG (Samsung Galaxy A71, canal verde Bayer), a sequência condicionada obteve:

| Métrica | Valor |
|--------|-------|
| Bits condicionados | \(40\,653\,441\) |
| \(\hat{p}\) | \(0{,}500158793\) |
| Entropia \(H\) | \(0{,}999999927\) bit/bit |
| \(1 - H\) | \(\approx 7{,}28\times 10^{-8}\) |
| TOST (\(\delta = 0{,}001\)) | equivalência prática aceita |
| Frames sem rejeitar \(H_0\) (Z) | \(97{,}2\%\) (69/71) |

Detalhes em [`outputs/summary.json`](outputs/summary.json).

> **Nota:** o repositório versiona métricas/figuras leves. Os DNGs brutos e os `.npy` (bits/máscaras) **não** entram no Git — rode o pipeline localmente com seus dados.

## Requisitos

- Python 3.10+
- Para DNGs reais: `rawpy` (e LibRaw no sistema, conforme o pacote)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Uso rápido (dados sintéticos)

O `config.yaml` vem em modo `synthetic` para o clone funcionar sem arquivos DNG:

```bash
python scripts/run_pipeline.py
```

Saídas em `outputs/`: `summary.json`, CSVs, figuras PNG e (opcionalmente) `.npy` locais.

Relatório didático em PDF:

```bash
python scripts/generate_report.py
```

## Usar dark frames DNG reais

1. Capture ~100 frames em **DNG** (lente vedada, ISO/exposição fixos).
2. Coloque os arquivos em `data/raw/` (pasta já prevista; `*.dng` são ignorados pelo Git).
3. Em `config.yaml`:

```yaml
data:
  mode: dng_split
  single_dir: data/raw
```

4. Rode de novo:

```bash
python scripts/run_pipeline.py
```

Alternativa com pastas já separadas:

```yaml
data:
  mode: dng_folders
  calibration_dir: data/calibration
  generation_dir: data/generation
```

O loader usa `rawpy` **sem demosaic** e extrai o canal **verde** do mosaico Bayer.

## Configuração

Arquivo principal: [`config.yaml`](config.yaml).

| Chave | Significado |
|-------|-------------|
| `data.mode` | `synthetic`, `dng_split` ou `dng_folders` |
| `split.calibration_fraction` | Fração de calibração (ex.: `0.2` → 20/80) |
| `split.n_calibration` / `n_generation` | Contagens explícitas (têm prioridade sobre a fração) |
| `mask.*` | Limiares stuck / hot (MAD) / baixa variância |
| `stats.tost_delta` | Margem de equivalência TOST (padrão `0.001`) |
| `product.widths` | Empacotamento em inteiros (`32`, `64`) |
| `synthetic.*` | Tamanho, ruído, hot/dead pixels, seed |

## Estrutura

```text
.
├── config.yaml           # configuração do pipeline
├── requirements.txt
├── data/
│   ├── raw/              # DNGs (local; não versionados)
│   ├── calibration/      # opcional (modo dng_folders)
│   ├── generation/       # opcional (modo dng_folders)
│   └── synthetic/
├── src/trng/             # biblioteca do pipeline
├── scripts/
│   ├── run_pipeline.py
│   └── generate_report.py
├── notebooks/
│   └── 01_analise_trng.ipynb
└── outputs/              # summary, CSVs, figuras (e .npy locais)
```

### Módulos (`src/trng`)

| Módulo | Função |
|--------|--------|
| `config.py` | YAML + split configurável |
| `synthetic.py` | dark frames sintéticos |
| `io_raw.py` | leitura DNG |
| `mask.py` | exclusão temporal de outliers |
| `bits.py` | mediana + Von Neumann |
| `stats.py` | Shannon, Z, TOST, Welch |
| `analysis_ext.py` | análise por frame/bloco e independência |
| `plots.py` | figuras |
| `pipeline.py` | orquestração |

## Interpretação rápida

Com dezenas de milhões de bits, o **teste Z** pode rejeitar \(H_0\!: p = 0{,}5\) mesmo com \(|\hat{p}-0{,}5|\) minúsculo. O pipeline reporta também **IC 95%**, **TOST** (equivalência prática) e métricas **por frame/bloco**.

O **Welch** entre regiões do sensor é **controle de qualidade da aquisição** (homogeneidade espacial), não o veredito central de aleatoriedade da sequência de bits.

O empacotamento em `uint32`/`uint64` é uma **camada de aplicação** do fluxo já validado.

## Notebook

```bash
jupyter notebook notebooks/01_analise_trng.ipynb
```

## Citação

Se usar este código em trabalho acadêmico, cite o repositório e o relatório técnico do projeto (UFABC, ESTO017-17, 2026).

## Licença

Código disponibilizado para fins acadêmicos do projeto. Ajuste a licença conforme o acordo do grupo antes de uma distribuição formal.
