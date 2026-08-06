# Dados

| Pasta | Uso |
|-------|-----|
| `raw/` | Dark frames DNG (modo `dng_split`) |
| `calibration/` / `generation/` | Pastas já separadas (modo `dng_folders`) |
| `synthetic/` | Opcional, se `save_synthetic: true` |

Arquivos `*.dng` e dumps intermediários **não** são versionados. Coloque os DNGs localmente e aponte `config.yaml` para a pasta correspondente.
