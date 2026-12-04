# LMP Apuestas — Liga Mexicana del Pacífico

El mismo sistema de análisis pre-apuesta que el de MLB (raíz del repo), adaptado a
la Liga Mexicana del Pacífico. Todo lo de la LMP vive en esta carpeta `lmp/`:
código, modelos, datos y log de predicciones. **No toca nada del sistema de MLB.**

## Qué hace (igual que MLB)

| Pestaña en la app | Script |
|---|---|
| 📋 Reporte del juego | `lmp_report.py` |
| 🤖 Predicción rápida | `lmp_ml_predict.py` |
| 📈 Evaluar predicciones | `lmp_ml_track.py` |
| 🔁 Reentrenar modelos | `lmp_retrain_pipeline.py` (`lmp_ml_data.py` + `lmp_ml_train.py` + `lmp_ml_train_matchup.py`) |

Los mismos 8 modelos: 0 carreras en el 1er inning, carreras de la 1 a la 3 y de la
1 a la 5 por abridor, y los picks del juego (favorito y total 1-3 / 1-5, total del
1er inning, money line).

## Qué cambia respecto a MLB

- **Datos:** la misma MLB Stats API, pero con `sportId=17` (Ligas Invernales) y
  filtrando solo a los equipos de la LMP. `lmp_report.get_json` agrega el
  `sportId` solo a cada llamada, así las estadísticas de un jugador son las de la
  LMP y no las de MLB.
- **Temporada:** la LMP cruza el cambio de año. La temporada 2026-27 es
  `season=2026` (el año en que empieza). Por defecto se usa la temporada actual.
- **Entrenamiento con 4 temporadas:** cada equipo juega ~68 juegos por temporada,
  así que `lmp_ml_data.py` junta la actual y las 3 anteriores
  (`--seasons 2023,2024,2025,2026` para elegir otras).
- **Rosters:** en invierno no existe el roster de 40 jugadores; se usa el de toda
  la temporada o el activo.
- **Estadios:** todos son a cielo abierto. Si la API no trae coordenadas del
  estadio, se usan las de la ciudad para el clima.
- **Sin umpires:** la API casi nunca publica umpires de la LMP, así que no hay
  pestaña de tendencia de umpires.
- **Reentrenamiento automático:** `.github/workflows/retrain_lmp.yml`, solo de
  octubre a febrero, cada ~3 días.

## Primera vez: revisar que la API trae los datos

```
cd lmp
pip install -r requirements.txt
python lmp_check_api.py
```

También corre solo en GitHub Actions ("Revisar datos LMP en la API") cada vez que
cambia algo en `lmp/`.

## Entrenar los modelos por primera vez

La carpeta empieza sin modelos. Para crearlos: GitHub → pestaña **Actions** →
**Reentrenar modelos LMP** → **Run workflow**. O en la compu:

```
cd lmp
python lmp_retrain_pipeline.py --force
```

Mientras no haya modelos, el reporte funciona igual pero sin las predicciones de ML.

## Publicar la app en Streamlit Cloud

Igual que la de MLB (ver el README de la raíz), con estos cambios:

- **Main file path:** `lmp/streamlit_app.py`
- **Secrets:** los mismos `GITHUB_TOKEN`, `GITHUB_REPO` y `APP_PASSWORD`. Si usas
  Google Sheets, el ID de la hoja va en `LMP_SHEET_ID`.

## Uso desde la terminal

```
cd lmp
python lmp_report.py "Tomateros" "Naranjeros"
python lmp_report.py "Culiacan" "Hermosillo" --season 2026
```

Se puede escribir el nombre del equipo, la ciudad o la abreviación, con o sin acentos.
