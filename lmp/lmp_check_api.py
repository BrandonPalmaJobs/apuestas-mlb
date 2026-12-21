"""
Revision rapida de que la MLB Stats API trae los datos de la LMP que necesita
el sistema. Corre en ~1 minuto y no escribe ningun archivo.

Revisa, en orden:
  1. Que existan los equipos de la LMP (sportId=17).
  2. Que haya juegos terminados en la temporada.
  3. Que un juego terminado tenga linescore por entrada, box score y
     jugada por jugada (sin esto no se pueden calcular las etiquetas).
  4. Que el game log de un abridor de ese juego traiga sus aperturas.
  5. Que el estadio tenga coordenadas (para el clima).

Uso:
    cd lmp && python lmp_check_api.py
    cd lmp && python lmp_check_api.py --season 2025
"""

import argparse
import sys

import lmp_report as m


def ok(msg):
    print(f"[OK]    {msg}")


def fail(msg):
    print(f"[FALLA] {msg}")


def main():
    parser = argparse.ArgumentParser(description="Revisa la cobertura de la LMP en la MLB Stats API")
    parser.add_argument("--season", type=int, default=m.current_season())
    args = parser.parse_args()
    season = args.season
    problems = 0

    print(f"Temporada {m.season_label(season)} (season={season}, sportId={m.SPORT_ID})\n")

    raw = m.get_json("/teams", {"sportId": m.SPORT_ID, "season": season, "hydrate": "league"})
    print("Todos los equipos de ligas invernales (id | nombre | liga):")
    for t in raw.get("teams", []):
        lg = t.get("league") or {}
        print(f"   {t['id']} | {t['name']} | {lg.get('id')} {lg.get('name')} | lmp={m._is_lmp_team(t)}")
    print()

    try:
        teams = m.get_teams(season)
        ok(f"{len(teams)} equipos de la LMP: " + ", ".join(t["name"] for t in teams))
    except Exception as e:
        fail(f"No se pudieron obtener los equipos: {e}")
        return 1

    team = teams[0]
    start, end = m.season_date_range(season)
    sched = m.get_json("/schedule", {"teamId": team["id"], "startDate": start, "endDate": end,
                                     "gameType": "R"})
    finals = [(d["date"], g) for d in sched.get("dates", []) for g in d["games"]
              if g["status"]["detailedState"] == "Final"]
    if not finals:
        fail(f"{team['name']} no tiene juegos terminados entre {start} y {end}")
        return 1
    ok(f"{team['name']}: {len(finals)} juegos terminados de temporada regular")

    gdate, game = finals[-1]
    pk = game["gamePk"]
    print(f"\nJuego de prueba: gamePk {pk} ({gdate})")

    try:
        ls = m.get_json(f"/game/{pk}/linescore")
        innings = ls.get("innings", [])
        if innings and innings[0].get("away", {}).get("runs") is not None:
            ok(f"Linescore por entrada ({len(innings)} entradas)")
        else:
            fail("Linescore sin carreras por entrada")
            problems += 1
    except Exception as e:
        fail(f"Linescore: {e}")
        problems += 1

    starter_id = None
    try:
        box = m.get_json(f"/game/{pk}/boxscore")
        pitchers = box["teams"]["home"].get("pitchers", [])
        if pitchers:
            starter_id = pitchers[0]
            ok(f"Box score con {len(pitchers)} pitchers del equipo local")
        else:
            fail("Box score sin lista de pitchers")
            problems += 1
    except Exception as e:
        fail(f"Box score: {e}")
        problems += 1

    try:
        pbp = m.get_json(f"/game/{pk}/playByPlay")
        plays = pbp.get("allPlays", [])
        if plays:
            ok(f"Jugada por jugada ({len(plays)} jugadas)")
        else:
            fail("Jugada por jugada vacia (las features de 1a vuelta al orden quedaran en blanco)")
            problems += 1
    except Exception as e:
        fail(f"Jugada por jugada: {e}")
        problems += 1

    if starter_id:
        starts = m.get_last_n_starts(starter_id, season, n=50)
        if starts:
            ok(f"Game log del abridor {starter_id}: {len(starts)} aperturas en la LMP")
        else:
            fail(f"Game log del abridor {starter_id} vacio con sportId={m.SPORT_ID}")
            problems += 1

    try:
        venue = m.get_venue_details(game["venue"]["id"])
        if venue.get("lat") is not None:
            ok(f"Estadio {venue.get('name')} con coordenadas ({venue['lat']}, {venue['lon']})")
        else:
            fail(f"Estadio {venue.get('name')} sin coordenadas (no habra pronostico de clima)")
            problems += 1
    except Exception as e:
        fail(f"Estadio: {e}")
        problems += 1

    # Abridores probables publicados por la liga (lmp.mx). No cuenta como
    # problema si no hay: fuera de temporada o temprano en el dia es normal.
    from datetime import date as _date, timedelta as _td
    for k in range(3):
        dd = (_date.today() + _td(days=k)).isoformat()
        probs = m.get_lmp_probables(dd)
        if probs:
            team_names = {t["id"]: t["name"] for t in teams}
            ok(f"lmp.mx {dd}: " + ", ".join(f"{team_names.get(tid, tid)}={v[1]} (mlbid {v[0]})"
                                            for tid, v in probs.items()))
            tid = next(iter(probs))
            pid, name = m._lmp_probable_for(tid, probs)
            print(f"        ejemplo resuelto: {team_names.get(tid, tid)} -> {name} (id {pid})")
            break
    else:
        print("[aviso] lmp.mx no publico abridores probables para hoy ni los 2 dias siguientes")

    print("\nResultado:", "todo bien" if problems == 0 else f"{problems} problema(s), revisa arriba")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
