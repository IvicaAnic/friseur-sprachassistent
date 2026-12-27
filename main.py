from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
import speech_recognition as sr
import json
import io
import os
import re
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

app = FastAPI()

API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
API_KEY_SOURCE = (
    "GEMINI_API_KEY"
    if os.environ.get("GEMINI_API_KEY")
    else ("GOOGLE_API_KEY" if os.environ.get("GOOGLE_API_KEY") else "NICHT_GESETZT")
)
client = genai.Client(api_key=API_KEY) if API_KEY else genai.Client()

DB_FILE = "termine.json"
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
AKTUELLE_MODELLE = ["gemini-3.5-flash-lite", "gemini-3.0-flash"]

# --- 1. DATENBANK-VERWALTUNG (JSON) ---

def lade_daten():
    """Lädt Leistungen und Termine oder erstellt initiale Demo-Daten."""
    if not os.path.exists(DB_FILE):
        heute = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d")
        morgen = (datetime.now(ZoneInfo("Europe/Berlin")) + timedelta(days=1)).strftime("%Y-%m-%d")
        daten = {
            "oeffnungszeiten": ["09:00", "10:00", "11:00", "12:00", "14:00", "15:00", "16:00", "17:00"],
            "leistungen": [
                {"kategorie": "Damen", "name": "Damenhaarschnitt & Föhnen", "dauer_min": 45, "preis": "42 Euro"},
                {"kategorie": "Damen", "name": "Färben & Schneiden", "dauer_min": 90, "preis": "75 Euro"},
                {"kategorie": "Damen", "name": "Waschen & Legen", "dauer_min": 30, "preis": "28 Euro"},
                {"kategorie": "Herren", "name": "Herrenhaarschnitt", "dauer_min": 30, "preis": "25 Euro"},
                {"kategorie": "Herren", "name": "Herrenhaarschnitt & Bartpflege", "dauer_min": 45, "preis": "38 Euro"},
                {"kategorie": "Herren", "name": "Bartpflege", "dauer_min": 20, "preis": "15 Euro"}
            ],
            "gebuchte_termine": [
                {"datum": heute, "uhrzeit": "10:00", "leistung": "Herrenhaarschnitt", "kunde": "Herr Müller"},
                {"datum": heute, "uhrzeit": "14:00", "leistung": "Damenhaarschnitt & Föhnen", "kunde": "Frau Schmidt"},
                {"datum": morgen, "uhrzeit": "11:00", "leistung": "Bartpflege", "kunde": "Herr Weber"}
            ]
        }
        speichere_daten(daten)
    with open(DB_FILE, "r", encoding="utf-8") as f:
        daten = json.load(f)
    for l in daten.get("leistungen", []):
        if "kategorie" not in l:
            l["kategorie"] = "Herren" if ("Herren" in l["name"] or "Bart" in l["name"]) else "Damen"
    return daten

def speichere_daten(daten):
    """Speichert Änderungen direkt in termine.json."""
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, indent=2)

# --- 2. PYDANTIC MODELLE ---

class FriseurAntwort(BaseModel):
    antwort_text: str
    erkannte_kategorie: str
    erkannte_leistung: str
    erkannter_tag: str
    vorgeschlagene_zeiten: list[str]
    buchung_bestaetigt: bool
    gebuchte_uhrzeit: str
    kundenname: str

class TextAnfrage(BaseModel):
    frage: str
    aktuelle_kategorie: str = ""
    aktuelle_leistung: str = ""
    aktueller_tag: str = ""
    aktuelle_uhrzeit: str = ""
    aktueller_schritt: str = "1"

class ManuelleBuchung(BaseModel):
    datum: str
    uhrzeit: str
    leistung: str
    kunde: str = "App-Kunde"

# --- 3. HILFSFUNKTIONEN FÜR BEREINIGUNG & LOKALE ERKENNUNG ---

def bereinige_wert(val: str) -> str:
    """Filtert Platzhalter wie 'noch offen' oder 'undefined' konsequent heraus."""
    if not val:
        return ""
    v = str(val).strip()
    if v.lower() in ["noch offen", "offen", "unbekannt", "none", "null", "undefined", "-"]:
        return ""
    return v

def erkenne_datum_im_text(text: str, jetzt: datetime) -> str | None:
    if "übermorgen" in text:
        return (jetzt + timedelta(days=2)).strftime("%Y-%m-%d")
    if "morgen" in text:
        return (jetzt + timedelta(days=1)).strftime("%Y-%m-%d")
    if "heute" in text:
        return jetzt.strftime("%Y-%m-%d")

    for idx, tag_name in enumerate(WOCHENTAGE):
        if tag_name.lower() in text:
            tage_diff = (idx - jetzt.weekday()) % 7
            if tage_diff == 0:
                tage_diff = 7
            return (jetzt + timedelta(days=tage_diff)).strftime("%Y-%m-%d")

    # Explizites Datum im Text (z. B. "28.12." oder "28.12.2026")
    m_date = re.search(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(?:(\d{2,4}))?", text)
    if m_date:
        tag_num = int(m_date.group(1))
        monat_num = int(m_date.group(2))
        jahr_str = m_date.group(3)
        jahr_num = int(jahr_str) if jahr_str else jetzt.year
        if jahr_num < 100:
            jahr_num += 2000
        try:
            kandidat = datetime(jahr_num, monat_num, tag_num, tzinfo=ZoneInfo("Europe/Berlin"))
            if not jahr_str and kandidat.date() < jetzt.date():
                kandidat = datetime(jahr_num + 1, monat_num, tag_num, tzinfo=ZoneInfo("Europe/Berlin"))
            return kandidat.strftime("%Y-%m-%d")
        except ValueError:
            pass

    return None

def erkenne_uhrzeit_im_text(text: str, schritt: str) -> str | None:
    # WICHTIG: In Schritt 3a (nur Tag!) werden Uhrzeit-Zahlen komplett ignoriert.
    if schritt == "3a":
        return None

    # Datumsangaben wie "28.12." oder "02.01.2027" entfernen, damit ".12" nicht als 12 Uhr zählt
    bereinigter_text = re.sub(r"\b\d{1,2}\.\d{1,2}\.(?:\d{2,4})?", " ", text)

    zahl_woerter = {
        "neun": 9, "zehn": 10, "elf": 11, "zwölf": 12,
        "vierzehn": 14, "fünfzehn": 15, "sechzehn": 16, "siebzehn": 17,
        "zwei uhr": 14, "drei uhr": 15, "vier uhr": 16, "fünf uhr": 17,
        "zwei": 14, "drei": 15, "vier": 16, "fünf": 17
    }
    for wort, stunde in zahl_woerter.items():
        if re.search(rf"(?<!\w){re.escape(wort)}(?!\w)", bereinigter_text):
            if wort in ["zwei", "drei", "vier", "fünf"] and schritt != "3b" and "uhr" not in bereinigter_text and "um" not in bereinigter_text:
                continue
            return f"{stunde:02d}:00"

    # Format HH:MM (mit Doppelpunkt, z. B. "14:00", "09:30")
    m_colon = re.search(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)", bereinigter_text)
    if m_colon:
        stunde = int(m_colon.group(1))
        minute = int(m_colon.group(2))
        if 2 <= stunde <= 5:
            stunde += 12
        return f"{stunde:02d}:{minute:02d}"

    # Zahl mit "Uhr", "um" oder isoliert in Schritt 3b (z. B. "14 Uhr", "um 14", "14")
    for m_uhr in re.finditer(r"(?<!\d)([01]?\d|2[0-3])(?!\d)", bereinigter_text):
        stunde = int(m_uhr.group(1))
        if 2 <= stunde <= 5:
            stunde += 12
        if 8 <= stunde <= 19:
            hat_kontext = ("uhr" in bereinigter_text) or ("um" in bereinigter_text) or (schritt == "3b")
            if hat_kontext:
                return f"{stunde:02d}:00"

    return None

def extrahiere_kundenname(rohtext: str) -> str:
    name = rohtext.strip()
    muster = [
        r"^(?:mein\s+name\s+ist|ich\s+heiße|ich\s+bin|hier\s+ist|für|auf\s+den\s+namen)\s+",
    ]
    for m in muster:
        name = re.sub(m, "", name, flags=re.IGNORECASE).strip()
    name = name.rstrip(".!?,")
    if not name:
        return "Sprach-Kunde"
    return " ".join(w.capitalize() for w in name.split())

def formatiere_tag_lesbar(datum_iso: str) -> str:
    try:
        dt = datetime.strptime(datum_iso, "%Y-%m-%d")
        return f"{WOCHENTAGE[dt.weekday()]}, den {dt.strftime('%d.%m.%Y')}"
    except Exception:
        return datum_iso

# --- 4. SCHNELL-ERKENNUNG (GETRENNTE SCHRITTE 3a & 3b MIT SPRACH-MUSTER) ---

def schnelle_vorverarbeitung(anfrage: TextAnfrage, daten: dict) -> dict | None:
    text = anfrage.frage.strip().lower()
    jetzt = datetime.now(ZoneInfo("Europe/Berlin"))
    schritt = str(anfrage.aktueller_schritt).strip()

    kat = bereinige_wert(anfrage.aktuelle_kategorie)
    leistung = bereinige_wert(anfrage.aktuelle_leistung)
    tag = bereinige_wert(anfrage.aktueller_tag)
    uhrzeit = bereinige_wert(anfrage.aktuelle_uhrzeit)

    # SCHRITT 4: Kundennamen entgegennehmen & endgültig buchen
    if schritt == "4" and leistung and tag and uhrzeit:
        kundenname = extrahiere_kundenname(anfrage.frage)
        belegt = [t["uhrzeit"] for t in daten["gebuchte_termine"] if t["datum"] == tag]
        if uhrzeit in belegt:
            frei = [z for z in daten["oeffnungszeiten"] if z not in belegt]
            return {
                "status": "ok",
                "text": anfrage.frage,
                "answer": f"Entschuldigung, {uhrzeit} Uhr wurde gerade vergeben. Bitte wählen Sie eine andere Uhrzeit.",
                "ui_data": {
                    "kategorie": kat,
                    "leistung": leistung,
                    "tag": tag,
                    "uhrzeit": "",
                    "freie_zeiten": frei,
                    "gebucht": False
                }
            }

        neuer_termin = {
            "datum": tag,
            "uhrzeit": uhrzeit,
            "leistung": leistung,
            "kunde": kundenname
        }
        daten["gebuchte_termine"].append(neuer_termin)
        speichere_daten(daten)
        tag_lesbar = formatiere_tag_lesbar(tag)
        return {
            "status": "ok",
            "text": anfrage.frage,
            "answer": f"Vielen Dank, {kundenname}! Ihr Termin für {leistung} am {tag_lesbar} um {uhrzeit} Uhr ist fest gebucht.",
            "ui_data": {
                "kategorie": kat,
                "leistung": leistung,
                "tag": tag,
                "uhrzeit": uhrzeit,
                "kundenname": kundenname,
                "freie_zeiten": [],
                "gebucht": True
            }
        }

    # SCHRITT 3a: NUR NACH DEM TAG SUCHEN (Uhrzeit-Zahlen werden komplett ignoriert!)
    if schritt == "3a" and leistung:
        gefundener_tag = erkenne_datum_im_text(text, jetzt)
        if not gefundener_tag:
            return {
                "status": "ok",
                "text": anfrage.frage,
                "answer": "Ich habe den Tag nicht genau verstanden. Sagen Sie zum Beispiel: Morgen, Montag oder Samstag – oder tippen Sie unten auf den Tag.",
                "ui_data": {
                    "kategorie": kat,
                    "leistung": leistung,
                    "tag": "",
                    "uhrzeit": "",
                    "freie_zeiten": [],
                    "gebucht": False
                }
            }
        dt_tag = datetime.strptime(gefundener_tag, "%Y-%m-%d")
        if WOCHENTAGE[dt_tag.weekday()] == "Sonntag":
            return {
                "status": "ok",
                "text": anfrage.frage,
                "answer": "Am Sonntag hat unser Salon leider geschlossen. Sagen Sie zum Beispiel: Morgen, Montag oder Samstag.",
                "ui_data": {
                    "kategorie": kat,
                    "leistung": leistung,
                    "tag": "",
                    "uhrzeit": "",
                    "freie_zeiten": [],
                    "gebucht": False
                }
            }
        belegt = [t["uhrzeit"] for t in daten["gebuchte_termine"] if t["datum"] == gefundener_tag]
        frei = [z for z in daten["oeffnungszeiten"] if z not in belegt]
        tag_lesbar = formatiere_tag_lesbar(gefundener_tag)
        if frei:
            liste = ", ".join(f"{int(z[:2])} Uhr" for z in frei[:4])
            beispiele = " oder ".join(f"{int(z[:2])} Uhr" for z in frei[:2])
            antwort = f"Am {tag_lesbar} sind noch frei: {liste}. Sagen Sie zum Beispiel: {beispiele} – oder tippen Sie auf die grüne Taste."
        else:
            antwort = f"Am {tag_lesbar} sind wir leider schon ausgebucht. Bitte wählen Sie einen anderen Tag."
        return {
            "status": "ok",
            "text": anfrage.frage,
            "answer": antwort,
            "ui_data": {
                "kategorie": kat,
                "leistung": leistung,
                "tag": gefundener_tag,
                "uhrzeit": "",
                "freie_zeiten": frei,
                "gebucht": False
            }
        }

    # SCHRITT 3b: NUR NACH DER UHRZEIT SUCHEN (Datumszahlen existieren hier gar nicht mehr!)
    if schritt == "3b" and leistung and tag:
        gefundene_uhrzeit = erkenne_uhrzeit_im_text(text, "3b")
        belegt = [t["uhrzeit"] for t in daten["gebuchte_termine"] if t["datum"] == tag]
        frei = [z for z in daten["oeffnungszeiten"] if z not in belegt]
        tag_lesbar = formatiere_tag_lesbar(tag)

        if not gefundene_uhrzeit:
            beispiele = " oder ".join(f"{int(z[:2])} Uhr" for z in frei[:2]) if frei else "14 Uhr"
            return {
                "status": "ok",
                "text": anfrage.frage,
                "answer": f"Ich habe die Uhrzeit nicht verstanden. Sagen Sie zum Beispiel: {beispiele} – oder tippen Sie auf eine grüne Taste.",
                "ui_data": {
                    "kategorie": kat,
                    "leistung": leistung,
                    "tag": tag,
                    "uhrzeit": "",
                    "freie_zeiten": frei,
                    "gebucht": False
                }
            }

        if gefundene_uhrzeit in frei:
            return {
                "status": "ok",
                "text": anfrage.frage,
                "answer": f"Sehr gerne, {leistung} am {tag_lesbar} um {gefundene_uhrzeit} Uhr ist frei. Auf welchen Namen darf ich den Termin eintragen? Sagen Sie zum Beispiel: Frau Müller.",
                "ui_data": {
                    "kategorie": kat,
                    "leistung": leistung,
                    "tag": tag,
                    "uhrzeit": gefundene_uhrzeit,
                    "freie_zeiten": [],
                    "gebucht": False
                }
            }
        else:
            liste = ", ".join(f"{int(z[:2])} Uhr" for z in frei[:4]) if frei else "keine mehr"
            return {
                "status": "ok",
                "text": anfrage.frage,
                "answer": f"Um {gefundene_uhrzeit} Uhr ist am {tag_lesbar} leider schon belegt. Frei sind noch: {liste}. Sagen Sie eine dieser Uhrzeiten oder tippen Sie auf die grüne Taste.",
                "ui_data": {
                    "kategorie": kat,
                    "leistung": leistung,
                    "tag": tag,
                    "uhrzeit": "",
                    "freie_zeiten": frei,
                    "gebucht": False
                }
            }

    # 1. Leistung im Text prüfen (inkl. akustischer Verhörer)
    if any(k in text for k in [
        "damenhaarschnitt", "damen haarschnitt", "föhnen", "föhn", "fönen",
        "tränen", "zähnen", "söhnen", "tönen", "stöhnen", "frönen"
    ]):
        leistung = "Damenhaarschnitt & Föhnen"
        kat = "Damen"
    elif any(k in text for k in ["färben", "farbe", "erben", "werben", "sterben", "schneiden"]):
        leistung = "Färben & Schneiden"
        kat = "Damen"
    elif any(k in text for k in ["waschen", "legen", "flaschen", "taschen", "naschen", "pflegen", "regen"]):
        leistung = "Waschen & Legen"
        kat = "Damen"
    elif any(k in text for k in ["herrenhaarschnitt", "herren haarschnitt", "ehrenhaarschnitt"]) and any(b in text for b in ["bart", "bad", "part", "fahrt"]):
        leistung = "Herrenhaarschnitt & Bartpflege"
        kat = "Herren"
    elif any(k in text for k in ["herrenhaarschnitt", "herren haarschnitt", "ehrenhaarschnitt", "männerschnitt"]):
        leistung = "Herrenhaarschnitt"
        kat = "Herren"
    elif any(b in text for b in ["bartpflege", "bart", "badpflege", "partpflege"]):
        leistung = "Bartpflege"
        kat = "Herren"

    # Nummern-Erkennung in Schritt 2 (3, 4, 5)
    if not leistung and (schritt == "2" or kat in ["Damen", "Herren"]):
        if re.search(r"\b(3|drei)\b", text):
            leistung = "Damenhaarschnitt & Föhnen" if kat == "Damen" else "Herrenhaarschnitt"
        elif re.search(r"\b(4|vier)\b", text):
            leistung = "Färben & Schneiden" if kat == "Damen" else "Herrenhaarschnitt & Bartpflege"
        elif re.search(r"\b(5|fünf)\b", text):
            leistung = "Waschen & Legen" if kat == "Damen" else "Bartpflege"

    # Kategorie-Erkennung (1 / Damen, 2 / Herren) falls noch offen
    if not kat and not leistung:
        if re.search(r"\b(1|eins|damen|dame|frau|frauen)\b", text):
            kat = "Damen"
        elif re.search(r"\b(2|zwei|herren|herr|ehren|mann|männer)\b", text):
            kat = "Herren"

    # Wenn in Schritt 1 oder 2 direkt eine Leistung erkannt wurde -> Ab in Schritt 3a (nur Tag fragen!)
    if leistung and not tag:
        return {
            "status": "ok",
            "text": anfrage.frage,
            "answer": f"Sie haben {leistung} gewählt. Welcher Tag passt Ihnen? Sagen Sie zum Beispiel: Morgen, Montag oder Samstag – oder tippen Sie unten auf den Tag.",
            "ui_data": {
                "kategorie": kat,
                "leistung": leistung,
                "tag": "",
                "uhrzeit": "",
                "freie_zeiten": [],
                "gebucht": False
            }
        }

    # Nur Kategorie bekannt -> Nach Leistung 3, 4 oder 5 fragen
    if kat and not leistung and bereinige_wert(anfrage.aktuelle_kategorie) != kat:
        if kat == "Damen":
            antwort = "Sie haben Damen gewählt. Bitte wählen Sie jetzt: Nummer 3 für Damenhaarschnitt und Föhnen, Nummer 4 für Färben und Schneiden, oder Nummer 5 für Waschen und Legen."
        else:
            antwort = "Sie haben Herren gewählt. Bitte wählen Sie jetzt: Nummer 3 für Herrenhaarschnitt, Nummer 4 für Herrenhaarschnitt und Bartpflege, oder Nummer 5 für Bartpflege."
        return {
            "status": "ok",
            "text": anfrage.frage,
            "answer": antwort,
            "ui_data": {
                "kategorie": kat,
                "leistung": "",
                "tag": "",
                "uhrzeit": "",
                "freie_zeiten": [],
                "gebucht": False
            }
        }

    return None

# --- 5. GEMINI LOGIK & AUTOMATISCHE BUCHUNG ---

def verarbeite_kundenwunsch(anfrage: TextAnfrage) -> dict:
    user_text = anfrage.frage.strip()
    daten = lade_daten()

    lokal = schnelle_vorverarbeitung(anfrage, daten)
    if lokal is not None:
        return lokal

    jetzt = datetime.now(ZoneInfo("Europe/Berlin"))
    wochentag = WOCHENTAGE[jetzt.weekday()]
    heute_str = f"{wochentag}, {jetzt.strftime('%Y-%m-%d (%d.%m.%Y), %H:%M')} Uhr"

    kalender_status = []
    for i in range(7):
        tag_dt = jetzt + timedelta(days=i)
        tag_iso = tag_dt.strftime("%Y-%m-%d")
        tag_name = WOCHENTAGE[tag_dt.weekday()]

        if tag_name == "Sonntag":
            kalender_status.append(f"{tag_name} ({tag_iso}): Geschlossen")
            continue

        belegt = [t["uhrzeit"] for t in daten["gebuchte_termine"] if t["datum"] == tag_iso]
        frei = [z for z in daten["oeffnungszeiten"] if z not in belegt]
        kalender_status.append(f"{tag_name} ({tag_iso}): Freie Zeiten -> {', '.join(frei) if frei else 'Ausgebucht'}")

    akt_kat = bereinige_wert(anfrage.aktuelle_kategorie)
    akt_leist = bereinige_wert(anfrage.aktuelle_leistung)
    akt_tag = bereinige_wert(anfrage.aktueller_tag)
    akt_uhr = bereinige_wert(anfrage.aktuelle_uhrzeit)

    prompt = f"""Du bist ein sehr freundlicher, geduldiger Sprachassistent für einen Friseursalon. Deine Kunden sind oft ältere Menschen.
Aktuelles Datum und Uhrzeit: {heute_str}.

Bisheriger Gesprächsstand im Frontend (leerer String bedeutet noch nicht gewählt):
- Aktueller Schritt: "{anfrage.aktueller_schritt}"
- Gewählte Kategorie: "{akt_kat}"
- Gewählte Leistung: "{akt_leist}"
- Gewählter Tag (YYYY-MM-DD): "{akt_tag}"
- Gewählte Uhrzeit (HH:MM): "{akt_uhr}"

Verfügbare Friseur-Leistungen:
{json.dumps(daten["leistungen"], ensure_ascii=False)}

Aktuelle Terminübersicht (nächste 7 Tage):
{chr(10).join(kalender_status)}

Deine Aufgaben:
1. Analysiere die neue Aussage des Kunden: "{user_text}" (beachte auch mögliche Spracherkennungsfehler wie "Zähnen" statt "Föhnen").
2. WICHTIG: Wenn ein Feld noch nicht bekannt ist, gib einen LEEREN STRING "" zurück (NIEMALS "noch offen" oder "unbekannt").
3. Übernimm bereits bekannte Werte aus dem Gesprächsstand, falls der Kunde sie nicht ändert.
4. Wenn Leistung gewählt wurde, aber kein Tag: frage NUR nach dem Tag mit einem Sprach-Muster ("Sagen Sie zum Beispiel: Morgen, Montag oder Samstag").
5. Wenn Leistung und Tag klar sind, schlage maximal 4 freie Uhrzeiten vor und nenne ein Sprach-Muster ("Sagen Sie zum Beispiel: 12 Uhr oder 14 Uhr").
6. Wenn Leistung, Tag (YYYY-MM-DD) und Uhrzeit (HH:MM) klar sind, aber noch kein Kundenname vorliegt, setze 'buchung_bestaetigt' auf false, trage 'gebuchte_uhrzeit' ein und frage freundlich nach dem Namen des Kunden.
7. Wenn auch der Kundenname genannt wurde, setze 'buchung_bestaetigt' auf true und bestätige die Buchung herzlich.
8. WICHTIG für 'antwort_text': Verwende KEINE Sternchen (*), Rauten (#) oder Aufzählungszeichen.
"""

    ergebnis = None
    letzter_fehler = ""

    for modell in AKTUELLE_MODELLE:
        for versuch in range(2):
            try:
                response = client.models.generate_content(
                    model=modell,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": FriseurAntwort,
                    },
                )
                ergebnis = json.loads(response.text)
                break
            except Exception as e:
                letzter_fehler = f"{modell}: {e}"
                print(f"[GEMINI FEHLER] {letzter_fehler}")
                if "429" in str(e) and versuch == 0:
                    time.sleep(2)
                    continue
                break
        if ergebnis is not None:
            break

    if ergebnis is None:
        return {
            "status": "error",
            "text": user_text,
            "answer": "Bitte sagen Sie zum Beispiel: Morgen oder 14 Uhr, oder tippen Sie unten auf eine Taste.",
            "debug_error": letzter_fehler,
            "ui_data": {
                "kategorie": akt_kat,
                "leistung": akt_leist,
                "tag": akt_tag,
                "uhrzeit": akt_uhr,
                "freie_zeiten": [],
                "gebucht": False
            }
        }

    kategorie = bereinige_wert(ergebnis.get("erkannte_kategorie")) or akt_kat
    leistung = bereinige_wert(ergebnis.get("erkannte_leistung")) or akt_leist
    tag = bereinige_wert(ergebnis.get("erkannter_tag")) or akt_tag
    uhrzeit = bereinige_wert(ergebnis.get("gebuchte_uhrzeit")) or akt_uhr

    if ergebnis.get("buchung_bestaetigt") and tag and uhrzeit:
        neuer_termin = {
            "datum": tag,
            "uhrzeit": uhrzeit,
            "leistung": leistung or "Haarschnitt",
            "kunde": bereinige_wert(ergebnis.get("kundenname")) or "Sprach-Kunde"
        }

        bereits_belegt = any(
            t["datum"] == neuer_termin["datum"] and t["uhrzeit"] == neuer_termin["uhrzeit"]
            for t in daten["gebuchte_termine"]
        )

        if not bereits_belegt:
            daten["gebuchte_termine"].append(neuer_termin)
            speichere_daten(daten)
        else:
            ergebnis["antwort_text"] = f"Entschuldigung, der Termin um {neuer_termin['uhrzeit']} Uhr wurde gerade eben vergeben. Bitte wählen Sie eine andere freie Uhrzeit."
            ergebnis["buchung_bestaetigt"] = False

    return {
        "status": "ok",
        "text": user_text,
        "answer": ergebnis.get("antwort_text", ""),
        "ui_data": {
            "kategorie": kategorie,
            "leistung": leistung,
            "tag": tag,
            "uhrzeit": uhrzeit,
            "kundenname": bereinige_wert(ergebnis.get("kundenname")),
            "freie_zeiten": ergebnis.get("vorgeschlagene_zeiten", []),
            "gebucht": ergebnis.get("buchung_bestaetigt", False)
        }
    }

# --- 6. API ENDPOINTS ---

@app.get("/health")
async def health_check():
    """Debug-Endpunkt: Prüft auf Render, ob der API-Key gesetzt ist und Gemini antwortet."""
    key_vorschau = f"{API_KEY[:6]}...{API_KEY[-4:]}" if API_KEY and len(API_KEY) > 10 else "KEIN_KEY"
    gemini_ok = False
    gemini_fehler = None
    modell_genutzt = None

    for modell in AKTUELLE_MODELLE:
        try:
            res = client.models.generate_content(
                model=modell,
                contents="Antworte nur mit OK."
            )
            if res.text:
                gemini_ok = True
                modell_genutzt = modell
                gemini_fehler = None
                break
        except Exception as e:
            gemini_fehler = f"{modell}: {str(e)}"

    return {
        "status": "ok" if gemini_ok else "error",
        "api_key_erkannt": bool(API_KEY),
        "api_key_variable": API_KEY_SOURCE,
        "api_key_vorschau": key_vorschau,
        "gemini_verbindung_ok": gemini_ok,
        "aktives_modell": modell_genutzt,
        "gemini_fehler": gemini_fehler
    }

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/salon", response_class=HTMLResponse)
async def serve_salon_ui():
    """Eigene Kalender-Ansicht für die Friseurin im Salon."""
    with open("salon.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/daten")
async def get_salon_daten():
    """Liefert Leistungen und aktuelle Termine an das Frontend."""
    return lade_daten()

@app.post("/buchen")
async def manuell_buchen(buchung: ManuelleBuchung):
    """Endpoint, wenn der Kunde in der App direkt auf einen Zeit-Button tippt."""
    daten = lade_daten()
    bereits_belegt = any(
        t["datum"] == buchung.datum and t["uhrzeit"] == buchung.uhrzeit
        for t in daten["gebuchte_termine"]
    )
    if bereits_belegt:
        return {"status": "error", "answer": "Dieser Termin ist leider schon vergeben."}

    daten["gebuchte_termine"].append(buchung.model_dump())
    speichere_daten(daten)
    return {
        "status": "ok",
        "answer": f"Vielen Dank, {buchung.kunde}! Ihr Termin für {buchung.leistung} am {buchung.datum} um {buchung.uhrzeit} Uhr ist fest gebucht."
    }

@app.delete("/termin/{datum}/{uhrzeit}")
async def termin_stornieren(datum: str, uhrzeit: str):
    """Ermöglicht der Friseurin, einen Termin wieder freizugeben."""
    daten = lade_daten()
    daten["gebuchte_termine"] = [
        t for t in daten["gebuchte_termine"]
        if not (t["datum"] == datum and t["uhrzeit"] == uhrzeit)
    ]
    speichere_daten(daten)
    return {"status": "ok"}

@app.post("/ask-text")
async def ask_text_endpoint(anfrage: TextAnfrage):
    if not anfrage.frage.strip():
        return {"status": "error", "text": "", "answer": "Bitte sagen oder schreiben Sie Ihren Wunsch."}
    return verarbeite_kundenwunsch(anfrage)

@app.post("/transcribe")
async def transcribe_and_answer(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    recognizer = sr.Recognizer()

    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)

    try:
        user_text = recognizer.recognize_google(audio_data, language="de-DE")
    except sr.UnknownValueError:
        return {
            "status": "error",
            "text": "",
            "answer": "Ich habe Sie leider nicht verstanden. Bitte drücken Sie auf den roten Knopf und sprechen Sie etwas deutlicher."
        }
    except sr.RequestError as e:
        return {
            "status": "error",
            "text": "",
            "answer": f"Es gab ein technisches Problem bei der Spracherkennung: {e}"
        }

    return verarbeite_kundenwunsch(TextAnfrage(frage=user_text))
