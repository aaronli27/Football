import difflib
import re
import unicodedata

# 統一權威隊名對照表（涵蓋 football-data.co.uk、ESPN、HKJC 常見縮寫與變體）
# 所有鍵值於查表時皆以小寫比對，值為系統內部標準全稱
CANONICAL_TEAM_MAP = {
    # 英超 & 英冠
    "man united": "Manchester United",
    "man utd": "Manchester United",
    "manchester utd": "Manchester United",
    "manchester united": "Manchester United",
    "man city": "Manchester City",
    "manchester city": "Manchester City",
    "nott'm forest": "Nottingham Forest",
    "nottm forest": "Nottingham Forest",
    "nottingham forest": "Nottingham Forest",
    "newcastle": "Newcastle United",
    "newcastle utd": "Newcastle United",
    "newcastle united": "Newcastle United",
    "wolves": "Wolverhampton Wanderers",
    "wolverhampton": "Wolverhampton Wanderers",
    "wolverhampton wanderers": "Wolverhampton Wanderers",
    "west ham": "West Ham United",
    "west ham united": "West Ham United",
    "tottenham": "Tottenham Hotspur",
    "spurs": "Tottenham Hotspur",
    "tottenham hotspur": "Tottenham Hotspur",
    "brighton": "Brighton & Hove Albion",
    "brighton and hove albion": "Brighton & Hove Albion",
    "brighton & hove albion": "Brighton & Hove Albion",
    "afc bournemouth": "Bournemouth",
    "bournemouth": "Bournemouth",
    "leicester": "Leicester City",
    "leicester city": "Leicester City",
    "ipswich": "Ipswich Town",
    "ipswich town": "Ipswich Town",
    "leeds": "Leeds United",
    "leeds united": "Leeds United",
    "sheff utd": "Sheffield United",
    "sheffield utd": "Sheffield United",
    "sheffield united": "Sheffield United",
    "sheff wed": "Sheffield Wednesday",
    "sheffield weds": "Sheffield Wednesday",
    "sheffield wednesday": "Sheffield Wednesday",
    "west brom": "West Bromwich Albion",
    "west bromwich albion": "West Bromwich Albion",
    "qpr": "Queens Park Rangers",
    "queens park rangers": "Queens Park Rangers",
    "blackburn": "Blackburn Rovers",
    "blackburn rovers": "Blackburn Rovers",
    "preston": "Preston North End",
    "preston north end": "Preston North End",
    "coventry": "Coventry City",
    "coventry city": "Coventry City",
    "norwich": "Norwich City",
    "norwich city": "Norwich City",
    "middlesbrough": "Middlesbrough",
    "hull": "Hull City",
    "hull city": "Hull City",
    "stoke": "Stoke City",
    "stoke city": "Stoke City",
    "swansea": "Swansea City",
    "swansea city": "Swansea City",
    "cardiff": "Cardiff City",
    "cardiff city": "Cardiff City",
    "bristol city": "Bristol City",
    "luton": "Luton Town",
    "luton town": "Luton Town",
    "burnley": "Burnley",
    "sunderland": "Sunderland",
    "fulham": "Fulham",
    "brentford": "Brentford",
    "crystal palace": "Crystal Palace",
    "everton": "Everton",
    "southampton": "Southampton",
    "watford": "Watford",
    # 西甲
    "ath madrid": "Atletico Madrid",
    "atletico madrid": "Atletico Madrid",
    "atlético madrid": "Atletico Madrid",
    "atletico": "Atletico Madrid",
    "ath bilbao": "Athletic Club",
    "athletic bilbao": "Athletic Club",
    "athletic club": "Athletic Club",
    "betis": "Real Betis",
    "real betis": "Real Betis",
    "sociedad": "Real Sociedad",
    "real sociedad": "Real Sociedad",
    "celta": "Celta Vigo",
    "celta vigo": "Celta Vigo",
    "vallecano": "Rayo Vallecano",
    "rayo vallecano": "Rayo Vallecano",
    "alaves": "Deportivo Alaves",
    "deportivo alaves": "Deportivo Alaves",
    "deportivo alavés": "Deportivo Alaves",
    "espanol": "Espanyol",
    "espanyol": "Espanyol",
    "rcd espanyol": "Espanyol",
    "valladolid": "Real Valladolid",
    "real valladolid": "Real Valladolid",
    "granada": "Granada",
    "cadiz": "Cadiz",
    "cádiz": "Cadiz",
    "almeria": "Almeria",
    "elche": "Elche",
    "levante": "Levante",
    # 德甲
    "ein frankfurt": "Eintracht Frankfurt",
    "eintracht frankfurt": "Eintracht Frankfurt",
    "leverkusen": "Bayer Leverkusen",
    "bayer leverkusen": "Bayer Leverkusen",
    "dortmund": "Borussia Dortmund",
    "borussia dortmund": "Borussia Dortmund",
    "m'gladbach": "Borussia Monchengladbach",
    "monchengladbach": "Borussia Monchengladbach",
    "borussia monchengladbach": "Borussia Monchengladbach",
    "borussia mönchengladbach": "Borussia Monchengladbach",
    "rb leipzig": "RB Leipzig",
    "stuttgart": "VfB Stuttgart",
    "vfb stuttgart": "VfB Stuttgart",
    "mainz": "Mainz 05",
    "mainz 05": "Mainz 05",
    "1. fsv mainz 05": "Mainz 05",
    "freiburg": "SC Freiburg",
    "sc freiburg": "SC Freiburg",
    "augsburg": "FC Augsburg",
    "fc augsburg": "FC Augsburg",
    "werder bremen": "Werder Bremen",
    "sv werder bremen": "Werder Bremen",
    "union berlin": "1. FC Union Berlin",
    "1. fc union berlin": "1. FC Union Berlin",
    "bochum": "VfL Bochum",
    "vfl bochum": "VfL Bochum",
    "heidenheim": "1. FC Heidenheim",
    "1. fc heidenheim": "1. FC Heidenheim",
    "1. fc heidenheim 1846": "1. FC Heidenheim",
    "st pauli": "FC St. Pauli",
    "fc st. pauli": "FC St. Pauli",
    "holstein kiel": "Holstein Kiel",
    "bayern munich": "Bayern Munich",
    "bayern münchen": "Bayern Munich",
    "fc bayern münchen": "Bayern Munich",
    "fc koln": "1. FC Koln",
    "1. fc koln": "1. FC Koln",
    "1. fc köln": "1. FC Koln",
    "fc cologne": "1. FC Koln",
    "cologne": "1. FC Koln",
    "hertha": "Hertha Berlin",
    "hertha berlin": "Hertha Berlin",
    "schalke 04": "Schalke 04",
    "darmstadt": "SV Darmstadt 98",
    "sv darmstadt 98": "SV Darmstadt 98",
    "bielefeld": "Arminia Bielefeld",
    "arminia bielefeld": "Arminia Bielefeld",
    "greuther furth": "SpVgg Greuther Furth",
    "spvgg greuther furth": "SpVgg Greuther Furth",
    "tsg hoffenheim": "Hoffenheim",
    "vfl wolfsburg": "Wolfsburg",
    # 意甲
    "inter": "Internazionale",
    "inter milan": "Internazionale",
    "internazionale": "Internazionale",
    "milan": "AC Milan",
    "ac milan": "AC Milan",
    "roma": "AS Roma",
    "as roma": "AS Roma",
    "ss lazio": "Lazio",
    "verona": "Hellas Verona",
    "hellas verona": "Hellas Verona",
    "parma": "Parma Calcio 1913",
    "parma calcio 1913": "Parma Calcio 1913",
    "como": "Como 1907",
    "como 1907": "Como 1907",
    "spezia": "Spezia",
    "salernitana": "Salernitana",
    "sampdoria": "Sampdoria",
    "cremonese": "Cremonese",
    "venezia": "Venezia",
    "benevento": "Benevento",
    "crotone": "Crotone",
    # 法甲
    "paris sg": "Paris Saint-Germain",
    "psg": "Paris Saint-Germain",
    "paris saint-germain": "Paris Saint-Germain",
    "st etienne": "Saint-Etienne",
    "saint-etienne": "Saint-Etienne",
    "as saint-étienne": "Saint-Etienne",
    "lyon": "Olympique Lyonnais",
    "olympique lyonnais": "Olympique Lyonnais",
    "marseille": "Olympique de Marseille",
    "olympique de marseille": "Olympique de Marseille",
    "as monaco": "Monaco",
    "losc lille": "Lille",
    "ogc nice": "Nice",
    "stade rennais": "Rennes",
    "rc lens": "Lens",
    "stade brestois 29": "Brest",
    "rc strasbourg alsace": "Strasbourg",
    "fc nantes": "Nantes",
    "toulouse fc": "Toulouse",
    "le havre ac": "Le Havre",
    "montpellier hsc": "Montpellier",
    "stade de reims": "Reims",
    "clermont": "Clermont Foot",
    "clermont foot": "Clermont Foot",
    "ajaccio": "AC Ajaccio",
    "ac ajaccio": "AC Ajaccio",
    "troyes": "ESTAC Troyes",
    "estac troyes": "ESTAC Troyes",
    "auxerre": "AJ Auxerre",
    "aj auxerre": "AJ Auxerre",
    "bordeaux": "Girondins de Bordeaux",
    "girondins de bordeaux": "Girondins de Bordeaux",
    "metz": "FC Metz",
    "fc metz": "FC Metz",
    "lorient": "FC Lorient",
    "fc lorient": "FC Lorient",
    "angers": "Angers SCO",
    "angers sco": "Angers SCO",
    # 荷甲 & 葡超
    "psv eindhoven": "PSV",
    "psv": "PSV",
    "feyenoord": "Feyenoord",
    "ajax": "Ajax",
    "az alkmaar": "AZ",
    "az": "AZ",
    "twente": "FC Twente",
    "fc twente": "FC Twente",
    "utrecht": "FC Utrecht",
    "fc utrecht": "FC Utrecht",
    "sp lisbon": "Sporting CP",
    "sporting lisbon": "Sporting CP",
    "sporting cp": "Sporting CP",
    "fc porto": "Porto",
    "porto": "Porto",
    "benfica": "Benfica",
    "sp braga": "Braga",
    "braga": "Braga",
    "guimaraes": "Vitoria de Guimaraes",
    "vitoria de guimaraes": "Vitoria de Guimaraes",
    # 日職 J1
    "urawa reds": "Urawa Red Diamonds",
    "urawa": "Urawa Red Diamonds",
    "urawa red diamonds": "Urawa Red Diamonds",
    "yokohama f.marinos": "Yokohama F. Marinos",
    "yokohama marinos": "Yokohama F. Marinos",
    "yokohama f. marinos": "Yokohama F. Marinos",
    "kashima": "Kashima Antlers",
    "kashima antlers": "Kashima Antlers",
    "kawasaki": "Kawasaki Frontale",
    "kawasaki frontale": "Kawasaki Frontale",
    "gamba": "Gamba Osaka",
    "gamba osaka": "Gamba Osaka",
    "cerezo": "Cerezo Osaka",
    "cerezo osaka": "Cerezo Osaka",
    "vissel": "Vissel Kobe",
    "vissel kobe": "Vissel Kobe",
    "sanfrecce": "Sanfrecce Hiroshima",
    "sanfrecce hiroshima": "Sanfrecce Hiroshima",
    "nagoya": "Nagoya Grampus",
    "nagoya grampus": "Nagoya Grampus",
    "kashiwa": "Kashiwa Reysol",
    "kashiwa reysol": "Kashiwa Reysol",
    "kyoto": "Kyoto Sanga",
    "kyoto sanga": "Kyoto Sanga",
    "avispa": "Avispa Fukuoka",
    "avispa fukuoka": "Avispa Fukuoka",
    "albirex": "Albirex Niigata",
    "albirex niigata": "Albirex Niigata",
    "shonan": "Shonan Bellmare",
    "shonan bellmare": "Shonan Bellmare",
    "jubilo": "Jubilo Iwata",
    "jubilo iwata": "Jubilo Iwata",
    "machida": "Machida Zelvia",
    "machida zelvia": "Machida Zelvia",
    "consadole sapporo": "Hokkaido Consadole Sapporo",
    "sapporo": "Hokkaido Consadole Sapporo",
    "hokkaido consadole sapporo": "Hokkaido Consadole Sapporo",
    "fc tokyo": "FC Tokyo",
    "tokyo verdy": "Tokyo Verdy",
    # 韓職 K1
    "ulsan hd": "Ulsan HD FC",
    "ulsan hyundai": "Ulsan HD FC",
    "ulsan": "Ulsan HD FC",
    "ulsan hd fc": "Ulsan HD FC",
    "jeonbuk motors": "Jeonbuk Hyundai Motors",
    "jeonbuk": "Jeonbuk Hyundai Motors",
    "jeonbuk hyundai motors": "Jeonbuk Hyundai Motors",
    "pohang": "Pohang Steelers",
    "pohang steelers": "Pohang Steelers",
    "gimcheon": "Gimcheon Sangmu",
    "gimcheon sangmu": "Gimcheon Sangmu",
    "gangwon": "Gangwon FC",
    "gangwon fc": "Gangwon FC",
    "gwangju": "Gwangju FC",
    "gwangju fc": "Gwangju FC",
    "daejeon": "Daejeon Hana Citizen",
    "daejeon citizen": "Daejeon Hana Citizen",
    "daejeon hana citizen": "Daejeon Hana Citizen",
    "jeju": "Jeju United",
    "jeju sk": "Jeju United",
    "jeju united": "Jeju United",
    "daegu": "Daegu FC",
    "daegu fc": "Daegu FC",
    "incheon": "Incheon United",
    "incheon united": "Incheon United",
    "suwon": "Suwon FC",
    "suwon fc": "Suwon FC",
    "suwon bluewings": "Suwon Samsung Bluewings",
    "seoul": "FC Seoul",
    "fc seoul": "FC Seoul",
    # 英冠補齊（2026/27 升降班與常見簡稱）
    "bolton": "Bolton",
    "bolton wanderers": "Bolton",
    "wrexham": "Wrexham",
    "wrexham afc": "Wrexham",
    "birmingham": "Birmingham",
    "birmingham city": "Birmingham",
    "charlton": "Charlton",
    "charlton athletic": "Charlton",
    # 德甲補齊
    "hamburg": "Hamburg",
    "hamburg sv": "Hamburg",
    "hamburger sv": "Hamburg",
    # 葡超補齊
    "academico de viseu": "Academico Viseu",
    "academico viseu": "Academico Viseu",
    "académico de viseu": "Academico Viseu",
    "viseu": "Academico Viseu",
    # 荷甲補齊
    "for sittard": "Fortuna Sittard",
    "fortuna sittard": "Fortuna Sittard",
    "zwolle": "PEC Zwolle",
    "pec zwolle": "PEC Zwolle",
    "excelsior": "Excelsior",
    "sbv excelsior": "Excelsior",
    "heracles": "Heracles",
    "heracles almelo": "Heracles",
    "sparta rotterdam": "Sparta Rotterdam",
    "go ahead eagles": "Go Ahead Eagles",
    "nec nijmegen": "Nijmegen",
    "nijmegen": "Nijmegen",
    # 日職 J1 補齊
    "tokyo verdy 1969": "Tokyo Verdy",
    "fc machida zelvia": "Machida Zelvia",
    "shimizu s-pulse": "Shimizu S-Pulse",
    "yokohama fc": "Yokohama FC",
    "fagiano okayama": "Fagiano Okayama",
    # 挪威超 (Eliteserien)
    "bodo/glimt": "Bodo/Glimt",
    "bodø/glimt": "Bodo/Glimt",
    "fk bodo/glimt": "Bodo/Glimt",
    "valerenga": "Valerenga",
    "vålerenga": "Valerenga",
    "tromso": "Tromso",
    "tromsø": "Tromso",
    "tromso il": "Tromso",
    "lillestrom": "Lillestrom",
    "lillestrøm": "Lillestrom",
    "lillestrom sk": "Lillestrom",
    "stromsgodset": "Stromsgodset",
    "strømsgodset": "Stromsgodset",
    "stabaek": "Stabaek",
    "stabæk": "Stabaek",
    "mjondalen": "Mjondalen",
    "mjøndalen": "Mjondalen",
    "sarpsborg 08": "Sarpsborg 08",
    "sarpsborg fk": "Sarpsborg 08",
    "sarpsborg": "Sarpsborg 08",
    "start": "Start",
    "ik start": "Start",
    "kristiansund": "Kristiansund",
    "kristiansund bk": "Kristiansund",
    "brann": "Brann",
    "sk brann": "Brann",
    "viking": "Viking",
    "viking fk": "Viking",
    "hamkam": "HamKam",
    "ham-kam": "HamKam",
    "hamarkameratene": "HamKam",
    "molde": "Molde",
    "molde fk": "Molde",
    "rosenborg": "Rosenborg",
    "rosenborg bk": "Rosenborg",
    "fredrikstad": "Fredrikstad",
    "fredrikstad fk": "Fredrikstad",
    "sandefjord": "Sandefjord",
    "sandefjord fotball": "Sandefjord",
    "aalesund": "Aalesund",
    "aalesunds fk": "Aalesund",
    "kfum oslo": "KFUM Oslo",
    "kfum": "KFUM Oslo",
    "haugesund": "Haugesund",
    "fk haugesund": "Haugesund",
    "bryne": "Bryne",
    "bryne fk": "Bryne",
}

_STOP_TOKENS = {
    "fc", "sc", "cf", "afc", "sv", "vfl", "vfb", "rb", "fk", "sk", "ac", "as",
    "ss", "rc", "rcd", "cd", "ud", "sd", "ogc", "losc", "aj", "estac", "sco",
    "1.", "98", "04", "05", "1913", "1907", "1846", "29", "de",
}


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_team(name: str) -> str:
    """將各來源（football-data.co.uk / ESPN / HKJC）隊名統一轉為系統標準名稱。"""
    clean = str(name or "").strip()
    if not clean:
        return ""
    low = clean.lower()
    if low in CANONICAL_TEAM_MAP:
        return CANONICAL_TEAM_MAP[low]
    ascii_low = _strip_accents(low)
    if ascii_low in CANONICAL_TEAM_MAP:
        return CANONICAL_TEAM_MAP[ascii_low]
    return clean


def _core_tokens(name: str) -> str:
    norm = _strip_accents(normalize_team(name).lower())
    norm = re.sub(r"[^a-z0-9/ ]+", " ", norm)
    tokens = [w for w in norm.split() if w not in _STOP_TOKENS]
    return " ".join(tokens) if tokens else norm.strip()


_RIVAL_DISTINGUISHERS = {
    "city", "united", "wednesday", "rovers", "town", "county", "athletic",
    "atletico", "real", "sociedad", "betis", "madrid", "miami", "inter",
}


def team_similarity(name_a: str, name_b: str) -> float:
    """計算兩支球隊名稱的相似度 [0.0, 1.0]，避免同城死敵與過鬆子串誤配。"""
    na = _strip_accents(normalize_team(name_a).lower())
    nb = _strip_accents(normalize_team(name_b).lower())
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    ca, cb = _core_tokens(na), _core_tokens(nb)
    ta = set(ca.split()) if ca else set()
    tb = set(cb.split()) if cb else set()

    # 若雙方都含同城區分詞且互相衝突（如 Manchester City vs Manchester United、Real Madrid vs Atletico Madrid）
    ra = ta & _RIVAL_DISTINGUISHERS
    rb = tb & _RIVAL_DISTINGUISHERS
    if ra and rb and (ra - rb) and (rb - ra):
        return round(difflib.SequenceMatcher(None, na, nb).ratio() * 0.5, 4)

    if ca and cb:
        if ca == cb:
            return 0.96
        if ta and tb and (ta.issubset(tb) or tb.issubset(ta)):
            shorter = min(len(ca), len(cb))
            if shorter >= 4:
                return 0.90

    ratio_full = difflib.SequenceMatcher(None, na, nb).ratio()
    ratio_core = difflib.SequenceMatcher(None, ca, cb).ratio() if (ca and cb) else 0.0
    return max(ratio_full, ratio_core)


def team_names_match(target_name: str, candidate_names: list[str], threshold: float = 0.78) -> bool:
    """判斷目標隊名是否與任一候選名稱匹配。"""
    for raw in candidate_names:
        if raw and team_similarity(target_name, str(raw)) >= threshold:
            return True
    return False


def resolve_team_in_roster(team_name: str, roster: list[str] | set[str], threshold: float = 0.78) -> str | None:
    """將外部來源隊名（如 ESPN 賽程）解析至模型內的確切隊名，精確匹配優先、安全模糊匹配次之。"""
    if not team_name or not roster:
        return None
    norm = normalize_team(team_name)
    if norm in roster:
        return norm
    if team_name in roster:
        return team_name
    best_name, best_score = None, 0.0
    for cand in roster:
        sc = team_similarity(norm, cand)
        if sc >= threshold and sc > best_score:
            best_score = sc
            best_name = cand
    return best_name


def parse_handicap_line(cond: str) -> float:
    """
    解析 HKJC / 亞盤盤口字串為數值。
    正確處理負數雙盤口，例如：
      "-0/0.5"    -> -0.25
      "-0.0/0.5"  -> -0.25
      "-0.5/1.0"  -> -0.75
      "-0.5/-1.0" -> -0.75
      "+0/0.5"    ->  0.25
      "[+1]"      ->  1.0
      "2.5/3.0"   ->  2.75
    """
    if cond is None:
        return 0.0
    s = str(cond).strip().replace("[", "").replace("]", "").replace(" ", "")
    if not s:
        return 0.0

    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            return 0.0
        try:
            p0_raw, p1_raw = parts[0].strip(), parts[1].strip()
            v0 = float(p0_raw)
            v1 = float(p1_raw)
            # 若整段或第一段以 '-' 開頭（含 '-0/0.5'，此時 v0 == -0.0 不滿足 v0 < 0）
            # 且第二段未帶顯式正負號，則第二段繼承負號
            if p0_raw.startswith("-") and not p1_raw.startswith(("-", "+")):
                v1 = -abs(v1)
            return round((v0 + v1) / 2.0, 2)
        except Exception:
            return 0.0

    try:
        val = float(s)
        return 0.0 if val == 0.0 else val
    except Exception:
        return 0.0
