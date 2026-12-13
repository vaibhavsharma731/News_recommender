"""Resolve recurring events from the headline already stored in V2 evidence."""
import re

BOARD = re.compile(r"^(cbse|icse|isc|jac|bseb|up board)\b")
GRADE = re.compile(r"\b(?:class(?:es)?\s+)?(?:8|10|12)(?:th)?\b")
CLASS_CONTEXT = re.compile(r" (?:exam|result|paper|admit|roll|board)\b")
MONTH = re.compile(r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
                   r"jul(?:y)?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
TEAMS = r"(?:csk|dc|gt|kkr|kxip|lsg|mi|pbks|rcb|rr|srh)"
FIXTURE = re.compile(rf"\b({TEAMS}) (?:vs?|versus) ({TEAMS})\b")
REGION = re.compile(
    r"\b(andhra pradesh|arunachal pradesh|assam|bihar|chhattisgarh|delhi|goa|gujarat|"
    r"haryana|himachal pradesh|jammu and kashmir|jharkhand|karnataka|kerala|madhya pradesh|"
    r"maharashtra|manipur|meghalaya|mizoram|nagaland|odisha|puducherry|punjab|rajasthan|"
    r"sikkim|tamil nadu|telangana|tripura|uttar pradesh|uttarakhand|west bengal) "
    r"(?:state )?assembly\b")
MARKET = re.compile(r"\b(?:stock market|share market|sensex|nifty)\b")
DAILY = re.compile(r"\b(?:today|live|highlights|tomorrow|trade setup|opening bell)\b")
FORECAST = re.compile(r"\b(?:weather (?:update|today|forecast)|imd (?:warns|issues)|rain forecast)\b")
ROUNDUP = re.compile(r"^(?:global markets|breaking news)\b")
INCIDENT = re.compile(r"\b(?:fire (?:breaks out|at|engulfs)|(?:road|rail|bus|train) accident)\b")


def board_classes(headline, board):
    """Recognise explicit classes and lists, avoiding bare calendar dates."""
    classes = set()
    end = 0
    for match in GRADE.finditer(headline):
        text = match.group()
        between = headline[end:match.start()].strip()
        previous = between.rpartition(" ")[-1]
        following = headline[match.end():].lstrip().partition(" ")[0]
        date = MONTH.fullmatch(previous) or MONTH.fullmatch(following)
        implied = (text.endswith("th") or (classes and between in {"", "and", "or"})
                   or (between.endswith(board) and CLASS_CONTEXT.match(headline, match.end())))
        if text.startswith("class") or (implied and not date):
            classes.add(text.split()[-1].removesuffix("th"))
        end = match.end()
    return classes


def compatible_exam(a, b):
    # Stored keys combine board and first grade. Resolve mixed and unspecified
    # classes at read time so that already published articles work too.
    def boards(row):
        return {m[1] for key in row["facts"]["exam"] if (m := BOARD.match(key))}

    shared = boards(a) & boards(b)
    if not shared:
        return not set(a["facts"]["exam"]).isdisjoint(b["facts"]["exam"])
    if len(shared) > 1:
        return True
    board = next(iter(shared))
    left, right = (board_classes(row["headline"], board) for row in (a, b))
    return not (left and right and left.isdisjoint(right))


def conflict(a, b):
    for key in a["facts"].keys() & b["facts"].keys():
        if key == "exam":
            if not compatible_exam(a, b):
                return True
        elif set(a["facts"][key]).isdisjoint(b["facts"][key]):
            return True

    left, right = a["headline"], b["headline"]
    if "assembly" in left and "assembly" in right:
        x, y = REGION.findall(left), REGION.findall(right)
        if x and y and set(x).isdisjoint(y):
            return True
    if " v" in left and " v" in right:
        x, y = FIXTURE.findall(left), FIXTURE.findall(right)
        if len(x) == len(y) == 1 and set(x[0]) != set(y[0]):
            return True
    return False


def recurring(a, b, days):
    if days <= 2:
        return False
    left, right = a["headline"], b["headline"]
    if ROUNDUP.match(left) and ROUNDUP.match(right):
        return True
    if days > 7 and any(pattern.search(left) and pattern.search(right)
                        for pattern in (FORECAST, INCIDENT)):
        return True
    return all(MARKET.search(h) and (DAILY.search(h) or h.startswith("will "))
               for h in (left, right))
