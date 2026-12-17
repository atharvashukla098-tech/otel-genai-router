"""Hand-written good and bad outputs for every prompt id, plus brute-force cross-checks of the
reasoning answers computed independently from the data lines in the prompt text."""

import itertools
import json
from datetime import date, timedelta

import jsonschema
import pytest

import graders

ROWS = {row["id"]: row for row in graders.load_prompts()}

GOOD = {
    "cls-01": ["billing", "  Billing\n"],
    "cls-02": ["negative", "NEGATIVE"],
    "cls-03": ["high", "High"],
    "cls-04": ["info", "info\n"],
    "cls-05": ["request", "Request"],
    "cls-06": ["german", "German "],
    "cls-07": ["no", "No"],
    "cls-08": ["not-spam", "Not-Spam"],
    "cls-09": ["finance", "finance\n"],
    "ext-01": [
        '{"invoice_number": "INV-2041", "date": "2026-03-14", "total": 1250.00, "currency": "EUR"}',
        '```json\n{"currency":"EUR","total":1250,"date":"2026-03-14","invoice_number":"INV-2041"}\n```',
    ],
    "ext-02": [
        '{"title": "Team sync", "start_date": "2026-05-06", "duration_minutes": 75}',
        '```\n{"duration_minutes": 75, "start_date": "2026-05-06", "title": "Team sync"}\n```',
    ],
    "ext-03": [
        '{"street": "42 Calle Mayor", "city": "Madrid", "postal_code": "28013", "country": "Spain"}',
        '{"country":"Spain","postal_code":"28013","city":"Madrid","street":"42 Calle Mayor"}\n',
    ],
    "ext-04": [
        '{"title": "Senior Data Engineer", "location": "Berlin, Germany", '
        '"salary_min": 70000, "salary_max": 90000}',
        '```json\n{"title":"Senior Data Engineer","location":"Berlin, Germany",'
        '"salary_min":70000,"salary_max":90000}\n```',
    ],
    "ext-05": [
        '{"name": "Lemon Pancakes", "servings": 4, "prep_minutes": 10}',
        '{"prep_minutes": 10, "servings": 4, "name": "Lemon Pancakes"}',
    ],
    "ext-06": [
        '{"signed": "2026-03-03", "expires": "2027-11-09"}',
        '```json\n{"expires": "2027-11-09", "signed": "2026-03-03"}\n```',
    ],
    "ext-07": [
        '{"login_page": "done", "search": "in_progress", "export": "blocked"}',
        '{"export":"blocked","search":"in_progress","login_page":"done"}',
    ],
    "ext-08": [
        '{"emails": ["sales@example.com", "support@example.com"], "phones": ["+1 555 0100"]}',
        '{"phones":["+1 555 0100"],"emails":["sales@example.com","support@example.com"]}',
    ],
    "ext-09": [
        '{"name": "UltraLight Backpack 35L", "weight_kg": 0.85, "price": 129.99}',
        '```json\n{"price":129.99,"weight_kg":0.85,"name":"UltraLight Backpack 35L"}\n```',
    ],
    "rsn-01": ["E", " E\n"],
    "rsn-02": [
        '["r2", "r4", "r5", "r1", "r7", "r3", "r6"]',
        '```json\n["r2","r4","r5","r1","r7","r3","r6"]\n```',
    ],
    "rsn-03": ["3", " 3\n"],
    "rsn-04": ["69.50", "$69.5"],
    "rsn-05": ["5", "5\n"],
    "rsn-06": [
        '{"Ana": "design", "Ben": "test", "Cy": "code"}',
        '```json\n{"Cy":"code","Ben":"test","Ana":"design"}\n```',
    ],
    "rsn-07": ["9", "9\n"],
    "rsn-08": ["463", "463.49"],
    "rsn-09": [
        '{"widgets": 105, "gadgets": 25, "total_units": 130}',
        '{"total_units":130,"gadgets":25,"widgets":105}',
    ],
}

BAD = {
    "cls-01": ["", "shipping", "The label is billing.", "billing, account"],
    "cls-02": ["", "positive", "Negative sentiment", "neutral"],
    "cls-03": ["", "medium", "high urgency", "low"],
    "cls-04": ["", "warning", "Label: info", "error"],
    "cls-05": ["", "question", "request.", "complaint"],
    "cls-06": ["", "english", "German text", "french"],
    "cls-07": ["", "yes", "no, it does not", "maybe"],
    "cls-08": ["", "spam", "not spam", "Not-Spam!"],
    "cls-09": ["", "sports", "Finance news", "travel"],
    "ext-01": [
        "",
        '{"invoice_number": "INV-2041", "date": "14/03/2026", "total": 1250, "currency": "EUR"}',
        '{"invoice_number": "INV-2041", "date": "2026-03-14", "total": 1250, "currency": "EUR"} done',
        '{"invoice_number": "INV-2041", "date": "2026-03-14", "total": "1250.00", "currency": "EUR"}',
    ],
    "ext-02": [
        "",
        '{"title": "Team sync", "start_date": "2026-05-06", "duration_minutes": 60}',
        'Here you go: {"title": "Team sync", "start_date": "2026-05-06", "duration_minutes": 75}',
        '{"title": "Team sync", "start_date": "2026-05-06"}',
    ],
    "ext-03": [
        "",
        '{"street": "Calle Mayor 42", "city": "Madrid", "postal_code": "28013", "country": "Spain"}',
        '{"street": "42 Calle Mayor", "city": "Madrid", "postal_code": 28013, "country": "Spain"}',
        "street: 42 Calle Mayor, city: Madrid",
    ],
    "ext-04": [
        "",
        '{"title": "Senior Data Engineer", "location": "Berlin", "salary_min": 70000, '
        '"salary_max": 90000}',
        '{"title": "Senior Data Engineer", "location": "Berlin, Germany", '
        '"salary_min": 90000, "salary_max": 70000}',
        '{"title": "Senior Data Engineer", "location": "Berlin, Germany", '
        '"salary_min": "70,000", "salary_max": "90,000"}',
    ],
    "ext-05": [
        "",
        '{"name": "Lemon Pancakes", "servings": 4, "prep_minutes": 25}',
        '{"name": "Lemon Pancakes", "servings": 4, "prep_minutes": 10, "cook_minutes": 15}',
        '{"name": "Lemon Pancakes", "servings": "4", "prep_minutes": 10}',
    ],
    "ext-06": [
        "",
        '{"signed": "2026-03-03", "expires": "2027-09-11"}',
        '{"signed": "March 3, 2026", "expires": "2027-11-09"}',
        '{"signed": "2026-03-03"}',
    ],
    "ext-07": [
        "",
        '{"login_page": "done", "search": "WIP", "export": "blocked"}',
        '{"login_page": "done", "search": "done", "export": "blocked"}',
        '{"login_page": "done", "search": "in_progress"}',
    ],
    "ext-08": [
        "",
        '{"emails": ["support@example.com", "sales@example.com"], "phones": ["+1 555 0100"]}',
        '{"emails": ["sales@example.com"], "phones": ["+1 555 0100"]}',
        '{"emails": ["sales@example.com", "support@example.com"], "phones": "+1 555 0100"}',
    ],
    "ext-09": [
        "",
        '{"name": "UltraLight Backpack 35L", "weight_kg": 850, "price": 129.99}',
        '{"name": "UltraLight Backpack", "weight_kg": 0.85, "price": 129.99}',
        '{"name": "UltraLight Backpack 35L", "weight_kg": 0.85, "price": "$129.99"}',
    ],
    "rsn-01": ["", "C", "The answer is E", "e."],
    "rsn-02": [
        "",
        '["r2", "r4", "r5", "r7", "r1", "r3", "r6"]',
        '["r2", "r5", "r4", "r1", "r7", "r3", "r6"]',
        "r2, r4, r5, r1, r7, r3, r6",
    ],
    "rsn-03": ["", "4", "three", "The count is 3"],
    "rsn-04": ["", "69.60", "63.50", "The total is 69.50"],
    "rsn-05": ["", "3", "Statement 5", "5, 1"],
    "rsn-06": [
        "",
        '{"Ana": "design", "Ben": "code", "Cy": "test"}',
        '{"Ana": "test", "Ben": "design", "Cy": "code"}',
        '{"Ana": "design", "Ben": "test"}',
    ],
    "rsn-07": ["", "10", "11", "9 business days"],
    "rsn-08": ["", "464", "579", "about 463 km"],
    "rsn-09": [
        "",
        '{"widgets": 105, "gadgets": 25, "total_units": 135}',
        '{"widgets": 105, "gadgets": 20, "total_units": 125}',
        '{"widgets": 105, "gadgets": 25}',
    ],
}


def test_every_id_has_hand_written_outputs():
    assert set(GOOD) == set(ROWS) == set(BAD)
    for pid in ROWS:
        assert len(GOOD[pid]) >= 2, pid
        assert len(BAD[pid]) >= 3, pid


@pytest.mark.parametrize("pid", sorted(ROWS))
def test_good_outputs_pass(pid):
    for text in GOOD[pid]:
        assert graders.grade(ROWS[pid], text) is True, (pid, text)


@pytest.mark.parametrize("pid", sorted(ROWS))
def test_bad_outputs_fail(pid):
    for text in BAD[pid]:
        assert graders.grade(ROWS[pid], text) is False, (pid, text)


def test_grade_handles_none():
    assert graders.grade(ROWS["cls-01"], None) is False
    assert graders.grade(ROWS["rsn-03"], None) is False


def test_extraction_schemas_are_valid_and_accept_good_outputs():
    for pid, row in ROWS.items():
        if row["task_type"] != "extraction":
            continue
        jsonschema.Draft202012Validator.check_schema(row["schema"])
        for text in GOOD[pid]:
            jsonschema.validate(graders.json.loads(graders.clean(text)), row["schema"])


def test_structural_validator_uses_only_labels_and_schema():
    cls = graders.structural_validator(ROWS["cls-08"])
    assert cls("spam") and cls(" Not-Spam\n") and not cls("not spam") and not cls("")
    assert cls("```\nnot-spam\n```") and cls("```text\nspam\n```")
    assert not cls("```\nnot-spam\n```\nextra")
    ext = graders.structural_validator(ROWS["ext-05"])
    # Structurally valid but wrong answer: the router must not know it is wrong.
    assert ext('{"name": "x", "servings": 1, "prep_minutes": 1}')
    assert not ext("") and not ext("{}") and not ext("not json")
    assert graders.structural_validator(ROWS["rsn-01"]) is None


def test_fenced_classification_passes_grader():
    assert graders.grade(ROWS["cls-01"], "```\nbilling\n```") is True
    assert graders.grade(ROWS["cls-01"], "```text\nBilling\n```") is True
    assert graders.grade(ROWS["cls-01"], "```\nbilling\n```\nextra") is False


# --- independent cross-checks of the reasoning answers ----------------------------------------


def lines_in_prompt(pid, lines):
    for line in lines:
        assert line in ROWS[pid]["prompt"], (pid, line)


def test_rsn_01_slot_by_filtering():
    slots = {
        "A": ("Monday", 9 * 60),
        "B": ("Monday", 14 * 60),
        "C": ("Tuesday", 10 * 60),
        "D": ("Tuesday", 15 * 60),
        "E": ("Wednesday", 11 * 60),
        "F": ("Thursday", 9 * 60 + 30),
        "G": ("Thursday", 16 * 60),
    }
    lines_in_prompt(
        "rsn-01", [f"{k}: {d} {m // 60:02d}:{m % 60:02d}" for k, (d, m) in slots.items()]
    )
    lines_in_prompt(
        "rsn-01",
        [
            "1. The meeting is not on Monday.",
            "2. The meeting starts before 12:00.",
            "3. The meeting is not on Thursday.",
            "4. The meeting starts after 10:30.",
        ],
    )
    ok = [
        k
        for k, (d, m) in slots.items()
        if d != "Monday" and m < 12 * 60 and d != "Thursday" and m > 10 * 60 + 30
    ]
    assert ok == ["E"] == [graders.RSN_SLOT]


def test_rsn_02_order_by_sorting():
    recs = [("r1", "B", 70), ("r2", "A", 90), ("r3", "C", 70), ("r4", "A", 85)]
    recs += [("r5", "B", 90), ("r6", "C", 60), ("r7", "B", 70)]
    lines_in_prompt("rsn-02", [f"{i}, {t}, {p}" for i, t, p in recs])
    ordered = [i for i, _, _ in sorted(recs, key=lambda r: (r[1], -r[2], r[0]))]
    assert ordered == graders.RSN_ORDER == ["r2", "r4", "r5", "r1", "r7", "r3", "r6"]


def test_rsn_03_count_by_filtering():
    rows = [
        (1, "EU", "shipped", 150),
        (2, "EU", "pending", 200),
        (3, "US", "shipped", 300),
        (4, "EU", "shipped", 100),
        (5, "EU", "shipped", 101),
        (6, "APAC", "shipped", 500),
        (7, "EU", "shipped", 99.5),
        (8, "EU", "cancelled", 400),
        (9, "EU", "shipped", 250),
        (10, "US", "pending", 120),
    ]
    lines_in_prompt("rsn-03", [f"{a}, {b}, {c}, {d}" for a, b, c, d in rows])
    hits = [r[0] for r in rows if r[1] == "EU" and r[2] == "shipped" and r[3] > 100]
    assert hits == [1, 5, 9] and len(hits) == graders.RSN_COUNT == 3


def test_rsn_04_amount_with_decimal():
    from decimal import Decimal

    subtotal = Decimal("24.50") * 3  # 73.50
    discounted = subtotal * Decimal("0.80")  # 58.800
    total = discounted + discounted * Decimal("0.08") + Decimal("6.00")  # 69.50400
    assert total == Decimal("69.50400")
    assert round(total, 2) == Decimal("69.50")
    assert graders.RSN_AMOUNT == 69.5
    lines_in_prompt(
        "rsn-04", ["3 items at $24.50", "20% discount", "8% sales tax", "$6.00 shipping"]
    )


def test_rsn_05_false_statement_by_brute_force():
    tests = [
        lambda n: n % 4 == 0,
        lambda n: 20 <= n <= 30,
        lambda n: n < 25,
        lambda n: n % 6 == 0,
        lambda n: n % 2 == 1,
        lambda n: n % 8 == 0,
    ]
    lines_in_prompt(
        "rsn-05",
        [
            "1. N is a multiple of 4.",
            "2. N is between 20 and 30, inclusive.",
            "3. N is less than 25.",
            "4. N is a multiple of 6.",
            "5. N is odd.",
            "6. N is a multiple of 8.",
        ],
    )
    false_sets = set()
    for n in range(-500, 501):
        false = [i + 1 for i, t in enumerate(tests) if not t(n)]
        if len(false) == 1:
            false_sets.add(false[0])
    assert false_sets == {graders.RSN_FALSE_STATEMENT} == {5}


def test_rsn_06_assignment_by_permutations():
    lines_in_prompt(
        "rsn-06",
        [
            "- Ana does not do code.",
            "- Ana does not do test.",
            "- Ben does not do design.",
            "- Cy does not do test.",
        ],
    )
    sols = []
    for tasks in itertools.permutations(["design", "code", "test"]):
        a, b, c = tasks
        if a != "code" and a != "test" and b != "design" and c != "test":
            sols.append({"Ana": a, "Ben": b, "Cy": c})
    assert sols == [graders.RSN_ASSIGNMENT] == [{"Ana": "design", "Ben": "test", "Cy": "code"}]


def test_rsn_07_business_days_by_enumeration():
    holidays = {date(2026, 12, 25), date(2027, 1, 1)}
    assert date(2026, 12, 25).weekday() == 4 and date(2027, 1, 1).weekday() == 4  # both Fridays
    days = [date(2026, 12, 24) + timedelta(d) for d in range(15)]
    assert days[-1] == date(2027, 1, 7)
    # Hand count: Dec 24 (1), Dec 28-31 (4), Jan 4-7 (4) = 9.
    counted = [d for d in days if d.weekday() < 5 and d not in holidays]
    assert len(counted) == graders.RSN_BUSINESS_DAYS == 9
    lines_in_prompt("rsn-07", ["2026-12-25", "2027-01-01", "2026-12-24", "2027-01-07"])


def test_rsn_08_distance_with_integers():
    usable_tenths_gallons = 12 * 10 * 8 // 10  # 80% of 12 gallons = 9.6 gallons -> 96 tenths
    assert usable_tenths_gallons == 96
    miles = 96 * 30 / 10  # 288 miles
    assert miles == 288
    km = miles * 1.609344
    assert round(km) == 463 and abs(km - 463.491072) < 1e-9
    assert abs(graders.RSN_DISTANCE - 463.491072) < 1e-6
    lines_in_prompt("rsn-08", ["12 US gallons", "30 miles per gallon", "80%", "1.609344"])


def test_rsn_09_inventory_by_simulation():
    stock = {"widgets": 100, "gadgets": 50}
    for item, delta in [("widgets", 40), ("gadgets", -30), ("widgets", -25), ("gadgets", 5)]:
        stock[item] += delta
    stock["widgets"] -= 10
    stock["total_units"] = stock["widgets"] + stock["gadgets"]
    assert stock == graders.RSN_INVENTORY == {"widgets": 105, "gadgets": 25, "total_units": 130}
    lines_in_prompt(
        "rsn-09",
        [
            "Opening stock: widgets 100, gadgets 50.",
            "1. receive 40 widgets",
            "2. ship 30 gadgets",
            "3. ship 25 widgets",
            "4. customer returns 5 gadgets (added to stock)",
            "5. ship 10 widgets",
        ],
    )


def test_expected_label_and_field_tables_cover_all_rows():
    assert set(graders.EXPECTED_LABEL) == {i for i in ROWS if i.startswith("cls-")}
    assert set(graders.EXPECTED_FIELDS) == {i for i in ROWS if i.startswith("ext-")}
    for pid, label in graders.EXPECTED_LABEL.items():
        assert label in ROWS[pid]["labels"]
    for pid, fields in graders.EXPECTED_FIELDS.items():
        assert set(fields) == set(ROWS[pid]["schema"]["required"])
        assert json.dumps(fields)  # plain JSON data
