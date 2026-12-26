from app.common import to_snake
from app.extractor import normalize_proposal
from app.validation import check_field_definitions, validate_answers

FIELDS = [
    {"name": "full_name", "label": "Full name", "type": "text", "required": True, "options": []},
    {"name": "age", "label": "Age", "type": "integer", "required": False, "options": []},
    {"name": "dob", "label": "DOB", "type": "date", "required": True, "options": []},
    {"name": "gender", "label": "Gender", "type": "choice", "required": False, "options": ["Female", "Male"]},
    {"name": "smoker", "label": "Smoker", "type": "boolean", "required": False, "options": []},
]


def test_valid_entry_is_cleaned():
    clean, errors = validate_answers(
        FIELDS, {"full_name": "  Asha  ", "age": "34", "dob": "1990-05-01", "smoker": "Yes"}
    )
    assert errors == {}
    assert clean == {"full_name": "Asha", "age": 34, "dob": "1990-05-01", "smoker": True}


def test_required_and_type_errors_are_per_field():
    _, errors = validate_answers(FIELDS, {"age": "abc", "dob": "01/05/1990"})
    assert errors["full_name"] == "required"
    assert errors["age"] == "must be a whole number"
    assert "YYYY-MM-DD" in errors["dob"]


def test_unknown_field_and_bad_choice_rejected():
    _, errors = validate_answers(FIELDS, {"full_name": "A", "dob": "2000-01-01", "gender": "X", "hacker": 1})
    assert errors["hacker"] == "unknown field"
    assert "must be one of" in errors["gender"]


def test_bool_is_not_an_integer():
    _, errors = validate_answers(FIELDS, {"full_name": "A", "dob": "2000-01-01", "age": True})
    assert "age" in errors


def test_field_definition_checks():
    bad = [
        {"name": "Bad Name", "type": "text"},
        {"name": "a", "type": "choice"},
        {"name": "a", "type": "nope"},
    ]
    problems = check_field_definitions(bad)
    assert any("snake_case" in p for p in problems)
    assert any("needs options" in p for p in problems)
    assert any("duplicate" in p for p in problems)
    assert any("type must be" in p for p in problems)
    assert check_field_definitions([]) == ["a template needs at least one field"]


def test_to_snake():
    assert to_snake("Date of Birth (DD/MM)") == "date_of_birth_dd_mm"
    assert to_snake("123") == "field_123"


def test_normalize_repairs_model_mistakes():
    out = normalize_proposal(
        {
            "name": "Survey",
            "fields": [
                {"label": "Name", "type": "weird"},
                {"label": "Name", "type": "text"},
                {"label": "Pick", "type": "choice", "options": []},
                {"label": "Score", "type": "integer", "confidence": 9},
                "junk",
                {"label": ""},
            ],
        }
    )
    names = [f["name"] for f in out["fields"]]
    assert names == ["name", "name_2", "pick", "score"]
    assert out["fields"][0]["type"] == "text"   # unknown type falls back
    assert out["fields"][2]["type"] == "text"   # choice without options falls back
    assert out["fields"][3]["confidence"] == 1.0  # clamped
