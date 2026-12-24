"""FUNSD annotation -> gold value pairs. Pure logic: no download, no database."""
from scripts.load_funsd import pairs_from_annotation


def ent(id, label, text, y, x=0, linking=()):
    return {"id": id, "label": label, "text": text, "box": [x, y, x + 10, y + 10], "linking": list(linking)}


def test_linked_pairs_with_duplicates_multi_answers_and_reversed_links():
    doc = {"form": [
        ent(1, "question", "Date:", 10, linking=[[1, 2]]),
        ent(2, "answer", "1/2/99", 10, x=50),
        ent(3, "question", "Date:", 30, linking=[[4, 3]]),          # link written answer-first
        ent(4, "answer", "3/4/99", 30, x=50),
        ent(5, "question", "Address", 50, linking=[[5, 7], [5, 6]]),
        ent(6, "answer", "12 Main St", 50, x=50),                    # read first (higher on page)
        ent(7, "answer", "Springfield", 60, x=50),
        ent(8, "question", "Fax:", 70),                              # no answer -> skipped
        ent(9, "header", "TITLE", 0, linking=[[9, 1]]),              # header link -> ignored
        ent(10, "question", "", 80, linking=[[10, 11]]),             # empty question -> skipped
        ent(11, "answer", "x", 80, x=50),
    ]}
    assert pairs_from_annotation(doc) == [
        ("date", "1/2/99"),
        ("date_2", "3/4/99"),
        ("address", "12 Main St Springfield"),
    ]
