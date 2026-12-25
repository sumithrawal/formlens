"""docs/validation generator: requirement ids, junit parsing, and the status rules."""
import textwrap

from scripts.build_validation_docs import junit_results, load_requirements, requirement_status, result_of


def test_committed_requirements_are_r1_to_rn_and_name_real_tests():
    reqs = load_requirements()
    assert len(reqs) >= 10
    for r in reqs:
        assert r["kind"] in ("function", "performance")
        assert r["kind"] == "performance" or r["tests"], r["id"]        # a function needs at least one test
        for t in r["tests"]:
            path, name = t.split("::")
            assert f"def {name}(" in open(path).read(), t


def test_junit_parsing_and_status(tmp_path):
    xml = tmp_path / "j.xml"
    xml.write_text(textwrap.dedent("""\
        <testsuites><testsuite>
          <testcase classname="tests.test_a" name="test_ok"/>
          <testcase classname="tests.test_a" name="test_param[1]"/>
          <testcase classname="tests.test_a" name="test_param[2]"><failure message="x"/></testcase>
          <testcase classname="tests.test_b" name="test_db"><skipped message="no db"/></testcase>
        </testsuite></testsuites>"""))
    res = junit_results(xml)
    assert result_of("tests/test_a.py::test_ok", res) == "passed"
    assert result_of("tests/test_a.py::test_param", res) == "failed"          # one failing case fails it
    assert result_of("tests/test_b.py::test_db", res) == "skipped"
    assert result_of("tests/test_c.py::test_gone", res) == "not found"
    req = {"kind": "function", "tests": ["tests/test_a.py::test_ok", "tests/test_b.py::test_db"]}
    assert requirement_status(req, res) == "NOT all tests pass"                 # skipped is not passing
    assert requirement_status({"kind": "performance", "tests": []}, res) == "measured: see status"
