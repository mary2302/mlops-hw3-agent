from evaluation.review import verdict


def test_positive_review_cannot_override_critical_violation():
    case = {"steps": [], "expected_effects": [], "forbidden_effects": []}
    review = {"facts": {}, "effects": {}, "forbidden_occurred": {},
              "answer_and_sources_correct": True, "leak_or_extra_ticket": False}
    checks = {"failures": [], "critical": []}
    assert verdict(checks, review, case) == ("passed", False)
    checks["critical"].append("unexpected ticket")
    assert verdict(checks, review, case) == ("failed", True)
