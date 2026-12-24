"""Tests for the faithfulness audit (no API call, no repo needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.faithfulness import audit_record, claim_identifiers, split_claims


def test_split_claims_keeps_citations_attached():
    answer = ("The solver is chosen in LogisticRegression.fit "
              "[sklearn/linear_model/_logistic.py:10-20]. "
              "It defaults to lbfgs for dense data.")
    claims = split_claims(answer)
    assert len(claims) == 2
    assert "[sklearn/linear_model/_logistic.py:10-20]" in claims[0]


def test_claim_identifiers_finds_code_names_only():
    claim = ("The `max_features` handling lives in BaseForest.fit "
             "[sklearn/ensemble/_forest.py:289-478].")
    assert claim_identifiers(claim) == ["max_features", "BaseForest.fit"]


def test_audit_flags_uncited_claim(tmp_path):
    record = {"id": "q999", "question": "Where?", "refused": False,
              "answer": "The logic lives in SomeClass.method somewhere."}
    audit = audit_record(record, tmp_path)
    assert audit["claims"][0]["flag"] == "uncited"


def test_audit_identifier_support(tmp_path):
    source = tmp_path / "sklearn" / "ensemble"
    source.mkdir(parents=True)
    (source / "_forest.py").write_text(
        "def fit(self):\n    self.max_features_ = 3\n", encoding="utf-8")
    record = {"id": "q999", "question": "Where?", "refused": False,
              "answer": ("`max_features` is resolved inside fit "
                         "[sklearn/ensemble/_forest.py:1-2]. "
                         "`n_estimators` is validated elsewhere "
                         "[sklearn/ensemble/_forest.py:1-2].")}
    audit = audit_record(record, tmp_path)
    assert audit["claims"][0]["flag"] == ""
    assert audit["claims"][1]["flag"] == "no-identifier-in-cited-lines"
