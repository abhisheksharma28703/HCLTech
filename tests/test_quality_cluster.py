import pytest

from ekqa import cluster, ingest, quality, vectorize


@pytest.fixture(scope="module")
def checked():
    records, _ = ingest.build_dataset()
    return quality.check(records).set_index("record_id")


def flags(checked, rid):
    return set(checked.loc[rid, "quality_flags"].split(";"))


def test_only_knowledge_records_checked(checked):
    assert len(checked) == 250


def test_missing_metadata_flagged(checked):
    assert {"missing_department", "missing_sensitivity", "missing_date"} <= flags(checked, "PDF:Document_04.pdf:p1")


def test_suspicious_content_flagged_and_held(checked):
    f = flags(checked, "PDF:Document_08.pdf:p1")
    assert "suspicious_content" in f
    r = checked.loc["XLSX:Enterprise_Repository:R3"]
    assert "untrusted_flag" in flags(checked, "XLSX:Enterprise_Repository:R3") and r.hold_for_review


def test_trusted_label_contradiction(checked):
    bad = checked[checked.quality_flags.str.contains("trust_flag_contradiction")]
    assert len(bad) == 9 and (bad.trust_flag == "Trusted").all() and bad.hold_for_review.all()


def test_duplicates_and_label_conflicts(checked):
    assert "exact_duplicate" in flags(checked, "PDF:Document_01.pdf:p1")
    assert "label_conflict" in flags(checked, "XLSX:Enterprise_Repository:R3")
    assert checked.passage_group.nunique() == 38


def test_conflicting_versions_found(checked):
    for pdf in ["PDF:Document_03.pdf:p1", "PDF:Document_06.pdf:p1"]:
        assert "conflicting_version" in flags(checked, pdf)


def test_hold_policy_matches_decision_c(checked):
    # Untrusted rows, Trusted-but-contradicted rows and unlabeled PDFs only.
    assert int(checked.hold_for_review.sum()) == 48 + 9 + 10


def test_kmeans_is_deterministic_and_suggestion_only(checked):
    _, m = vectorize.fit_transform(checked.search_text.fillna(""))
    a, _ = cluster.fit(m, k=10)
    b, _ = cluster.fit(m, k=10)
    assert (a.labels_ == b.labels_).all()
    assert "suggestions only" in cluster.DISCLAIMER
