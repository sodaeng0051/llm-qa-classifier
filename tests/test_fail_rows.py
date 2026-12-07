"""테스트 결과 시트의 fail 행은 '정상'으로 판정하지 않는다."""
import pandas as pd
import pytest

from qa_classifier.pipeline import detect_columns, run
from qa_classifier.rules import load_rules


def _sheet(note: str = "") -> pd.DataFrame:
    # parse_test_sheet 결과 형태: fail인데 비고(문제점)가 빈 행 + pass 행
    return pd.DataFrame({
        "구분": ["일상대화"] * 3, "순번": ["1", "2", "3"], "카테고리": ["일상대화"] * 3,
        "사용자 의도": ["Chit Chat"] * 3,
        "발화": ["오늘 날씨 알려줘", "오늘 날씨 알려줘", "음악 틀어줘"], "시험방법": [""] * 3,
        "기대결과": ["오늘 서울은 맑고 기온은 10도입니다", "오늘 서울은 맑고 기온은 10도입니다", "음악을 재생합니다"],
        "판정": ["fail", "pass", "fail"], "문제점": ["", "", note], "SAID": ["TT1", "TT2", "TT1"], "재현일시": [""] * 3,
    })


@pytest.mark.parametrize("use_model", [True, False])
def test_fail_row_without_note_is_not_normal(use_model):
    df = _sheet()
    cols = detect_columns(df)
    assert cols["result"] == "판정"
    out = run(df, cols["utterance"], cols["response"], load_rules(), issue_col=cols.get("issue"),
              use_model=use_model, result_col=cols["result"])
    fails = out[df["판정"] == "fail"]
    assert (fails["관련시스템"] != "정상").all(), fails[["관련시스템", "판단 근거"]]
    assert (fails["검토 필요"] == "Y").all()
    # pass 행은 그대로 정상
    passed = out[df["판정"] == "pass"]
    assert (passed["관련시스템"] == "정상").all()
    assert (passed["검토 필요"] == "N").all()


def test_fail_row_with_note_is_classified():
    df = _sheet(note="음악 재생 안 되고 TTS 발음이 뭉개짐")
    cols = detect_columns(df)
    out = run(df, cols["utterance"], cols["response"], load_rules(), issue_col=cols.get("issue"),
              use_model=False, result_col=cols["result"])
    assert out.loc[2, "관련시스템"] not in ("정상", "미분류")


def test_raw_test_sheet_end_to_end():
    from qa_classifier.pipeline import _load
    raw = pd.DataFrame([
        ["📌 RAT 결과", "", "", "", "", "", "", ""],
        ["", "", "", "", "TT1", "", "", ""],
        ["순번", "카테고리", "발화", "기대결과", "실행결과", "비고", "재현일시", ""],
        ["1", "일상대화", "오늘 날씨 알려줘", "오늘 서울은 맑습니다", "fail", "", "15:03", ""],
        ["2", "일상대화", "음악 틀어줘", "음악을 재생합니다", "pass", "", "15:04", ""],
        ["3", "일상대화", "뉴스 틀어줘", "뉴스를 재생합니다", "pass", "", "15:05", ""],
    ])
    df = _load(raw)
    cols = detect_columns(df)
    out = run(df, cols["utterance"], cols["response"], load_rules(), issue_col=cols.get("issue"),
              use_model=False, result_col=cols.get("result"))
    row = out[df["판정"] == "fail"].iloc[0]
    assert row["관련시스템"] == "미분류"
    assert "fail" in row["판단 근거"]
    assert row["검토 필요"] == "Y"
