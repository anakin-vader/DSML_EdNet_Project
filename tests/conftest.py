"""Synthetic EdNet-KT4-shaped zip. Entirely fake data: used only for tests."""
import zipfile

import pytest

HEADER = "timestamp,action_type,item_id,cursor_time,source,user_answer,platform\n"
DAY = 86_400_000
T0 = 1_540_000_000_000  # arbitrary; synthetic

USERS = {
    # normal user, sorted, 3 distinct days
    1: HEADER + f"{T0},enter,b1,,diagnosis,,mobile\n{T0 + 1000},respond,q1,,diagnosis,a,mobile\n"
                f"{T0 + 2000},submit,b1,,diagnosis,,mobile\n{T0 + DAY},enter,b2,,sprint,,web\n"
                f"{T0 + 3 * DAY},respond,q2,,sprint,b,web\n",
    # unsorted + duplicate row + respond without answer + unseen action/source
    2: HEADER + f"{T0 + 500},respond,q9,,sprint,,web\n{T0},enter,b9,,sprint,,web\n{T0},enter,b9,,sprint,,web\n"
                f"{T0 + 900},weird_action,x7,,newsource,,tablet\n",
    # empty file
    3: "",
    # wrong header
    4: "a,b,c\n1,2,3\n",
    # bad timestamp row
    5: HEADER + f"notatime,enter,b1,,sprint,,web\n{T0 + DAY},enter,b1,,sprint,,web\n",
    # single event
    6: HEADER + f"{T0 + 10 * DAY},pay,p141,,,,\n",
}


@pytest.fixture(scope="session")
def synthetic_zip(tmp_path_factory):
    path = tmp_path_factory.mktemp("zip") / "fake-KT4.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("KT4/", "")
        for uid, text in USERS.items():
            zf.writestr(f"KT4/u{uid}.csv", text)
        zf.writestr("KT4/readme.txt", "ignored")
    return path
