import datetime

import pytest
from pydantic import ValidationError

from src.schemas.attendance import AttendanceCreate, AttendanceRead
from src.schemas.person import PersonCreate, PersonRead


def _embedding(value=1.0):
    vec = [0.0] * 512
    vec[0] = value
    return vec


def test_person_create_defaults_role_and_active():
    person = PersonCreate.model_validate({"name": "Alice", "embedding": _embedding()})
    assert person.role == "employee"
    assert person.is_active is True
    assert person.employee_id is None


def test_person_create_normalizes_embedding_to_unit_length():
    person = PersonCreate.model_validate(
        {"name": "Alice", "embedding": _embedding(4.0)}
    )
    assert person.embedding[0] == pytest.approx(1.0)


def test_person_create_rejects_all_zero_embedding():
    with pytest.raises(ValidationError):
        PersonCreate.model_validate({"name": "Alice", "embedding": [0.0] * 512})


def test_person_create_rejects_name_too_short():
    with pytest.raises(ValidationError):
        PersonCreate.model_validate({"name": "A", "embedding": [0.0] * 512})


def test_person_create_rejects_embedding_wrong_length():
    with pytest.raises(ValidationError):
        PersonCreate.model_validate({"name": "Alice", "embedding": [0.0] * 10})


def test_person_create_accepts_exact_embedding_length():
    person = PersonCreate.model_validate({"name": "Alice", "embedding": [0.1] * 512})
    assert len(person.embedding) == 512


def test_person_read_from_attributes():
    class FakeOrmPerson:
        id = 1
        name = "Alice"
        employee_id = "EMP-001"
        role = "employee"
        is_active = True
        created_at = datetime.datetime(2024, 1, 1)
        updated_at = datetime.datetime(2024, 1, 1)

    read = PersonRead.model_validate(FakeOrmPerson())
    assert read.id == 1
    assert read.name == "Alice"


def test_attendance_create_defaults_date_to_today():
    attendance = AttendanceCreate.model_validate({"person_id": 1})
    assert attendance.date == datetime.date.today()  # noqa: DTZ011
    assert attendance.method == "face_bio"


def test_attendance_create_rejects_confidence_score_out_of_range():
    with pytest.raises(ValidationError):
        AttendanceCreate.model_validate({"person_id": 1, "confidence_score": 1.5})


def test_attendance_create_accepts_boundary_confidence_scores():
    low = AttendanceCreate.model_validate({"person_id": 1, "confidence_score": 0.0})
    high = AttendanceCreate.model_validate({"person_id": 1, "confidence_score": 1.0})
    assert low.confidence_score == 0.0
    assert high.confidence_score == 1.0


def test_attendance_read_aliases_created_at_to_timestamp():
    class FakePerson:
        id = 1
        name = "Alice"
        employee_id = "EMP-001"
        role = "employee"
        is_active = True
        created_at = datetime.datetime(2024, 1, 1)
        updated_at = datetime.datetime(2024, 1, 1)

    class FakeAttendance:
        id = 1
        person_id = 1
        date = datetime.date(2024, 1, 1)
        method = "face_bio"
        confidence_score = 0.9
        created_at = datetime.datetime(2024, 1, 1, 9, 0, 0)
        person = FakePerson()

    read = AttendanceRead.model_validate(FakeAttendance())
    assert read.timestamp == datetime.datetime(2024, 1, 1, 9, 0, 0)
    assert read.person is not None
    assert read.person.name == "Alice"
