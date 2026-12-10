import logging

from src.utils.logging import logger


def test_logger_has_expected_name():
    assert logger.name == "face_attendance_app"


def test_logger_is_a_standard_library_logger():
    assert isinstance(logger, logging.Logger)


def test_getlogger_with_same_name_returns_same_instance():
    assert logging.getLogger("face_attendance_app") is logger
