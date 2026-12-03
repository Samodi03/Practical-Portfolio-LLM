import os
import tempfile
import unittest
from unittest.mock import patch

import main


class FakeRequest:
    def __init__(self, response):
        self.response = response

    def execute(self):
        return self.response


class FakeEvents:
    def __init__(self):
        self.list_arguments = None
        self.insert_arguments = None

    def list(self, **kwargs):
        self.list_arguments = kwargs
        return FakeRequest(
            {
                "items": [
                    {
                        "summary": "Project meeting",
                        "start": {"dateTime": "2026-12-03T09:00:00+05:30"},
                        "end": {"dateTime": "2026-12-03T10:00:00+05:30"},
                    }
                ]
            }
        )

    def insert(self, **kwargs):
        self.insert_arguments = kwargs
        return FakeRequest(
            {
                "summary": kwargs["body"]["summary"],
                "htmlLink": "https://calendar.google.com/event",
            }
        )


class FakeCalendarService:
    def __init__(self):
        self.event_resource = FakeEvents()

    def events(self):
        return self.event_resource


class CalendarToolTests(unittest.TestCase):
    def test_schedule_reports_missing_oauth_client(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            credentials_path = f"{temp_dir}\\missing-client.json"
            token_path = f"{temp_dir}\\token.json"
            with patch.dict(
                os.environ,
                {
                    "GOOGLE_CALENDAR_CREDENTIALS": credentials_path,
                    "GOOGLE_CALENDAR_TOKEN": token_path,
                },
            ):
                result = main.calendar_today_schedule.invoke({})

        self.assertIn("Google Calendar setup required", result)
        self.assertIn("missing-client.json", result)

    def test_today_schedule_lists_expanded_events(self):
        service = FakeCalendarService()
        with patch.object(main, "get_google_calendar_service", return_value=service):
            result = main.calendar_today_schedule.invoke({})

        self.assertIn("Project meeting", result)
        self.assertTrue(service.event_resource.list_arguments["singleEvents"])
        self.assertEqual(service.event_resource.list_arguments["calendarId"], "primary")

    def test_create_event_sends_localized_event_and_returns_link(self):
        service = FakeCalendarService()
        with patch.object(main, "get_google_calendar_service", return_value=service):
            result = main.calendar_create_event.invoke(
                {
                    "summary": "Project meeting",
                    "start_time": "2026-12-04T14:00",
                    "end_time": "2026-12-04T15:00",
                    "time_zone": "Asia/Colombo",
                    "description": "Discuss milestones",
                }
            )

        event = service.event_resource.insert_arguments["body"]
        self.assertEqual(event["start"]["dateTime"], "2026-12-04T14:00:00+05:30")
        self.assertEqual(event["start"]["timeZone"], "Asia/Colombo")
        self.assertEqual(event["description"], "Discuss milestones")
        self.assertIn("https://calendar.google.com/event", result)

    def test_create_event_rejects_end_before_start_without_api_call(self):
        with patch.object(main, "get_google_calendar_service") as get_service:
            result = main.calendar_create_event.invoke(
                {
                    "summary": "Project meeting",
                    "start_time": "2026-12-04T15:00",
                    "end_time": "2026-12-04T14:00",
                    "time_zone": "Asia/Colombo",
                }
            )

        self.assertIn("end time must be after", result)
        get_service.assert_not_called()


if __name__ == "__main__":
    unittest.main()
