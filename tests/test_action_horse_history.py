import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

from keiba_llm_agent import main
from keiba_llm_agent.fetchers import netkeiba_horse_fetcher as horses
from keiba_llm_agent.schemas.race_data import HorseEntry, RaceData, RaceInfo
from pipeline import netkeiba_access as access


class ActionHorseHistoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.cache = root / "horses"
        self.marker = root / "shared" / "pause_netkeiba_access.json"
        for mock in (patch.object(horses, "HORSE_HTML_CACHE_DIR", self.cache),
                     patch.object(access, "pause_file", return_value=self.marker)):
            mock.start()
            self.addCleanup(mock.stop)
        self.race = RaceData(race_info=RaceInfo(race_id="sample", race_date="2026-12-09"),
                             horses=[HorseEntry(horse_no=i, horse_id=str(i), horse_name=str(i)) for i in (1, 2)])

    def test_history_denial_stops_before_second_horse_and_before_prediction(self):
        import time
        from email.utils import formatdate

        for code, delay in ((403, None), (429, "120"), (429, formatdate(time.time()+180, usegmt=True))):
            with self.subTest(code=code, delay=delay):
                self.marker.unlink(missing_ok=True)
                self.marker.with_name("netkeiba_retry_after").unlink(missing_ok=True)
                response = requests.Response()
                response.status_code = code
                response._content_consumed = True
                if delay:
                    response.headers["Retry-After"] = delay
                with (patch.object(main, "fetch_and_parse_netkeiba_race", return_value=self.race),
                      patch.object(horses.requests, "get", return_value=response) as network,
                      patch.object(main, "run_analysis") as predict):
                    with self.assertRaisesRegex(access.NetkeibaAccessBlocked, f"HTTP {code} for url: https://db.netkeiba.com/horse/result/1/"):
                        main.run_predict_race("test", refresh_race_card=True)
                    network.assert_called_once()
                    predict.assert_not_called()
                self.assertTrue(access.access_paused())
                self.assertEqual(self.marker.exists(), code == 403)

    def test_cached_history_survives_card_refresh_and_transport_error_is_visible(self):
        self.cache.mkdir()
        fixture = Path(__file__).parent / "fixtures" / "netkeiba_horse_sample.html"
        (self.cache / "1.html").write_bytes(fixture.read_bytes())
        with (patch.object(main, "fetch_and_parse_netkeiba_race", return_value=self.race) as card,
              patch.object(horses.requests, "get", side_effect=requests.ConnectionError("connection reset")) as network,
              patch.object(main, "save_race_data", side_effect=StopIteration) as save,
              self.assertWarnsRegex(UserWarning, "horse_id=2: .*ConnectionError: connection reset")):
            with self.assertRaises(StopIteration):
                main.run_predict_race("test", refresh_race_card=True)
        card.assert_called_once_with("test", force_refresh=True)
        self.assertEqual(network.call_count, 1)
        self.assertTrue(save.call_args.args[0].horses[0].recent_runs)
        self.assertFalse(self.marker.exists())
