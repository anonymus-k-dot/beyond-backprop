import unittest

from ncn_chat import Interface, ModelSpec
from demos import weather_ncn as w


class WeatherTests(unittest.TestCase):
    def test_linear_rule_and_unit_conversion(self):
        model = w.build()
        for prev, now in ((-10, -8), (20, 22), (30, 25), (-2, -2), (-2, 2)):
            expected = now + .5*(now-prev)
            self.assertAlmostEqual(w.forecast(model, prev, now), expected)
            self.assertAlmostEqual(w.forecast(model, prev*1.8+32, now*1.8+32, "F"), expected*1.8+32)
        for prev in (float("nan"), float("inf"), -290):
            with self.assertRaises(ValueError):
                w.forecast(model, prev, 0)

    def test_export_and_interactive_session_isolation(self):
        ui = Interface()
        self.addCleanup(ui.close)
        self.assertIn("23.0", ui.handle("forecast 20 22 C"))
        ui.handle("forecast")
        ui.handle("68 F")
        ui.handle("/use conversation")
        ui.handle("My name is Mira")
        ui.handle("/use weather")
        self.assertIn("current reading in F", ui.handle("22 C"))
        self.assertIn("73.4", ui.handle("71.6"))
        ui.handle("/reset")
        ui.handle("/use conversation")
        self.assertIn("Mira", ui.handle("What is my name?"))
        self.assertIn("Unknown model", ui.handle("/use missing"))
        self.assertEqual(ui.active, "conversation")

    def test_future_model_contract(self):
        class Echo:
            def reply(self, text):
                return text
        ui = Interface("echo", {"echo": ModelSpec("echo input", Echo)})
        self.addCleanup(ui.close)
        self.assertEqual(ui.handle("new model"), "new model")
        self.assertIsNone(ui.handle("/quit"))
