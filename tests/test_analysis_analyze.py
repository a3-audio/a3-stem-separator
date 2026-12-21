# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""analyze(): stems or mix in, the contract JSON (.claude analyze-contract, schema 1) out."""
import copy
import json
import unittest

import numpy as np

from stemseparator.analysis import analyze
from tests import analysis_signals as signals

STEM_NAMES = ("low", "tops", "music", "vocals")


def grid_tracker(calls: list | None = None):
    def track(mono, sample_rate):
        if calls is not None:
            calls.append((mono.shape, sample_rate))
        return signals.beat_grid()
    return track


def stems_as_channels() -> np.ndarray:
    """The four mono stems as eight channels (frames, 8): each stem as a stereo pair."""
    stems = signals.make_stems()
    return np.stack([stems[name] for name in STEM_NAMES for _ in range(2)], axis=1)


class AnalyzeStemsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calls = []
        cls.result = analyze.analyze(stems_as_channels(), signals.SAMPLE_RATE, STEM_NAMES,
                                     grid_tracker(cls.calls))

    def test_the_result_follows_the_contract(self):
        analyze.validate_result(self.result)
        self.assertEqual(self.result["schema"], 1)
        self.assertEqual(self.result["analyzer"], {"name": "a3-analyze", "version": "1",
                                                   "beats": "beat-this",
                                                   "events": "a3-features-1",
                                                   "cues": "cue-detr@caca89a"})
        self.assertEqual(self.result["warnings"], [])

    def test_beats_come_from_the_tracker_on_the_mono_mix(self):
        self.assertEqual(self.calls, [((len(stems_as_channels()),), signals.SAMPLE_RATE)])
        self.assertEqual(len(self.result["beats"]), signals.BARS * 4)
        self.assertEqual(self.result["downbeats"][:2], [0.0, 2.0])

    def test_tempo(self):
        self.assertAlmostEqual(self.result["tempo"]["bpm"], 120.0, places=1)
        self.assertAlmostEqual(self.result["tempo"]["confidence"], 1.0)

    def test_events_carry_times_on_their_downbeats(self):
        drops = [e for e in self.result["events"] if e["kind"] == "drop"]
        self.assertEqual([(d["start_bar"], d["end_bar"]) for d in drops], [(24, 32)])
        self.assertAlmostEqual(drops[0]["start"], 48.0)
        self.assertAlmostEqual(drops[0]["end"], 64.0)
        self.assertGreaterEqual(drops[0]["confidence"], 0.5)
        self.assertEqual({e["kind"] for e in self.result["events"]},
                         {"build-up", "roll", "drop", "breakdown"})

    def test_cues_are_empty_until_a_detector_is_wired(self):
        self.assertEqual(self.result["cues"], [])

    def test_the_result_is_strict_json_and_round_trips(self):
        text = json.dumps(self.result, allow_nan=False)
        self.assertEqual(json.loads(text), self.result)


class AnalyzeMixTest(unittest.TestCase):
    def test_a_mix_alone_gives_beats_and_lower_confidence(self):
        mix = sum(signals.make_stems().values())
        result = analyze.analyze(np.stack([mix, mix], axis=1), signals.SAMPLE_RATE, None,
                                 grid_tracker())
        analyze.validate_result(result)
        drops = [e for e in result["events"] if e["kind"] == "drop"]
        self.assertIn(24, [d["start_bar"] for d in drops])
        for event in result["events"]:
            self.assertLessEqual(event["confidence"], analyze.MIX_CONFIDENCE)

    def test_silence_has_no_beats_and_no_events(self):
        result = analyze.analyze(np.zeros((22050, 2)), 22050, None, lambda m, s: ([], []))
        analyze.validate_result(result)
        self.assertEqual((result["beats"], result["downbeats"], result["events"]), ([], [], []))
        self.assertEqual(result["tempo"], {"bpm": 0.0, "confidence": 0.0})


class InputsTest(unittest.TestCase):
    def test_eight_channels_need_four_stem_names(self):
        with self.assertRaises(ValueError):
            analyze.analyze(np.zeros((100, 8)), 22050, ("low", "tops"), grid_tracker())

    def test_stem_names_need_eight_channels(self):
        with self.assertRaises(ValueError):
            analyze.analyze(np.zeros((100, 2)), 22050, STEM_NAMES, grid_tracker())

    def test_the_cue_detector_is_called_with_the_grid(self):
        seen = []

        def detector(mono, sample_rate, beats, downbeats):
            seen.append((len(beats), len(downbeats)))
            return [{"time": 48.0, "bar": 24, "kind": "cue", "confidence": 0.9}]

        mix = sum(signals.make_stems().values())
        result = analyze.analyze(mix[:, None], signals.SAMPLE_RATE, None, grid_tracker(),
                                 cue_detector=detector)
        self.assertEqual(seen, [(signals.BARS * 4, signals.BARS)])
        self.assertEqual(result["cues"], [{"time": 48.0, "bar": 24, "kind": "cue",
                                           "confidence": 0.9}])

    def analyze_with_cues(self, detector) -> dict:
        mix = sum(signals.make_stems().values())
        return analyze.analyze(mix[:, None], signals.SAMPLE_RATE, None, grid_tracker(),
                               cue_detector=detector)

    def test_a_failing_cue_model_leaves_no_cues_and_a_warning_but_the_rest_stands(self):
        def broken(mono, sample_rate, beats, downbeats):
            raise RuntimeError("CUDA out of memory")

        with self.assertLogs("stemseparator.analysis", "WARNING") as logged:
            result = self.analyze_with_cues(broken)
        analyze.validate_result(result)
        self.assertEqual(result["cues"], [])
        self.assertEqual(result["warnings"], ["cues: the cue model failed (RuntimeError)"])
        self.assertIn("CUDA out of memory", "\n".join(logged.output))
        self.assertTrue(result["events"])
        self.assertEqual(len(result["downbeats"]), signals.BARS)

    def test_cues_that_break_the_contract_are_dropped_with_a_warning(self):
        for cues in ([{"time": 1.0, "bar": 0.5, "kind": "cue", "confidence": 0.5}],
                     [{"time": 4.0, "bar": 2, "kind": "cue", "confidence": 0.5},
                      {"time": 2.0, "bar": 1, "kind": "cue", "confidence": 0.5}]):
            with self.subTest(cues=cues):
                with self.assertLogs("stemseparator.analysis", "WARNING"):
                    result = self.analyze_with_cues(lambda *args, found=cues: found)
                analyze.validate_result(result)
                self.assertEqual(result["cues"], [])
                self.assertEqual(len(result["warnings"]), 1)
                self.assertTrue(result["warnings"][0].startswith("cues: "))

    def test_the_stage_before_the_cues_is_reported(self):
        stages = []
        mix = sum(signals.make_stems().values())
        analyze.analyze(mix[:, None], signals.SAMPLE_RATE, None, grid_tracker(),
                        on_stage=lambda text, progress: stages.append(text))
        self.assertEqual(stages[-1], "cues")


def stems_as_separated() -> np.ndarray:
    """The four stems as the separator returns them: (4, frames, 2)."""
    stems = signals.make_stems()
    return np.stack([np.stack([stems[name]] * 2, axis=1) for name in STEM_NAMES])


class GridThenEventsTest(unittest.TestCase):
    """A prepare job (API 1.2): the grid from the original first, the events from the stems
    later, on that grid."""

    @classmethod
    def setUpClass(cls):
        cls.calls = []
        mix = sum(signals.make_stems().values())
        cls.grid = analyze.analyze_grid(np.stack([mix, mix], axis=1), signals.SAMPLE_RATE,
                                        grid_tracker(cls.calls))
        cls.final = analyze.add_events(cls.grid, stems_as_separated(), STEM_NAMES,
                                       signals.SAMPLE_RATE)

    def test_the_grid_is_a_valid_incomplete_analysis_without_events(self):
        analyze.validate_result(self.grid)
        self.assertEqual((self.grid["complete"], self.grid["events"]), (False, []))
        self.assertEqual(len(self.grid["downbeats"]), signals.BARS)
        self.assertEqual(self.calls, [((len(stems_as_separated()[0]),), signals.SAMPLE_RATE)])

    def test_the_final_document_keeps_the_grid_and_adds_events_from_the_stems(self):
        analyze.validate_result(self.final)
        self.assertTrue(self.final["complete"])
        for name in ("schema", "analyzer", "tempo", "beats", "downbeats", "cues", "warnings"):
            self.assertEqual(self.final[name], self.grid[name], name)
        from_stems = analyze.analyze(stems_as_channels(), signals.SAMPLE_RATE, STEM_NAMES,
                                     grid_tracker())
        self.assertEqual([(e["kind"], e["start_bar"], e["end_bar"], e["confidence"])
                          for e in self.final["events"]],
                         [(e["kind"], e["start_bar"], e["end_bar"], e["confidence"])
                          for e in from_stems["events"]])

    def test_the_grid_has_no_curves_and_the_final_document_one_sample_per_beat(self):
        self.assertIsNone(self.grid["curves"])
        found = self.final["curves"]
        self.assertEqual(found["beat_count"], len(self.final["beats"]))
        self.assertEqual([s["name"] for s in found["stems"]], list(STEM_NAMES))

    def test_the_curves_see_the_sections_of_the_generated_track(self):
        low = self.final["curves"]["stems"][0]["level_db"]
        beat = {bar: 4 * bar for bar in range(signals.BARS)}
        self.assertGreater(low[beat[2]] - low[beat[10]], 20.0)  # full against breakdown

    def test_the_grid_is_not_changed_in_place(self):
        self.assertEqual(self.grid["events"], [])

    def test_stems_must_be_four_stereo_with_four_names(self):
        with self.assertRaises(ValueError):
            analyze.add_events(self.grid, stems_as_separated()[:3], STEM_NAMES[:3],
                               signals.SAMPLE_RATE)

    def test_no_downbeats_no_events(self):
        grid = analyze.analyze_grid(np.zeros((22050, 2)), 22050, lambda m, s: ([], []))
        final = analyze.add_events(grid, np.zeros((4, 22050, 2)), STEM_NAMES, 22050)
        analyze.validate_result(final)
        self.assertEqual((final["events"], final["complete"]), ([], True))


class CurvesFieldTest(unittest.TestCase):
    def test_an_analysis_of_stems_carries_curves_and_one_of_the_mix_none(self):
        from_stems = analyze.analyze(stems_as_channels(), signals.SAMPLE_RATE, STEM_NAMES,
                                     grid_tracker())
        analyze.validate_result(from_stems)
        self.assertEqual(from_stems["curves"]["beat_count"], len(from_stems["beats"]))
        mix = sum(signals.make_stems().values())[: signals.SAMPLE_RATE * 8]
        from_mix = analyze.analyze(mix[:, None], signals.SAMPLE_RATE, None, grid_tracker())
        self.assertIsNone(from_mix["curves"])

    def test_the_document_survives_json(self):
        result = analyze.analyze(stems_as_channels()[: signals.SAMPLE_RATE * 8],
                                 signals.SAMPLE_RATE, STEM_NAMES, grid_tracker())
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)


class CompleteFieldTest(unittest.TestCase):
    def test_analyze_marks_its_result_complete(self):
        result = analyze.analyze(np.zeros((22050, 2)), 22050, None, lambda m, s: ([], []))
        self.assertIs(result["complete"], True)

    def test_complete_must_be_a_boolean_when_present(self):
        result = analyze.analyze(np.zeros((22050, 2)), 22050, None, lambda m, s: ([], []))
        result["complete"] = "yes"
        with self.assertRaises(ValueError):
            analyze.validate_result(result)


class ValidateTest(unittest.TestCase):
    def valid(self) -> dict:
        return {"schema": 1, "analyzer": dict(analyze.ANALYZER),
                "tempo": {"bpm": 128.0, "confidence": 0.9},
                "beats": [0.5, 0.97, 1.44, 1.91, 2.38], "downbeats": [0.5, 2.38],
                "events": [{"kind": "drop", "start": 0.5, "end": 2.38, "start_bar": 0,
                            "end_bar": 1, "confidence": 0.8, "evidence": {"x": 1.0}}],
                "cues": [], "curves": self.curves()}

    @staticmethod
    def curves() -> dict:
        def stem(name, role, pitch):
            return {"name": name, "role": role, "level_db": [-12.5] * 5, "onsets": [1] * 5,
                    "centroid_hz": [800.0] * 5, "flatness": [0.2] * 5,
                    "pitch_hz": [220.0] * 5 if pitch else None}
        return {"beat_count": 5,
                "stems": [stem("low", "bass", False), stem("tops", "drums", False),
                          stem("music", "music", True), stem("vocals", "vocals", True)]}

    def test_curves_may_be_null_or_absent(self):
        for curves in ("absent", None):
            result = self.valid()
            if curves == "absent":
                del result["curves"]
            else:
                result["curves"] = None
            analyze.validate_result(result)

    def test_absent_and_empty_cues_are_both_valid_and_round_trip(self):
        for cues in ("absent", []):
            result = self.valid()
            if cues == "absent":
                del result["cues"]
            analyze.validate_result(result)
            self.assertEqual(json.loads(json.dumps(result)), result)

    def test_refusals(self):
        cases = {
            "confidence above 1": lambda r: r["events"][0].update(confidence=1.5),
            "unknown kind": lambda r: r["events"][0].update(kind="chorus"),
            "start off its downbeat": lambda r: r["events"][0].update(start=0.7),
            "bar not an integer": lambda r: r["events"][0].update(start_bar=0.0),
            "empty span": lambda r: r["events"][0].update(end_bar=0),
            "evidence not numbers": lambda r: r["events"][0].update(evidence={"x": "y"}),
            "tempo confidence": lambda r: r["tempo"].update(confidence=-0.1),
            "schema": lambda r: r.update(schema=2),
            "cue kind": lambda r: r.update(cues=[{"time": 1.0, "bar": 0, "kind": "x",
                                                  "confidence": 0.5}]),
            "unsorted cues": lambda r: r.update(cues=[
                {"time": 2.0, "bar": 1, "kind": "cue", "confidence": 0.5},
                {"time": 1.0, "bar": 0, "kind": "cue", "confidence": 0.5}]),
            "warnings not text": lambda r: r.update(warnings=[1]),
            "unsorted events": lambda r: r["events"].insert(0, {**r["events"][0], "start_bar": 1,
                                                                 "end_bar": 2, "start": 2.38,
                                                                 "end": 4.0, "kind": "roll"}),
            "overlap in a kind": lambda r: r["events"].append({**r["events"][0]}),
            "curves not an object": lambda r: r.update(curves=[]),
            "beat_count off the beats": lambda r: r["curves"].update(beat_count=4),
            "a curve too short": lambda r: r["curves"]["stems"][0].update(level_db=[0.0]),
            "pitch on the bass": lambda r: r["curves"]["stems"][0].update(
                pitch_hz=[0.0] * 5),
            "unknown role": lambda r: r["curves"]["stems"][0].update(role="keys"),
            "three stems": lambda r: r["curves"]["stems"].pop(),
            "flatness above 1": lambda r: r["curves"]["stems"][1].update(flatness=[1.5] * 5),
            "onsets not integers": lambda r: r["curves"]["stems"][1].update(onsets=[0.5] * 5),
            "negative pitch": lambda r: r["curves"]["stems"][2].update(pitch_hz=[-1.0] * 5),
        }
        for name, spoil in cases.items():
            with self.subTest(name):
                result = copy.deepcopy(self.valid())
                spoil(result)
                with self.assertRaises(ValueError):
                    analyze.validate_result(result)


if __name__ == "__main__":
    unittest.main()


class LocalAnalyzerTest(unittest.TestCase):
    def probe(self, cuda: bool):
        from stemseparator.local_separator import Probe
        return lambda: Probe(True, True, cuda, "NVIDIA L4" if cuda else "", 24 if cuda else None)

    def run_with(self, requested: str, cuda: bool):
        from stemseparator.analysis.local import LocalAnalyzer
        made, self.cue_devices = [], []

        def make_tracker(device):
            made.append(device)
            return grid_tracker()

        def make_cue_detector(device):
            self.cue_devices.append(device)
            return lambda mono, rate, beats, downbeats: [
                {"time": float(downbeats[2]), "bar": 2, "kind": "cue", "confidence": 0.7}]

        analyzer = LocalAnalyzer(requested, probe=self.probe(cuda), make_tracker=make_tracker,
                                 make_cue_detector=make_cue_detector)
        mix = sum(signals.make_stems().values())[: signals.SAMPLE_RATE * 8]
        done = analyzer.analyze(mix[:, None], signals.SAMPLE_RATE, None)
        analyzer.analyze(mix[:, None], signals.SAMPLE_RATE, None)
        return made, done

    def test_auto_takes_the_gpu_and_loads_the_tracker_once(self):
        made, done = self.run_with("auto", cuda=True)
        self.assertEqual(made, ["cuda"])
        self.assertEqual(self.cue_devices, ["cuda"])
        self.assertEqual([cue["bar"] for cue in done.result["cues"]], [2])
        self.assertEqual(done.device, "NVIDIA L4")
        self.assertGreaterEqual(done.seconds, 0.0)
        analyze.validate_result(done.result)

    def test_cpu_when_asked_or_without_a_gpu(self):
        self.assertEqual(self.run_with("cpu", cuda=True)[0], ["cpu"])
        made, done = self.run_with("auto", cuda=False)
        self.assertEqual((made, done.device), (["cpu"], "cpu"))

    def test_grid_then_events_load_the_models_once(self):
        from stemseparator.analysis.local import LocalAnalyzer
        made = []
        analyzer = LocalAnalyzer("auto", probe=self.probe(True),
                                 make_tracker=lambda device: made.append(device) or grid_tracker(),
                                 make_cue_detector=lambda device: analyze.no_cues)
        mix = sum(signals.make_stems().values())
        grid = analyzer.analyze_grid(mix[:, None], signals.SAMPLE_RATE)
        final = analyzer.add_events(grid.result, stems_as_separated(), STEM_NAMES,
                                    signals.SAMPLE_RATE)
        self.assertEqual(made, ["cuda"])
        self.assertEqual((grid.result["complete"], final.result["complete"]), (False, True))
        self.assertTrue(final.result["events"])
        self.assertEqual((grid.device, final.device), ("NVIDIA L4", "NVIDIA L4"))

    def test_info_entry_names_the_model_and_its_licence(self):
        from stemseparator.analysis.local import describe
        entry = describe()
        self.assertEqual((entry["name"], entry["inputs"]), ("a3-analyze", ["mix", "stems"]))
        self.assertEqual(entry["models"][0]["name"], "beat-this-final0")
        self.assertEqual(entry["models"][1]["name"], "cue-detr")
        self.assertIn("MIT", entry["models"][1]["licence"])
        self.assertEqual(entry["cues"], "cue-detr@caca89a")

    def test_weights_are_ready_when_both_models_have_theirs(self):
        from unittest import mock
        from stemseparator.analysis import beats, cues, local
        for beat_ready, cue_ready in ((True, True), (True, False), (False, True)):
            with self.subTest(beats=beat_ready, cues=cue_ready), \
                    mock.patch.object(beats, "weights_ready", return_value=beat_ready), \
                    mock.patch.object(cues, "weights_ready", return_value=cue_ready):
                self.assertEqual(local.describe()["weights_ready"], beat_ready and cue_ready)
