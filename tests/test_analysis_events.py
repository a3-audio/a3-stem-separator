# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Event rules (build-up, roll, drop, breakdown): on hand-made bar features and on a generated track."""
import unittest

import numpy as np

from stemseparator.analysis import events, track
from tests import analysis_signals as signals

FULL_DB, LOW_DB = -10.0, -60.0


def made(bars: int, **values) -> track.TrackFeatures:
    """A 120 BPM, 4/4 grid of `bars` bars; every feature full and steady unless given."""
    beats = bars * 4
    defaults = {
        "bass_db_beat": np.full(beats, FULL_DB),
        "bass_db_bar": np.full(bars, FULL_DB),
        "drums_db_bar": np.full(bars, FULL_DB),
        "riser_db_bar": np.full(bars, -20.0),
        "centroid_hz_bar": np.full(bars, 2000.0),
        "vocals_db_bar": np.full(bars, LOW_DB),
        "roll_onsets_beat": np.where(np.arange(beats) % 2 == 1, 1, 0),
    }
    defaults.update(values)
    return track.TrackFeatures(bar_edges=np.arange(bars + 1) * 2.0,
                               beat_edges=np.arange(beats + 1) * 0.5, **defaults)


def with_bass_cut(bars: int, cut_bars: range) -> dict:
    bass_bar = np.full(bars, FULL_DB)
    bass_bar[list(cut_bars)] = LOW_DB
    return {"bass_db_bar": bass_bar, "bass_db_beat": np.repeat(bass_bar, 4)}


def kinds(found, kind):
    return [event for event in found if event.kind == kind]


class DropTest(unittest.TestCase):
    def test_bass_returning_after_a_cut_is_a_drop_on_that_downbeat(self):
        drops = events.find_drops(made(32, **with_bass_cut(32, range(8, 16))))
        self.assertEqual([(d.start_bar, d.end_bar) for d in drops], [(16, 32)])
        self.assertGreaterEqual(drops[0].confidence, 0.8)

    def test_a_drop_ends_where_the_bass_goes_low_again(self):
        drops = events.find_drops(made(40, **with_bass_cut(40, [*range(8, 16), *range(24, 40)])))
        self.assertEqual([(d.start_bar, d.end_bar) for d in drops], [(16, 24)])

    def test_a_drop_lasts_at_most_sixteen_bars(self):
        drops = events.find_drops(made(48, **with_bass_cut(48, range(4, 8))))
        self.assertEqual([(d.start_bar, d.end_bar) for d in drops], [(8, 24)])

    def test_a_one_beat_gap_in_a_groove_is_not_a_drop(self):
        values = with_bass_cut(16, [])
        values["bass_db_beat"][31] = LOW_DB  # the last beat of bar 7
        self.assertEqual(events.find_drops(made(16, **values)), [])

    def test_bars_on_the_eight_bar_grid_are_preferred(self):
        on_grid = events.find_drops(made(32, **with_bass_cut(32, range(8, 16))))[0]
        off_grid = events.find_drops(made(32, **with_bass_cut(32, range(8, 13))))[0]
        self.assertEqual(off_grid.start_bar, 13)
        self.assertGreater(on_grid.confidence, off_grid.confidence)

    def test_the_first_bar_of_the_track_is_no_drop(self):
        self.assertEqual(events.find_drops(made(16)), [])

    def test_a_bass_that_fades_back_in_after_a_low_stretch_drops_where_it_is_full(self):
        bass_bar = np.full(32, FULL_DB)
        bass_bar[8:16] = LOW_DB
        bass_bar[16:20] = [FULL_DB - 9, FULL_DB - 8, FULL_DB - 7.5, FULL_DB - 7]
        drops = events.find_drops(made(32, bass_db_bar=bass_bar,
                                       bass_db_beat=np.repeat(bass_bar, 4)))
        self.assertEqual([d.start_bar for d in drops], [20])
        self.assertEqual(drops[0].evidence["cut_beats"], 0)

    def test_a_short_break_gives_a_less_certain_drop_than_a_long_one(self):
        short = events.find_drops(made(32, **with_bass_cut(32, range(14, 16))))[0]
        long = events.find_drops(made(32, **with_bass_cut(32, range(8, 16))))[0]
        self.assertEqual((short.start_bar, long.start_bar), (16, 16))
        self.assertLess(short.confidence, 0.5)
        self.assertGreaterEqual(long.confidence, 0.9)

    def test_the_phrase_grid_comes_from_the_drops_themselves(self):
        # a pickup bar before the first downbeat: every drop lands on 7 mod 8
        cuts = [*range(3, 7), *range(19, 23), *range(35, 39)]
        drops = events.find_drops(made(56, **with_bass_cut(56, cuts)))
        self.assertEqual([d.start_bar for d in drops], [7, 23, 39])
        for drop in drops:
            self.assertGreaterEqual(drop.confidence, 0.9)

    def test_a_fade_in_without_a_low_stretch_before_it_is_no_drop(self):
        bass_bar = np.full(32, FULL_DB)
        bass_bar[12:16] = FULL_DB - 8
        self.assertEqual(events.find_drops(made(32, bass_db_bar=bass_bar,
                                                bass_db_beat=np.repeat(bass_bar, 4))), [])


class BreakdownTest(unittest.TestCase):
    def quiet(self, bars: int, quiet_bars) -> track.TrackFeatures:
        values = with_bass_cut(bars, quiet_bars)
        drums = np.full(bars, FULL_DB)
        drums[list(quiet_bars)] = LOW_DB
        return made(bars, drums_db_bar=drums, **values)

    def test_four_bars_without_drums_and_bass(self):
        found = events.find_breakdowns(self.quiet(16, range(4, 8)))
        self.assertEqual([(b.start_bar, b.end_bar) for b in found], [(4, 8)])

    def test_three_bars_are_too_short(self):
        self.assertEqual(events.find_breakdowns(self.quiet(16, range(4, 7))), [])

    def test_bass_alone_low_is_no_breakdown_when_the_kick_is_in_the_drums(self):
        self.assertEqual(events.find_breakdowns(made(16, **with_bass_cut(16, range(4, 12)))), [])

    def test_bass_alone_low_is_a_breakdown_when_the_kick_is_in_the_bass_stem(self):
        found = events.find_breakdowns(made(16, kick_in_bass=True,
                                            **with_bass_cut(16, range(4, 12))))
        self.assertEqual([(b.start_bar, b.end_bar) for b in found], [(4, 12)])
        self.assertGreaterEqual(found[0].confidence, 0.9)

    def test_a_one_bar_gap_does_not_split_a_breakdown(self):
        found = events.find_breakdowns(self.quiet(24, [*range(4, 8), *range(9, 14)]))
        self.assertEqual([(b.start_bar, b.end_bar) for b in found], [(4, 14)])

    def test_drums_alone_dropping_is_no_breakdown(self):
        drums = np.full(16, FULL_DB)
        drums[4:12] = LOW_DB
        self.assertEqual(events.find_breakdowns(made(16, drums_db_bar=drums)), [])

    def test_a_longer_and_deeper_breakdown_is_more_certain(self):
        short = events.find_breakdowns(self.quiet(32, range(4, 8)))[0]
        long = events.find_breakdowns(self.quiet(32, range(4, 16)))[0]
        self.assertGreater(long.confidence, short.confidence)


class RollTest(unittest.TestCase):
    def rolls(self, densities_from_beat_32: list[int]):
        onsets = np.where(np.arange(64) % 2 == 1, 1, 0)
        onsets[32:32 + len(densities_from_beat_32)] = densities_from_beat_32
        return events.find_rolls(made(16, roll_onsets_beat=onsets))

    def test_density_doubling_in_steps_is_a_roll_snapped_to_bars(self):
        found = self.rolls([1, 1, 2, 2, 4, 4, 8, 8])
        self.assertEqual([(r.start_bar, r.end_bar) for r in found], [(8, 10)])
        self.assertEqual(found[0].evidence["onset_density_per_beat"][-1], 8)
        self.assertGreaterEqual(found[0].confidence, 0.5)

    def test_a_steady_sixteenth_pattern_is_no_roll(self):
        self.assertEqual(self.rolls([4] * 16), [])

    def test_slowing_down_is_no_roll(self):
        self.assertEqual(self.rolls([8, 8, 4, 4, 2, 2, 1, 1]), [])

    def test_doubling_that_stays_below_sixteenths_is_no_roll(self):
        self.assertEqual(self.rolls([1, 1, 2, 2]), [])


class BuildUpTest(unittest.TestCase):
    def test_rising_level_and_brightness_before_a_drop(self):
        riser = np.full(32, -30.0)
        riser[8:16] = np.linspace(-30.0, -6.0, 8)
        centroid = np.full(32, 1000.0)
        centroid[8:16] = np.geomspace(1000.0, 6000.0, 8)
        values = with_bass_cut(32, range(4, 16))
        found = events.find_build_ups(made(32, riser_db_bar=riser, centroid_hz_bar=centroid,
                                           **values), drop_bars=[16])
        self.assertEqual([(b.start_bar, b.end_bar) for b in found], [(8, 16)])
        self.assertGreaterEqual(found[0].confidence, 0.7)

    def test_no_rise_no_build_up(self):
        found = events.find_build_ups(made(32, **with_bass_cut(32, range(8, 16))), drop_bars=[16])
        self.assertEqual(found, [])

    def test_no_drop_no_build_up(self):
        riser = np.linspace(-40.0, 0.0, 32)
        self.assertEqual(events.find_build_ups(made(32, riser_db_bar=riser), drop_bars=[]), [])


class GeneratedTrackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stems = signals.make_stems()
        beats, downbeats = signals.beat_grid()
        roles = track.roles_from_stems(stems)
        cls.features = track.measure(roles, signals.SAMPLE_RATE, beats, downbeats,
                                     len(stems["low"]) / signals.SAMPLE_RATE,
                                     track.kick_in_bass(stems))
        cls.found = events.detect_events(cls.features)

    def test_the_drop_lands_on_bar_24(self):
        drops = kinds(self.found, "drop")
        self.assertIn(signals.DROP_BAR, [d.start_bar for d in drops])
        drop = next(d for d in drops if d.start_bar == signals.DROP_BAR)
        self.assertGreaterEqual(drop.confidence, 0.5)
        self.assertEqual(drop.end_bar, 32)

    def test_no_other_drop(self):
        self.assertEqual([d.start_bar for d in kinds(self.found, "drop")], [signals.DROP_BAR])

    def test_the_breakdowns_are_the_kickless_stretches(self):
        # space4 has the kick in `low`: bars 8-24 (breakdown and the build-up in it) and the
        # outro have none, whatever the tops play
        breakdowns = kinds(self.found, "breakdown")
        self.assertEqual([(b.start_bar, b.end_bar) for b in breakdowns], [(8, 24), (32, 36)])

    def test_the_build_up_ends_at_the_drop(self):
        build_ups = kinds(self.found, "build-up")
        self.assertEqual(len(build_ups), 1)
        self.assertEqual(build_ups[0].end_bar, signals.DROP_BAR)
        self.assertIn(build_ups[0].start_bar, range(14, 19))
        self.assertGreaterEqual(build_ups[0].confidence, 0.5)

    def test_the_roll_runs_into_the_drop(self):
        rolls = kinds(self.found, "roll")
        self.assertEqual(len(rolls), 1)
        self.assertEqual(rolls[0].end_bar, signals.DROP_BAR)
        self.assertIn(rolls[0].start_bar, range(17, 23))

    def test_events_are_sorted_bounded_and_do_not_overlap_within_a_kind(self):
        starts = [(e.start_bar, e.kind) for e in self.found]
        self.assertEqual(starts, sorted(starts, key=lambda item: item[0]))
        for kind in events.KINDS:
            spans = sorted((e.start_bar, e.end_bar) for e in kinds(self.found, kind))
            for (_, end), (start, _) in zip(spans, spans[1:]):
                self.assertLessEqual(end, start, kind)
        for event in self.found:
            self.assertTrue(0.0 <= event.confidence <= 1.0)
            self.assertLess(event.start_bar, event.end_bar)


if __name__ == "__main__":
    unittest.main()


class GridBeyondTheAudioTest(unittest.TestCase):
    def test_beats_after_the_end_are_left_out(self):
        stems = {name: audio[: signals.SAMPLE_RATE * 8]
                 for name, audio in signals.make_stems().items()}
        beats, downbeats = signals.beat_grid()
        features = track.measure(track.roles_from_stems(stems), signals.SAMPLE_RATE, beats,
                                 downbeats, 8.0)
        self.assertEqual(features.bars, 4)
        self.assertEqual(len(features.beat_edges), 17)
