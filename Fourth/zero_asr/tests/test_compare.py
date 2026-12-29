import unittest

from zero_asr.compare import REASONS, diagnose


L = dict(ref="我们今天去北京开会。", text="我们今天去北京开会",
         lang="zh", language="Chinese", start_ms=0, end_ms=4000)
R = dict(ref="I think that's right.", text="I think that's right.",
         lang="en", language="English", start_ms=4000, end_ms=8000)


class CompareTest(unittest.TestCase):
    def test_exact_and_normalized(self):
        cases = [
            [L, R],
            [dict(L, ref="共１０２个。", text="共102个！"),
             dict(R, text=" i THINK that’s right")],
            [dict(L, ref="حوالي ١٢،", text="حوالي 12", lang="ar", language="Arabic"),
             dict(R, ref="ขอบคุณค่ะ", text="ขอบคุณค่ะ!", lang="th", language="Thai")],
            [dict(L, ref="내일 출발합니다.", text="내일출발합니다", lang="ko", language="Korean"),
             dict(R, ref="また明日。", text="また明日", lang="ja", language="Japanese")],
        ]
        for a, b in cases:
            with self.subTest(a=a, b=b):
                res = diagnose(a, b)
                self.assertEqual(res["category"], "consistent")
                self.assertFalse(res["probe"])

    def test_direct_transfer_both_directions(self):
        res = diagnose(dict(L, text="我们今天去北京"), dict(R, text="开会 I think that's right"))
        self.assertEqual(res["category"], "suspect_early")
        self.assertTrue(res["probe"])
        self.assertIn("left_to_right", res["reasons"])
        self.assertEqual(res["edges"]["left"]["missing"], ["开", "会"])
        self.assertEqual(res["edges"]["right"]["extra"], ["开", "会"])
        res = diagnose(dict(L, text=L["text"] + " I"), dict(R, text="think that's right"))
        self.assertEqual(res["category"], "suspect_late")
        self.assertIn("right_to_left", res["reasons"])
        self.assertLessEqual(set(res["reasons"]), REASONS.keys())

    def test_require_extra_whole_words_on_the_other_side(self):
        # 'I' is not the start of 'it'. A word already in the reference
        # on the opposite side is not a transferred word either.
        for other in (dict(L, text=L["text"] + " it"), dict(L, text=L["text"] + " I",
                                                           ref=L["text"] + " I")):
            res = diagnose(other, dict(R, text="think that's right"))
            self.assertEqual(res["category"], "review")
            self.assertNotIn("right_to_left", res["reasons"])

    def test_shift_requires_recovery_without_regression(self):
        left = dict(L, text="我们今天去北京")
        self.assertEqual(diagnose(left, R)["category"], "review")
        self.assertEqual(diagnose(left, R, {"-320": [L, R]})["category"], "review")
        removed = dict(R, text="think that's right")
        self.assertEqual(diagnose(left, R, {"320": [L, removed]})["category"], "review")
        res = diagnose(left, R, {"320": [dict(L, end_ms=4320), dict(R, start_ms=4320)]})
        self.assertEqual(res["category"], "suspect_early")
        self.assertEqual(res["supporting_offsets_ms"], [320])
        self.assertFalse(res["probe"])
        right = dict(R, text="that's right")
        res = diagnose(L, right, {"-320": [dict(L, end_ms=3680), dict(R, start_ms=3680)]})
        self.assertEqual(res["category"], "suspect_late")
        self.assertEqual(res["supporting_offsets_ms"], [-320])
        # One weak syllable or article may be a completion.
        self.assertEqual(diagnose(L, removed, {"-320": [L, R]})["category"], "review")

    def test_no_probe_with_weak_or_unrelated_evidence(self):
        for other, reason in [(dict(L, text=""), "empty_asr"), (dict(L, ref="。"), "empty_ref"),
                              (dict(L, text="其实是另一个意思"), "poor_match"),
                              (dict(L, ref="我们今天去北京2", text="我们今天去北京二"), "number"),
                              (dict(L, start_ms=3750), "short"),
                              (dict(L, language="English"), "language")]:
            res = diagnose(other, R)
            self.assertEqual(res["category"], "uncertain")
            self.assertIn(reason, res["reasons"])
            self.assertFalse(res["probe"])
        res = diagnose(dict(L, text="你们今天去北京开会。"), dict(R, text="I think that's wrong"))
        self.assertEqual(res["category"], "consistent")
        self.assertFalse(res["probe"])

    def test_both_shifts_improve_both_sides(self):
        left = dict(L, text="我们今天去北京")
        right = dict(R, text="that's right")
        for before in (right, R):
            res = diagnose(left, before, {"-320": [L, R], "320": [L, R]})
            self.assertEqual(res["category"], "review")
            self.assertIn("conflict", res["reasons"])
