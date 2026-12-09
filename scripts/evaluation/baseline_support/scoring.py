"""TEST accounting: no GT text corrections; localization assignment is text blind."""

from collections import Counter

from common import distance
from matching import match

COLORS = ["blue", "green", "yellow", "white", "unknown"]
SOURCES = ["ccpd", "ccpd-green", "crpd"]


def color(value):
    return "yellow" if value == "yellow-single" else value


class Scores:
    def __init__(self, ocr):
        self.ocr = ocr
        self.total = Counter()
        self.colors = {k: Counter() for k in COLORS}
        self.sources = {k: Counter() for k in SOURCES}

    def add(self, row, record):
        truth = row["truth"]
        source = self.sources[row["source"]]
        groups = [self.total, source]
        if self.ocr:
            for t, p in zip(truth, record["crops"], strict=True):
                text = p["text"]
                ok = int(not p.get("error") and bool(text) and text == t["text"])
                for c in groups + [self.colors[color(t["color"])]]:
                    c.update(
                        targets=1,
                        correct=ok,
                        characters=len(t["text"]),
                        edits=distance(t["text"], text),
                        failures=int(bool(p.get("error"))),
                        empty=int(not text),
                    )
            for c in groups:
                c.update(scenes=1)
            return
        predictions = record["predictions"]
        pairs = match(predictions, truth)
        found = {t: p for p, t, _ in pairs}
        owners = {p: t for p, t, _ in pairs}
        correct = set()
        for i, t in enumerate(truth):
            p = predictions[found[i]] if i in found else None
            ok = int(
                not record.get("error")
                and p is not None
                and bool(p["text"])
                and p["text"] == t["text"]
            )
            if ok:
                correct.add(i)
            for c in groups + [self.colors[color(t["color"])]]:
                c.update(
                    targets=1,
                    correct=ok,
                    localized=int(p is not None),
                    empty=int(p is not None and not p["text"]),
                )
        for i, _p in enumerate(predictions):
            label = color(truth[owners[i]]["color"]) if i in owners else "unknown"
            for c in groups + [self.colors[label]]:
                c.update(outputs=1)
        all_correct = int(
            not record.get("error") and len(correct) == len(truth) == len(predictions)
        )
        for c in groups + [self.colors[k] for k in {color(t["color"]) for t in truth}]:
            c.update(scenes=1, scene_correct=all_correct, failures=int(bool(record.get("error"))))

    def result(self):
        def metrics(c):
            def ratio(a, b):
                return c[a] / c[b] if c[b] else None

            value = {k: c[k] for k in ["scenes", "targets", "correct", "failures", "empty"]}
            value["exact_match"] = ratio("correct", "targets")
            if self.ocr:
                value.update(
                    characters=c["characters"], edits=c["edits"], cer=ratio("edits", "characters")
                )
            else:
                value.update(
                    outputs=c["outputs"],
                    localized=c["localized"],
                    recall=ratio("correct", "targets"),
                    precision=ratio("correct", "outputs"),
                    scene_correct=c["scene_correct"],
                    scene_all_correct=ratio("scene_correct", "scenes"),
                )
            return value

        return dict(
            overall=metrics(self.total),
            by_color={k: metrics(v) for k, v in self.colors.items()},
            by_source={k: metrics(v) for k, v in self.sources.items()},
        )
