import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cats import DEFAULT_COLOR, PROFILE_GREY, PROFILE_ORANGE, Cat, Cats, load_cats  # noqa: E402


class LoadCatsTest(unittest.TestCase):
    def write(self, folder, payload) -> str:
        path = Path(folder) / "cats.json"
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
        return str(path)

    def test_loads_and_normalizes(self):
        with tempfile.TemporaryDirectory() as folder:
            cats = load_cats(self.write(folder, {"cats": [
                {"id": " Luna ", "name": " Luna ", "profile": "orange", "color": "#f97316", "photo": "/srv/luna.png"},
                {"id": "milo", "name": "Milo", "profile": "grey"},
            ]}))
        self.assertEqual(cats.ids, ("luna", "milo"))
        self.assertEqual(cats.for_profile(PROFILE_ORANGE), Cat("luna", "Luna", "orange", "#f97316", "/srv/luna.png"))
        self.assertEqual(cats.for_profile(PROFILE_GREY).id, "milo")
        self.assertEqual(cats.color("luna"), "#f97316")
        self.assertEqual(cats.color("milo"), DEFAULT_COLOR)
        self.assertEqual(cats.color("gato"), DEFAULT_COLOR)

    def test_missing_file_or_empty_path_means_no_cats(self):
        for path in ("", "/no/existe/cats.json"):
            cats = load_cats(path)
            self.assertEqual(cats.ids, ())
            self.assertIsNone(cats.for_profile(PROFILE_ORANGE))

    def test_rejects_invalid_config(self):
        invalid = [
            [{"id": "gato", "name": "G", "profile": "orange"}],
            [{"id": "a b", "name": "A", "profile": "orange"}],
            [{"id": "a", "name": "", "profile": "orange"}],
            [{"id": "a", "name": "A", "profile": "black"}],
            [{"id": "a", "name": "A", "profile": "orange", "color": "red"}],
            [{"id": "a", "name": "A", "profile": "orange"}, {"id": "a", "name": "B", "profile": "grey"}],
            [{"id": "a", "name": "A", "profile": "grey"}, {"id": "b", "name": "B", "profile": "grey"}],
        ]
        with tempfile.TemporaryDirectory() as folder:
            for cats in invalid:
                with self.subTest(cats=cats), self.assertRaises(ValueError):
                    load_cats(self.write(folder, {"cats": cats}))
            with self.assertRaises(ValueError):
                load_cats(self.write(folder, "{"))

    def test_empty_registry(self):
        self.assertEqual(Cats().ids, ())
        self.assertIsNone(Cats().get("luna"))


if __name__ == "__main__":
    unittest.main()
