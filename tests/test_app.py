"""Fast checks of everything that needs neither the scan nor KataGo.

    python -m unittest discover tests
"""
import json
import os
import sys
import tempfile
import unittest

os.environ["KIFU_DATA"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import fitz

import engine
import library
import pdf_to_sgf as reader


def stone(color, num=None, labelled=False, marked=False):
    return {"color": color, "num": num, "labelled": labelled or num is not None, "marked": marked}


def diagram(caption, stones, page=0, y=0, **more):
    return dict({"page": page, "pos": (y, 0), "box": (0, y, 100, y + 100), "caption": caption, "description": "Text.",
                 "notes": "", "stones": stones, "letters": {}, "region": (0, 0, 19, 19)}, **more)


START = {(3, 3): stone("B"), (15, 15): stone("W")}


def answer(stones, **more):
    problems, _ = reader.assemble([diagram("Problem 1. Black to play", START),
                                   diagram("Problem 1: Correct Answer", {**START, **stones}, y=200, **more)])
    return problems[0]["answers"][0]


class Sequences(unittest.TestCase):
    def test_numbered_stones_become_moves(self):
        a = answer({(4, 4): stone("B", 1), (5, 5): stone("W", 2), (6, 6): stone("B", 3)})
        self.assertEqual(a["moves"], [[1, "B", "ee"], [2, "W", "ff"], [3, "B", "gg"]])
        self.assertEqual(a["issues"], [])

    def test_unnumbered_stones_become_setup(self):
        a = answer({(4, 4): stone("B", 1), (9, 9): stone("W")})
        self.assertEqual((a["white"], len(a["moves"])), (["jj"], 1))

    def test_unread_number_fills_the_hole(self):
        a = answer({(4, 4): stone("B", 1), (5, 5): stone("W", None, labelled=True), (6, 6): stone("B", 3)})
        self.assertEqual([m[2] for m in a["moves"]], ["ee", "ff", "gg"])
        self.assertTrue(a["issues"])

    def test_misread_last_number(self):
        stones = {(4, 4): stone("B", 1), (5, 5): stone("W", 2), (6, 6): stone("B", 3), (7, 7): stone("W", 8)}
        self.assertEqual(answer(stones)["moves"][-1], [4, "W", "hh"])
        self.assertEqual(answer(stones, edited=True)["moves"][-1], [8, "W", "hh"])  # the user's word counts

    def test_note_places_a_move(self):
        a = answer({(4, 4): stone("B", 1), (5, 5): stone("W", 2), (7, 7): stone("W", 4)}, notes="3: connects below 1")
        self.assertEqual(a["moves"][2], [3, "B", "ef"])

    def test_answer_decides_whose_move_it_is(self):
        problems, _ = reader.assemble([diagram("Problem 1. Black to play", START),
                                       diagram("Problem 1: Correct Answer", {**START, **{(4, 4): stone("W", 1)}}, y=200)])
        self.assertEqual(problems[0]["turn"], "W")
        self.assertTrue(problems[0]["issues"])

    def test_missing_move_is_a_pass(self):
        a = answer({(4, 4): stone("B", 1), (6, 6): stone("B", 3)})
        self.assertEqual(a["moves"][1], [2, "W", ""])

    def test_mislabelled_answer_moves_to_its_neighbour(self):
        second = {(9, 3): stone("B"), (9, 15): stone("W")}
        problems, messages = reader.assemble([
            diagram("Problem 1. Black to play", START), diagram("Problem 2. Black to play", second, y=200),
            diagram("Problem 2: Failure", {**START, **{(4, 4): stone("B", 1)}}, page=1)])
        self.assertEqual([len(p["answers"]) for p in problems], [1, 0])
        self.assertTrue(messages)

    def test_sgf_escapes_and_labels(self):
        problems, _ = reader.assemble([diagram("Problem 1. Black to play", {**START, **{(4, 4): stone("W", 1)}},
                                               description="Odd ] text", letters={(9, 9): "A"})])
        sgf = reader.create_sgf(problems[0])
        self.assertIn("LB[ee:1][jj:A]", sgf)
        self.assertIn("Odd \\] text", sgf)


class Books(unittest.TestCase):
    def setUp(self):
        doc = fitz.open()
        doc.new_page().insert_text((72, 72), self.id())
        self.data = doc.tobytes()
        self.book = library.add_book(self.data, "My_Book.pdf")
        found = [diagram("Problem 1. Black to play", START),
                 diagram("Problem 1: Correct Answer", {**START, **{(4, 4): stone("B", 1)}}, y=200)]
        library.write_json(self.book.path("pages", "0.json"), [library.pack(d) for d in found])

    def test_same_file_is_the_same_book(self):
        self.assertEqual(library.add_book(self.data, "other/My_Book.pdf").id, self.book.id)
        with self.assertRaises(library.UserError):
            library.add_book(b"not a pdf", "x.pdf")

    def test_book_ids_cannot_leave_the_folder(self):
        for bad in ("..", "../x", "a/b", ""):
            with self.assertRaises(library.UserError):
                library.Book(bad)

    def test_edit_changes_problems_and_can_be_undone(self):
        item = self.book.review()[1]
        item["stones"]["gg"] = {"color": "W", "num": 2, "marked": False}
        self.book.save_edit(item["id"], item)
        self.assertEqual(self.book.problems()[0]["answers"][0]["moves"], [[1, "B", "ee"], [2, "W", "gg"]])
        self.assertTrue(self.book.review()[1]["edited"])
        self.book.save_edit(item["id"], None)
        self.assertEqual(len(self.book.problems()[0]["answers"][0]["moves"]), 1)

    def test_bad_edits_are_refused(self):
        item = self.book.review()[0]
        for change in ({"caption": "nonsense"}, {"stones": {"zz": {"color": "B"}}}, {"letters": {"aa": "long"}}):
            with self.assertRaises(library.UserError):
                self.book.save_edit(item["id"], dict(item, **change))

    def test_solved_is_kept(self):
        for status in ("tried", "solved", "seen"):
            self.book.update_progress(1, status)
        self.book.update_progress(1, None, True)
        self.assertEqual(self.book.progress(), {"problems": {"1": {"status": "solved", "revisit": True}}, "last": 1})


class Explaining(unittest.TestCase):
    def test_move_words(self):
        say = lambda stones, color, p, last=None: engine.describe_move(stones, color, p, last)
        self.assertEqual(say({(3, 3): "W", (2, 3): "B", (4, 3): "B", (3, 2): "B"}, "B", (3, 4)), "captures 1 stone")
        self.assertEqual(say({(3, 3): "W", (2, 3): "B", (4, 3): "B"}, "B", (3, 2)), "atari")
        self.assertEqual(say({(3, 3): "B"}, "B", (3, 5)), "one-space jump")
        self.assertEqual(say({(3, 3): "B"}, "B", (4, 5)), "knight's move")
        self.assertEqual(say({(3, 3): "W"}, "B", (3, 4)), "attaches")

    def test_moves_translate_both_ways(self):
        for p in ("aa", "qd", "ss", "ih"):
            self.assertEqual(engine.to_sgf(reader.board_point(library.point(p))), p)


if __name__ == "__main__":
    unittest.main()
