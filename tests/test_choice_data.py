# -*- coding: utf-8 -*-

import json
import tempfile
import unittest
from pathlib import Path

from src.choice_data import load_choice_examples, normalize_record


class ChoiceDataTest(unittest.TestCase):
    def test_dict_options_and_letter_answer(self):
        item = normalize_record({
            "id": "q1", "question_type": "choice", "stem": "题目 {{IMG:1}}",
            "options": {"A": "甲", "B": "乙", "C": "丙", "D": "丁"}, "answer": "C",
        })
        self.assertEqual(item["answer_index"], 2)
        self.assertEqual(item["answer"], "C")
        self.assertEqual(item["question"], "题目 [图片]")

    def test_list_options_and_text_answer(self):
        item = normalize_record({
            "id": "q2", "question_type": "choice", "question": "选出正确项",
            "choices": ["甲", "乙"], "answer": "乙",
        })
        self.assertEqual(item["answer_index"], 1)

    def test_blank_is_skipped(self):
        self.assertIsNone(normalize_record({"id": "q3", "question_type": "blank", "stem": "x", "answer": "1"}))

    def test_multi_answers(self):
        item = normalize_record({
            "id": "m1", "question_type": "multiple_choice", "question": "多选题",
            "choices": {"A": "甲", "B": "乙", "C": "丙", "D": "丁"}, "answers": ["A", "C"],
        })
        self.assertEqual(item["answer_indices"], [0, 2])
        self.assertEqual(item["label"], [1, 0, 1, 0])
        self.assertEqual(item["answers"], ["A", "C"])

    def test_jsonl_load(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.jsonl"
            p.write_text(
                json.dumps({"id": "q1", "question_type": "choice", "stem": "题", "options": ["A", "B"],
                            "answer": "A"}, ensure_ascii=False) + "\n"
                + json.dumps({"id": "q2", "question_type": "blank", "stem": "题", "answer": "1"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            out = load_choice_examples(p)
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["id"], "q1")


if __name__ == "__main__":
    unittest.main()
