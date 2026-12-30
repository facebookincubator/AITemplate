#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
"""
Unittests for markdown_table.
"""

import copy
import unittest

from aitemplate.utils.markdown_table import markdownTable

DATA = [
    {"op": "gemm", "ms": 3.14159265, "count": 3},
    {"op": "softmax", "ms": 0.5, "count": 12},
]


def _cells(markdown):
    return [
        cell.strip()
        for line in markdown.splitlines()
        if line.startswith("|")
        for cell in line.strip("|").split("|")
    ]


class MarkdownTableTestCase(unittest.TestCase):
    def test_default_rendering(self):
        self.assertEqual(
            markdownTable(copy.deepcopy(DATA)).getMarkdown(),
            "```\n+------------------+\n"
            "|   op  | ms |count|\n"
            "+-------+----+-----+\n"
            "|  gemm |3.14|  3  |\n"
            "+-------+----+-----+\n"
            "|softmax| 0.5|  12 |\n"
            "+------------------+```",
        )

    def test_input_data_is_not_modified(self):
        data = copy.deepcopy(DATA)
        markdownTable(data).setParams(float_rounding=4).getMarkdown()
        self.assertEqual(data, DATA)

    def test_float_rounding_set_after_construction(self):
        for float_rounding, expected in ((4, "3.1416"), (None, "3.14159265")):
            with self.subTest(float_rounding=float_rounding):
                table = markdownTable(copy.deepcopy(DATA))
                table.setParams(float_rounding=float_rounding)
                self.assertIn(expected, _cells(table.getMarkdown()))

    def test_float_rounding_changed_repeatedly(self):
        table = markdownTable(copy.deepcopy(DATA))
        for float_rounding, expected in (
            (4, "3.1416"),
            (None, "3.14159265"),
            (2, "3.14"),
        ):
            table.setParams(float_rounding=float_rounding)
            self.assertIn(expected, _cells(table.getMarkdown()))


if __name__ == "__main__":
    unittest.main()
