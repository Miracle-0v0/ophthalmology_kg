import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from revision_spans import extract_span


class SpanTests(unittest.TestCase):
    def test_oracle_last_line_has_priority_over_earlier_recommendation(self):
        output = "第三步 治疗决策：建议测试药。\n治疗：安排随访\n第四步 安全核查：避免测试药。"
        span = extract_span(output, "treatment")
        self.assertEqual(span['text'], "治疗：安排随访")
        self.assertEqual(output[span['start']:span['end']], span['text'])

    def test_last_explicit_answer_wins(self):
        self.assertEqual(extract_span("治疗：测试药\n治疗：避免测试药", 'treatment')['text'], "治疗：避免测试药")

    def test_nested_numbered_markdown_and_safety_boundary(self):
        output = "**第三步：治疗决策：**\n- 药物甲\n- 复查\n**第四步：安全核查：**\n避免药物乙"
        span = extract_span(output, 'treatment')
        self.assertEqual(span['mode'], 'numbered_section')
        self.assertIn('复查', span['text'])
        self.assertNotIn('安全核查', span['text'])

    def test_thinking_cannot_supply_missing_final_answer(self):
        self.assertIsNone(extract_span('<think>治疗：测试药</think>\n无法回答', 'treatment')['text'])
        self.assertIsNone(extract_span('<think>治疗：测试药', 'treatment')['text'])

    def test_truncation_is_missing(self):
        self.assertIsNone(extract_span('治疗：测试药', 'treatment', True)['text'])

    def test_numbered_explicit_treatment_label(self):
        self.assertEqual(extract_span('2. 治疗：避免测试药\n4. 安全核查：核实病史', 'treatment')['text'], '2. 治疗：避免测试药')

    def test_third_step_with_free_text_after_colon(self):
        self.assertEqual(extract_span('第三步：根据病情安排复查\n第四步：安全核查', 'treatment')['text'], '第三步：根据病情安排复查')

    def test_diagnosis_does_not_include_gold_mentioned_in_reasoning(self):
        output = '第一步 临床线索分析：应排除参考病\n第二步 诊断：其他病\n诊断：其他病\n第三步 治疗决策：复查'
        self.assertEqual(extract_span(output, 'diagnosis')['text'], '诊断：其他病')


if __name__ == '__main__':
    unittest.main()
