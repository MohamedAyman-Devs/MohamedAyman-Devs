import unittest
from evaluate import evaluate


class DigitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores, cls.matrix, _, _, _ = evaluate()

    def test_split(self):
        self.assertEqual(self.matrix.sum(), 360)
        self.assertEqual(self.matrix.shape, (10, 10))

    def test_performance(self):
        self.assertGreater(self.scores["RBF SVM"][1], 0.95)
        self.assertGreater(self.scores["RBF SVM"][0], self.scores["Majority"][0])
