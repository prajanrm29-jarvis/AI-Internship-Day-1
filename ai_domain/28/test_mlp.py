import unittest
import torch
from train_mlp import DigitMLP, RepeatedDataset

class TinyDataset:
    def __len__(self):
        return 3

    def __getitem__(self, index):
        return index

class MLPTests(unittest.TestCase):
    def test_repeated_dataset_length_and_cycle(self):
        data = RepeatedDataset(TinyDataset(), 8)
        self.assertEqual(len(data), 8)
        self.assertEqual([data[i] for i in range(8)], [0, 1, 2, 0, 1, 2, 0, 1])

    def test_invalid_target_length(self):
        with self.assertRaises(ValueError):
            RepeatedDataset(TinyDataset(), 0)

    def test_model_output_shape(self):
        model = DigitMLP()
        output = model(torch.randn(4, 1, 28, 28))
        self.assertEqual(tuple(output.shape), (4, 10))

if __name__ == "__main__":
    unittest.main()
