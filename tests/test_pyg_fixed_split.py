import unittest

import torch
from torch_geometric.data import Data

from deepsnap.dataset import GraphDataset


def example(offset):
    return Data(
        x=torch.ones(4, 2),
        y=torch.arange(4) + offset,
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
        train_mask=torch.tensor([True, False, False, True]),
        val_mask=torch.tensor([False, True, False, False]),
        test_mask=torch.tensor([False, False, True, False]),
    )


class TestFixedSplit(unittest.TestCase):
    def test_keep_each_graph_and_singleton_indices(self):
        for tensor in (False, True):
            with self.subTest(tensor=tensor):
                splits = GraphDataset.pyg_to_graphs(
                    [example(0), example(4)], fixed_split=True,
                    tensor_backend=tensor
                )
                self.assertEqual([len(split) for split in splits], [2, 2, 2])
                for graphs, rows in zip(splits, ([0, 3], [1], [2])):
                    for i, graph in enumerate(graphs):
                        self.assertEqual(graph.node_label_index.tolist(), rows)
                        self.assertEqual(graph.node_label.tolist(),
                                         [r + 4 * i for r in rows])

    def test_column_and_empty_masks(self):
        data = example(0)
        data.train_mask = data.train_mask[:, None]
        data.val_mask.fill_(False)
        train, val, _ = GraphDataset.pyg_to_graphs([data], fixed_split=True)
        self.assertEqual(train[0].node_label_index.tolist(), [0, 3])
        self.assertEqual(val[0].node_label.shape, (0,))

    def test_multiple_split_columns(self):
        data = example(0)
        data.train_mask = data.train_mask[:, None].repeat(1, 2)
        with self.assertRaises(ValueError):
            GraphDataset.pyg_to_graphs([data], fixed_split=True)

    def test_empty_collection(self):
        self.assertEqual(GraphDataset.pyg_to_graphs([], fixed_split=True), [])

    def test_different_mask_names(self):
        a, b = example(0), example(4)
        del a.test_mask
        del b.val_mask
        with self.assertRaises(ValueError):
            GraphDataset.pyg_to_graphs([a, b], fixed_split=True)
