import pickle
import unittest

import networkx as nx
import torch

from deepsnap.batch import Batch
from deepsnap.graph import Graph
from deepsnap.hetero_graph import HeteroGraph
from tests.utils import generate_simple_hete_graph


class TestBatchExclude(unittest.TestCase):
    def setUp(self):
        self.graphs = []
        for size in (3, 5):
            network = nx.path_graph(size)
            Graph.add_node_attr(
                network, "node_feature", torch.arange(size).view(-1, 1)
            )
            self.graphs.append(Graph(network))

    def test_exclude_network(self):
        originals = [data.G for data in self.graphs]
        expected = Batch.from_data_list(self.graphs)
        self.assertEqual(expected.G, originals)
        batch = Batch.from_data_list(self.graphs, exclude_keys=["G"])
        self.assertNotIn("G", batch.keys)
        self.assertEqual(batch.num_nodes, 8)
        self.assertEqual(batch.num_graphs, 2)
        for key in expected.keys:
            if key != "G":
                self.assertTrue(torch.equal(batch[key], expected[key]))
        for i, data in enumerate(batch.to_data_list()):
            self.assertIsNone(data.G)
            self.assertIs(self.graphs[i].G, originals[i])
            self.assertTrue(torch.equal(data.edge_index, self.graphs[i].edge_index))
            self.assertEqual(data.num_nodes, self.graphs[i].num_nodes)

    def test_follow_only_retained_keys(self):
        collate = Batch.collate(
            follow_batch=["node_feature", "node_label_index"],
            exclude_keys=["G", "node_label_index", "absent"],
        )
        # DataLoader workers using spawn need to serialize the collator.
        batch = pickle.loads(pickle.dumps(collate))(self.graphs)
        self.assertNotIn("node_label_index", batch.keys)
        self.assertNotIn("node_label_index_batch", batch.keys)
        self.assertTrue(torch.equal(batch.node_feature_batch, batch.batch))

    def test_only_exclude_top_level(self):
        for data in self.graphs:
            data.metadata = {"G": torch.tensor([data.num_nodes])}
        batch = Batch.collate(exclude_keys=["G"])(self.graphs)
        self.assertIsNone(batch.G)
        self.assertEqual(batch.metadata["G"].tolist(), [3, 5])

    def test_keep_heterogeneous_indices(self):
        graphs = [HeteroGraph(generate_simple_hete_graph()) for _ in range(2)]
        full = Batch.from_data_list(graphs)
        batch = Batch.from_data_list(graphs, exclude_keys=["G"])
        self.assertIsNone(batch.G)
        self.assertTrue(torch.equal(batch.batch, full.batch))
        for message_type, indices in full.edge_index.items():
            self.assertTrue(torch.equal(batch.edge_index[message_type], indices))

    def test_exclude_after_transform(self):
        def transform(data, scale):
            data.size_feature = torch.tensor([scale * data.G.number_of_nodes()])
            data.transient = torch.tensor([1])

        batch = Batch.collate(
            transform=transform, scale=2, update_tensor=False,
            exclude_keys=["G", "transient"],
        )(self.graphs)
        self.assertEqual(batch.size_feature.tolist(), [6, 10])
        self.assertNotIn("transient", batch.keys)
        self.assertNotIn("size_feature", self.graphs[0].keys)
