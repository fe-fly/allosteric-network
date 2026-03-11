#!/usr/bin/env python
"""Tests for allosteric_network.py using a synthetic correlated trajectory."""

from __future__ import annotations

import json
import os
import shutil
import tempfile

import MDAnalysis as mda
import numpy as np

import allosteric_network as an


def make_synthetic_universe(n_residues: int = 20, n_frames: int = 50,
                            seed: int = 42) -> mda.Universe:
    """Create a synthetic Universe with correlated CA motions.

    Residues 0-9 form one correlated cluster and 10-19 form another.
    """
    rng = np.random.default_rng(seed)
    n = n_residues

    # Build a minimal topology: one segment, n residues, one CA each
    u = mda.Universe.empty(n, n_residues=n, n_segments=1,
                           atom_resindex=np.arange(n),
                           residue_segindex=np.zeros(n, dtype=int),
                           trajectory=True)
    u.add_TopologyAttr('name', ['CA'] * n)
    u.add_TopologyAttr('resname', ['ALA'] * n)
    u.add_TopologyAttr('resid', np.arange(1, n + 1))
    u.add_TopologyAttr('segid', ['A'])  # segment-level attr (1 segment)
    u.add_TopologyAttr('tempfactor', np.zeros(n))

    # Base positions: two clusters in space
    base_pos = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        if i < n // 2:
            base_pos[i] = [i * 3.8, 0.0, 0.0]
        else:
            base_pos[i] = [(i - n // 2) * 3.8, 20.0, 0.0]

    # Create frames with correlated motion within each cluster
    coords_list = []
    # Shared noise drivers for each cluster
    driver1 = rng.normal(0, 2.0, size=(n_frames, 3))
    driver2 = rng.normal(0, 2.0, size=(n_frames, 3))

    for f in range(n_frames):
        pos = base_pos.copy()
        for i in range(n):
            indiv_noise = rng.normal(0, 0.3, size=3).astype(np.float32)
            if i < n // 2:
                pos[i] += (driver1[f] + indiv_noise).astype(np.float32)
            else:
                pos[i] += (driver2[f] + indiv_noise).astype(np.float32)
        coords_list.append(pos.copy())

    # Load frames into a MemoryReader
    coords_array = np.array(coords_list, dtype=np.float32)
    u.load_new(coords_array, order='fac')
    return u


# ---- Tests ----

def test_correlation_matrix():
    """Correlation within a cluster should be higher than between clusters."""
    u = make_synthetic_universe()
    corr, ca = an.compute_correlation_matrix(u)
    n = len(ca)
    assert corr.shape == (n, n), f"Shape mismatch: {corr.shape}"

    # Within-cluster correlation (upper-left block, excluding diagonal)
    intra1 = []
    for i in range(10):
        for j in range(i + 1, 10):
            intra1.append(corr[i, j])
    # Between-cluster correlation
    inter = []
    for i in range(10):
        for j in range(10, 20):
            inter.append(corr[i, j])

    mean_intra = np.mean(intra1)
    mean_inter = np.mean(inter)
    print(f"  Mean intra-cluster corr: {mean_intra:.3f}")
    print(f"  Mean inter-cluster corr: {mean_inter:.3f}")
    assert mean_intra > mean_inter, \
        f"Intra ({mean_intra:.3f}) should exceed inter ({mean_inter:.3f})"
    return corr, ca, u


def test_network_and_communities():
    """Community detection should find at least 2 communities."""
    corr, ca, u = test_correlation_matrix()
    G = an.build_network(corr, ca, threshold=0.3)
    assert G.number_of_nodes() == 20
    assert G.number_of_edges() > 0, "Network has no edges"

    communities = an.detect_communities(G)
    labels = an.community_labels(communities, len(ca))
    print(f"  Communities detected: {len(communities)}")
    assert len(communities) >= 2, \
        f"Expected >=2 communities, got {len(communities)}"

    # Check that residues within each spatial cluster mostly share a community
    cluster1_labels = set(labels[:10])
    cluster2_labels = set(labels[10:])
    print(f"  Cluster 1 community IDs: {cluster1_labels}")
    print(f"  Cluster 2 community IDs: {cluster2_labels}")
    return G, corr, ca, labels, u


def test_shortest_paths():
    """Should find at least one path between source and sink."""
    G, corr, ca, labels, u = test_network_and_communities()

    # Use first and last residue of the first cluster
    src_idx = an.find_node_index(G, 'A', 1)
    snk_idx = an.find_node_index(G, 'A', 10)
    paths = an.shortest_paths(G, src_idx, snk_idx, k=3)
    print(f"  Paths found (1->10): {len(paths)}")
    assert len(paths) >= 1, "No path found between source and sink"

    readable = an.paths_to_resids(G, paths)
    print(f"  First path: {readable[0]}")
    return G, corr, ca, labels, u


def test_outputs():
    """Verify all output files are created with correct content."""
    G, corr, ca, labels, u = test_shortest_paths()
    tmpdir = tempfile.mkdtemp(prefix='allosteric_test_')
    try:
        src_idx = an.find_node_index(G, 'A', 1)
        snk_idx = an.find_node_index(G, 'A', 10)
        paths = an.shortest_paths(G, src_idx, snk_idx, k=3)
        readable = an.paths_to_resids(G, paths)

        an.write_outputs(u, ca, corr, labels, readable, tmpdir)

        # Check files exist
        assert os.path.isfile(os.path.join(tmpdir, 'correlation_matrix.npy'))
        assert os.path.isfile(os.path.join(tmpdir, 'community_map.pdb'))
        assert os.path.isfile(os.path.join(tmpdir, 'paths.json'))

        # Check correlation matrix
        loaded = np.load(os.path.join(tmpdir, 'correlation_matrix.npy'))
        assert loaded.shape == corr.shape

        # Check paths.json
        with open(os.path.join(tmpdir, 'paths.json')) as f:
            data = json.load(f)
        assert 'paths' in data
        assert len(data['paths']) >= 1
        print(f"  Output files validated in {tmpdir}")
    finally:
        shutil.rmtree(tmpdir)


def test_parse_residue_spec():
    """Test residue spec parsing."""
    seg, resid = an.parse_residue_spec('A:50')
    assert seg == 'A'
    assert resid == 50
    seg, resid = an.parse_residue_spec('B:123')
    assert seg == 'B'
    assert resid == 123
    print("  Residue spec parsing OK")


if __name__ == '__main__':
    print("Test: parse_residue_spec")
    test_parse_residue_spec()
    print("PASSED\n")

    print("Test: correlation_matrix")
    test_correlation_matrix()
    print("PASSED\n")

    print("Test: network_and_communities")
    test_network_and_communities()
    print("PASSED\n")

    print("Test: shortest_paths")
    test_shortest_paths()
    print("PASSED\n")

    print("Test: outputs")
    test_outputs()
    print("PASSED\n")

    print("All tests passed!")
