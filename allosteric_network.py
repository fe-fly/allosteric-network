#!/usr/bin/env python
"""Allosteric network analysis pipeline.

Computes inter-residue contact correlations from an MD trajectory,
builds a residue-level network, detects communities, and finds
shortest paths between user-specified source and sink residues.

Usage
-----
python allosteric_network.py traj.xtc top.tpr \
    --source A:50 --sink A:200 --output network_report/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import MDAnalysis as mda
import networkx as nx
import numpy as np
from networkx.algorithms.community import greedy_modularity_communities


# ---------------------------------------------------------------------------
# 1. Correlation matrix
# ---------------------------------------------------------------------------

def compute_ca_distance_matrix(universe: mda.Universe) -> np.ndarray:
    """Return (n_frames, n_residues, n_residues) pairwise Calpha distance matrix."""
    ca = universe.select_atoms("name CA")
    n_res = len(ca)
    n_frames = len(universe.trajectory)
    dist_series = np.empty((n_frames, n_res, n_res), dtype=np.float32)
    for i, _ts in enumerate(universe.trajectory):
        pos = ca.positions  # (n_res, 3)
        diff = pos[:, None, :] - pos[None, :, :]  # (n_res, n_res, 3)
        dist_series[i] = np.sqrt((diff ** 2).sum(axis=-1))
    return dist_series


def correlation_matrix_from_distances(dist_series: np.ndarray) -> np.ndarray:
    """Compute Pearson correlation of pairwise Calpha distances over time.

    Parameters
    ----------
    dist_series : ndarray, shape (n_frames, n_res, n_res)

    Returns
    -------
    corr : ndarray, shape (n_res, n_res)
        Absolute value of Pearson r for each residue pair.
    """
    n_frames, n_res, _ = dist_series.shape
    # Flatten upper triangle pairs
    idx_i, idx_j = np.triu_indices(n_res, k=1)
    # Each column is the time series for one pair
    pair_ts = dist_series[:, idx_i, idx_j]  # (n_frames, n_pairs)

    # Mean-centre each pair time series
    mean = pair_ts.mean(axis=0, keepdims=True)
    std = pair_ts.std(axis=0, keepdims=True)
    std[std == 0] = 1.0  # avoid division by zero
    normed = (pair_ts - mean) / std

    # For the correlation *between residues* we use a different approach:
    # correlate each residue's distance profile (row of the distance matrix)
    # with every other residue's profile.
    # Reshape to (n_frames, n_res * n_res), then correlate per-residue blocks.
    flat = dist_series.reshape(n_frames, n_res * n_res)
    # Per-residue: distances from residue i to all others -> (n_frames, n_res)
    corr = np.zeros((n_res, n_res), dtype=np.float64)
    for i in range(n_res):
        for j in range(i, n_res):
            ts_i = dist_series[:, i, :]  # (n_frames, n_res)
            ts_j = dist_series[:, j, :]
            # flatten and correlate
            vi = ts_i.ravel()
            vj = ts_j.ravel()
            vi_c = vi - vi.mean()
            vj_c = vj - vj.mean()
            denom = np.sqrt((vi_c ** 2).sum() * (vj_c ** 2).sum())
            if denom == 0:
                corr[i, j] = corr[j, i] = 0.0
            else:
                corr[i, j] = corr[j, i] = abs(np.dot(vi_c, vj_c) / denom)
    return corr


def compute_correlation_matrix(universe: mda.Universe) -> Tuple[np.ndarray, mda.AtomGroup]:
    """End-to-end: trajectory -> correlation matrix.

    Returns
    -------
    corr : ndarray (n_res, n_res)
    ca : AtomGroup of Calpha atoms (one per residue)
    """
    ca = universe.select_atoms("name CA")
    dist_series = compute_ca_distance_matrix(universe)
    corr = correlation_matrix_from_distances(dist_series)
    return corr, ca


# ---------------------------------------------------------------------------
# 2. Build network
# ---------------------------------------------------------------------------

def build_network(corr: np.ndarray, ca: mda.AtomGroup,
                  threshold: float = 0.3) -> nx.Graph:
    """Build residue-level network from correlation matrix.

    Parameters
    ----------
    corr : ndarray (n_res, n_res)
    ca : AtomGroup (one CA per residue)
    threshold : float
        Minimum |correlation| to create an edge.

    Returns
    -------
    G : nx.Graph
        Nodes carry resid, resname, segid attributes.
        Edges carry weight = correlation value.
    """
    n_res = len(ca)
    G = nx.Graph()
    for idx, atom in enumerate(ca):
        res = atom.residue
        G.add_node(idx, resid=res.resid, resname=res.resname,
                   segid=res.segid if hasattr(res, 'segid') else '')
    for i in range(n_res):
        for j in range(i + 1, n_res):
            w = float(corr[i, j])
            if w >= threshold:
                G.add_edge(i, j, weight=w)
    return G


# ---------------------------------------------------------------------------
# 3. Community detection
# ---------------------------------------------------------------------------

def detect_communities(G: nx.Graph) -> List[set]:
    """Detect communities via greedy modularity optimisation.

    Returns list of sets, each set contains node indices.
    """
    if G.number_of_nodes() == 0:
        return []
    communities = list(greedy_modularity_communities(G, weight='weight'))
    return communities


def community_labels(communities: List[set], n_res: int) -> np.ndarray:
    """Convert community sets to per-residue integer labels."""
    labels = np.full(n_res, -1, dtype=int)
    for cid, members in enumerate(communities):
        for node in members:
            labels[node] = cid
    return labels


# ---------------------------------------------------------------------------
# 4. Shortest paths
# ---------------------------------------------------------------------------

def parse_residue_spec(spec: str) -> Tuple[str, int]:
    """Parse 'A:50' -> ('A', 50)."""
    parts = spec.split(':')
    if len(parts) != 2:
        raise ValueError(f"Invalid residue spec '{spec}', expected CHAIN:RESID")
    return parts[0], int(parts[1])


def find_node_index(G: nx.Graph, segid: str, resid: int) -> int:
    """Find node index matching segid and resid."""
    for node, data in G.nodes(data=True):
        if data['resid'] == resid:
            node_segid = data.get('segid', '')
            if node_segid == segid or node_segid == '' or segid == '':
                return node
    raise ValueError(f"Residue {segid}:{resid} not found in network")


def shortest_paths(G: nx.Graph, source_idx: int, sink_idx: int,
                   k: int = 5) -> List[List[int]]:
    """Find up to k shortest paths (by inverse weight = distance).

    Uses inverse correlation as edge length so high-correlation edges
    are 'short'.
    """
    # Create a copy with inverted weights for path finding
    Ginv = G.copy()
    for u, v, d in Ginv.edges(data=True):
        d['distance'] = 1.0 / d['weight'] if d['weight'] > 0 else 1e6

    paths = []
    try:
        for p in nx.shortest_simple_paths(Ginv, source_idx, sink_idx,
                                          weight='distance'):
            paths.append(p)
            if len(paths) >= k:
                break
    except nx.NetworkXNoPath:
        pass
    return paths


def paths_to_resids(G: nx.Graph, paths: List[List[int]]) -> List[List[str]]:
    """Convert node-index paths to human-readable resid strings."""
    result = []
    for p in paths:
        readable = []
        for node in p:
            d = G.nodes[node]
            seg = d.get('segid', '')
            label = f"{seg}:{d['resid']}" if seg else str(d['resid'])
            readable.append(label)
        result.append(readable)
    return result


# ---------------------------------------------------------------------------
# 5. Output
# ---------------------------------------------------------------------------

def write_community_pdb(universe: mda.Universe, ca: mda.AtomGroup,
                        labels: np.ndarray, outpath: str):
    """Write PDB with B-factor set to community ID."""
    # Set B-factors for all atoms based on their residue community
    all_atoms = universe.atoms
    # Reset
    all_atoms.tempfactors = 0.0
    for idx, atom in enumerate(ca):
        res_atoms = atom.residue.atoms
        res_atoms.tempfactors = float(labels[idx])
    all_atoms.write(outpath)


def write_outputs(universe: mda.Universe, ca: mda.AtomGroup,
                  corr: np.ndarray, labels: np.ndarray,
                  paths_readable: List[List[str]], outdir: str):
    """Write all output files to outdir."""
    os.makedirs(outdir, exist_ok=True)
    # correlation matrix
    np.save(os.path.join(outdir, 'correlation_matrix.npy'), corr)
    # community PDB
    write_community_pdb(universe, ca, labels, os.path.join(outdir, 'community_map.pdb'))
    # paths JSON
    with open(os.path.join(outdir, 'paths.json'), 'w') as fh:
        json.dump({'paths': paths_readable}, fh, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: List[str] | None = None):
    parser = argparse.ArgumentParser(
        description='Allosteric network analysis pipeline')
    parser.add_argument('trajectory', help='Trajectory file (e.g. .xtc)')
    parser.add_argument('topology', help='Topology file (e.g. .tpr, .pdb)')
    parser.add_argument('--source', required=True,
                        help='Source residue CHAIN:RESID (e.g. A:50)')
    parser.add_argument('--sink', required=True,
                        help='Sink residue CHAIN:RESID (e.g. A:200)')
    parser.add_argument('--output', default='network_report/',
                        help='Output directory')
    parser.add_argument('--threshold', type=float, default=0.3,
                        help='Correlation threshold for edges (default 0.3)')
    parser.add_argument('--k-paths', type=int, default=5,
                        help='Number of shortest paths to find')
    args = parser.parse_args(argv)

    print(f"Loading trajectory: {args.trajectory}")
    print(f"Topology: {args.topology}")
    u = mda.Universe(args.topology, args.trajectory)

    print("Computing correlation matrix ...")
    corr, ca = compute_correlation_matrix(u)
    print(f"  {len(ca)} residues, {len(u.trajectory)} frames")

    print("Building network ...")
    G = build_network(corr, ca, threshold=args.threshold)
    print(f"  {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("Detecting communities ...")
    communities = detect_communities(G)
    labels = community_labels(communities, len(ca))
    print(f"  {len(communities)} communities found")

    src_seg, src_resid = parse_residue_spec(args.source)
    snk_seg, snk_resid = parse_residue_spec(args.sink)
    src_idx = find_node_index(G, src_seg, src_resid)
    snk_idx = find_node_index(G, snk_seg, snk_resid)

    print(f"Finding shortest paths {args.source} -> {args.sink} ...")
    spaths = shortest_paths(G, src_idx, snk_idx, k=args.k_paths)
    paths_readable = paths_to_resids(G, spaths)
    print(f"  {len(spaths)} paths found")

    print(f"Writing outputs to {args.output} ...")
    write_outputs(u, ca, corr, labels, paths_readable, args.output)
    print("Done.")


if __name__ == '__main__':
    main()
