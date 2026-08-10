import networkx as nx
import gzip

def _open_edgelist(path: str):
    """Open an edge list whether or not it is gzipped.

    Detected by the gzip magic number rather than the file extension, so a
    compressed file named `.txt` and a plain file named `.gz` both work.
    """
    with open(path, "rb") as probe:
        is_gzip = probe.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt") if is_gzip else open(path, "r")


def load_graph(path: str):
    """
    Load a SNAP ego-network edge list into a NetworkX graph.

    Accepts plain text or gzip. Blank lines and `#` comments are skipped, so the
    raw SNAP downloads load without pre-cleaning.
    """
    G = nx.Graph()
    with _open_edgelist(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            u, v = line.split()[:2]
            G.add_edge(int(u), int(v))
    return G

def select_seeds(G, k=5, method="degree"):
    """
    Select seed nodes for diffusion simulation.
    - degree: top k highest degree nodes
    - pagerank: top k nodes by PageRank
    - random: random k nodes
    """
    if method == "degree":
        seeds = sorted(G.degree, key=lambda x: x[1], reverse=True)[:k]
        return [node for node, _ in seeds]
    elif method == "pagerank":
        pr = nx.pagerank(G)
        seeds = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:k]
        return [node for node, _ in seeds]
    else:
        import random
        return random.sample(list(G.nodes()), k)
