from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx

from src.search import KeywordBestFirstSearcher


def plot_decision_graph(
    raw_text: str,
    searcher: KeywordBestFirstSearcher,
    top_k: int = 5,
    title_prefix: str = "",
    save_path: str | Path | None = None,
    show: bool = True,
) -> dict:
    """
    Build and render a 3-layer decision graph:
    Email -> Influential Keywords (from Best-First Search) -> SPAM / HAM.
    """
    result = searcher.search(raw_text, top_k=top_k)
    pred = result["prediction"]
    keywords = result["keywords"]
    spam_prob = pred["probabilities"]["spam"]
    ham_prob = pred["probabilities"]["ham"]

    G = nx.DiGraph()

    root_node = "Email\nInput"
    spam_node = f"SPAM\n({spam_prob:.1%})"
    ham_node = f"HAM\n({ham_prob:.1%})"

    G.add_node(root_node)
    G.add_node(spam_node)
    G.add_node(ham_node)

    pos = {
        root_node: (0.0, 0.0),
        spam_node: (2.2, 0.65),
        ham_node: (2.2, -0.65),
    }

    # Place keyword nodes evenly along the middle column
    n = len(keywords)
    y_positions = [0.0] if n == 1 else [1.1 - i * (2.2 / (n - 1)) for i in range(n)]

    kw_nodes = []
    kw_colors = []
    edge_labels = {}
    edge_widths = []
    edge_colors = []

    for kw, y in zip(keywords, y_positions):
        node_name = f"{kw.word}\n({kw.likelihood_ratio:.1f}x)"
        kw_nodes.append(node_name)
        pos[node_name] = (1.1, y)
        G.add_node(node_name)

        target = spam_node if kw.direction == "spam" else ham_node
        color = "#E63946" if kw.direction == "spam" else "#2A9D8F"
        kw_colors.append(color)

        G.add_edge(root_node, node_name)
        G.add_edge(node_name, target)

        # Edge styling in the exact order edges are added
        edge_widths.extend([1.6, max(1.5, min(5.0, abs(kw.llr) * 0.9))])
        edge_colors.extend(["#94A3B8", color])
        edge_labels[(node_name, target)] = f"LLR {kw.llr:+.2f}"

    fig, ax = plt.subplots(figsize=(11, 5.2))

    # Draw nodes by role for crisp visual hierarchy
    nx.draw_networkx_nodes(G, pos, nodelist=[root_node], node_color="#1D3557", node_size=2800, ax=ax)
    if kw_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=kw_nodes, node_color=kw_colors, node_size=2300, alpha=0.92, ax=ax)

    # Highlight the winning class node with a darker border
    spam_edge = "#7F1D1D" if pred["label"] == "spam" else "#CBD5E1"
    ham_edge = "#134E4A" if pred["label"] == "ham" else "#CBD5E1"
    nx.draw_networkx_nodes(
        G, pos, nodelist=[spam_node], node_color="#E63946",
        edgecolors=spam_edge, linewidths=3.5 if pred["label"] == "spam" else 1.0,
        node_size=3100, ax=ax,
    )
    nx.draw_networkx_nodes(
        G, pos, nodelist=[ham_node], node_color="#2A9D8F",
        edgecolors=ham_edge, linewidths=3.5 if pred["label"] == "ham" else 1.0,
        node_size=3100, ax=ax,
    )

    # Draw edges and labels
    nx.draw_networkx_edges(
        G, pos,
        width=edge_widths if edge_widths else 1.5,
        edge_color=edge_colors if edge_colors else "#94A3B8",
        arrows=True, arrowsize=18, arrowstyle="-|>",
        connectionstyle="arc3,rad=0.05",
        min_source_margin=24, min_target_margin=26,
        ax=ax,
    )
    nx.draw_networkx_labels(G, pos, font_color="white", font_weight="bold", font_size=9, ax=ax)
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels, font_size=8.5,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
        ax=ax,
    )

    snippet = raw_text if len(raw_text) <= 75 else raw_text[:72] + "..."
    header = f"{title_prefix}Decision: {pred['label'].upper()} | \"{snippet}\""
    ax.set_title(header, fontsize=11, fontweight="bold", pad=14)
    ax.set_xlim(-0.4, 2.65)
    ax.set_ylim(-1.45, 1.45)
    ax.axis("off")
    plt.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return result

# ------

def build_decision_figure(
    raw_text: str,
    searcher: KeywordBestFirstSearcher,
    top_k: int = 5,
    figsize: tuple[float, float] = (7.2, 3.8),
):
    """Build and return (fig, result) for embedding directly inside a desktop GUI."""
    result = searcher.search(raw_text, top_k=top_k)
    pred = result["prediction"]
    keywords = result["keywords"]
    spam_prob = pred["probabilities"]["spam"]
    ham_prob = pred["probabilities"]["ham"]

    G = nx.DiGraph()
    root_node = "Email\nInput"
    spam_node = f"SPAM\n({spam_prob:.1%})"
    ham_node = f"HAM\n({ham_prob:.1%})"

    G.add_nodes_from([root_node, spam_node, ham_node])
    pos = {root_node: (0.0, 0.0), spam_node: (2.2, 0.65), ham_node: (2.2, -0.65)}

    n = len(keywords)
    y_positions = [0.0] if n == 1 else [1.1 - i * (2.2 / (n - 1)) for i in range(n)]

    kw_nodes, kw_colors, edge_widths, edge_colors = [], [], [], []
    edge_labels = {}

    for kw, y in zip(keywords, y_positions):
        node_name = f"{kw.word}\n({kw.likelihood_ratio:.1f}x)"
        kw_nodes.append(node_name)
        pos[node_name] = (1.1, y)
        G.add_node(node_name)

        target = spam_node if kw.direction == "spam" else ham_node
        color = "#E63946" if kw.direction == "spam" else "#2A9D8F"
        kw_colors.append(color)

        G.add_edge(root_node, node_name)
        G.add_edge(node_name, target)
        edge_widths.extend([1.5, max(1.4, min(4.5, abs(kw.llr) * 0.85))])
        edge_colors.extend(["#94A3B8", color])
        edge_labels[(node_name, target)] = f"LLR {kw.llr:+.2f}"

    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    fig.patch.set_facecolor("#1E293B")
    ax.set_facecolor("#1E293B")

    nx.draw_networkx_nodes(G, pos, nodelist=[root_node], node_color="#3B82F6", node_size=2100, ax=ax)
    if kw_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=kw_nodes, node_color=kw_colors, node_size=1850, alpha=0.94, ax=ax)

    nx.draw_networkx_nodes(
        G, pos, nodelist=[spam_node], node_color="#E63946",
        edgecolors="#FFFFFF" if pred["label"] == "spam" else "#475569",
        linewidths=3.0 if pred["label"] == "spam" else 1.0, node_size=2300, ax=ax,
    )
    nx.draw_networkx_nodes(
        G, pos, nodelist=[ham_node], node_color="#2A9D8F",
        edgecolors="#FFFFFF" if pred["label"] == "ham" else "#475569",
        linewidths=3.0 if pred["label"] == "ham" else 1.0, node_size=2300, ax=ax,
    )
    nx.draw_networkx_edges(
        G, pos, width=edge_widths if edge_widths else 1.5,
        edge_color=edge_colors if edge_colors else "#94A3B8",
        arrows=True, arrowsize=15, arrowstyle="-|>",
        connectionstyle="arc3,rad=0.05", min_source_margin=20, min_target_margin=22, ax=ax,
    )
    nx.draw_networkx_labels(G, pos, font_color="white", font_weight="bold", font_size=8.5, ax=ax)
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels, font_size=8, font_color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="none", alpha=0.9), ax=ax,
    )

    ax.set_title(f"Decision Path -> {pred['label'].upper()}", color="#F8FAFC", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlim(-0.4, 2.65)
    ax.set_ylim(-1.45, 1.45)
    ax.axis("off")
    fig.tight_layout()
    return fig, result