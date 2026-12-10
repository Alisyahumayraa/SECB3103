import os
import json
import time
import math
from datetime import datetime
from collections import Counter
import requests
import pandas as pd
import networkx as nx

# Target species taxonomy IDs specified in Task 1
TARGET_SPECIES = {
    "human": 9606,
    "mouse": 10090,
    "rat": 10116,
    "bovine": 9913,
    "chicken": 9031,
    "african_clawed_frog": 8355,
    "zebrafish": 7955,
    "fruit_fly": 7227,
}

CACHE_DIR = "data_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


# ==============================================================================
# TASK 1: DATA RETRIEVAL & CACHING
# ==============================================================================

def retrieve_ppi_string(target_protein: str, score_cutoff: float = 0.7, limit: int = 100) -> pd.DataFrame:
    """
    Retrieves human interaction partners of target_protein from STRING with combined score >= 0.7,
    ordered highest score first.
    """
    url = "https://string-db.org/api/json/interaction_partners"
    params = {
        "identifiers": target_protein,
        "species": 9606,
        "required_score": int(score_cutoff * 1000),
        "limit": limit,
        "caller_identity": "SECB3103_Student_App"
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(1)  # Respect STRING API 1-second rate limit

    data = response.json()
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    # Filter >= 0.7 and preserve STRING's highest-score-first ordering
    df = df[df["score"] >= score_cutoff].reset_index(drop=True)
    return df


def fetch_uniprot_family(gene_name: str) -> dict:
    """
    Queries UniProt REST API for reviewed entries matching exact gene_name across the 8 target species.
    Returns a dict of {species_name: sequence} if valid (human seq <= 1000 aa and >= 3 species), else {}.
    """
    tax_query = " OR ".join([f"taxonomy_id:{tid}" for tid in TARGET_SPECIES.values()])
    query = f"(gene_exact:{gene_name}) AND (reviewed:true) AND ({tax_query})"
    url = "https://rest.uniprot.org/uniprotkb/search"
    params = {
        "query": query,
        "format": "json",
        "fields": "accession,gene_names,organism_id,sequence",
        "size": 50
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(0.5)

    results = response.json().get("results", [])
    id_to_species = {v: k for k, v in TARGET_SPECIES.items()}
    family_seqs = {}

    for entry in results:
        tax_id = entry.get("organism", {}).get("taxonId")
        if tax_id in id_to_species:
            sp_name = id_to_species[tax_id]
            # Keep the first reviewed canonical isoform encountered per species
            if sp_name not in family_seqs:
                seq = entry.get("sequence", {}).get("value", "")
                if seq:
                    family_seqs[sp_name] = seq

    # Validation criteria: human sequence <= 1000 residues AND present in >= 3 target species
    if "human" not in family_seqs:
        return {}
    if len(family_seqs["human"]) > 1000:
        return {}
    if len(family_seqs) < 3:
        return {}

    return family_seqs


def retrieve_network_string(protein_list: list, score_cutoff: float = 0.7) -> pd.DataFrame:
    """
    Retrieves all pairwise interactions among the 21 selected proteins from STRING at cutoff >= 0.7.
    """
    url = "https://string-db.org/api/json/network"
    params = {
        "identifiers": "%0d".join(protein_list),
        "species": 9606,
        "required_score": int(score_cutoff * 1000),
        "caller_identity": "SECB3103_Student_App"
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(1)

    df = pd.DataFrame(response.json())
    if not df.empty:
        df = df[df["score"] >= score_cutoff].reset_index(drop=True)
    return df


def collect_and_cache_data(seed_protein: str = "MAPK1", force_refresh: bool = False) -> dict:
    """
    Orchestrates Task 1 and saves all API responses + retrieval date to disk.
    """
    cache_file = os.path.join(CACHE_DIR, f"{seed_protein}_dataset.json")
    if os.path.exists(cache_file) and not force_refresh:
        with open(cache_file, "r") as f:
            return json.load(f)

    # 1. Get initial partners of seed protein
    partners_df = retrieve_ppi_string(seed_protein, score_cutoff=0.7, limit=150)

    # Verify seed protein itself
    families = {}
    seed_fam = fetch_uniprot_family(seed_protein)
    if not seed_fam:
        raise ValueError(f"Seed protein {seed_protein} did not meet UniProt filtering criteria.")
    families[seed_protein] = seed_fam

    # 2. Iterate down ranked partners until 20 valid partners are found
    selected_proteins = [seed_protein]
    for _, row in partners_df.iterrows():
        if len(selected_proteins) == 21:
            break
        partner = row["preferredName_B"] if row["preferredName_A"] == seed_protein else row["preferredName_A"]
        if partner in families:
            continue

        fam = fetch_uniprot_family(partner)
        if fam:
            families[partner] = fam
            selected_proteins.append(partner)

    if len(selected_proteins) < 21:
        raise RuntimeError(f"Only found {len(selected_proteins)} valid proteins. Increase STRING limit.")

    # 3. Get all interactions among the 21 proteins
    network_df = retrieve_network_string(selected_proteins, score_cutoff=0.7)

    payload = {
        "seed_protein": seed_protein,
        "retrieval_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "proteins": selected_proteins,
        "families": families,
        "network_edges": network_df.to_dict(orient="records")
    }

    with open(cache_file, "w") as f:
        json.dump(payload, f, indent=2)

    return payload


# ==============================================================================
# TASK 2: ALIGNMENT & CONSERVATION (FROM SCRATCH)
# ==============================================================================

def needleman_wunsch(seq1: str, seq2: str, match: int = 2, mismatch: int = -1, gap: int = -2) -> tuple[str, str, int]:
    """
    Custom Needleman-Wunsch global pairwise alignment.
    Returns (aligned_seq1, aligned_seq2, optimal_score).
    """
    n, m = len(seq1), len(seq2)
    # Initialize DP score matrix
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * gap
    for j in range(1, m + 1):
        dp[0][j] = j * gap

    # Fill DP matrix
    for i in range(1, n + 1):
        s1_char = seq1[i - 1]
        row_prev = dp[i - 1]
        row_curr = dp[i]
        for j in range(1, m + 1):
            diag = row_prev[j - 1] + (match if s1_char == seq2[j - 1] else mismatch)
            up = row_prev[j] + gap
            left = row_curr[j - 1] + gap
            row_curr[j] = max(diag, up, left)

    # Traceback
    aln1, aln2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (match if seq1[i - 1] == seq2[j - 1] else mismatch):
            aln1.append(seq1[i - 1])
            aln2.append(seq2[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + gap:
            aln1.append(seq1[i - 1])
            aln2.append("-")
            i -= 1
        else:
            aln1.append("-")
            aln2.append(seq2[j - 1])
            j -= 1

    return "".join(reversed(aln1)), "".join(reversed(aln2)), dp[n][m]


def build_msa(sequences: list[str]) -> list[str]:
    """
    Centre-Star Multiple Sequence Alignment using custom Needleman-Wunsch.
    Takes a list of unaligned sequences and returns them aligned to identical length.
    """
    k = len(sequences)
    if k == 0:
        return []
    if k == 1:
        return list(sequences)

    # 1. Compute all-against-all pairwise alignments to find the centre sequence
    pairwise_results = {}
    total_scores = [0] * k

    for i in range(k):
        for j in range(i + 1, k):
            a1, a2, score = needleman_wunsch(sequences[i], sequences[j])
            pairwise_results[(i, j)] = (a1, a2)
            pairwise_results[(j, i)] = (a2, a1)
            total_scores[i] += score
            total_scores[j] += score

    # Select sequence with highest cumulative pairwise similarity as centre
    center_idx = max(range(k), key=lambda idx: total_scores[idx])

    # 2. Iteratively merge pairwise alignments to the centre sequence ("once a gap, always a gap")
    aligned_msa = [sequences[center_idx]]
    ordered_indices = [center_idx]

    for idx in range(k):
        if idx == center_idx:
            continue
        center_aln, other_aln = pairwise_results[(center_idx, idx)]

        # Merge current MSA master center with new pairwise center alignment
        merged_msa = [[] for _ in range(len(aligned_msa))]
        merged_other = []

        p_msa = 0   # pointer in aligned_msa[0] (current master center)
        p_pair = 0  # pointer in center_aln (new pairwise center)
        len_msa = len(aligned_msa[0])
        len_pair = len(center_aln)

        while p_msa < len_msa or p_pair < len_pair:
            if p_msa < len_msa and p_pair < len_pair:
                if aligned_msa[0][p_msa] == center_aln[p_pair]:
                    for r in range(len(aligned_msa)):
                        merged_msa[r].append(aligned_msa[r][p_msa])
                    merged_other.append(other_aln[p_pair])
                    p_msa += 1
                    p_pair += 1
                elif aligned_msa[0][p_msa] == "-":
                    # Gap already exists in master MSA; insert gap in new sequence
                    for r in range(len(aligned_msa)):
                        merged_msa[r].append(aligned_msa[r][p_msa])
                    merged_other.append("-")
                    p_msa += 1
                else:
                    # New gap introduced in pairwise alignment; insert gap column across existing MSA
                    for r in range(len(aligned_msa)):
                        merged_msa[r].append("-")
                    merged_other.append(other_aln[p_pair])
                    p_pair += 1
            elif p_msa < len_msa:
                for r in range(len(aligned_msa)):
                    merged_msa[r].append(aligned_msa[r][p_msa])
                merged_other.append("-")
                p_msa += 1
            else:
                for r in range(len(aligned_msa)):
                    merged_msa[r].append("-")
                merged_other.append(other_aln[p_pair])
                p_pair += 1

        aligned_msa = ["".join(row) for row in merged_msa]
        aligned_msa.append("".join(merged_other))
        ordered_indices.append(idx)

    # Restore original input sequence order
    final_msa = [""] * k
    for pos, orig_idx in enumerate(ordered_indices):
        final_msa[orig_idx] = aligned_msa[pos]

    return final_msa


def sp_score(alignment: list[str], match: int = 2, mismatch: int = -1, gap: int = -2) -> int:
    """
    Computes the Sum-of-Pairs (SP) score of an alignment.
    Gap-gap pairs contribute 0.
    """
    if not alignment:
        return 0
    num_seqs = len(alignment)
    aln_len = len(alignment[0])
    total = 0

    for col in range(aln_len):
        for i in range(num_seqs):
            for j in range(i + 1, num_seqs):
                c1, c2 = alignment[i][col], alignment[j][col]
                if c1 == "-" and c2 == "-":
                    continue
                elif c1 == "-" or c2 == "-":
                    total += gap
                elif c1 == c2:
                    total += match
                else:
                    total += mismatch
    return total


def column_entropy(column: str) -> float:
    """
    Computes Shannon entropy of a single alignment column in bits (log2), ignoring gaps.
    """
    residues = [c for c in column if c != "-"]
    if not residues:
        return 0.0
    total = len(residues)
    counts = Counter(residues)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def per_column_conservation(alignment: list[str]) -> list[float | None]:
    """
    Returns log2(20) - entropy for each column with <= 50% gaps, or None if > 50% gaps.
    """
    if not alignment:
        return []
    num_seqs = len(alignment)
    aln_len = len(alignment[0])
    max_entropy = math.log2(20)
    scores = []

    for col_idx in range(aln_len):
        col = "".join(seq[col_idx] for seq in alignment)
        gap_fraction = col.count("-") / num_seqs
        if gap_fraction <= 0.5:
            scores.append(max_entropy - column_entropy(col))
        else:
            scores.append(None)
    return scores


def conservation_score(alignment: list[str]) -> float:
    """
    Returns the mean of (log2(20) - entropy) over columns with at most 50% gaps.
    """
    col_scores = [s for s in per_column_conservation(alignment) if s is not None]
    if not col_scores:
        return 0.0
    return sum(col_scores) / len(col_scores)


# ==============================================================================
# TASK 3: NETWORK & CENTRALITY ANALYSIS
# ==============================================================================

def generate_network(dataframe: pd.DataFrame) -> nx.Graph:
    """
    Builds and returns an undirected weighted NetworkX graph from the STRING interaction DataFrame.
    """
    G = nx.Graph()
    for _, row in dataframe.iterrows():
        p1 = row["preferredName_A"]
        p2 = row["preferredName_B"]
        score = float(row["score"])
        if p1 != p2:
            # Avoid duplicate edges if STRING returns A-B and B-A
            if G.has_edge(p1, p2):
                G[p1][p2]["weight"] = max(G[p1][p2]["weight"], score)
            else:
                G.add_edge(p1, p2, weight=score)
    return G


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    """
    Computes the five centrality measures from Appendix B for every protein in the network.
    """
    deg = nx.degree_centrality(network_graph)
    btw = nx.betweenness_centrality(network_graph)
    cls = nx.closeness_centrality(network_graph)
    eig = nx.eigenvector_centrality(network_graph, max_iter=1000)
    pgr = nx.pagerank(network_graph)

    records = []
    for node in network_graph.nodes():
        records.append({
            "Protein": node,
            "Degree": deg[node],
            "Betweenness": btw[node],
            "Closeness": cls[node],
            "Eigenvector": eig[node],
            "PageRank": pgr[node]
        })
    return pd.DataFrame(records)


# ==============================================================================
# FULL PIPELINE EXECUTION & CACHING
# ==============================================================================

def run_full_pipeline(seed_protein: str = "MAPK1", force_recompute: bool = False) -> dict:
    """
    Runs Tasks 1–3, validates lecture unit tests, and caches computed MSAs and scores.
    """
    # Lecture sanity checks (Task 2.2 and 2.3)
    assert sp_score(["GA-TT", "GACTT", "GA-TA"]) == 14, "SP score check failed!"
    assert math.isclose(column_entropy("KKVE"), 1.5), "Column entropy check failed!"

    results_cache = os.path.join(CACHE_DIR, f"{seed_protein}_results.json")
    if os.path.exists(results_cache) and not force_recompute:
        with open(results_cache, "r") as f:
            return json.load(f)

    raw_data = collect_and_cache_data(seed_protein)
    proteins = raw_data["proteins"]
    families = raw_data["families"]
    edges_df = pd.DataFrame(raw_data["network_edges"])

    # Task 2: Align all 21 families and compute conservation
    msa_results = {}
    conservation_records = []

    for prot in proteins:
        sp_dict = families[prot]
        species_names = list(sp_dict.keys())
        seqs = list(sp_dict.values())

        aligned_seqs = build_msa(seqs)
        c_score = conservation_score(aligned_seqs)
        col_scores = per_column_conservation(aligned_seqs)

        msa_results[prot] = {
            "species": species_names,
            "aligned_sequences": aligned_seqs,
            "sp_score": sp_score(aligned_seqs),
            "conservation_score": c_score,
            "per_column_conservation": col_scores
        }
        conservation_records.append({
            "Protein": prot,
            "Species_Count": len(species_names),
            "Alignment_Length": len(aligned_seqs[0]),
            "Conservation": c_score
        })

    # Task 3: Network & Centrality
    G = generate_network(edges_df)
    # Ensure isolated nodes (if any) are present
    for prot in proteins:
        if prot not in G:
            G.add_node(prot)

    cent_df = get_centralities(G)
    cons_df = pd.DataFrame(conservation_records)
    merged_df = pd.merge(cons_df, cent_df, on="Protein")

    output = {
        "seed_protein": seed_protein,
        "retrieval_date": raw_data["retrieval_date"],
        "network_edges": raw_data["network_edges"],
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "msa_results": msa_results,
        "summary_table": merged_df.to_dict(orient="records")
    }

    with open(results_cache, "w") as f:
        json.dump(output, f, indent=2)

    return output


if __name__ == "__main__":
    print("Running MAPK1 pipeline (first run downloads from STRING/UniProt and computes MSAs)...")
    res = run_full_pipeline("MAPK1")
    print(f"Completed! Nodes: {res['num_nodes']}, Edges: {res['num_edges']}")
    df = pd.DataFrame(res["summary_table"])
    print(df.sort_values(by="Degree", ascending=False).to_string(index=False))