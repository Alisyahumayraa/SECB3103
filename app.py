"""SECB3103 - Labs 1 & 2 + Assignment 1: Conservation & Connectivity."""

from collections import Counter
from datetime import datetime
from io import StringIO
import json
import math
import os
import time

from Bio import Entrez, SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import requests
from scipy.stats import spearmanr
import streamlit as st

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

ENTREZ_EMAIL = "alisyahumayraa@graduate.utm.my"
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

MAX_LENGTH = 1000  # residues per sequence (keeps the DP matrix sane)
DEFAULT_SEQ_A = "ACDEFGHIKLMNPQRSTVWY"
DEFAULT_SEQ_B = "ACDFGHIKLMNPQRSAVWY"

GLOBAL = "global"
LOCAL = "local"

PAGE_LAB1 = "Lab 1 - Sequence retriever & analyser"
PAGE_ALIGN = "Lab 2 - Pairwise alignment"
PAGE_ASSIGN1 = "Assignment 1 - Conservation & connectivity"

MOVES = {"diag": "\u2196", "up": "\u2191", "left": "\u2190"}
OFFSET_KEYS = ("matrix_row_offset", "matrix_col_offset")

# Assignment 1 constants
SEED_PROTEINS_BY_DIGIT = {
    "0": "CDK2",
    "1": "PCNA",
    "2": "KRAS",
    "3": "MAPK1",
    "4": "CASP3",
    "5": "SOD1",
    "6": "RAC1",
    "7": "RAD51",
    "8": "BCL2",
    "9": "GSK3B",
}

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

CSS = """
<style>
.aln-wrap {
    max-height: 720px;
    overflow: auto;
    border: 1px solid rgba(128, 128, 128, .35);
    border-radius: 8px;
    padding: 4px;
    width: fit-content;
    max-width: 100%;
}
table.aln-matrix {
    border-collapse: collapse;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    margin: 0;
}
table.aln-matrix th, table.aln-matrix td {
    border: 1px solid rgba(128, 128, 128, .25);
    padding: 2px 6px;
    text-align: right;
    white-space: nowrap;
}
table.aln-matrix th.hdr {
    background: rgba(128, 128, 128, .16);
    font-weight: 600;
    text-align: center;
    line-height: 1.15;
}
table.aln-matrix th.hdr .idx {
    display: block;
    font-size: 9px;
    opacity: .65;
    font-weight: 400;
}
table.aln-matrix td { min-width: 36px; }
table.aln-matrix td .arrow {
    font-size: 11px;
    opacity: .65;
    margin-left: 3px;
}
table.aln-matrix td.path {
    background: rgba(255, 183, 77, .6);
    font-weight: 700;
}
table.aln-matrix td.path .arrow { opacity: .9; }
table.aln-matrix td.start { box-shadow: inset 0 0 0 2px #2e9e5b; }
table.aln-matrix td.end { box-shadow: inset 0 0 0 2px #e53935; }

.aln-seq {
    white-space: pre;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 13px;
    line-height: 1.45;
    overflow-x: auto;
    background: rgba(128, 128, 128, .08);
    padding: 12px 14px;
    border-radius: 8px;
    margin: 0;
}
.aln-seq .match { color: #2e9e5b; font-weight: 700; }
.aln-seq .mismatch { color: #e53935; font-weight: 700; }
.aln-seq .gap { color: #fb8c00; font-weight: 700; }
.aln-seq .mark { color: rgba(128, 128, 128, .9); }
.aln-seq .label { color: rgba(128, 128, 128, .95); font-weight: 700; }

.aln-legend {
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
    font-size: 13px;
    margin: .35rem 0 .6rem 0;
}
.aln-legend .chip {
    display: inline-block;
    width: 12px;
    height: 12px;
    border-radius: 3px;
    margin-right: 6px;
    vertical-align: -1px;
    border: 1px solid rgba(128, 128, 128, .45);
}
</style>
"""

# --------------------------------------------------------------------------- #
# Lab 1 - retrieval and basic analysis
# --------------------------------------------------------------------------- #


@st.cache_data(ttl=86400, show_spinner=False)
def retrieve_data(accession: str) -> dict:
    """Retrieve a protein record from NCBI Entrez and return it as plain data."""
    Entrez.email = ENTREZ_EMAIL
    handle = Entrez.efetch(
        db="protein", id=accession.strip(), rettype="fasta", retmode="text"
    )
    try:
        text = handle.read()
    finally:
        handle.close()

    if not text.startswith(">"):
        raise LookupError(f"No protein record found for '{accession}'.")

    record = SeqIO.read(StringIO(text), "fasta")
    return {
        "accession": record.id,
        "name": record.name,
        "description": record.description,
        "sequence": str(record.seq).upper(),
    }


def get_basic_analysis(sequence):
    """Analyse a protein sequence and return its basic biochemical metrics."""
    seq_str = str(sequence).upper()
    nonstandard = sorted(set(seq_str) - STANDARD_AA)
    standard = "".join(residue for residue in seq_str if residue in STANDARD_AA)

    analysis_outcome = {
        "length": len(seq_str),
        "aa_counts": ProteinAnalysis(seq_str).count_amino_acids() if seq_str else {},
        "molecular_weight": None,
        "isoelectric_point": None,
        "nonstandard": nonstandard,
    }

    if standard:
        seq_analysis = ProteinAnalysis(standard)
        analysis_outcome["molecular_weight"] = seq_analysis.molecular_weight()
        analysis_outcome["isoelectric_point"] = seq_analysis.isoelectric_point()

    return analysis_outcome


# --------------------------------------------------------------------------- #
# Lab 2 - alignment algorithm
# --------------------------------------------------------------------------- #


def clean_sequence(text: str, label: str) -> str:
    """Normalise raw input (remove whitespace, uppercase) and validate residues."""
    sequence = "".join(str(text).split()).upper()
    invalid = sorted(
        {char for char in sequence if not char.isalpha() or not char.isascii()}
    )
    if invalid:
        raise ValueError(
            f"Sequence {label} contains invalid characters: {' '.join(invalid)}. "
            "Use single-letter amino acid codes only."
        )
    return sequence


def align_sequences(
    seq_a, seq_b, match_score, mismatch_score, gap_score, mode=GLOBAL
):
    """Align two sequences with Needleman-Wunsch (global) or Smith-Waterman (local)."""
    a = seq_a.upper()
    b = seq_b.upper()
    n, m = len(a), len(b)

    score = [[0] * (m + 1) for _ in range(n + 1)]
    pointer = [[""] * (m + 1) for _ in range(n + 1)]

    if mode == GLOBAL:
        for i in range(1, n + 1):
            score[i][0] = i * gap_score
            pointer[i][0] = "up"
        for j in range(1, m + 1):
            score[0][j] = j * gap_score
            pointer[0][j] = "left"

    best_score, best_i, best_j = 0, 0, 0

    for i in range(1, n + 1):
        row = score[i]
        previous_row = score[i - 1]
        pointer_row = pointer[i]
        residue_a = a[i - 1]
        for j in range(1, m + 1):
            substitution = match_score if residue_a == b[j - 1] else mismatch_score
            diagonal = previous_row[j - 1] + substitution
            up = previous_row[j] + gap_score
            left = row[j - 1] + gap_score

            if mode == LOCAL:
                if diagonal >= up and diagonal >= left and diagonal > 0:
                    row[j], pointer_row[j] = diagonal, "diag"
                elif up >= left and up > 0:
                    row[j], pointer_row[j] = up, "up"
                elif left > 0:
                    row[j], pointer_row[j] = left, "left"
                else:
                    row[j], pointer_row[j] = 0, ""
                if row[j] > best_score:
                    best_score, best_i, best_j = row[j], i, j
            else:
                if diagonal >= up and diagonal >= left:
                    row[j], pointer_row[j] = diagonal, "diag"
                elif up >= left:
                    row[j], pointer_row[j] = up, "up"
                else:
                    row[j], pointer_row[j] = left, "left"

    if mode == GLOBAL:
        final_score = score[n][m]
        i, j = n, m
    else:
        final_score = best_score
        i, j = best_i, best_j

    path, columns = [], []
    while True:
        if mode == LOCAL and score[i][j] <= 0:
            break
        path.append((i, j))
        move = pointer[i][j]
        if move == "diag":
            columns.append((i, j))
            i, j = i - 1, j - 1
        elif move == "up":
            columns.append((i, 0))
            i -= 1
        elif move == "left":
            columns.append((0, j))
            j -= 1
        else:
            break

    columns.reverse()
    path.reverse()

    aligned_a = "".join(a[ci - 1] if ci else "-" for ci, _ in columns)
    aligned_b = "".join(b[cj - 1] if cj else "-" for _, cj in columns)

    matches = sum(
        1 for ca, cb in zip(aligned_a, aligned_b) if ca == cb and ca != "-"
    )
    gaps = sum(1 for ca, cb in zip(aligned_a, aligned_b) if ca == "-" or cb == "-")
    length = len(aligned_a)
    a_positions = [ci for ci, _ in columns if ci]
    b_positions = [cj for _, cj in columns if cj]

    return {
        "mode": mode,
        "seq_a": a,
        "seq_b": b,
        "score": final_score,
        "score_matrix": score,
        "pointers": pointer,
        "path": path,
        "columns": columns,
        "aligned_a": aligned_a,
        "aligned_b": aligned_b,
        "matches": matches,
        "mismatches": length - matches - gaps,
        "gap_columns": gaps,
        "length": length,
        "identity": (matches / length * 100.0) if length else 0.0,
        "start_a": a_positions[0] if a_positions else 0,
        "end_a": a_positions[-1] if a_positions else 0,
        "start_b": b_positions[0] if b_positions else 0,
        "end_b": b_positions[-1] if b_positions else 0,
        "best_cell": (best_i, best_j),
    }


@st.cache_data(show_spinner=False)
def run_alignment(seq_a, seq_b, match_score, mismatch_score, gap_score, mode):
    """Cached wrapper: keeps reruns (sliders, toggles) instant."""
    return align_sequences(
        seq_a, seq_b, match_score, mismatch_score, gap_score, mode
    )


# --------------------------------------------------------------------------- #
# Lab 2 - rendering helpers
# --------------------------------------------------------------------------- #


def matrix_html(
    result, row_start, row_count, col_start, col_count, show_arrows=True
):
    """Build the score-matrix table as HTML with the backtrace path marked."""
    a, b = result["seq_a"], result["seq_b"]
    score_matrix = result["score_matrix"]
    pointers = result["pointers"]
    path = result["path"]
    path_cells = set(path)
    start_cell = path[0] if path else None
    end_cell = path[-1] if path else None

    def header(label, index):
        return (
            f'<th class="hdr"><span class="res">{label}</span>'
            f'<span class="idx">{index}</span></th>'
        )

    parts = ['<div class="aln-wrap"><table class="aln-matrix"><thead><tr>']
    parts.append(
        '<th class="hdr corner"><span class="res">i \\ j</span>'
        '<span class="idx">\u2013</span></th>'
    )
    for j in range(col_start, col_start + col_count):
        parts.append(header(b[j - 1] if j else "\u2013", j))
    parts.append("</tr></thead><tbody>")

    for i in range(row_start, row_start + row_count):
        parts.append("<tr>")
        parts.append(header(a[i - 1] if i else "\u2013", i))
        for j in range(col_start, col_start + col_count):
            classes = []
            if (i, j) in path_cells:
                classes.append("path")
            if (i, j) == start_cell:
                classes.append("start")
            if (i, j) == end_cell:
                classes.append("end")
            arrow = MOVES.get(pointers[i][j], "") if show_arrows else ""
            parts.append(
                f'<td class="{" ".join(classes)}">{score_matrix[i][j]}'
                f'<span class="arrow">{arrow}</span></td>'
            )
        parts.append("</tr>")

    parts.append("</tbody></table></div>")
    return "".join(parts)


def alignment_html(result, line_width=60):
    """Render the two aligned sequences in monospace blocks with colour classes."""
    aligned_a = result["aligned_a"]
    aligned_b = result["aligned_b"]
    blocks = []

    for start in range(0, len(aligned_a), line_width):
        chunk_a = aligned_a[start : start + line_width]
        chunk_b = aligned_b[start : start + line_width]

        markers = []
        line_a, line_b = [], []
        for residue_a, residue_b in zip(chunk_a, chunk_b):
            if residue_a == "-" or residue_b == "-":
                markers.append('<span class="mark"> </span>')
                line_a.append(f'<span class="gap">{residue_a}</span>')
                line_b.append(f'<span class="gap">{residue_b}</span>')
            elif residue_a == residue_b:
                markers.append('<span class="mark">|</span>')
                line_a.append(f'<span class="match">{residue_a}</span>')
                line_b.append(f'<span class="match">{residue_b}</span>')
            else:
                markers.append('<span class="mark">.</span>')
                line_a.append(f'<span class="mismatch">{residue_a}</span>')
                line_b.append(f'<span class="mismatch">{residue_b}</span>')

        blocks.append(
            '<span class="label">A</span> '
            + "".join(line_a)
            + "\n"
            + '<span class="label"> </span> '
            + "".join(markers)
            + "\n"
            + '<span class="label">B</span> '
            + "".join(line_b)
        )

    return '<div class="aln-seq">' + "\n\n".join(blocks) + "</div>"


def alignment_steps(result):
    """Return the backtrace as table rows (one row per path cell)."""
    path = result["path"]
    a, b = result["seq_a"], result["seq_b"]
    score_matrix = result["score_matrix"]
    rows = []

    for step, (i, j) in enumerate(path):
        if step == 0:
            move, residue_a, residue_b = "start", "\u2013", "\u2013"
            a_pos = b_pos = "\u2013"
        else:
            previous_i, previous_j = path[step - 1]
            delta = (i - previous_i, j - previous_j)
            move = {
                (1, 1): "\u2196 diagonal (match / mismatch)",
                (1, 0): "\u2191 up (gap in B)",
                (0, 1): "\u2190 left (gap in A)",
            }.get(delta, "?")
            residue_a = a[i - 1] if delta[0] else "\u2013"
            residue_b = b[j - 1] if delta[1] else "\u2013"
            a_pos = str(i) if delta[0] else "\u2013"
            b_pos = str(j) if delta[1] else "\u2013"

        rows.append(
            {
                "Step": step + 1,
                "Move into cell": move,
                "Cell (i, j)": f"({i}, {j})",
                "A pos": a_pos,
                "A": residue_a,
                "B pos": b_pos,
                "B": residue_b,
                "Cumulative score": score_matrix[i][j],
            }
        )

    return rows


# --------------------------------------------------------------------------- #
# Assignment 1 - Task 1: Data retrieval & caching
# --------------------------------------------------------------------------- #


def retrieve_ppi_string(
    target_protein: str, score_cutoff: float = 0.7, limit: int = 100
) -> pd.DataFrame:
    """Retrieve human interaction partners from STRING with combined score >= 0.7."""
    url = "https://string-db.org/api/json/interaction_partners"
    params = {
        "identifiers": target_protein,
        "species": 9606,
        "required_score": int(score_cutoff * 1000),
        "limit": limit,
        "caller_identity": "SECB3103_Student_App",
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(1)

    data = response.json()
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df = df[df["score"] >= score_cutoff].reset_index(drop=True)
    return df


def fetch_uniprot_family(gene_name: str) -> dict:
    """Query UniProt REST API for reviewed entries matching exact gene_name."""
    tax_query = " OR ".join(
        [f"taxonomy_id:{tid}" for tid in TARGET_SPECIES.values()]
    )
    query = f"(gene_exact:{gene_name}) AND (reviewed:true) AND ({tax_query})"
    url = "https://rest.uniprot.org/uniprotkb/search"
    params = {
        "query": query,
        "format": "json",
        "fields": "accession,gene_names,organism_id,sequence",
        "size": 50,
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
            if sp_name not in family_seqs:
                seq = entry.get("sequence", {}).get("value", "")
                if seq:
                    family_seqs[sp_name] = seq

    if "human" not in family_seqs:
        return {}
    if len(family_seqs["human"]) > 1000:
        return {}
    if len(family_seqs) < 3:
        return {}

    return family_seqs


def retrieve_network_string(
    protein_list: list, score_cutoff: float = 0.7
) -> pd.DataFrame:
    """Retrieve all pairwise interactions among the 21 selected proteins from STRING."""
    url = "https://string-db.org/api/json/network"
    params = {
        "identifiers": "%0d".join(protein_list),
        "species": 9606,
        "required_score": int(score_cutoff * 1000),
        "caller_identity": "SECB3103_Student_App",
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    time.sleep(1)

    df = pd.DataFrame(response.json())
    if not df.empty:
        df = df[df["score"] >= score_cutoff].reset_index(drop=True)
    return df


def collect_and_cache_data(
    seed_protein: str = "MAPK1", force_refresh: bool = False
) -> dict:
    """Orchestrate Task 1 and save all API responses + retrieval date to disk."""
    cache_file = os.path.join(CACHE_DIR, f"{seed_protein}_dataset.json")
    if os.path.exists(cache_file) and not force_refresh:
        with open(cache_file, "r") as f:
            return json.load(f)

    partners_df = retrieve_ppi_string(seed_protein, score_cutoff=0.7, limit=150)

    families = {}
    seed_fam = fetch_uniprot_family(seed_protein)
    if not seed_fam:
        raise ValueError(
            f"Seed protein {seed_protein} did not meet UniProt filtering criteria."
        )
    families[seed_protein] = seed_fam

    selected_proteins = [seed_protein]
    for _, row in partners_df.iterrows():
        if len(selected_proteins) == 21:
            break
        partner = (
            row["preferredName_B"]
            if row["preferredName_A"] == seed_protein
            else row["preferredName_A"]
        )
        if partner in families:
            continue

        fam = fetch_uniprot_family(partner)
        if fam:
            families[partner] = fam
            selected_proteins.append(partner)

    if len(selected_proteins) < 21:
        raise RuntimeError(
            f"Only found {len(selected_proteins)} valid proteins for {seed_protein}."
        )

    network_df = retrieve_network_string(selected_proteins, score_cutoff=0.7)

    payload = {
        "seed_protein": seed_protein,
        "retrieval_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "proteins": selected_proteins,
        "families": families,
        "network_edges": network_df.to_dict(orient="records"),
    }

    with open(cache_file, "w") as f:
        json.dump(payload, f, indent=2)

    return payload


# --------------------------------------------------------------------------- #
# Assignment 1 - Task 2: Alignment & conservation (from scratch)
# --------------------------------------------------------------------------- #


def needleman_wunsch(
    seq1: str, seq2: str, match: int = 2, mismatch: int = -1, gap: int = -2
) -> tuple[str, str, int]:
    """Custom Needleman-Wunsch global pairwise alignment."""
    n, m = len(seq1), len(seq2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * gap
    for j in range(1, m + 1):
        dp[0][j] = j * gap

    for i in range(1, n + 1):
        s1_char = seq1[i - 1]
        row_prev = dp[i - 1]
        row_curr = dp[i]
        for j in range(1, m + 1):
            diag = row_prev[j - 1] + (
                match if s1_char == seq2[j - 1] else mismatch
            )
            up = row_prev[j] + gap
            left = row_curr[j - 1] + gap
            row_curr[j] = max(diag, up, left)

    aln1, aln2 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and dp[i][j]
            == dp[i - 1][j - 1]
            + (match if seq1[i - 1] == seq2[j - 1] else mismatch)
        ):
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
    """Centre-Star Multiple Sequence Alignment using custom Needleman-Wunsch."""
    k = len(sequences)
    if k == 0:
        return []
    if k == 1:
        return list(sequences)

    pairwise_results = {}
    total_scores = [0] * k

    for i in range(k):
        for j in range(i + 1, k):
            a1, a2, score = needleman_wunsch(sequences[i], sequences[j])
            pairwise_results[(i, j)] = (a1, a2)
            pairwise_results[(j, i)] = (a2, a1)
            total_scores[i] += score
            total_scores[j] += score

    center_idx = max(range(k), key=lambda idx: total_scores[idx])

    aligned_msa = [sequences[center_idx]]
    ordered_indices = [center_idx]

    for idx in range(k):
        if idx == center_idx:
            continue
        center_aln, other_aln = pairwise_results[(center_idx, idx)]

        merged_msa = [[] for _ in range(len(aligned_msa))]
        merged_other = []

        p_msa = 0
        p_pair = 0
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
                    for r in range(len(aligned_msa)):
                        merged_msa[r].append(aligned_msa[r][p_msa])
                    merged_other.append("-")
                    p_msa += 1
                else:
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

    final_msa = [""] * k
    for pos, orig_idx in enumerate(ordered_indices):
        final_msa[orig_idx] = aligned_msa[pos]

    return final_msa


def sp_score(
    alignment: list[str], match: int = 2, mismatch: int = -1, gap: int = -2
) -> int:
    """Compute the Sum-of-Pairs (SP) score of an alignment."""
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
    """Compute Shannon entropy of a single alignment column in bits (log2), ignoring gaps."""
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
    """Return log2(20) - entropy for each column with <= 50% gaps, or None if > 50% gaps."""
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
    """Return mean of (log2(20) - entropy) over columns with at most 50% gaps."""
    col_scores = [s for s in per_column_conservation(alignment) if s is not None]
    if not col_scores:
        return 0.0
    return sum(col_scores) / len(col_scores)


# --------------------------------------------------------------------------- #
# Assignment 1 - Task 3: Network & centrality analysis
# --------------------------------------------------------------------------- #


def generate_network(dataframe: pd.DataFrame) -> nx.Graph:
    """Build and return an undirected weighted NetworkX graph from STRING interactions."""
    G = nx.Graph()
    if dataframe.empty:
        return G
    for _, row in dataframe.iterrows():
        p1 = row["preferredName_A"]
        p2 = row["preferredName_B"]
        score = float(row["score"])
        if p1 != p2:
            if G.has_edge(p1, p2):
                G[p1][p2]["weight"] = max(G[p1][p2]["weight"], score)
            else:
                G.add_edge(p1, p2, weight=score)
    return G


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    """Compute the five centrality measures from Appendix B for every protein."""
    deg = nx.degree_centrality(network_graph)
    btw = nx.betweenness_centrality(network_graph)
    cls = nx.closeness_centrality(network_graph)
    try:
        eig = nx.eigenvector_centrality(network_graph, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eig = nx.eigenvector_centrality_numpy(network_graph)
    pgr = nx.pagerank(network_graph)

    records = []
    for node in network_graph.nodes():
        records.append(
            {
                "Protein": node,
                "Degree": deg[node],
                "Betweenness": btw[node],
                "Closeness": cls[node],
                "Eigenvector": eig[node],
                "PageRank": pgr[node],
            }
        )
    return pd.DataFrame(records)


@st.cache_data(show_spinner=False)
def run_full_pipeline(
    seed_protein: str = "MAPK1", force_recompute: bool = False
) -> dict:
    """Run Tasks 1–3, validate lecture unit tests, and cache MSAs and scores."""
    assert sp_score(["GA-TT", "GACTT", "GA-TA"]) == 14, "SP score check failed!"
    assert math.isclose(column_entropy("KKVE"), 1.5), "Column entropy check failed!"

    results_cache = os.path.join(CACHE_DIR, f"{seed_protein}_results.json")
    if os.path.exists(results_cache) and not force_recompute:
        with open(results_cache, "r") as f:
            return json.load(f)

    raw_data = collect_and_cache_data(
        seed_protein, force_refresh=force_recompute
    )
    proteins = raw_data["proteins"]
    families = raw_data["families"]
    edges_df = pd.DataFrame(raw_data["network_edges"])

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
            "per_column_conservation": col_scores,
        }
        conservation_records.append(
            {
                "Protein": prot,
                "Species_Count": len(species_names),
                "Alignment_Length": len(aligned_seqs[0]),
                "Conservation": c_score,
            }
        )

    G = generate_network(edges_df)
    for prot in proteins:
        if prot not in G:
            G.add_node(prot)

    cent_df = get_centralities(G)
    cons_df = pd.DataFrame(conservation_records)
    merged_df = pd.merge(cons_df, cent_df, on="Protein")

    output = {
        "seed_protein": seed_protein,
        "retrieval_date": raw_data["retrieval_date"],
        "proteins": proteins,
        "network_edges": raw_data["network_edges"],
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "msa_results": msa_results,
        "summary_table": merged_df.to_dict(orient="records"),
    }

    with open(results_cache, "w") as f:
        json.dump(output, f, indent=2)

    return output


# --------------------------------------------------------------------------- #
# Assignment 1 - Rendering helpers
# --------------------------------------------------------------------------- #


def msa_html(
    species_list: list[str], aligned_seqs: list[str], line_width: int = 70
) -> str:
    """Render a multiple sequence alignment with conserved/variable/gap colouring."""
    if not aligned_seqs:
        return ""
    aln_len = len(aligned_seqs[0])
    num_seqs = len(aligned_seqs)
    max_label = max(len(sp) for sp in species_list)
    blocks = []

    for start in range(0, aln_len, line_width):
        end = min(start + line_width, aln_len)
        header = (
            f'<span class="label">{"Position".ljust(max_label)}</span> '
            f'<span class="mark">{start + 1} .. {end}</span>'
        )
        lines = [header]

        for sp, seq in zip(species_list, aligned_seqs):
            chunk = seq[start:end]
            styled_chars = []
            for offset, ch in enumerate(chunk):
                col_idx = start + offset
                col_residues = [
                    s[col_idx] for s in aligned_seqs if s[col_idx] != "-"
                ]
                if ch == "-":
                    styled_chars.append('<span class="gap">-</span>')
                elif (
                    col_residues
                    and len(set(col_residues)) == 1
                    and len(col_residues) == num_seqs
                ):
                    styled_chars.append(f'<span class="match">{ch}</span>')
                elif (
                    col_residues
                    and Counter(col_residues).most_common(1)[0][1]
                    / len(col_residues)
                    >= 0.7
                ):
                    styled_chars.append(f'<span class="mismatch">{ch}</span>')
                else:
                    styled_chars.append(ch)
            lines.append(
                f'<span class="label">{sp.ljust(max_label)}</span> '
                + "".join(styled_chars)
            )
        blocks.append("\n".join(lines))

    return '<div class="aln-seq">' + "\n\n".join(blocks) + "</div>"


def draw_ppi_network(G: nx.Graph, seed_protein: str, summary_df: pd.DataFrame):
    """Draw the PPI network using Matplotlib and NetworkX."""
    fig, ax = plt.subplots(figsize=(9, 6.5))
    pos = nx.spring_layout(G, seed=42, k=0.75)

    cons_map = dict(zip(summary_df["Protein"], summary_df["Conservation"]))
    deg_map = dict(nx.degree(G))

    node_sizes = [350 + deg_map.get(n, 0) * 65 for n in G.nodes()]
    node_colors = [cons_map.get(n, 2.0) for n in G.nodes()]

    weights = [G[u][v].get("weight", 0.7) for u, v in G.edges()]
    edge_widths = [0.6 + (w - 0.7) * 6.0 for w in weights]

    nx.draw_networkx_edges(
        G, pos, ax=ax, width=edge_widths, alpha=0.35, edge_color="#64748b"
    )
    nodes = nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        cmap=plt.cm.YlGnBu,
        edgecolors=[
            "#e53935" if n == seed_protein else "#1e293b" for n in G.nodes()
        ],
        linewidths=[2.6 if n == seed_protein else 1.1 for n in G.nodes()],
    )
    nx.draw_networkx_labels(
        G, pos, ax=ax, font_size=8.5, font_weight="bold", font_color="#0f172a"
    )

    cbar = plt.colorbar(nodes, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("Mean Conservation Score (bits)", fontsize=9)

    ax.set_title(
        f"STRING Human PPI Network around {seed_protein} (score >= 0.70)\n"
        "Node size = Degree | Node colour = Conservation | Red border = Seed protein",
        fontsize=10.5,
    )
    ax.axis("off")
    plt.tight_layout()
    return fig


def build_interpretation(corr_df: pd.DataFrame, seed: str, n: int) -> str:
    """Write the answer (<= 200 words) from the actual Spearman results."""
    sig = corr_df[corr_df["p-value"] < 0.05]
    pos = sig[sig["Spearman rho"] > 0]["Centrality Measure"].tolist()
    neg = sig[sig["Spearman rho"] < 0]["Centrality Measure"].tolist()
    best_index = int(corr_df["Spearman rho"].abs().to_numpy().argmax())
    best = corr_df.iloc[best_index]
    best_txt = (
        f"The strongest association is with {best['Centrality Measure']} "
        f"(\u03c1 = {best['Spearman rho']:.2f}, p = {best['p-value']:.3f})."
    )

    if pos and not neg:
        verdict = (
            f"**Yes, partly.** In this {seed}-centred network of {n} proteins, "
            f"conservation rises significantly with {', '.join(pos)} (p < 0.05). "
            f"{best_txt}"
        )
    elif neg and not pos:
        verdict = (
            f"**No, the opposite.** Conservation falls significantly with "
            f"{', '.join(neg)} (p < 0.05), so better-connected proteins here are "
            f"less conserved. {best_txt}"
        )
    elif pos and neg:
        verdict = (
            f"**Mixed.** Conservation rises with {', '.join(pos)} but falls with "
            f"{', '.join(neg)} (p < 0.05), so the answer depends on which "
            f"centrality is used. {best_txt}"
        )
    else:
        verdict = (
            f"**No clear evidence.** In this {seed}-centred network of {n} proteins, "
            f"none of the five centralities correlates significantly with "
            f"conservation (all p \u2265 0.05). {best_txt} With so few proteins, "
            f"a weak real effect could be missed."
        )

    return (
        f"{verdict}\n\n"
        "**Two reasons this may not hold in general:**\n"
        "1. **Small, seed-biased network:** the 21 proteins are the top STRING "
        "partners of one seed, so centralities describe this neighbourhood, not "
        "the whole interactome.\n"
        "2. **Study bias and averaging:** well-studied proteins get more STRING "
        "edges, and a mean over the whole sequence hides strongly conserved "
        "domains inside weakly conserved regions."
    )


def render_assignment1():
    """Assignment 1 page: Conservation vs. Network Connectivity."""
    st.title("Assignment 1: Are Well-Connected Proteins Well Conserved?")
    st.caption(
        "Integrating STRING PPI networks, UniProt orthologue families, Centre-Star MSA, "
        "Shannon entropy conservation, and NetworkX centralities."
    )

    with st.container(border=True):
        col_seed, col_custom, col_refresh = st.columns([2, 2, 1])
        seed_choice = col_seed.selectbox(
            "Seed protein (by matric last digit)",
            options=list(SEED_PROTEINS_BY_DIGIT.values()),
            index=3,  # Default: MAPK1 (digit 3)
            help="Digit 0: CDK2, 1: PCNA, 2: KRAS, 3: MAPK1, 4: CASP3, 5: SOD1, 6: RAC1, 7: RAD51, 8: BCL2, 9: GSK3B",
        )
        custom_seed = col_custom.text_input(
            "Or enter custom human gene symbol",
            value="",
            placeholder="e.g. TP53",
        )
        force_refresh = col_refresh.checkbox(
            "Force API refresh",
            value=False,
            help="Bypass local disk cache and re-download from STRING and UniProt.",
        )
        run_btn = st.button("Load / Run Pipeline", type="primary")

    active_seed = (
        custom_seed.strip().upper() if custom_seed.strip() else seed_choice
    )

    if run_btn:
        if force_refresh:
            run_full_pipeline.clear()
        st.session_state["a1_seed"] = active_seed
        st.session_state["a1_force"] = force_refresh

    target_seed = st.session_state.get("a1_seed", active_seed)
    do_force = st.session_state.pop("a1_force", False)

    with st.spinner(
        f"Running pipeline for {target_seed} (uses disk cache if already retrieved)..."
    ):
        try:
            results = run_full_pipeline(target_seed, force_recompute=do_force)
        except Exception as err:
            st.error(f"Pipeline error for '{target_seed}': {err}")
            return

    summary_df = pd.DataFrame(results["summary_table"])
    edges_df = pd.DataFrame(results["network_edges"])
    G = generate_network(edges_df)
    for prot in results["proteins"]:
        if prot not in G:
            G.add_node(prot)

    st.success(
        f"Dataset ready for **{results['seed_protein']}** "
        f"(Retrieved on `{results['retrieval_date']}` | Cached in `{CACHE_DIR}/`)."
    )

    # ----------------------------------------------------------------------- #
    # Task 5.1: PPI Data Information
    # ----------------------------------------------------------------------- #
    st.markdown("---")
    st.subheader("1. PPI Network Data & Topology")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Seed Protein", results["seed_protein"])
    m2.metric("Nodes (Proteins)", results["num_nodes"])
    m3.metric("Edges (Interactions >= 0.7)", results["num_edges"])
    density = nx.density(G) if results["num_nodes"] > 1 else 0.0
    m4.metric("Network Density", f"{density:.3f}")

    net_left, net_right = st.columns([1.25, 1])
    with net_left:
        fig_net = draw_ppi_network(G, results["seed_protein"], summary_df)
        st.pyplot(fig_net)
        plt.close(fig_net)

    with net_right:
        st.markdown("**STRING Interaction Table (Combined Score >= 0.70)**")
        if not edges_df.empty:
            display_cols = [
                c
                for c in [
                    "preferredName_A",
                    "preferredName_B",
                    "score",
                    "escore",
                    "dscore",
                    "tscore",
                ]
                if c in edges_df.columns
            ]
            st.dataframe(
                edges_df[display_cols].sort_values(
                    by="score", ascending=False
                ),
                use_container_width=True,
                height=440,
                hide_index=True,
            )
        else:
            st.info("No edges found above the 0.70 cut-off.")

    # ----------------------------------------------------------------------- #
    # Task 5.2: Centrality Measures
    # ----------------------------------------------------------------------- #
    st.markdown("---")
    st.subheader("2. Network Centrality Measures")
    st.caption(
        "Five topological centrality metrics computed with NetworkX across the 21-protein subnetwork."
    )

    cent_cols = [
        "Protein",
        "Degree",
        "Betweenness",
        "Closeness",
        "Eigenvector",
        "PageRank",
    ]
    cent_only_df = summary_df[cent_cols].sort_values(
        by="Degree", ascending=False
    )

    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.dataframe(
            cent_only_df.style.format(
                {
                    "Degree": "{:.3f}",
                    "Betweenness": "{:.3f}",
                    "Closeness": "{:.3f}",
                    "Eigenvector": "{:.3f}",
                    "PageRank": "{:.4f}",
                }
            ),
            use_container_width=True,
            height=410,
            hide_index=True,
        )

    with c_right:
        selected_metric = st.selectbox(
            "Compare proteins by centrality metric",
            options=[
                "Degree",
                "Betweenness",
                "Closeness",
                "Eigenvector",
                "PageRank",
            ],
            index=0,
        )
        chart_df = cent_only_df[["Protein", selected_metric]].sort_values(
            by=selected_metric, ascending=False
        )
        st.bar_chart(
            chart_df,
            x="Protein",
            y=selected_metric,
            height=330,
        )

    with st.expander("How to interpret each centrality measure", expanded=False):
        st.markdown(
            "- **Degree:** Fraction of network partners directly connected to the protein (identifies local hubs).\n"
            "- **Betweenness:** Fraction of shortest paths passing through the protein (identifies bottleneck bridges between modules).\n"
            "- **Closeness:** Inverse average shortest-path distance to all other nodes (identifies fast signal spreaders).\n"
            "- **Eigenvector:** Influence weighted by how well-connected a protein's neighbours are.\n"
            "- **PageRank:** Stationary random-walk importance combining link count and neighbour prestige."
        )

    # ----------------------------------------------------------------------- #
    # Task 5.3: Conservation & Multiple Sequence Alignment
    # ----------------------------------------------------------------------- #
    st.markdown("---")
    st.subheader("3. Orthologue Family Conservation & MSA")

    selected_prot = st.selectbox(
        "Select a protein family to inspect alignment and conservation",
        options=results["proteins"],
        index=0,
    )
    prot_msa = results["msa_results"][selected_prot]

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Species Aligned", len(prot_msa["species"]))
    p2.metric("Alignment Length", f"{len(prot_msa['aligned_sequences'][0])} aa")
    p3.metric("Sum-of-Pairs (SP) Score", f"{prot_msa['sp_score']:,}")
    p4.metric(
        "Mean Conservation",
        f"{prot_msa['conservation_score']:.3f} bits",
    )

    st.markdown(
        "**Per-Column Conservation Profile (`log2(20) - H`, columns with <= 50% gaps)**"
    )
    col_scores = prot_msa["per_column_conservation"]
    profile_df = pd.DataFrame(
        {
            "Alignment Column": list(range(1, len(col_scores) + 1)),
            "Conservation (bits)": [
                s if s is not None else 0.0 for s in col_scores
            ],
        }
    )
    st.bar_chart(
        profile_df,
        x="Alignment Column",
        y="Conservation (bits)",
        height=230,
    )

    with st.expander(
        f"View Centre-Star Multiple Sequence Alignment for {selected_prot} "
        f"({', '.join(prot_msa['species'])})",
        expanded=True,
    ):
        st.markdown(
            '<div class="aln-legend">'
            '<span><span class="chip" style="background:#2e9e5b"></span>100% conserved across all species</span>'
            '<span><span class="chip" style="background:#e53935"></span>>= 70% majority residue</span>'
            '<span><span class="chip" style="background:#fb8c00"></span>gap (-)</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            msa_html(prot_msa["species"], prot_msa["aligned_sequences"]),
            unsafe_allow_html=True,
        )

    # ----------------------------------------------------------------------- #
    # Task 5.4: Correlation Analysis & Biological Interpretation
    # ----------------------------------------------------------------------- #
    st.markdown("---")
    st.subheader("4. Analysis & Biological Interpretation")

    centrality_names = [
        "Degree",
        "Betweenness",
        "Closeness",
        "Eigenvector",
        "PageRank",
    ]
    corr_rows = []
    for metric in centrality_names:
        res = spearmanr(summary_df[metric], summary_df["Conservation"])
        rho_val = float(res.statistic)  # type: ignore[arg-type]
        p_val = float(res.pvalue)  # type: ignore[arg-type]
        if math.isnan(rho_val):
            rho_val = 0.0
        if math.isnan(p_val):
            p_val = 1.0
        corr_rows.append(
            {
                "Centrality Measure": metric,
                "Spearman rho": rho_val,
                "p-value": p_val,
                "Significant (p < 0.05)": "Yes" if p_val < 0.05 else "No",
            }
        )
    corr_df = pd.DataFrame(corr_rows)

    an_left, an_right = st.columns([1.15, 1])
    with an_left:
        scatter_metric = st.selectbox(
            "Select centrality measure for scatter plot (x-axis)",
            options=centrality_names,
            index=0,
            key="scatter_cent_choice",
        )
        fig_sc, ax_sc = plt.subplots(figsize=(6.5, 4.5))
        ax_sc.scatter(
            summary_df[scatter_metric],
            summary_df["Conservation"],
            c="#0284c7",
            s=65,
            alpha=0.85,
            edgecolors="#0f172a",
        )
        for _, row in summary_df.iterrows():
            ax_sc.annotate(
                row["Protein"],
                (row[scatter_metric], row["Conservation"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
                color="#1e293b",
            )
        ax_sc.set_xlabel(f"{scatter_metric} Centrality", fontsize=10)
        ax_sc.set_ylabel("Mean Conservation Score (bits)", fontsize=10)
        ax_sc.set_title(
            f"Sequence Conservation vs. {scatter_metric} Centrality (n = {len(summary_df)})",
            fontsize=10.5,
        )
        ax_sc.grid(True, linestyle="--", alpha=0.35)
        plt.tight_layout()
        st.pyplot(fig_sc)
        plt.close(fig_sc)

    with an_right:
        st.markdown("**Spearman Rank Correlation Across All Five Centralities**")
        st.dataframe(
            corr_df.style.format(
                {"Spearman rho": "{:.3f}", "p-value": "{:.4f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**Answer to the Biologist's Question**")
        st.info(
            build_interpretation(corr_df, results["seed_protein"], len(summary_df))
        )


# --------------------------------------------------------------------------- #
# Lab 1 page
# --------------------------------------------------------------------------- #


def render_lab1():
    """Lab 1 page: retrieve a protein by accession and analyse it."""
    st.title("Lab 1: Protein Sequence Retriever & Analyzer")
    st.caption(
        "Integrated into Lab 2 - any retrieved sequence can be sent straight to the aligner."
    )

    with st.form("lab1_form"):
        st.subheader("Input parameters")
        accession = st.text_input(
            "Enter UniProt / NCBI Protein ID:",
            value="P04637",
            key="lab1_accession",
            help="Example: P04637 (human p53).",
        )
        retrieve_btn = st.form_submit_button("Retrieve & analyze", type="primary")
        st.caption(
            "1. Enter a valid UniProt / NCBI accession ID.  2. Click Retrieve & analyze. "
            "3. Review the metrics and composition below."
        )

    if retrieve_btn:
        if not accession.strip():
            st.session_state["lab1_error"] = (
                "Please enter a valid UniProt / NCBI Protein ID."
            )
            st.session_state.pop("lab1_record", None)
        else:
            with st.spinner(
                f"Fetching protein record `{accession.strip()}` from NCBI Entrez..."
            ):
                try:
                    record = retrieve_data(accession.strip())
                except LookupError as error:
                    record = None
                    st.session_state["lab1_error"] = str(error)
                except Exception as error:
                    record = None
                    st.session_state["lab1_error"] = (
                        f"Could not retrieve '{accession.strip()}': {error}"
                    )
                else:
                    st.session_state.pop("lab1_error", None)

            if record:
                st.session_state["lab1_record"] = record
                st.session_state["lab1_error"] = None

    if st.session_state.get("lab1_error"):
        st.error(st.session_state["lab1_error"])

    record = st.session_state.get("lab1_record")
    if not record:
        st.info(
            "No record retrieved yet. Enter an accession ID above to begin."
        )
        return

    st.success("Sequence successfully retrieved!")

    st.subheader("Basic protein information")
    info_left, info_right = st.columns(2)
    with info_left:
        st.markdown(f"**ID / Name:** `{record['name']}`")
        st.markdown(f"**Accession ID:** `{record['accession']}`")
    with info_right:
        st.markdown(f"**Description:** {record['description']}")

    with st.spinner("Computing sequence metrics..."):
        analysis = get_basic_analysis(record["sequence"])

    st.subheader("Basic sequence analysis")
    metric_1, metric_2, metric_3 = st.columns(3)
    metric_1.metric("Sequence length", f"{analysis['length']} aa")
    metric_2.metric(
        "Molecular weight",
        f"{analysis['molecular_weight']:.2f} Da"
        if analysis["molecular_weight"]
        else "n/a",
    )
    metric_3.metric(
        "Isoelectric point (pI)",
        f"{analysis['isoelectric_point']:.2f}"
        if analysis["isoelectric_point"]
        else "n/a",
    )
    if analysis["nonstandard"]:
        st.warning(
            "Non-standard residue(s) found: "
            + ", ".join(analysis["nonstandard"])
            + ". Molecular weight and pI are computed from the standard residues only."
        )

    with st.expander("View raw protein sequence (FASTA)", expanded=True):
        st.code(record["sequence"], language="text")

    st.subheader("Amino acid composition")
    aa_counts = analysis["aa_counts"]
    composition_left, composition_right = st.columns([1, 2])
    with composition_left:
        st.dataframe(
            {
                "Amino acid": list(aa_counts.keys()),
                "Count": list(aa_counts.values()),
            },
            use_container_width=True,
            height=300,
            hide_index=True,
        )
    with composition_right:
        st.caption("Residue counts across the sequence")
        st.bar_chart(
            {
                "Amino acid": list(aa_counts.keys()),
                "Count": list(aa_counts.values()),
            },
            x="Amino acid",
            y="Count",
            height=300,
        )

    st.markdown("---")
    st.subheader("Continue in Lab 2")
    st.caption(
        "Send this protein straight into the aligner as sequence A or B."
    )
    send_a, send_b = st.columns(2)
    if send_a.button("Use as sequence A", key="send_as_a"):
        st.session_state["_pending_a"] = record["sequence"]
        st.session_state["_pending_run"] = True
        st.session_state["_goto_alignment"] = True
        st.rerun()
    if send_b.button("Use as sequence B", key="send_as_b"):
        st.session_state["_pending_b"] = record["sequence"]
        st.session_state["_pending_run"] = True
        st.session_state["_goto_alignment"] = True
        st.rerun()


# --------------------------------------------------------------------------- #
# Lab 2 page
# --------------------------------------------------------------------------- #


def render_legend():
    """Colour key for the aligned-sequence view and the matrix."""
    st.markdown(
        '<div class="aln-legend">'
        '<span><span class="chip" style="background:#2e9e5b"></span>match</span>'
        '<span><span class="chip" style="background:#e53935"></span>mismatch</span>'
        '<span><span class="chip" style="background:#fb8c00"></span>gap</span>'
        '<span><span class="chip" style="background:rgba(255,183,77,.6)"></span>backtrace cell</span>'
        '<span><span class="chip" style="background:transparent;box-shadow:inset 0 0 0 2px #2e9e5b"></span>alignment start</span>'
        '<span><span class="chip" style="background:transparent;box-shadow:inset 0 0 0 2px #e53935"></span>alignment end</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_result(result):
    """Show score, aligned sequences, matrix and backtrace for one alignment."""
    mode = result["mode"]
    st.markdown("---")
    st.subheader("Alignment result")
    st.caption(
        f"{'Global (Needleman-Wunsch)' if mode == GLOBAL else 'Local (Smith-Waterman)'} alignment "
        f"of A ({len(result['seq_a'])} aa) and B ({len(result['seq_b'])} aa)."
    )

    if mode == LOCAL and result["score"] == 0:
        st.info(
            "No local alignment scores above zero with these parameters, so the optimal "
            "local alignment is empty (score 0). Try a higher match score or a softer "
            "mismatch / gap penalty."
        )
    else:
        score_col, length_col, identity_col, gap_col = st.columns(4)
        score_col.metric("Alignment score", result["score"])
        length_col.metric("Aligned columns", result["length"])
        identity_col.metric("Identity", f"{result['identity']:.1f}%")
        gap_col.metric("Gap columns", result["gap_columns"])

        if mode == LOCAL:
            st.caption(
                f"Aligned region: A {result['start_a']}-{result['end_a']}, "
                f"B {result['start_b']}-{result['end_b']} (1-based, inclusive). "
                "Residues outside this region are unaligned and not shown."
            )

        st.markdown("**Aligned sequences**")
        render_legend()
        st.markdown(alignment_html(result), unsafe_allow_html=True)

    st.markdown("**Score matrix with backtrace path**")
    st.caption(
        "Each cell shows F(i, j) and the stored pointer (↖ diagonal, ↑ up, ← left)."
    )

    row_total = len(result["score_matrix"])
    col_total = len(result["score_matrix"][0])
    window = 61

    if row_total > window or col_total > window:
        end_i, end_j = (
            result["path"][-1]
            if result["path"]
            else (row_total - 1, col_total - 1)
        )
        max_row = max(0, row_total - window)
        max_col = max(0, col_total - window)
        default_row = min(max(0, end_i - window // 2), max_row)
        default_col = min(max(0, end_j - window // 2), max_col)

        row_start, col_start = 0, 0
        if max_row > 0 and max_col > 0:
            offset_row, offset_col = st.columns(2)
            row_start = offset_row.slider(
                "Matrix row offset",
                0,
                max_row,
                default_row,
                key="matrix_row_offset",
            )
            col_start = offset_col.slider(
                "Matrix column offset",
                0,
                max_col,
                default_col,
                key="matrix_col_offset",
            )
        elif max_row > 0:
            row_start = st.slider(
                "Matrix row offset",
                0,
                max_row,
                default_row,
                key="matrix_row_offset",
            )
        elif max_col > 0:
            col_start = st.slider(
                "Matrix column offset",
                0,
                max_col,
                default_col,
                key="matrix_col_offset",
            )
        row_count = min(window, row_total - row_start)
        col_count = min(window, col_total - col_start)
        st.caption(
            f"Showing rows {row_start}-{row_start + row_count - 1} of 0-{row_total - 1} "
            f"and columns {col_start}-{col_start + col_count - 1} of 0-{col_total - 1} "
            f"(full matrix: {row_total} x {col_total} cells)."
        )
    else:
        row_start, row_count = 0, row_total
        col_start, col_count = 0, col_total

    show_arrows = st.toggle(
        "Show traceback arrows", value=True, key="show_arrows"
    )
    st.markdown(
        matrix_html(
            result, row_start, row_count, col_start, col_count, show_arrows
        ),
        unsafe_allow_html=True,
    )

    with st.expander(
        "Backtrace path, step by step", expanded=result["length"] <= 30
    ):
        if not result["path"]:
            st.write(
                "The score matrix has no traceback path (empty local alignment)."
            )
        else:
            st.dataframe(
                alignment_steps(result),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                f"{len(result['path'])} matrix cells on the path, from "
                f"{result['path'][0]} to {result['path'][-1]} (i, j)."
            )


def render_lab2():
    """Lab 2 page: inputs, scoring parameters and the alignment output."""
    st.title("Lab 2: Pairwise Sequence Alignment")
    st.caption(
        "Needleman-Wunsch (global) and Smith-Waterman (local), implemented from "
        "scratch with a linear gap penalty."
    )

    st.session_state.setdefault("seq_a_input", DEFAULT_SEQ_A)
    st.session_state.setdefault("seq_b_input", DEFAULT_SEQ_B)
    st.session_state.setdefault("align_mode_label", "Global (Needleman-Wunsch)")

    with st.form("align_form"):
        st.subheader("Input sequences")
        input_a, input_b = st.columns(2)
        seq_a_raw = input_a.text_area(
            "Sequence A (single-letter amino acid codes)",
            height=140,
            key="seq_a_input",
        )
        seq_b_raw = input_b.text_area(
            "Sequence B (single-letter amino acid codes)",
            height=140,
            key="seq_b_input",
        )

        st.subheader("Alignment parameters")
        mode_col, match_col, mismatch_col, gap_col = st.columns(4)
        mode_label = mode_col.radio(
            "Alignment type",
            ["Global (Needleman-Wunsch)", "Local (Smith-Waterman)"],
            key="align_mode_label",
        )
        match_score = match_col.number_input(
            "Match score", value=2, step=1, key="match_score"
        )
        mismatch_score = mismatch_col.number_input(
            "Mismatch score", value=-1, step=1, key="mismatch_score"
        )
        gap_score = gap_col.number_input(
            "Gap score (per column)", value=-2, step=1, key="gap_score"
        )
        submitted = st.form_submit_button("Run alignment", type="primary")

    mode = GLOBAL if mode_label.startswith("Global") else LOCAL

    if submitted or st.session_state.pop("_pending_run", False):
        st.session_state["alignment_job"] = {
            "seq_a": seq_a_raw,
            "seq_b": seq_b_raw,
            "match": int(match_score),
            "mismatch": int(mismatch_score),
            "gap": int(gap_score),
            "mode": mode,
        }
        for key in OFFSET_KEYS:
            st.session_state.pop(key, None)
        st.session_state.pop("show_arrows", None)

    job = st.session_state.get("alignment_job")
    if not job:
        st.info(
            "Enter two sequences, set the scoring parameters and press Run alignment."
        )
        return

    st.caption(
        f"Parameters used - {job['mode']} alignment, match {job['match']}, "
        f"mismatch {job['mismatch']}, gap {job['gap']}."
    )

    try:
        seq_a = clean_sequence(job["seq_a"], "A")
        seq_b = clean_sequence(job["seq_b"], "B")
    except ValueError as error:
        st.error(str(error))
        return

    if not seq_a or not seq_b:
        st.warning(
            "Both sequences are required before an alignment can be computed."
        )
        return

    if len(seq_a) > MAX_LENGTH or len(seq_b) > MAX_LENGTH:
        st.error(
            f"Sequences longer than {MAX_LENGTH} residues are rejected to keep the "
            f"dynamic-programming matrix responsive (A: {len(seq_a)}, B: {len(seq_b)})."
        )
        return

    if job["gap"] >= 0:
        st.warning(
            "A non-negative gap score rewards gaps, so the optimal alignment degenerates "
            "into gap padding. A negative gap score (e.g. -2) is the usual choice."
        )

    with st.spinner("Filling the score matrix..."):
        result = run_alignment(
            seq_a, seq_b, job["match"], job["mismatch"], job["gap"], job["mode"]
        )

    render_result(result)


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #


def main():
    """Configure the page, draw the sidebar and dispatch to the active page."""
    st.set_page_config(
        page_title="SECB3103 Bioinformatics App",
        page_icon="\U0001F9EC",
        layout="wide",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    if st.session_state.pop("_goto_alignment", False):
        st.session_state["nav_page"] = PAGE_ALIGN
    for widget_key, pending_key in (
        ("seq_a_input", "_pending_a"),
        ("seq_b_input", "_pending_b"),
    ):
        pending_value = st.session_state.pop(pending_key, None)
        if pending_value is not None:
            st.session_state[widget_key] = pending_value

    with st.sidebar:
        st.title("SECB3103")
        page = st.radio(
            "Navigation",
            [PAGE_LAB1, PAGE_ALIGN, PAGE_ASSIGN1],
            key="nav_page",
        )
        st.markdown("---")
        with st.expander("Scoring & Pipeline Notes", expanded=False):
            st.markdown(
                "**Lab 2 Scoring:**\n"
                "`F(i,j) = max(F(i-1,j-1)+s, F(i-1,j)+g, F(i,j-1)+g)` (Global) "
                "with a `0` floor for Local.\n\n"
                "**Assignment 1 Pipeline:**\n"
                "STRING human PPIs (score >= 0.7) + UniProt reviewed orthologues "
                "(>= 3 of 8 target species, human <= 1000 aa), Centre-Star MSA, "
                "Shannon entropy conservation (`log2(20) - H`), and NetworkX centralities."
            )
        st.caption(
            "Lab 1: NCBI Entrez + ProtParam.\n"
            "Lab 2: Pairwise alignment.\n"
            "Assignment 1: PPI network & conservation."
        )

    if page == PAGE_LAB1:
        render_lab1()
    elif page == PAGE_ALIGN:
        render_lab2()
    else:
        render_assignment1()


if __name__ == "__main__":
    main()