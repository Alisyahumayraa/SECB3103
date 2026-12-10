
"""SECB3103 - Lab 2: Pairwise sequence alignment (global and local).
"""

from io import StringIO

import streamlit as st
from Bio import Entrez, SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

ENTREZ_EMAIL = "alisyahumayraa@graduate.utm.my"
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

MAX_LENGTH = 1000          # residues per sequence (keeps the DP matrix sane)
DEFAULT_SEQ_A = "ACDEFGHIKLMNPQRSTVWY"
DEFAULT_SEQ_B = "ACDFGHIKLMNPQRSAVWY"

GLOBAL = "global"
LOCAL = "local"

PAGE_LAB1 = "Lab 1 - Sequence retriever & analyser"
PAGE_ALIGN = "Lab 2 - Pairwise alignment"

MOVES = {"diag": "\u2196", "up": "\u2191", "left": "\u2190"}
OFFSET_KEYS = ("matrix_row_offset", "matrix_col_offset")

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
    font-size: 14px;
    line-height: 1.5;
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
    """Retrieve a protein record from NCBI Entrez and return it as plain data.

    Parameters:
        accession (str): UniProt / NCBI protein ID (e.g. 'P04637').

    Returns:
        dict: accession, name, description and uppercase sequence.

    Raises:
        LookupError: if NCBI returns nothing that looks like a FASTA record.
        Exception:  any network / parsing error from Biopython.
    """
    Entrez.email = ENTREZ_EMAIL
    handle = Entrez.efetch(db="protein", id=accession.strip(), rettype="fasta", retmode="text")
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
    """Analyse a protein sequence and return its basic biochemical metrics.

    Non-standard residues (X, B, Z, U, ...) are reported separately: ProtParam
    raises ValueError on 'X', which real RefSeq/TrEMBL records contain, so the
    mass and pI are computed on the standard residues only.

    Parameters:
        sequence (str or Seq): protein amino acid sequence.

    Returns:
        dict: length, aa_counts, molecular_weight, isoelectric_point and the
              sorted list of non-standard residues found.
    """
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
    """Normalise raw input (remove whitespace, uppercase) and validate residues.

    Parameters:
        text (str): raw sequence typed or pasted by the user.
        label (str): 'A' or 'B', used in the error message.

    Returns:
        str: cleaned sequence.

    Raises:
        ValueError: if the input contains anything that is not a letter.
    """
    sequence = "".join(str(text).split()).upper()
    invalid = sorted({char for char in sequence if not char.isalpha() or not char.isascii()})
    if invalid:
        raise ValueError(
            f"Sequence {label} contains invalid characters: {' '.join(invalid)}. "
            "Use single-letter amino acid codes only."
        )
    return sequence


def align_sequences(seq_a, seq_b, match_score, mismatch_score, gap_score, mode=GLOBAL):
    """Align two sequences with Needleman-Wunsch (global) or Smith-Waterman (local).

    Recurrence, filled row by row:
        diagonal = F(i-1, j-1) + (match if A[i] == B[j] else mismatch)
        up       = F(i-1, j) + gap
        left     = F(i, j-1) + gap
        F(i, j)  = max(diagonal, up, left)                [global]
                   max(0, diagonal, up, left)             [local]

    Tie-break (documented, applied everywhere): diagonal > up > left. For the
    local variant a cell is only restarted when none of the three moves scores
    above zero, and the first highest cell in row-major order is used.

    The traceback follows the pointer that was stored while filling each cell,
    so the per-column scores always add up to the reported score.

    Parameters:
        seq_a (str): first sequence.
        seq_b (str): second sequence.
        match_score (int): score for an identical residue pair.
        mismatch_score (int): score for a differing residue pair.
        gap_score (int): linear penalty for one gap column (normally negative).
        mode (str): 'global' or 'local'.

    Returns:
        dict: score, score matrix, pointer matrix, backtrace path (start -> end),
              aligned strings, match/gap counts, identity and the 1-based
              coordinates of the aligned region.
    """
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
                # max(0, ...) - a cell restarts at 0 when no move is positive.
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

    # Traceback: `columns` (1-based residue indices, 0 = gap) are collected
    # backwards and reversed, `path` holds the matrix cells from start to end.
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

    matches = sum(1 for ca, cb in zip(aligned_a, aligned_b) if ca == cb and ca != "-")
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
    return align_sequences(seq_a, seq_b, match_score, mismatch_score, gap_score, mode)


# --------------------------------------------------------------------------- #
# Lab 2 - rendering helpers
# --------------------------------------------------------------------------- #


def matrix_html(result, row_start, row_count, col_start, col_count, show_arrows=True):
    """Build the score-matrix table as HTML with the backtrace path marked.

    Cell classes: `path` (on the traceback), `start` (first path cell),
    `end` (last path cell / highest-scoring cell in local mode).
    """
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
    parts.append('<th class="hdr corner"><span class="res">i \\ j</span><span class="idx">\u2013</span></th>')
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
        chunk_a = aligned_a[start:start + line_width]
        chunk_b = aligned_b[start:start + line_width]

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
            '<span class="label">A</span> ' + "".join(line_a) + "\n"
            + '<span class="label"> </span> ' + "".join(markers) + "\n"
            + '<span class="label">B</span> ' + "".join(line_b)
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

        rows.append({
            "Step": step + 1,
            "Move into cell": move,
            "Cell (i, j)": f"({i}, {j})",
            "A pos": a_pos,
            "A": residue_a,
            "B pos": b_pos,
            "B": residue_b,
            "Cumulative score": score_matrix[i][j],
        })

    return rows


# --------------------------------------------------------------------------- #
# Lab 1 page
# --------------------------------------------------------------------------- #


def render_lab1():
    """Lab 1 page: retrieve a protein by accession and analyse it."""
    st.title("Lab 1: Protein Sequence Retriever & Analyzer")
    st.caption("Integrated into Lab 2 - any retrieved sequence can be sent straight to the aligner.")

    with st.form("lab1_form"):
        st.subheader("Input parameters")
        accession = st.text_input(
            "Enter UniProt / NCBI Protein ID:",
            value="P04637",
            key="lab1_accession",
            help="Example: P04637 (human p53).",
        )
        retrieve_btn = st.form_submit_button("Retrieve & analyze", type="primary")
        st.caption("1. Enter a valid UniProt / NCBI accession ID.  2. Click Retrieve & analyze. "
                   "3. Review the metrics and composition below.")

    if retrieve_btn:
        if not accession.strip():
            st.session_state["lab1_error"] = "Please enter a valid UniProt / NCBI Protein ID."
            st.session_state.pop("lab1_record", None)
        else:
            with st.spinner(f"Fetching protein record `{accession.strip()}` from NCBI Entrez..."):
                try:
                    record = retrieve_data(accession.strip())
                except LookupError as error:
                    record = None
                    st.session_state["lab1_error"] = str(error)
                except Exception as error:  # network / parse failures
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
        st.info("No record retrieved yet. Enter an accession ID above to begin.")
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
        f"{analysis['molecular_weight']:.2f} Da" if analysis["molecular_weight"] else "n/a",
    )
    metric_3.metric(
        "Isoelectric point (pI)",
        f"{analysis['isoelectric_point']:.2f}" if analysis["isoelectric_point"] else "n/a",
    )
    if analysis["nonstandard"]:
        st.warning(
            "Non-standard residue(s) found: " + ", ".join(analysis["nonstandard"])
            + ". Molecular weight and pI are computed from the standard residues only."
        )

    with st.expander("View raw protein sequence (FASTA)", expanded=True):
        st.code(record["sequence"], language="text")

    st.subheader("Amino acid composition")
    aa_counts = analysis["aa_counts"]
    composition_left, composition_right = st.columns([1, 2])
    with composition_left:
        st.dataframe(
            {"Amino acid": list(aa_counts.keys()), "Count": list(aa_counts.values())},
            width="stretch",
            height=300,
            hide_index=True,
        )
    with composition_right:
        st.caption("Residue counts across the sequence")
        st.bar_chart(
            {"Amino acid": list(aa_counts.keys()), "Count": list(aa_counts.values())},
            x="Amino acid",
            y="Count",
            height=300,
        )

    st.markdown("---")
    st.subheader("Continue in Lab 2")
    st.caption("Send this protein straight into the aligner as sequence A or B.")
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

    # ----------------------------- score matrix ----------------------------- #
    st.markdown("**Score matrix with backtrace path**")
    st.caption("Each cell shows F(i, j) and the stored pointer (↖ diagonal, ↑ up, ← left).")

    row_total = len(result["score_matrix"])
    col_total = len(result["score_matrix"][0])
    window = 61

    if row_total > window or col_total > window:
        end_i, end_j = result["path"][-1] if result["path"] else (row_total - 1, col_total - 1)
        max_row = max(0, row_total - window)
        max_col = max(0, col_total - window)
        default_row = min(max(0, end_i - window // 2), max_row)
        default_col = min(max(0, end_j - window // 2), max_col)

        row_start, col_start = 0, 0
        # st.slider rejects min_value == max_value, so only draw a slider when
        # that axis actually needs scrolling.
        if max_row > 0 and max_col > 0:
            offset_row, offset_col = st.columns(2)
            row_start = offset_row.slider(
                "Matrix row offset", 0, max_row, default_row, key="matrix_row_offset"
            )
            col_start = offset_col.slider(
                "Matrix column offset", 0, max_col, default_col, key="matrix_col_offset"
            )
        elif max_row > 0:
            row_start = st.slider(
                "Matrix row offset", 0, max_row, default_row, key="matrix_row_offset"
            )
        elif max_col > 0:
            col_start = st.slider(
                "Matrix column offset", 0, max_col, default_col, key="matrix_col_offset"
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

    show_arrows = st.toggle("Show traceback arrows", value=True, key="show_arrows")
    st.markdown(
        matrix_html(result, row_start, row_count, col_start, col_count, show_arrows),
        unsafe_allow_html=True,
    )

    # ----------------------------- backtrace -------------------------------- #
    with st.expander("Backtrace path, step by step", expanded=result["length"] <= 30):
        if not result["path"]:
            st.write("The score matrix has no traceback path (empty local alignment).")
        else:
            st.dataframe(alignment_steps(result), width="stretch", hide_index=True)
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
            "Sequence A (single-letter amino acid codes)", height=140, key="seq_a_input"
        )
        seq_b_raw = input_b.text_area(
            "Sequence B (single-letter amino acid codes)", height=140, key="seq_b_input"
        )

        st.subheader("Alignment parameters")
        mode_col, match_col, mismatch_col, gap_col = st.columns(4)
        mode_label = mode_col.radio(
            "Alignment type",
            ["Global (Needleman-Wunsch)", "Local (Smith-Waterman)"],
            key="align_mode_label",
        )
        match_score = match_col.number_input("Match score", value=2, step=1, key="match_score")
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
        st.info("Enter two sequences, set the scoring parameters and press Run alignment.")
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
        st.warning("Both sequences are required before an alignment can be computed.")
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
        page_title="SECB3103 Labs 1 & 2",
        page_icon="\U0001F9EC",
        layout="wide",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    # Pending values from the Lab 1 buttons must be applied before the Lab 2
    # widgets are created, otherwise Streamlit raises for a widget that already
    # exists in this run.
    if st.session_state.pop("_goto_alignment", False):
        st.session_state["nav_page"] = PAGE_ALIGN
    for widget_key, pending_key in (("seq_a_input", "_pending_a"), ("seq_b_input", "_pending_b")):
        pending_value = st.session_state.pop(pending_key, None)
        if pending_value is not None:
            st.session_state[widget_key] = pending_value

    with st.sidebar:
        st.title("SECB3103")
        page = st.radio("Navigation", [PAGE_LAB1, PAGE_ALIGN], key="nav_page")
        st.markdown("---")
        with st.expander("Scoring model", expanded=False):
            st.markdown(
                "Global (Needleman-Wunsch):\n\n"
                "`F(i,j) = max(F(i-1,j-1)+s, F(i-1,j)+g, F(i,j-1)+g)`\n\n"
                "Local (Smith-Waterman) adds a zero floor:\n\n"
                "`F(i,j) = max(0, F(i-1,j-1)+s, F(i-1,j)+g, F(i,j-1)+g)`\n\n"
                "`s` = match or mismatch score for the residue pair, "
                "`g` = linear penalty per gap column.\n\n"
                "Tie-break: diagonal > up > left. Local traceback stops at the first "
                "cell scoring 0; the reported score is the highest matrix cell."
            )
        st.caption(
            "Lab 1: NCBI Entrez retrieval + ProtParam analysis.\n "
            "Lab 2: hand-written global / local alignment."
        )

    if page == PAGE_LAB1:
        render_lab1()
    else:
        render_lab2()


if __name__ == "__main__":
    main()
