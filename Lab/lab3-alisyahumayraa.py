"""Lab 3: Sequence matching. Call render() from app.py."""
import time

import pandas as pd
import requests
import streamlit as st

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
SAMPLES = {
    "Escherichia phage lambda": "NC_001416.1",
    "Escherichia phage phiX174": "NC_001422.1",
}


# ---------- Genome ----------
@st.cache_data(show_spinner=False)
def fetch_genome(accession):
    """Return (description, sequence) for an NCBI nucleotide accession."""
    params = {"db": "nuccore", "id": accession, "rettype": "fasta", "retmode": "text"}
    reply = requests.get(EFETCH, params=params, timeout=60)
    text = reply.text.strip()
    if reply.status_code == 400 or (reply.ok and not text.startswith(">")):
        raise ValueError(f"No genome found for accession '{accession}'. Check the spelling.")
    reply.raise_for_status()
    lines = text.splitlines()
    sequence = "".join(line.strip() for line in lines[1:]).upper()
    if not sequence:
        raise ValueError(f"NCBI returned no bases for '{accession}'.")
    return lines[0].lstrip(">"), sequence


def gc_content(seq):
    return 100 * (seq.count("G") + seq.count("C")) / len(seq)


# ---------- Matching ----------
def revcomp(seq):
    pairs = {"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"}
    return "".join(pairs.get(base, "N") for base in reversed(seq))


def naive(p, t):
    """Try every alignment, comparing left to right."""
    m, offsets = len(p), []
    if m == 0:
        return offsets
    for i in range(len(t) - m + 1):
        j = 0
        while j < m and t[i + j] == p[j]:
            j += 1
        if j == m:
            offsets.append(i)
    return offsets


def good_suffix_table(p):
    """shift[j + 1] is the shift after a mismatch at p[j]; shift[0] after a match."""
    m = len(p)
    shift = [0] * (m + 1)
    border = [0] * (m + 1)
    i, j = m, m + 1
    border[i] = j
    while i > 0:
        while j <= m and p[i - 1] != p[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = border[j]
        i, j = i - 1, j - 1
        border[i] = j
    j = border[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = border[j]
    return shift


def boyer_moore(p, t):
    """Compare right to left; shift by the larger of bad character and good suffix."""
    m, offsets = len(p), []
    if m == 0:
        return offsets
    last = {base: i for i, base in enumerate(p)}
    shift = good_suffix_table(p)
    i = 0
    while i <= len(t) - m:
        j = m - 1
        while j >= 0 and p[j] == t[i + j]:
            j -= 1
        if j < 0:
            offsets.append(i)
            i += shift[0]
        else:
            i += max(shift[j + 1], j - last.get(t[i + j], -1))
    return offsets


ALGORITHMS = {"Naive": naive, "Boyer–Moore": boyer_moore}


def parse_fastq(text):
    lines = text.strip().splitlines()
    if not lines or len(lines) % 4 != 0:
        raise ValueError("This is not a valid FASTQ file (each read needs four lines).")
    reads = []
    for i in range(0, len(lines), 4):
        if not lines[i].startswith("@") or not lines[i + 2].startswith("+"):
            raise ValueError(f"Bad FASTQ record starting at line {i + 1}.")
        name = (lines[i][1:].split() or [f"read{i // 4 + 1}"])[0]
        reads.append((name, lines[i + 1].strip().upper()))
    return reads


def match_reads(reads, genome, algorithm, progress):
    """Match each read and its reverse complement. Only the searches are timed."""
    search = ALGORITHMS[algorithm]
    results, seconds = [], 0.0
    for n, (name, seq) in enumerate(reads, start=1):
        rc = revcomp(seq)
        start = time.perf_counter()
        forward, reverse = search(seq, genome), search(rc, genome)
        seconds += time.perf_counter() - start
        results.append({"name": name, "seq": seq, "forward": forward, "reverse": reverse})
        progress.progress(n / len(reads), text=f"{algorithm}: read {n} of {len(reads)}")
    return results, seconds


def strand_of(r):
    if r["forward"] and r["reverse"]:
        return "both"
    if r["forward"]:
        return "forward"
    return "reverse" if r["reverse"] else "no match"


def to_table(results):
    return pd.DataFrame(
        {
            "name": r["name"],
            "matches": "yes" if r["forward"] or r["reverse"] else "no",
            "count": len(r["forward"]) + len(r["reverse"]),
            "strand": strand_of(r),
            "offsets": "; ".join(map(str, sorted(r["forward"] + r["reverse"]))),
        }
        for r in results
    )


def draw_alignment(read, genome, offset, width=60, flank=10):
    """The read drawn under the part of the genome it matches."""
    start = max(0, offset - flank)
    end = min(len(genome), offset + len(read) + flank)
    part = genome[start:end]
    pad = " " * (offset - start)
    bars = pad + "|" * len(read)
    under = pad + read
    blocks = []
    for i in range(0, len(part), width):
        blocks.append(
            f"genome {start + i:>8}  {part[i:i + width]}\n"
            f"                 {bars[i:i + width]}\n"
            f"read             {under[i:i + width]}"
        )
    return "\n\n".join(blocks)


# ---------- Tabs ----------
def genome_tab():
    choice = st.selectbox("Genome", [*SAMPLES, "Other accession"], key="lab3_choice")
    if choice in SAMPLES:
        accession = SAMPLES[choice]
        st.caption(f"Accession {accession}")
    else:
        accession = st.text_input("NCBI accession", key="lab3_accession").strip()

    if st.button("Load genome", key="lab3_load"):
        # Drop the old genome and results so they are never mixed up
        st.session_state.pop("lab3_genome", None)
        st.session_state.pop("lab3_run", None)
        if not accession:
            st.warning("Type an accession first.")
        else:
            try:
                with st.spinner("Downloading from NCBI..."):
                    description, sequence = fetch_genome(accession)
                st.session_state["lab3_genome"] = {
                    "accession": accession,
                    "description": description,
                    "sequence": sequence,
                }
            except ValueError as error:
                st.error(str(error))
            except requests.RequestException:
                st.error("Could not get the genome from NCBI. Wait a moment and try again.")

    genome = st.session_state.get("lab3_genome")
    if genome:
        st.write(f"**{genome['description']}**")
        left, right = st.columns(2)
        left.metric("Length (bases)", f"{len(genome['sequence']):,}")
        right.metric("GC content", f"{gc_content(genome['sequence']):.2f}%")


def matching_tab():
    genome = st.session_state.get("lab3_genome")
    if not genome:
        st.info("Load a genome in the Genome tab first.")
        return
    upload = st.file_uploader("Reads file (FASTQ)", type=["fastq", "fq"], key="lab3_file")
    if upload is None:
        st.info("Upload lambda_sim_reads.fastq to start.")
        return
    try:
        reads = parse_fastq(upload.getvalue().decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        st.error(str(error))
        return

    count = st.number_input(
        f"Number of reads to match (file has {len(reads):,})",
        min_value=1, max_value=len(reads), value=min(100, len(reads)), key="lab3_count",
    )
    choice = st.radio("Algorithm", [*ALGORITHMS, "Both"], index=2, horizontal=True, key="lab3_algo")

    if st.button("Match reads", type="primary", key="lab3_match"):
        names = list(ALGORITHMS) if choice == "Both" else [choice]
        progress = st.progress(0.0)
        runs = {
            name: match_reads(reads[: int(count)], genome["sequence"], name, progress)
            for name in names
        }
        progress.empty()
        st.session_state["lab3_run"] = {"genome": genome, "runs": runs}

    run = st.session_state.get("lab3_run")
    if not run:
        return

    for column, (name, (results, seconds)) in zip(st.columns(len(run["runs"])), run["runs"].items()):
        with column:
            st.subheader(name)
            st.metric("Execution time", f"{seconds:.3f} s")
            st.dataframe(to_table(results), hide_index=True)

    all_results = [results for results, _ in run["runs"].values()]
    if len(all_results) == 2:
        if all_results[0] == all_results[1]:
            st.success("Both algorithms returned the same offsets.")
        else:
            st.error("The two algorithms returned different offsets.")

    st.subheader("View one read")
    matched = {r["name"]: r for r in all_results[0] if r["forward"] or r["reverse"]}
    if not matched:
        st.info("No read matched this genome.")
        return
    r = matched[st.selectbox("Read", list(matched), key="lab3_read")]
    hits = [(o, "forward") for o in r["forward"]] + [(o, "reverse") for o in r["reverse"]]
    offset, strand = st.selectbox(
        "Match", hits, format_func=lambda h: f"offset {h[0]} ({h[1]} strand)", key="lab3_hit"
    )
    shown = r["seq"] if strand == "forward" else revcomp(r["seq"])
    if strand == "reverse":
        st.caption("Reverse strand: the line below is the reverse complement of the read.")
    st.code(draw_alignment(shown, run["genome"]["sequence"], offset), language=None)


def report_tab():
    run = st.session_state.get("lab3_run")
    if not run:
        st.info("Run a match in the Matching tab first.")
        return
    results = next(iter(run["runs"].values()))[0]
    total = len(results)
    forward = sum(1 for r in results if r["forward"])
    reverse = sum(1 for r in results if r["reverse"] and not r["forward"])
    matched = forward + reverse

    genome = run["genome"]
    st.write(f"**Genome:** {genome['description']} ({genome['accession']})")
    st.write(f"**Reads:** {total:,}  \n**Algorithm:** {' and '.join(run['runs'])}")

    def card(column, label, value):
        column.metric(label, f"{value:,}")
        column.caption(f"{100 * value / total:.1f}% of reads")

    cols = st.columns(4)
    card(cols[0], "Match", matched)
    card(cols[1], "Do not match", total - matched)
    card(cols[2], "Forward strand", forward)
    card(cols[3], "Reverse complement only", reverse)

    for column, (name, (_, seconds)) in zip(st.columns(len(run["runs"])), run["runs"].items()):
        column.metric(f"{name} time", f"{seconds:.3f} s")

    table = to_table(results)[["name", "strand", "offsets"]]
    st.dataframe(table, hide_index=True)
    st.download_button(
        "Download CSV", table.to_csv(index=False), "lab3_report.csv", "text/csv", key="lab3_csv"
    )


def render():
    st.header("Sequence matching")
    tab1, tab2, tab3 = st.tabs(["Genome", "Matching", "Report"])
    with tab1:
        genome_tab()
    with tab2:
        matching_tab()
    with tab3:
        report_tab()


if __name__ == "__main__":
    render()