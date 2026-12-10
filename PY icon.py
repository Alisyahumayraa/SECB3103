PY icon
app

from __future__ import annotations

import bisect
import csv
import datetime as dt
import io
import math
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

try:
    import streamlit as st
except ImportError:
    st = None  # Allows importing/testing the search engine module without Streamlit installed

try:
    from pyteomics import mass as pyteomics_mass
    HAS_PYTEOMICS = True
except ImportError:
    HAS_PYTEOMICS = False


# ==============================================================================
# 1. CONSTANTS, RESIDUE MASSES & DEFAULT TEACHING DATASET
# ==============================================================================

EXPASY_MONOISOTOPIC_MASSES: Dict[str, float] = {
    "A": 71.03711,
    "R": 156.10111,
    "N": 114.04293,
    "D": 115.02694,
    "C": 103.00919,
    "E": 129.04259,
    "Q": 128.05858,
    "G": 57.02146,
    "H": 137.05891,
    "I": 113.08406,
    "L": 113.08406,
    "K": 128.09496,
    "M": 131.04049,
    "F": 147.06841,
    "P": 97.05276,
    "S": 87.03203,
    "T": 101.04768,
    "W": 186.07931,
    "Y": 163.06333,
    "V": 99.06841,
}

H2O_MONO_MASS: float = 18.010565
PROTON_MASS: float = 1.007276

DEFAULT_OBSERVED_PEAKS_STR = (
    "748.31, 842.51, 910.51, 1179.60, 1350.68, "
    "1515.62, 1632.77, 1913.02, 1931.92, 2211.10"
)

TEACHING_CANDIDATE_ACCESSIONS = [
    ("P02144", "Human myoglobin"),
    ("P68871", "Human haemoglobin beta"),
    ("P69905", "Human haemoglobin alpha"),
    ("P01308", "Human preproinsulin"),
    ("P00698", "Chicken lysozyme C precursor"),
    ("P99999", "Human cytochrome c"),
]

# Canonical UniProt sequences (full length, preserving initial Met & signal peptides)
BUILTIN_CANDIDATES_FASTA = """>sp|P02144|MYG_HUMAN Myoglobin OS=Homo sapiens OX=9606 GN=MB PE=1 SV=2
MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASE
DLKKHGATVLTALGGILKKKGHHEAEIKPLAQSHATKHKIPVKYLEFISECIIQVLQSKH
PGDFGADAQGAMNKALELFRKDMASNYKELGFQG
>sp|P68871|HBB_HUMAN Hemoglobin subunit beta OS=Homo sapiens OX=9606 GN=HBB PE=1 SV=2
MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPK
VKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFG
KEFTPPVQAAYQKVVAGVANALAHKYH
>sp|P69905|HBA_HUMAN Hemoglobin subunit alpha OS=Homo sapiens OX=9606 GN=HBA1 PE=1 SV=2
MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG
KKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTP
AVHASLDKFLASVSTVLTSKYR
>sp|P01308|INS_HUMAN Insulin OS=Homo sapiens OX=9606 GN=INS PE=1 SV=1
MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAED
LQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN
>sp|P00698|LYSC_CHICK Lysozyme C OS=Gallus gallus OX=9031 GN=LYZ PE=1 SV=1
MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQA
TNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDG
NGMNAWVAWRNRCKGTDVQAWIRGCRL
>sp|P99999|CYC_HUMAN Cytochrome c OS=Homo sapiens OX=9606 GN=CYCS PE=1 SV=2
MGDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGIIW
GEDTLMEYLENPKKYIPGTKMIFVGIKKKEERADLIAYLKKATNE
"""


# ==============================================================================
# 2. DATA STRUCTURES
# ==============================================================================

@dataclass
class ProteinRecord:
    accession: str
    name: str
    sequence: str
    sequence_version: str = "N/A"
    retrieval_date: str = ""
    source: str = "Built-in"


@dataclass
class ObservedPeak:
    peak_id: int
    mz: float


@dataclass
class PeptideRecord:
    peptide: str
    accession: str
    protein_name: str
    start: int          # 0-based inclusive
    end: int            # 0-based exclusive
    missed_cleavages: int
    predicted_mz: float


@dataclass
class PeakMatch:
    peak_id: int
    observed_mz: float
    predicted_mz: float
    signed_error: float  # observed - predicted
    peptide: str
    accession: str
    protein_name: str
    start: int
    end: int
    missed_cleavages: int


@dataclass
class CandidateSummary:
    accession: str
    protein_name: str
    sequence_length: int
    distinct_matched_peaks: int
    total_observed_peaks: int
    matched_peak_pct: float
    distinct_covered_residues: int
    coverage_pct: float
    has_ambiguous_assignments: bool
    matches: List[PeakMatch] = field(default_factory=list)
    unmatched_peaks: List[ObservedPeak] = field(default_factory=list)
    covered_positions: Set[int] = field(default_factory=set)
    rank: int = 0
    is_tied: bool = False


# ==============================================================================
# 3. RESIDUE MASSES, VALIDATION, FASTA PARSING & UNIPROT RETRIEVAL
# ==============================================================================

def load_residue_masses(csv_path: Optional[str] = "amino_acid_masses.csv") -> Dict[str, float]:
    """Load monoisotopic residue masses from CSV if available, otherwise use embedded ExPASy table."""
    if csv_path:
        try:
            df = pd.read_csv(csv_path)
            if {"residue", "mass_da"}.issubset(df.columns):
                masses = {
                    str(row["residue"]).strip().upper(): float(row["mass_da"])
                    for _, row in df.iterrows()
                }
                if len(masses) == 20:
                    return masses
        except Exception:
            pass
    return dict(EXPASY_MONOISOTOPIC_MASSES)


def validate_sequence(seq: str, residue_masses: Dict[str, float]) -> Tuple[bool, str, str]:
    """Clean and validate an amino acid sequence against the 20 standard residues."""
    cleaned = re.sub(r"\s+", "", seq).upper()
    if not cleaned:
        return False, cleaned, "Sequence is empty."
    invalid_chars = sorted(set(cleaned) - set(residue_masses.keys()))
    if invalid_chars:
        return (
            False,
            cleaned,
            f"Invalid residue character(s) found: {', '.join(invalid_chars)}. "
            "Only the 20 standard amino acids are supported.",
        )
    return True, cleaned, ""


def parse_fasta(
    fasta_text: str,
    residue_masses: Dict[str, float],
    source_label: str = "FASTA",
    retrieval_date: Optional[str] = None,
) -> Tuple[List[ProteinRecord], List[str]]:
    """Parse one or more FASTA entries, keeping accession, name, version, sequence, and date."""
    if retrieval_date is None:
        retrieval_date = dt.date.today().isoformat()

    records: List[ProteinRecord] = []
    errors: List[str] = []

    current_header: Optional[str] = None
    seq_lines: List[str] = []

    def _finalize_entry(header: str, lines: List[str]) -> None:
        raw_seq = "".join(lines)
        valid, cleaned_seq, err = validate_sequence(raw_seq, residue_masses)
        if not valid:
            errors.append(f"Header '{header[:50]}': {err}")
            return

        # Parse UniProt-style header: >sp|P02144|MYG_HUMAN Myoglobin ... SV=2
        header_body = header[1:].strip()
        parts = header_body.split("|")
        sv_match = re.search(r"\bSV=(\d+)\b", header_body)
        seq_version = sv_match.group(1) if sv_match else "N/A"

        if len(parts) >= 3 and parts[0] in {"sp", "tr"}:
            accession = parts[1].strip()
            rest = parts[2].strip()
            name_part = rest.split(" OS=")[0].strip()
            # Drop entry mnemonic if followed by space
            tokens = name_part.split(" ", 1)
            name = tokens[1].strip() if len(tokens) > 1 else tokens[0]
        else:
            tokens = header_body.split(None, 1)
            accession = tokens[0] if tokens else f"SEQ_{len(records) + 1}"
            name = tokens[1] if len(tokens) > 1 else accession

        records.append(
            ProteinRecord(
                accession=accession,
                name=name,
                sequence=cleaned_seq,
                sequence_version=seq_version,
                retrieval_date=retrieval_date,
                source=source_label,
            )
        )

    for line in fasta_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_header is not None:
                _finalize_entry(current_header, seq_lines)
            current_header = line
            seq_lines = []
        else:
            if current_header is None:
                errors.append("FASTA sequence lines encountered before any '>' header.")
                return records, errors
            seq_lines.append(line)

    if current_header is not None:
        _finalize_entry(current_header, seq_lines)
    elif fasta_text.strip():
        errors.append("No '>' FASTA header found.")

    return records, errors


def fetch_uniprot_fasta(
    accessions: Sequence[str],
    residue_masses: Dict[str, float],
) -> Tuple[List[ProteinRecord], List[str], str]:
    """Retrieve canonical FASTA sequences from UniProt REST API by accession ID."""
    today = dt.date.today().isoformat()
    fetched_records: List[ProteinRecord] = []
    errors: List[str] = []
    raw_fasta_blocks: List[str] = []

    for raw_acc in accessions:
        acc = raw_acc.strip().upper()
        if not acc:
            continue
        url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SECB3103-PMF-App/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                text = resp.read().decode("utf-8")
            if not text.strip().startswith(">"):
                errors.append(f"{acc}: Empty or non-FASTA response from UniProt.")
                continue
            raw_fasta_blocks.append(text.strip())
            recs, parse_errs = parse_fasta(
                text,
                residue_masses,
                source_label="UniProt Live",
                retrieval_date=today,
            )
            fetched_records.extend(recs)
            errors.extend(parse_errs)
        except urllib.error.HTTPError as e:
            errors.append(f"{acc}: HTTP {e.code} ({e.reason}) from UniProt.")
        except Exception as e:
            errors.append(f"{acc}: Retrieval failed ({e}).")

    combined_fasta = "\n".join(raw_fasta_blocks)
    return fetched_records, errors, combined_fasta


def parse_observed_peaks(raw_input: str) -> Tuple[List[ObservedPeak], List[str], List[float]]:
    """
    Parse observed m/z peaks separated by spaces, commas, or line breaks.
    Reject empty, non-numeric, non-finite, or non-positive inputs.
    Remove exact duplicate peaks and report them.
    """
    tokens = [t.strip() for t in re.split(r"[\s,;]+", raw_input.strip()) if t.strip()]
    if not tokens:
        return [], ["No observed m/z peaks provided."], []

    valid_peaks: List[ObservedPeak] = []
    warnings_or_errors: List[str] = []
    seen_values: Set[float] = set()
    duplicates_removed: List[float] = []

    for tok in tokens:
        try:
            val = float(tok)
        except ValueError:
            warnings_or_errors.append(f"Rejected non-numeric peak token: '{tok}'")
            continue

        if not math.isfinite(val):
            warnings_or_errors.append(f"Rejected non-finite peak value: '{tok}'")
            continue

        if val <= 0.0:
            warnings_or_errors.append(f"Rejected non-positive peak value: {val}")
            continue

        if val in seen_values:
            duplicates_removed.append(val)
            continue

        seen_values.add(val)
        valid_peaks.append(ObservedPeak(peak_id=len(valid_peaks) + 1, mz=val))

    return valid_peaks, warnings_or_errors, duplicates_removed


# ==============================================================================
# 4. TRYPSIN DIGESTION & MONOISOTOPIC MASS CALCULATION
# ==============================================================================

def calculate_mh_plus(
    peptide: str,
    residue_masses: Dict[str, float],
) -> float:
    """
    Calculate theoretical monoisotopic [M+H]+ m/z:
        sum(residue masses) + 18.010565 (H2O) + 1.007276 (proton)
    Retains full floating-point precision internally.
    """
    residue_sum = sum(residue_masses[aa] for aa in peptide)
    return residue_sum + H2O_MONO_MASS + PROTON_MASS


def digest_protein_trypsin(
    protein: ProteinRecord,
    residue_masses: Dict[str, float],
    max_missed_cleavages: int = 1,
) -> List[PeptideRecord]:
    """
    In-silico trypsin digestion:
    - Cut after K or R unless P immediately follows.
    - Emit final non-empty segment.
    - Keep repeated occurrences and short peptides.
    - Store 0-based, end-exclusive intervals [start, end).
    - For missed cleavages >= 1, join contiguous adjacent fully cleaved peptides up to `max_missed_cleavages`.
    """
    seq = protein.sequence
    n = len(seq)
    if n == 0:
        return []

    # Step 1: 0-missed-cleavage peptides
    zero_mc_peptides: List[PeptideRecord] = []
    start_idx = 0

    for i in range(n):
        aa = seq[i]
        is_cleavage_residue = aa in ("K", "R")
        followed_by_proline = (i + 1 < n) and (seq[i + 1] == "P")

        if is_cleavage_residue and not followed_by_proline:
            end_idx = i + 1
            pep_seq = seq[start_idx:end_idx]
            zero_mc_peptides.append(
                PeptideRecord(
                    peptide=pep_seq,
                    accession=protein.accession,
                    protein_name=protein.name,
                    start=start_idx,
                    end=end_idx,
                    missed_cleavages=0,
                    predicted_mz=calculate_mh_plus(pep_seq, residue_masses),
                )
            )
            start_idx = end_idx

    # Emit final non-empty segment
    if start_idx < n:
        pep_seq = seq[start_idx:n]
        zero_mc_peptides.append(
            PeptideRecord(
                peptide=pep_seq,
                accession=protein.accession,
                protein_name=protein.name,
                start=start_idx,
                end=n,
                missed_cleavages=0,
                predicted_mz=calculate_mh_plus(pep_seq, residue_masses),
            )
        )

    all_peptides: List[PeptideRecord] = list(zero_mc_peptides)

    # Step 2: Join adjacent fully cleaved peptides for 1..max_missed_cleavages
    num_base = len(zero_mc_peptides)
    for mc in range(1, max_missed_cleavages + 1):
        for i in range(num_base - mc):
            first = zero_mc_peptides[i]
            last = zero_mc_peptides[i + mc]
            joined_seq = seq[first.start : last.end]
            all_peptides.append(
                PeptideRecord(
                    peptide=joined_seq,
                    accession=protein.accession,
                    protein_name=protein.name,
                    start=first.start,
                    end=last.end,
                    missed_cleavages=mc,
                    predicted_mz=calculate_mh_plus(joined_seq, residue_masses),
                )
            )

    return all_peptides


# ==============================================================================
# 5. EXHAUSTIVE SEARCH & BINARY-SEARCH MASS INDEX
# ==============================================================================

def search_peaks_exhaustive(
    peaks: Sequence[ObservedPeak],
    peptides: Sequence[PeptideRecord],
    tolerance_da: float,
) -> List[PeakMatch]:
    """Compare every observed peak against every candidate peptide prediction (O(P * M))."""
    matches: List[PeakMatch] = []
    for peak in peaks:
        for pep in peptides:
            diff = peak.mz - pep.predicted_mz
            if abs(diff) <= tolerance_da:
                matches.append(
                    PeakMatch(
                        peak_id=peak.peak_id,
                        observed_mz=peak.mz,
                        predicted_mz=pep.predicted_mz,
                        signed_error=diff,
                        peptide=pep.peptide,
                        accession=pep.accession,
                        protein_name=pep.protein_name,
                        start=pep.start,
                        end=pep.end,
                        missed_cleavages=pep.missed_cleavages,
                    )
                )
    return matches


class SortedMassIndex:
    """Sorted mass index supporting binary search range queries while retaining identical masses."""

    def __init__(self, peptides: Sequence[PeptideRecord]) -> None:
        # Sort stably by predicted_mz, then accession, start, end
        self.sorted_peptides: List[PeptideRecord] = sorted(
            peptides,
            key=lambda p: (p.predicted_mz, p.accession, p.start, p.end, p.missed_cleavages),
        )
        self.masses: List[float] = [p.predicted_mz for p in self.sorted_peptides]

    def query(self, observed_mz: float, tolerance_da: float) -> List[PeptideRecord]:
        low = observed_mz - tolerance_da
        high = observed_mz + tolerance_da
        left_idx = bisect.bisect_left(self.masses, low)
        right_idx = bisect.bisect_right(self.masses, high)
        return self.sorted_peptides[left_idx:right_idx]

    def search_peaks(
        self,
        peaks: Sequence[ObservedPeak],
        tolerance_da: float,
    ) -> List[PeakMatch]:
        matches: List[PeakMatch] = []
        for peak in peaks:
            hits = self.query(peak.mz, tolerance_da)
            for pep in hits:
                matches.append(
                    PeakMatch(
                        peak_id=peak.peak_id,
                        observed_mz=peak.mz,
                        predicted_mz=pep.predicted_mz,
                        signed_error=peak.mz - pep.predicted_mz,
                        peptide=pep.peptide,
                        accession=pep.accession,
                        protein_name=pep.protein_name,
                        start=pep.start,
                        end=pep.end,
                        missed_cleavages=pep.missed_cleavages,
                    )
                )
        return matches


def verify_search_equivalence(
    exhaustive_matches: Sequence[PeakMatch],
    indexed_matches: Sequence[PeakMatch],
) -> bool:
    """Confirm that exhaustive and binary-search indexed methods return the exact same match set."""
    def _key(m: PeakMatch) -> Tuple:
        return (
            m.peak_id,
            round(m.observed_mz, 8),
            round(m.predicted_mz, 8),
            m.peptide,
            m.accession,
            m.start,
            m.end,
            m.missed_cleavages,
        )

    return sorted(_key(m) for m in exhaustive_matches) == sorted(_key(m) for m in indexed_matches)


# ==============================================================================
# 6. CANDIDATE SUMMARISATION & RANKING
# ==============================================================================

def summarize_and_rank_candidates(
    proteins: Sequence[ProteinRecord],
    peaks: Sequence[ObservedPeak],
    matches: Sequence[PeakMatch],
) -> List[CandidateSummary]:
    """
    Summarise matches per protein without double-counting overlapping residues or multi-assigned peaks.
    Rank by distinct matched peaks (desc), then sequence coverage % (desc).
    """
    total_peaks = len(peaks)
    matches_by_acc: Dict[str, List[PeakMatch]] = {p.accession: [] for p in proteins}
    for m in matches:
        if m.accession in matches_by_acc:
            matches_by_acc[m.accession].append(m)

    summaries: List[CandidateSummary] = []
    for prot in proteins:
        prot_matches = matches_by_acc.get(prot.accession, [])
        matched_peak_ids = {m.peak_id for m in prot_matches}
        distinct_matched = len(matched_peak_ids)
        matched_pct = (distinct_matched / total_peaks * 100.0) if total_peaks > 0 else 0.0

        # Check if any peak has multiple peptide assignments within this protein
        peak_counts: Dict[int, int] = {}
        for m in prot_matches:
            peak_counts[m.peak_id] = peak_counts.get(m.peak_id, 0) + 1
        has_ambiguity = any(cnt > 1 for cnt in peak_counts.values())

        covered_positions: Set[int] = set()
        for m in prot_matches:
            covered_positions.update(range(m.start, m.end))

        seq_len = len(prot.sequence)
        distinct_cov = len(covered_positions)
        cov_pct = (distinct_cov / seq_len * 100.0) if seq_len > 0 else 0.0

        unmatched = [pk for pk in peaks if pk.peak_id not in matched_peak_ids]

        summaries.append(
            CandidateSummary(
                accession=prot.accession,
                protein_name=prot.name,
                sequence_length=seq_len,
                distinct_matched_peaks=distinct_matched,
                total_observed_peaks=total_peaks,
                matched_peak_pct=matched_pct,
                distinct_covered_residues=distinct_cov,
                coverage_pct=cov_pct,
                has_ambiguous_assignments=has_ambiguity,
                matches=sorted(prot_matches, key=lambda x: (x.peak_id, abs(x.signed_error))),
                unmatched_peaks=unmatched,
                covered_positions=covered_positions,
            )
        )

    # Sort by distinct matched peaks descending, then coverage percentage descending
    summaries.sort(
        key=lambda s: (s.distinct_matched_peaks, s.coverage_pct, s.accession),
        reverse=False,
    )
    summaries.sort(
        key=lambda s: (s.distinct_matched_peaks, round(s.coverage_pct, 6)),
        reverse=True,
    )

    # Assign ranks and detect ties
    for idx, item in enumerate(summaries):
        if idx == 0:
            item.rank = 1
        else:
            prev = summaries[idx - 1]
            if (
                item.distinct_matched_peaks == prev.distinct_matched_peaks
                and round(item.coverage_pct, 6) == round(prev.coverage_pct, 6)
            ):
                item.rank = prev.rank
                item.is_tied = True
                prev.is_tied = True
            else:
                item.rank = idx + 1

    return summaries


# ==============================================================================
# 7. BUILT-IN VERIFICATION & EDGE-CASE TEST SUITE (SECTION 8)
# ==============================================================================

def run_verification_suite(residue_masses: Dict[str, float]) -> List[Dict[str, str]]:
    """Run automated checks required by Sections 3, 4, 5, 6, and 8."""
    results: List[Dict[str, str]] = []

    # Test 1: AKPQRK digestion with 0 missed cleavages -> AKPQR and K
    dummy_akpqrk = ProteinRecord(accession="TEST1", name="AKPQRK test", sequence="AKPQRK")
    peps_1 = digest_protein_trypsin(dummy_akpqrk, residue_masses, max_missed_cleavages=0)
    seq_list_1 = [p.peptide for p in peps_1]
    pos_list_1 = [(p.start, p.end) for p in peps_1]
    results.append({
        "Test": "Trypsin K/R followed by P & terminal K/R (AKPQRK, 0 MC)",
        "Expected": "['AKPQR', 'K'] at [(0,5), (5,6)]",
        "Actual": f"{seq_list_1} at {pos_list_1}",
        "Status": "PASS" if seq_list_1 == ["AKPQR", "K"] and pos_list_1 == [(0, 5), (5, 6)] else "FAIL",
    })

    # Test 2: VHLTPEEK [M+H]+ theoretical mass ~= 952.5098
    mh_vhltpeek = calculate_mh_plus("VHLTPEEK", residue_masses)
    pyteo_note = ""
    if HAS_PYTEOMICS:
        pyteo_val = pyteomics_mass.calculate_mass(sequence="VHLTPEEK", ion_type="M", charge=1)
        pyteo_note = f" (Pyteomics={pyteo_val:.4f})"
    results.append({
        "Test": "Theoretical [M+H]+ mass of VHLTPEEK",
        "Expected": "~952.5098",
        "Actual": f"{mh_vhltpeek:.4f}{pyteo_note}",
        "Status": "PASS" if abs(mh_vhltpeek - 952.5098) < 0.001 else "FAIL",
    })

    # Test 3: Invalid peak input filtering & duplicate removal
    pks, errs, dups = parse_observed_peaks("748.31, -5.0, 0, abc, nan, inf, 748.31, 842.51")
    results.append({
        "Test": "Peak validation & duplicate removal",
        "Expected": "2 valid peaks ([748.31, 842.51]), 5 rejected, 1 duplicate",
        "Actual": f"{len(pks)} valid ({[p.mz for p in pks]}), {len(errs)} rejected, dups={dups}",
        "Status": "PASS" if len(pks) == 2 and len(errs) == 5 and dups == [748.31] else "FAIL",
    })

    # Test 4: Repeated peptides preserved with distinct positions
    rep_prot = ProteinRecord(accession="TEST_REP", name="Repeat test", sequence="AEKAEK")
    rep_peps = digest_protein_trypsin(rep_prot, residue_masses, max_missed_cleavages=0)
    rep_info = [(p.peptide, p.start, p.end) for p in rep_peps]
    results.append({
        "Test": "Repeated peptides preserved with distinct coordinates (AEKAEK)",
        "Expected": "[('AEK', 0, 3), ('AEK', 3, 6)]",
        "Actual": str(rep_info),
        "Status": "PASS" if rep_info == [("AEK", 0, 3), ("AEK", 3, 6)] else "FAIL",
    })

    # Test 5: Empty match window
    empty_idx = SortedMassIndex(rep_peps)
    empty_hits = empty_idx.search_peaks([ObservedPeak(peak_id=1, mz=5000.0)], tolerance_da=0.5)
    results.append({
        "Test": "Empty match window (m/z 5000.0 ± 0.5 Da)",
        "Expected": "0 matches",
        "Actual": f"{len(empty_hits)} matches",
        "Status": "PASS" if len(empty_hits) == 0 else "FAIL",
    })

    # Test 6: Multiple assignments to one peak & overlapping coverage non-double-counting
    overlap_prot = ProteinRecord(accession="TEST_OV", name="Overlap test", sequence="AAAAKGGGGK")
    ov_peps = digest_protein_trypsin(overlap_prot, residue_masses, max_missed_cleavages=1)
    # Match both AAAAK (0..5) and GGGGK (5..10) AND AAAAKGGGGK (0..10)
    ov_matches = [
        PeakMatch(1, 500.0, 500.0, 0.0, "AAAAK", "TEST_OV", "Overlap test", 0, 5, 0),
        PeakMatch(1, 500.0, 500.1, -0.1, "GGGGK", "TEST_OV", "Overlap test", 5, 10, 0),
        PeakMatch(2, 900.0, 900.0, 0.0, "AAAAKGGGGK", "TEST_OV", "Overlap test", 0, 10, 1),
    ]
    ov_sum = summarize_and_rank_candidates(
        [overlap_prot],
        [ObservedPeak(1, 500.0), ObservedPeak(2, 900.0)],
        ov_matches,
    )[0]
    results.append({
        "Test": "Multi-assignment peak & overlapping coverage deduplication",
        "Expected": "2/2 peaks, 10/10 residues (100.0%), ambiguity=True",
        "Actual": (
            f"{ov_sum.distinct_matched_peaks}/{ov_sum.total_observed_peaks} peaks, "
            f"{ov_sum.distinct_covered_residues}/{ov_sum.sequence_length} residues "
            f"({ov_sum.coverage_pct:.1f}%), ambiguity={ov_sum.has_ambiguous_assignments}"
        ),
        "Status": (
            "PASS"
            if ov_sum.distinct_matched_peaks == 2
            and ov_sum.distinct_covered_residues == 10
            and ov_sum.has_ambiguous_assignments
            else "FAIL"
        ),
    })

    # Test 7: Supplied 6-protein benchmark (P02144 Myoglobin = 7/10 peaks, 91/154 residues = 59.1%)
    bench_prots, _ = parse_fasta(BUILTIN_CANDIDATES_FASTA, residue_masses, source_label="Teaching Set")
    bench_pks, _, _ = parse_observed_peaks(DEFAULT_OBSERVED_PEAKS_STR)
    all_bench_peps: List[PeptideRecord] = []
    for bp in bench_prots:
        all_bench_peps.extend(digest_protein_trypsin(bp, residue_masses, max_missed_cleavages=1))
    ex_m = search_peaks_exhaustive(bench_pks, all_bench_peps, tolerance_da=0.5)
    idx_m = SortedMassIndex(all_bench_peps).search_peaks(bench_pks, tolerance_da=0.5)
    equiv_ok = verify_search_equivalence(ex_m, idx_m)
    ranked = summarize_and_rank_candidates(bench_prots, bench_pks, idx_m)
    top = ranked[0]
    others_zero = all(r.distinct_matched_peaks == 0 for r in ranked[1:])
    results.append({
        "Test": "Benchmark dataset (±0.5 Da, 1 MC, 6 UniProt candidates)",
        "Expected": "P02144: 7/10 peaks, 91/154 (59.1%); others 0; index==exhaustive",
        "Actual": (
            f"{top.accession}: {top.distinct_matched_peaks}/10 peaks, "
            f"{top.distinct_covered_residues}/{top.sequence_length} ({top.coverage_pct:.1f}%); "
            f"others_zero={others_zero}; equiv={equiv_ok}"
        ),
        "Status": (
            "PASS"
            if top.accession == "P02144"
            and top.distinct_matched_peaks == 7
            and top.distinct_covered_residues == 91
            and round(top.coverage_pct, 1) == 59.1
            and others_zero
            and equiv_ok
            else "FAIL"
        ),
    })

    return results


# ==============================================================================
# 8. STREAMLIT USER INTERFACE
# ==============================================================================

def render_sequence_coverage_html(sequence: str, covered_positions: Set[int], line_width: int = 60) -> str:
    """Render sequence with highlighted matched residue positions and 1-based coordinate ruler."""
    html_lines = [
        "<div style='font-family: monospace; font-size: 13px; line-height: 1.6; "
        "background: #0e1117; color: #e6edf3; padding: 12px; border-radius: 6px; overflow-x: auto;'>"
    ]
    for start in range(0, len(sequence), line_width):
        chunk = sequence[start : start + line_width]
        ruler = f"<span style='color:#8b949e;'>{start + 1:>4d}  </span>"
        chars = []
        for offset, aa in enumerate(chunk):
            pos = start + offset
            if pos in covered_positions:
                chars.append(
                    f"<span style='background-color:#1f6feb; color:#ffffff; font-weight:bold; "
                    f"padding:1px 2px; border-radius:2px;'>{aa}</span>"
                )
            else:
                chars.append(f"<span style='color:#c9d1d9;'>{aa}</span>")
            if (offset + 1) % 10 == 0 and (offset + 1) < len(chunk):
                chars.append(" ")
        html_lines.append(ruler + "".join(chars) + "<br/>")
    html_lines.append("</div>")
    return "".join(html_lines)


def build_export_csv(
    ranked_summaries: Sequence[CandidateSummary],
    tolerance_da: float,
    max_missed_cleavages: int,
    total_candidates: int,
    total_peaks: int,
) -> str:
    """Create a CSV export containing search settings, summary rankings, and detailed peak matches."""
    buf = io.StringIO()
    writer = csv.writer(buf)

    writer.writerow(["# SECB3103 Peptide Mass Fingerprinting Export"])
    writer.writerow(["Search Setting", "Value"])
    writer.writerow(["Enzyme", "Trypsin (cleave after K/R unless P follows)"])
    writer.writerow(["Ion Type & Charge", "Monoisotopic [M+H]+, charge +1"])
    writer.writerow(["Fixed/Variable Modifications", "None"])
    writer.writerow(["Mass Tolerance (Da)", f"±{tolerance_da}"])
    writer.writerow(["Max Missed Cleavages", max_missed_cleavages])
    writer.writerow(["Candidate Sequences Evaluated", total_candidates])
    writer.writerow(["Valid Unique Observed Peaks", total_peaks])
    writer.writerow([])

    writer.writerow([
        "Rank",
        "Tied",
        "Accession",
        "Protein Name",
        "Sequence Length",
        "Distinct Matched Peaks",
        "Total Observed Peaks",
        "Matched Peaks (%)",
        "Distinct Covered Residues",
        "Sequence Coverage (%)",
        "Coverage Type",
    ])
    for s in ranked_summaries:
        cov_label = "Possible mapped coverage (ambiguous assignments)" if s.has_ambiguous_assignments else "Direct mapped coverage"
        writer.writerow([
            s.rank,
            "Yes" if s.is_tied else "No",
            s.accession,
            s.protein_name,
            s.sequence_length,
            s.distinct_matched_peaks,
            s.total_observed_peaks,
            f"{s.matched_peak_pct:.2f}",
            s.distinct_covered_residues,
            f"{s.coverage_pct:.2f}",
            cov_label,
        ])

    writer.writerow([])
    writer.writerow([
        "Peak ID",
        "Observed m/z",
        "Predicted [M+H]+",
        "Signed Error (Obs - Pred)",
        "Peptide",
        "Accession",
        "Protein Name",
        "Start (0-based)",
        "End (0-based excl.)",
        "Missed Cleavages",
    ])
    for s in ranked_summaries:
        for m in s.matches:
            writer.writerow([
                m.peak_id,
                f"{m.observed_mz:.4f}",
                f"{m.predicted_mz:.4f}",
                f"{m.signed_error:+.4f}",
                m.peptide,
                m.accession,
                m.protein_name,
                m.start,
                m.end,
                m.missed_cleavages,
            ])

    return buf.getvalue()


def run_streamlit_app() -> None:
    st.set_page_config(
        page_title="SECB3103 Protein Identification (PMF)",
        page_icon="🧬",
        layout="wide",
    )

    residue_masses = load_residue_masses("amino_acid_masses.csv")

    st.title("🧬 Peptide Mass Fingerprinting (PMF) Protein Identifier")
    st.caption(
        "SECB3103 Bioinformatics II — Evidence-based candidate ranking with trypsin digestion, "
        "monoisotopic [M+H]+ prediction, and sorted binary-search mass indexing."
    )

    # ---------------- Sidebar: Search Parameters & Inputs ----------------
    with st.sidebar:
        st.header("1. Search Settings")
        tolerance_da = st.number_input(
            "Mass Tolerance (± Da)",
            min_value=0.001,
            max_value=10.0,
            value=0.50,
            step=0.05,
            format="%.3f",
        )
        max_mc = st.selectbox(
            "Max Missed Cleavages",
            options=[0, 1, 2, 3],
            index=1,
        )

        st.markdown("---")
        st.header("2. Observed Peaks (m/z)")
        peak_source = st.radio(
            "Peak Input Mode",
            ["Paste / Edit Peaks", "Upload Peak File (.txt / .csv)"],
            index=0,
        )
        if peak_source == "Paste / Edit Peaks":
            raw_peaks_text = st.text_area(
                "Observed monoisotopic [M+H]+ m/z values",
                value=DEFAULT_OBSERVED_PEAKS_STR,
                height=110,
                help="Accepts spaces, commas, or line breaks.",
            )
        else:
            uploaded_peaks = st.file_uploader("Upload peak list", type=["txt", "csv", "tsv"])
            if uploaded_peaks is not None:
                raw_peaks_text = uploaded_peaks.read().decode("utf-8", errors="replace")
            else:
                raw_peaks_text = ""

        st.markdown("---")
        st.header("3. Candidate Protein Sequences")
        cand_mode = st.selectbox(
            "Candidate Source",
            [
                "Built-in 6 UniProt Teaching Candidates",
                "Retrieve from UniProt by Accession ID",
                "Upload FASTA File (.fasta / .fa)",
                "Paste Labelled Single Sequence",
            ],
            index=0,
        )

    # ---------------- Parse Observed Peaks ----------------
    peaks, peak_issues, duplicate_peaks = parse_observed_peaks(raw_peaks_text)

    # ---------------- Load Candidate Sequences ----------------
    candidates: List[ProteinRecord] = []
    candidate_errors: List[str] = []
    fasta_for_download = BUILTIN_CANDIDATES_FASTA

    if cand_mode == "Built-in 6 UniProt Teaching Candidates":
        candidates, candidate_errors = parse_fasta(
            BUILTIN_CANDIDATES_FASTA,
            residue_masses,
            source_label="Built-in Teaching FASTA",
            retrieval_date="2026-01-01 (Canonical UniProt)",
        )
    elif cand_mode == "Retrieve from UniProt by Accession ID":
        default_accs = ", ".join(acc for acc, _ in TEACHING_CANDIDATE_ACCESSIONS)
        acc_input = st.sidebar.text_input(
            "UniProt Accession IDs (comma/space separated)",
            value=default_accs,
        )
        acc_list = [a.strip() for a in re.split(r"[\s,;]+", acc_input) if a.strip()]
        if acc_list:
            with st.spinner("Fetching canonical FASTA records from UniProt..."):
                candidates, candidate_errors, fetched_fasta = fetch_uniprot_fasta(acc_list, residue_masses)
                if fetched_fasta:
                    fasta_for_download = fetched_fasta
    elif cand_mode == "Upload FASTA File (.fasta / .fa)":
        uploaded_fasta = st.sidebar.file_uploader("Upload FASTA file", type=["fasta", "fa", "txt"])
        if uploaded_fasta is not None:
            fasta_text = uploaded_fasta.read().decode("utf-8", errors="replace")
            fasta_for_download = fasta_text
            candidates, candidate_errors = parse_fasta(
                fasta_text,
                residue_masses,
                source_label=f"Uploaded ({uploaded_fasta.name})",
            )
    elif cand_mode == "Paste Labelled Single Sequence":
        single_label = st.sidebar.text_input("Sequence Label / Accession", value="CUSTOM_SEQ_1")
        single_name = st.sidebar.text_input("Protein Name", value="User-supplied sequence")
        single_seq_raw = st.sidebar.text_area(
            "Amino Acid Sequence (single-letter codes)",
            value="MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEK",
            height=120,
        )
        valid_seq, cleaned_seq, seq_err = validate_sequence(single_seq_raw, residue_masses)
        if valid_seq:
            candidates = [
                ProteinRecord(
                    accession=single_label.strip() or "CUSTOM_SEQ_1",
                    name=single_name.strip() or "User-supplied sequence",
                    sequence=cleaned_seq,
                    sequence_version="User",
                    retrieval_date=dt.date.today().isoformat(),
                    source="Manual Paste",
                )
            ]
            fasta_for_download = f">{candidates[0].accession} {candidates[0].name}\n{cleaned_seq}\n"
        else:
            candidate_errors.append(seq_err)

    # ---------------- Assumptions & Input Diagnostics ----------------
    with st.expander("Search Model Assumptions & Input Diagnostics", expanded=False):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                f"""
                **Search Parameters & Assumptions**
                - **Peak Type:** Processed monoisotopic $[M+H]^{{+}}$ ions, charge $+1$
                - **Digestion Rule:** Trypsin — cleave C-terminal to `K` or `R` unless followed by `P`
                - **Missed Cleavages:** Up to **{max_mc}** contiguous missed cleavage(s)
                - **Mass Tolerance:** **$\pm {tolerance_da:.3f}$ Da**
                - **Modifications:** None (initial Met and signal peptides retained as supplied)
                - **Theoretical Mass Formula:** $\sum \text{{residue masses}} + 18.010565\text{{ (H}}_2\text{{O)}} + 1.007276\text{{ (H}}^+\text{{)}}$
                """
            )
        with col_b:
            st.markdown("**Candidate Database Metadata**")
            if candidates:
                meta_df = pd.DataFrame([
                    {
                        "Accession": c.accession,
                        "Name": c.name,
                        "Length (aa)": len(c.sequence),
                        "Version": c.sequence_version,
                        "Retrieved": c.retrieval_date,
                        "Source": c.source,
                    }
                    for c in candidates
                ])
                st.dataframe(meta_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download candidates.fasta",
                    data=fasta_for_download,
                    file_name="candidates.fasta",
                    mime="text/plain",
                )

    for err in peak_issues:
        st.warning(f"Peak Input Warning: {err}")
    if duplicate_peaks:
        st.info(
            f"Removed {len(duplicate_peaks)} exact duplicate observed peak(s): "
            f"{', '.join(f'{d:.4f}' for d in duplicate_peaks)}"
        )
    for err in candidate_errors:
        st.error(f"Sequence Retrieval / Validation Error: {err}")

    if not peaks or not candidates:
        st.info("Provide at least one valid observed peak and one valid candidate sequence to run the search.")
        return

    # ---------------- Execute Digestion & Both Search Strategies ----------------
    all_peptides: List[PeptideRecord] = []
    for prot in candidates:
        all_peptides.extend(digest_protein_trypsin(prot, residue_masses, max_missed_cleavages=max_mc))

    exhaustive_matches = search_peaks_exhaustive(peaks, all_peptides, tolerance_da)
    mass_index = SortedMassIndex(all_peptides)
    indexed_matches = mass_index.search_peaks(peaks, tolerance_da)
    search_verified = verify_search_equivalence(exhaustive_matches, indexed_matches)

    ranked_summaries = summarize_and_rank_candidates(candidates, peaks, indexed_matches)

    # ---------------- Interpretive Scope Banner ----------------
    if len(candidates) == 1:
        st.info(
            "**Single-Sequence Mode (Compatibility Evaluation):** Only one candidate sequence was provided. "
            "Results below assess sequence compatibility with the observed peaks rather than competitive "
            "identification across a proteome."
        )
    else:
        st.info(
            f"**Multi-Sequence Mode (Database Comparison across {len(candidates)} candidates):** "
            "Rankings reflect relative support within the supplied database only. A high score or coverage "
            "percentage is not a formal statistical probability of correct identification."
        )

    # ---------------- Main Navigation Tabs ----------------
    tab_rank, tab_matches, tab_cov, tab_tests = st.tabs([
        "1. Candidate Ranking & Evidence",
        "2. Detailed Peak Matches & Spectrum",
        "3. Sequence Coverage Map",
        "4. Index Complexity & Verification Tests",
    ])

    # ---- TAB 1: Ranked Table ----
    with tab_rank:
        top_cand = ranked_summaries[0]
        if top_cand.distinct_matched_peaks == 0:
            st.warning(
                "No candidate proteins matched any observed peaks within "
                f"±{tolerance_da:.3f} Da and {max_mc} missed cleavage(s)."
            )
        elif top_cand.distinct_matched_peaks < 3:
            st.warning(
                f"Weak support: Top candidate **{top_cand.accession} ({top_cand.protein_name})** "
                f"matched only {top_cand.distinct_matched_peaks}/{len(peaks)} peak(s)."
            )

        if any(s.is_tied for s in ranked_summaries if s.distinct_matched_peaks > 0):
            st.warning("Tied rankings detected among matching candidates — inspect detailed peptide assignments.")

        rank_rows = []
        for s in ranked_summaries:
            cov_label = (
                f"{s.coverage_pct:.1f}% (possible mapped coverage)"
                if s.has_ambiguous_assignments
                else f"{s.coverage_pct:.1f}%"
            )
            rank_rows.append({
                "Rank": f"{s.rank} (Tie)" if s.is_tied else str(s.rank),
                "Accession": s.accession,
                "Candidate Protein": s.protein_name,
                "Length": s.sequence_length,
                "Matched Peaks": f"{s.distinct_matched_peaks} / {s.total_observed_peaks}",
                "Matched (%)": round(s.matched_peak_pct, 1),
                "Covered Residues": f"{s.distinct_covered_residues} / {s.sequence_length}",
                "Sequence Coverage": cov_label,
                "Ambiguous Peaks": "Yes" if s.has_ambiguous_assignments else "No",
            })

        st.dataframe(pd.DataFrame(rank_rows), use_container_width=True, hide_index=True)

        csv_data = build_export_csv(
            ranked_summaries,
            tolerance_da=tolerance_da,
            max_missed_cleavages=max_mc,
            total_candidates=len(candidates),
            total_peaks=len(peaks),
        )
        st.download_button(
            "Download Full Results & Search Settings (CSV)",
            data=csv_data,
            file_name="pmf_identification_results.csv",
            mime="text/csv",
        )

    # ---- TAB 2: Detailed Matches & Spectrum ----
    with tab_matches:
        selected_acc = st.selectbox(
            "Inspect Candidate Protein",
            options=[s.accession for s in ranked_summaries],
            format_func=lambda acc: next(
                f"{s.accession} — {s.protein_name} ({s.distinct_matched_peaks}/{s.total_observed_peaks} peaks, {s.coverage_pct:.1f}% cov)"
                for s in ranked_summaries
                if s.accession == acc
            ),
        )
        sel_summary = next(s for s in ranked_summaries if s.accession == selected_acc)

        c1, c2, c3 = st.columns(3)
        c1.metric("Distinct Matched Peaks", f"{sel_summary.distinct_matched_peaks} / {sel_summary.total_observed_peaks}")
        c2.metric("Matched Peak Percentage", f"{sel_summary.matched_peak_pct:.1f}%")
        c3.metric(
            "Possible Mapped Coverage" if sel_summary.has_ambiguous_assignments else "Sequence Coverage",
            f"{sel_summary.coverage_pct:.1f}% ({sel_summary.distinct_covered_residues}/{sel_summary.sequence_length} aa)",
        )

        if sel_summary.has_ambiguous_assignments:
            st.warning(
                "One or more observed peaks matched multiple candidate peptides in this protein. "
                "Coverage is reported as **possible mapped coverage** without double-counting overlapping residues."
            )

        st.subheader("Matched Peak Assignments")
        if sel_summary.matches:
            match_df = pd.DataFrame([
                {
                    "Peak ID": m.peak_id,
                    "Observed m/z": round(m.observed_mz, 4),
                    "Predicted [M+H]+": round(m.predicted_mz, 4),
                    "Signed Error (Obs - Pred)": round(m.signed_error, 4),
                    "Peptide": m.peptide,
                    "Accession": m.accession,
                    "Start (0-based)": m.start,
                    "End (excl.)": m.end,
                    "Missed Cleavages": m.missed_cleavages,
                }
                for m in sel_summary.matches
            ])
            st.dataframe(match_df, use_container_width=True, hide_index=True)
        else:
            st.info("No observed peaks matched theoretical peptides from this protein.")

        st.subheader("Observed Spectrum Breakdown (Matched vs. Unmatched Peaks)")
        matched_ids = {m.peak_id for m in sel_summary.matches}
        spec_df = pd.DataFrame([
            {
                "Peak ID": pk.peak_id,
                "Observed m/z": pk.mz,
                "Status": "Matched" if pk.peak_id in matched_ids else "Unmatched",
                "Signal Intensity (schematic)": 1.0,
            }
            for pk in peaks
        ])
        st.bar_chart(spec_df.set_index("Observed m/z")["Signal Intensity (schematic)"])

        if sel_summary.unmatched_peaks:
            unmatched_str = ", ".join(f"#{p.peak_id} ({p.mz:.2f})" for p in sel_summary.unmatched_peaks)
            st.markdown(f"**Unmatched Peaks ({len(sel_summary.unmatched_peaks)}):** {unmatched_str}")
        else:
            st.success("All observed peaks were matched to this candidate.")

    # ---- TAB 3: Sequence Coverage ----
    with tab_cov:
        cov_acc = st.selectbox(
            "Select Candidate for Sequence Map",
            options=[s.accession for s in ranked_summaries],
            key="cov_select",
            format_func=lambda acc: next(
                f"{s.accession} — {s.protein_name} ({s.coverage_pct:.1f}%)"
                for s in ranked_summaries
                if s.accession == acc
            ),
        )
        cov_prot = next(c for c in candidates if c.accession == cov_acc)
        cov_sum = next(s for s in ranked_summaries if s.accession == cov_acc)

        label_type = "Possible Mapped Coverage" if cov_sum.has_ambiguous_assignments else "Sequence Coverage"
        st.markdown(
            f"**{cov_prot.accession} ({cov_prot.name})** — {label_type}: "
            f"**{cov_sum.distinct_covered_residues} / {cov_sum.sequence_length} residues ({cov_sum.coverage_pct:.1f}%)**"
        )
        st.markdown(
            render_sequence_coverage_html(cov_prot.sequence, cov_sum.covered_positions),
            unsafe_allow_html=True,
        )

    # ---- TAB 4: Complexity & Verification Tests ----
    with tab_tests:
        st.subheader("Search Algorithm Verification & Complexity Analysis")
        st.success(
            f"Exhaustive vs. Sorted Binary-Search Index Equivalence Check: "
            f"{'VERIFIED IDENTICAL' if search_verified else 'MISMATCH'} "
            f"({len(indexed_matches)} total candidate-peak match pairs returned)."
        )
        st.markdown(
            """
            - **Exhaustive Search Complexity:** $\mathcal{O}(P \cdot M + K)$, where $P$ is the number of observed peaks,
              $M$ is the total number of theoretical peptides across all candidates, and $K$ is the number of accepted matches.
              Every peak is compared against every theoretical peptide.
            - **Sorted Mass Index (Binary Search) Complexity:**
              - *Index construction:* $\mathcal{O}(M \log M)$ to sort all theoretical peptide records by predicted $[M+H]^+$.
              - *Querying:* $\mathcal{O}(P \log M + K)$, using `bisect_left` and `bisect_right` to locate the lower and upper
                tolerance boundaries for each peak in $\mathcal{O}(\log M)$ time and then scanning only the $K$ records inside the window
                (retaining all identical masses).
            """
        )

        st.subheader("Automated Edge-Case & Benchmark Test Suite (Section 8)")
        test_df = pd.DataFrame(run_verification_suite(residue_masses))
        st.dataframe(test_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    if st is not None:
        run_streamlit_app()
    else:
        # CLI fallback to execute verification tests directly with `python app.py`
        masses = load_residue_masses("amino_acid_masses.csv")
        for row in run_verification_suite(masses):
            print(f"[{row['Status']}] {row['Test']}: {row['Actual']}")
Processed and analyzed in code