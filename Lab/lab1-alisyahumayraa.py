import streamlit as st
from Bio import Entrez, SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis


st.set_page_config(
    page_title="Bioinformatics Lab 1: Protein Sequence Analysis",
    layout="wide"
)


def retrieve_data(id):
    """
    Retrieves the protein sequence data from NCBI Entrez based on the given UniProt / NCBI ID.
    
    Parameters:
        id (str): UniProt or NCBI Protein ID (e.g., 'P04637')
        
    Returns:
        Bio.SeqRecord.SeqRecord: Retrieved FASTA record object, or None if retrieval fails.
    """
    Entrez.email = "alisyahumayraa@graduate.utm.my"  
    try:
        handle = Entrez.efetch(db="protein", id=id.strip(), rettype="fasta", retmode="text")
        record = SeqIO.read(handle, "fasta")
        handle.close()
        return record
    except Exception as e:
        st.error(f"Error retrieving sequence for ID '{id}': {e}")
        return None


def get_basic_analysis(sequence):
    """
    Analyses the given protein sequence and returns basic biochemical metrics.
    
    Parameters:
        sequence (str or Seq): Protein amino acid sequence
        
    Returns:
        dict: Dictionary containing length, amino acid counts, molecular weight, and pI.
    """
    seq_str = str(sequence).upper()
    seq_analysis = ProteinAnalysis(seq_str)
    
    analysis_outcome = {
        "length": len(seq_str),
        "aa_counts": seq_analysis.count_amino_acids(),
        "molecular_weight": seq_analysis.molecular_weight(),
        "isoelectric_point": seq_analysis.isoelectric_point()
    }
    return analysis_outcome

#UI/UX Design and Layout

def main():
    st.title(" Lab 1: Protein Sequence Retriever & Analyzer")
    st.markdown("---")

    with st.status("Please enter a valid UniProt / NCBI Protein ID to retrieve and analyze the protein sequence."):
        st.header("Input Parameters")
        protein_id = st.text_input("Enter UniProt / NCBI Protein ID:", value="P04637", help="Example: P04637 (Human p53)")
        retrieve_btn = st.button("Retrieve & Analyze", type="primary", use_container_width=True)
        
        st.markdown("---")
        st.markdown("### Instructions")
        st.markdown("""
        1. Enter a valid **UniProt** or **NCBI** accession ID.
        2. Click **Retrieve & Analyze**.
        3. View sequence metadata, metrics, and amino acid composition below.
        """)

    
    if retrieve_btn:
        if not protein_id.strip():
            st.warning(" Please enter a valid UniProt / NCBI Protein ID.")
        else:
            with st.spinner(f"Fetching protein record `{protein_id}` from NCBI Entrez..."):
                record = retrieve_data(protein_id)
                
            if record:
                st.success(" Sequence successfully retrieved!")
                
                
                analysis = get_basic_analysis(record.seq)

               
                st.subheader(" Basic Protein Information")
                col_info1, col_info2 = st.columns(2)
                with col_info1:
                    st.markdown(f"**ID / Name:** `{record.name}`")
                    st.markdown(f"**Accession ID:** `{record.id}`")
                with col_info2:
                    st.markdown(f"**Description:** {record.description}")

                st.markdown("---")

                
                st.subheader(" Basic Sequence Analysis")
                
                col1, col2, col3 = st.columns(3)
                col1.metric(label="Sequence Length", value=f"{analysis['length']} aa")
                col2.metric(label="Molecular Weight", value=f"{analysis['molecular_weight']:.2f} Da")
                col3.metric(label="Isoelectric Point (pI)", value=f"{analysis['isoelectric_point']:.2f}")

                
                with st.expander(" View Raw Protein Sequence (FASTA)", expanded=True):
                    st.code(record.seq, language="text")

                
                st.subheader(" Amino Acid Composition")
                aa_counts = analysis['aa_counts']
                
                aa_col1, aa_col2 = st.columns([1, 2])
                with aa_col1:
                    st.dataframe(
                        {"Amino Acid": list(aa_counts.keys()), "Count": list(aa_counts.values())},
                        use_container_width=True,
                        height=300
                    )

if __name__ == "__main__":
    main()