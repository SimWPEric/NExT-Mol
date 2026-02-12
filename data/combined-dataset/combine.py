import pandas as pd
from pathlib import Path

# =========================
# CONFIGURATION FLAGS
# =========================
INCLUDE_DATASET_1 = True
INCLUDE_DATASET_2 = True
INCLUDE_DATASET_3 = True
INCLUDE_DATASET_4 = True

# =========================
# FILE PATHS
# =========================
BASE_DIR = Path(__file__).resolve().parent          
RAW_DATASET_DIR = BASE_DIR.parent / "raw-dataset"  

DATASET_1_PATH = RAW_DATASET_DIR / "[1] Project1 - LNP data from lib251104.xlsx"
DATASET_2_PATH = RAW_DATASET_DIR / "[2] all_data.xlsx"
DATASET_3_PATH = RAW_DATASET_DIR / "[3] 0913_0916_unique_mean.xlsx"
DATASET_4_PATH = RAW_DATASET_DIR / "[4] AGILE_smiles_with_value_group.xlsx"

# =========================
# STANDARD OUTPUT COLUMNS
# =========================
OUTPUT_COLUMNS = [
    "dataset_source",
    "Ionizable_Lipid_Smiles",
    "Ionizable_Lipid_ID",
    "Luciferase mRNA Expression Efficiency",
]

combined_rows = []

# =========================
# DATASET 1
# =========================
if INCLUDE_DATASET_1:
    df1 = pd.read_excel(DATASET_1_PATH)

    temp = pd.DataFrame({
        "dataset_source": DATASET_1_PATH.name,
        "Ionizable_Lipid_Smiles": df1.get("SMILES"),
        "Ionizable_Lipid_ID": None,  
        "Luciferase mRNA Expression Efficiency": df1.get("Y2"),
    })

    combined_rows.append(temp)

# =========================
# DATASET 2
# =========================
if INCLUDE_DATASET_2:
    df2 = pd.read_excel(DATASET_2_PATH)

    temp = pd.DataFrame({
        "dataset_source": DATASET_2_PATH.name,
        "Ionizable_Lipid_Smiles": df2.get("smiles"),
        "Ionizable_Lipid_ID": df2.get("Lipid_name"), 
        "Luciferase mRNA Expression Efficiency": df2.get("unnormalized_delivery"), 
    })

    combined_rows.append(temp)

# =========================
# DATASET 3 
# =========================
if INCLUDE_DATASET_3:
    df3 = pd.read_excel(DATASET_3_PATH)

    temp = pd.DataFrame({
        "dataset_source": DATASET_3_PATH.name,
        "Ionizable_Lipid_Smiles": df3.get("Ionizable_Lipid_Smiles"),
        "Ionizable_Lipid_ID": df3.get("Ionizable_Lipid_ID"),
        "Luciferase mRNA Expression Efficiency": df3.get("Luciferase mRNA Expression Efficiency"),
    })

    combined_rows.append(temp)

# =========================
# DATASET 4
# =========================
if INCLUDE_DATASET_4:
    df4 = pd.read_excel(DATASET_4_PATH)

    temp = pd.DataFrame({
        "dataset_source": DATASET_4_PATH.name,
        "Ionizable_Lipid_Smiles": df4.get("combined_mol_SMILES"),
        "Ionizable_Lipid_ID": df4.get("label"),
        "Luciferase mRNA Expression Efficiency": df4.get("expt_Hela"),
    })

    combined_rows.append(temp)

# =========================
# COMBINE & EXPORT
# =========================
combined_df = pd.concat(combined_rows, ignore_index=True)
combined_df = combined_df[OUTPUT_COLUMNS]

combined_df.to_excel("combined.xlsx", index=False)

print("combined.xlsx successfully generated")
