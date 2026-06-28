from chembl_webresource_client.new_client import new_client
import pandas as pd
import numpy as np

target_api = new_client.target
activity_api = new_client.activity

bone_targets = ["CTSK", "RANKL", "ESR1"]

# -------------------------
# 1. Find targets
# -------------------------
targets = []

for kw in bone_targets:
    res = target_api.search(kw)
    targets.extend(res)

targets_df = pd.DataFrame(targets)[["target_chembl_id", "pref_name"]].dropna()

print("Targets found:", len(targets_df))

# -------------------------
# 2. Extract activities
# -------------------------
data_list = []

for tid in targets_df["target_chembl_id"].unique():

    acts = activity_api.filter(
        target_chembl_id=tid,
        standard_type="IC50"
    )

    df = pd.DataFrame.from_dict(acts)

    if len(df) > 0:
        data_list.append(df)

full_df = pd.concat(data_list, ignore_index=True)

# -------------------------
# 3. Clean dataset
# -------------------------
full_df = full_df[[
    "canonical_smiles",
    "standard_value",
    "standard_units",
    "target_chembl_id"
]].dropna()

full_df = full_df[full_df["standard_units"] == "nM"]

# remove invalid values
full_df = full_df[full_df["standard_value"].astype(float) > 0]

# -------------------------
# 4. Convert to pIC50
# -------------------------
full_df["pIC50"] = -np.log10(full_df["standard_value"].astype(float) * 1e-9)

print("Final dataset size:", len(full_df))
