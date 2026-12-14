"""
Menyiapkan data untuk dashboard dari hasil notebook.
Jalankan SEKALI setelah notebook selesai:
    python prepare_data.py --csv output/23A_BigData_1_HasilOlahData.csv --model-dir model

Output:
- data/kiva_dashboard.parquet : data pinjaman ringkas (±10x lebih kecil dari CSV)
- data/model_params.json      : parameter scaler + centroid K-Means dalam JSON,
                                sehingga dashboard tidak bergantung pada versi scikit-learn
"""
import argparse, json, os
import numpy as np
import pandas as pd

ISO_OVERRIDE = {
    "Cote D'Ivoire": "CIV", "The Democratic Republic of the Congo": "COD", "Congo": "COG",
    "Myanmar (Burma)": "MMR", "Lao People's Democratic Republic": "LAO", "Kosovo": "XKX",
    "Palestine": "PSE", "Turkey": "TUR", "Vietnam": "VNM", "Moldova": "MDA",
    "Bolivia": "BOL", "Tanzania": "TZA", "Kyrgyzstan": "KGZ",
}

def to_iso3(name):
    if name in ISO_OVERRIDE:
        return ISO_OVERRIDE[name]
    try:
        import pycountry
        return pycountry.countries.lookup(name).alpha_3
    except Exception:
        try:
            import pycountry
            return pycountry.countries.search_fuzzy(name)[0].alpha_3
        except Exception:
            return None

def main(csv, model_dir, out_dir="data", k_eval_json=None):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv)
    df["n_female"] = (df["female_ratio"] * df["group_size"]).round().astype("int16")
    df["funding_gap"] = (df["loan_amount"] - df["funded_amount"]).clip(lower=0)
    df["gender_group"] = pd.cut(df["female_ratio"], [-0.01, 0, 0.99, 1],
                                labels=["Laki-laki", "Campuran", "Perempuan"]).astype(str)
    iso = {c: to_iso3(c) for c in df["country"].unique()}
    df["iso3"] = df["country"].map(iso)
    missing = [c for c, v in iso.items() if v is None]
    if missing:
        print("Negara tanpa kode ISO (tidak tampil di peta):", missing)

    for c in ["sector", "activity", "country", "repayment_interval", "Segment", "gender_group", "iso3"]:
        df[c] = df[c].astype("category")
    for c in ["loan_amount", "funded_amount", "term_in_months", "female_ratio", "funding_ratio",
              "amount_per_lender", "days_to_fund", "pca1", "pca2", "funding_gap"]:
        df[c] = df[c].astype("float32")
    for c in ["year", "group_size", "lender_count", "fully_funded", "cluster"]:
        df[c] = df[c].astype("int32")
    df.to_parquet(f"{out_dir}/kiva_dashboard.parquet", index=False, compression="zstd")

    import joblib
    km = joblib.load(f"{model_dir}/kmeans_model.pkl")
    sc = joblib.load(f"{model_dir}/scaler.pkl")
    pre = json.load(open(f"{model_dir}/preprocess.json"))
    params = {
        "features": pre["features"], "skewed_log1p": pre["skewed_log1p"], "clip_bounds": pre["clip_bounds"],
        "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
        "centers": km.cluster_centers_.tolist(), "metrics": pre["metrics"],
        "segment_map_notebook": pre["segment_map"],
    }
    if k_eval_json:
        params["k_eval"] = json.load(open(k_eval_json))
    json.dump(params, open(f"{out_dir}/model_params.json", "w"), indent=2)
    print("Selesai:", df.shape, "->", out_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model-dir", default="model")
    ap.add_argument("--k-eval", default=None, help="opsional: JSON hasil evaluasi k")
    a = ap.parse_args()
    main(a.csv, a.model_dir, k_eval_json=a.k_eval)
