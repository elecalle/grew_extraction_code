from pathlib import Path
import pandas as pd


# ---- pathS 
CLAUSE_CSV = Path("che_XP_overtnull_clause.csv")
XP_CSV = Path("che_XP_overtnull_xp.csv")

# -- Settings ----
TOP_N = 30  # how many top sequences/pairs to show


def load_data():
    clause = pd.read_csv(CLAUSE_CSV)
    xp = pd.read_csv(XP_CSV)

    # basic sanity checks / types
    if "xp_count" in clause.columns:
        clause["xp_count"] = pd.to_numeric(clause["xp_count"], errors="coerce").fillna(0).astype(int)
    if "xp_count_in_clause" in xp.columns:
        xp["xp_count_in_clause"] = pd.to_numeric(xp["xp_count_in_clause"], errors="coerce").fillna(0).astype(int)
    if "xp_rank" in xp.columns:
        xp["xp_rank"] = pd.to_numeric(xp["xp_rank"], errors="coerce").fillna(0).astype(int)

    return clause, xp


def overall_counts(clause: pd.DataFrame):
    # One row per (CHE, V) clause example
    n_examples = len(clause)

    # Distribution of xp_count
    dist = clause["xp_count"].value_counts().sort_index()

    # Threshold counts: >1, >2, >3, >4, >5
    thresholds = {f"> {k}": int((clause["xp_count"] > k).sum()) for k in [1, 2, 3, 4, 5]}

    # Also useful: >=2, >=3, ...
    ge_thresholds = {f">= {k}": int((clause["xp_count"] >= k).sum()) for k in [2, 3, 4, 5, 6]}

    return n_examples, dist, thresholds, ge_thresholds


def sequence_stats(clause: pd.DataFrame):
    """
    "How many examples contain what" as sequences:
      - by dependency relation sequence (xp_deprels)
      - by phrase type sequence (xp_types) if present
    """
    out = {}

    if "xp_deprels" in clause.columns:
        # normalize a bit (strip spaces)
        seq = clause["xp_deprels"].fillna("").astype(str).str.strip()
        out["deprel_sequences"] = seq.value_counts().head(TOP_N)

    if "xp_types" in clause.columns:
        seq = clause["xp_types"].fillna("").astype(str).str.strip()
        out["phrase_type_sequences"] = seq.value_counts().head(TOP_N)

    # TThis is to look at "sets ignoring order" if needed (optional)
    if "xp_deprels" in clause.columns:
        unordered = (
            clause["xp_deprels"]
            .fillna("")
            .astype(str)
            .apply(lambda s: "|".join(sorted([x.strip() for x in s.split("|") if x.strip()])))
        )
        out["deprel_unordered_multiset"] = unordered.value_counts().head(TOP_N)

    return out


def _build_precedence_pairs(
    xp: pd.DataFrame,
    label_col: str,
    mode: str = "adjacent",
):
    """
    Build precedence pairs from xp-level long data.

    mode:
      - "adjacent": only consecutive pairs by rank (XP1 ≺ XP2, XP2 ≺ XP3, ...)
      - "allpairs": all i<j within clause (XP1 ≺ XP2, XP1 ≺ XP3, XP2 ≺ XP3, ...)
    """
    needed = {"clause_key", "xp_rank", label_col}
    missing = needed - set(xp.columns)
    if missing:
        raise ValueError(f"Missing columns in XP CSV needed for precedence: {missing}")

    # keep only clauses with at least 2 XPs (using xp_count_in_clause if available, else compute)
    x = xp.copy()
    if "xp_count_in_clause" in x.columns:
        x = x[x["xp_count_in_clause"] >= 2]
    else:
        counts = x.groupby("clause_key")["xp_rank"].transform("count")
        x = x[counts >= 2]

    # Sort within clause
    x = x.sort_values(["clause_key", "xp_rank"])

    pairs = []
    for clause_key, g in x.groupby("clause_key", sort=False):
        labels = g[label_col].fillna("").astype(str).tolist()
        ranks = g["xp_rank"].tolist()

        # defensive: make sure labels align with rank order
        # (they should, because we sorted)
        n = len(labels)
        if n < 2:
            continue

        if mode == "adjacent":
            for i in range(n - 1):
                pairs.append((clause_key, ranks[i], labels[i], ranks[i + 1], labels[i + 1]))
        elif mode == "allpairs":
            for i in range(n - 1):
                for j in range(i + 1, n):
                    pairs.append((clause_key, ranks[i], labels[i], ranks[j], labels[j]))
        else:
            raise ValueError("mode must be 'adjacent' or 'allpairs'")

    pairs_df = pd.DataFrame(
        pairs,
        columns=["clause_key", "left_rank", "left_label", "right_rank", "right_label"],
    )
    pairs_df["pair"] = pairs_df["left_label"] + " ≺ " + pairs_df["right_label"]
    return pairs_df


def precedence_stats(xp: pd.DataFrame):
    """
    Precedence statistics for:
      - XP_deprel (syntactic dependency label)
      - XP_phrase_type or XP_type (depending on what your current extractor writes)

    Produces:
      - top adjacent precedence pairs
      - top all-pairs precedence pairs
      - optional directional comparisons (A≺B vs B≺A) if you want them
    """
    results = {}

    # --- choose the phrase type column name based on your current file ---
    phrase_type_col = None
    for c in ["XP_phrase_type", "XP_type"]:
        if c in xp.columns:
            phrase_type_col = c
            break

    # Adjacent precedence (maybe most interpretable for cartography-like sequences?)
    adj_dep = _build_precedence_pairs(xp, "XP_deprel", mode="adjacent")
    results["adjacent_deprel_pairs_top"] = adj_dep["pair"].value_counts().head(TOP_N)

    all_dep = _build_precedence_pairs(xp, "XP_deprel", mode="allpairs")
    results["allpairs_deprel_pairs_top"] = all_dep["pair"].value_counts().head(TOP_N)

    if phrase_type_col:
        adj_type = _build_precedence_pairs(xp, phrase_type_col, mode="adjacent")
        results["adjacent_phrase_type_pairs_top"] = adj_type["pair"].value_counts().head(TOP_N)

        all_type = _build_precedence_pairs(xp, phrase_type_col, mode="allpairs")
        results["allpairs_phrase_type_pairs_top"] = all_type["pair"].value_counts().head(TOP_N)

    # Optional: directional balance table for a manageable set of labels
    # (Shows A<B and B<A counts side-by-side for deprel pairs.)
    # This is often the most useful “precedence statistic” summary.
    def directional_table(pairs_df: pd.DataFrame, max_labels: int = 20):
        # find most frequent labels overall
        labels = pd.concat([pairs_df["left_label"], pairs_df["right_label"]]).value_counts().head(max_labels).index
        sub = pairs_df[pairs_df["left_label"].isin(labels) & pairs_df["right_label"].isin(labels)].copy()
        ct = pd.crosstab(sub["left_label"], sub["right_label"])
        return ct

    results["adjacent_deprel_directional_crosstab"] = directional_table(adj_dep)

    if phrase_type_col:
        adj_type = _build_precedence_pairs(xp, phrase_type_col, mode="adjacent")
        results["adjacent_phrase_type_directional_crosstab"] = pd.crosstab(adj_type["left_label"], adj_type["right_label"])

    return results


def main():
    clause, xp = load_data()

    # 1) Overall counts and thresholds
    n_examples, dist, gt, ge = overall_counts(clause)
    print("\n=== OVERALL ===")
    print(f"Total extracted clause examples (rows in che_lp_clause.csv): {n_examples}")

    print("\nDistribution of xp_count (how many LP XPs per clause):")
    print(dist.to_string())

    print("\nCounts with more than k XPs:")
    for k, v in gt.items():
        print(f"  {k}: {v}")

    print("\nCounts with at least k XPs:")
    for k, v in ge.items():
        print(f"  {k}: {v}")

    # 2) “What examples contain what” (sequences)
    seq = sequence_stats(clause)
    print("\n=== TOP SEQUENCES (CLAUSE-LEVEL) ===")
    if "deprel_sequences" in seq:
        print("\nTop deprel sequences (xp_deprels):")
        print(seq["deprel_sequences"].to_string())

    if "phrase_type_sequences" in seq:
        print("\nTop phrase type sequences (xp_types):")
        print(seq["phrase_type_sequences"].to_string())

    print("\nTop unordered deprel multisets (ignores order; useful diagnostic):")
    print(seq["deprel_unordered_multiset"].to_string())

    # 3) Precedence statistics (XP-level)
    prec = precedence_stats(xp)
    print("\n=== PRECEDENCE (XP-LEVEL) ===")

    print("\nTop adjacent precedence pairs by deprel:")
    print(prec["adjacent_deprel_pairs_top"].to_string())

    print("\nTop all-pairs precedence by deprel:")
    print(prec["allpairs_deprel_pairs_top"].to_string())

    if "adjacent_phrase_type_pairs_top" in prec:
        print("\nTop adjacent precedence pairs by phrase type:")
        print(prec["adjacent_phrase_type_pairs_top"].to_string())

        print("\nTop all-pairs precedence by phrase type:")
        print(prec["allpairs_phrase_type_pairs_top"].to_string())

    print("\nDirectional crosstab (adjacent, deprel) for the most frequent labels:")
    print(prec["adjacent_deprel_directional_crosstab"].to_string())

    if "adjacent_phrase_type_directional_crosstab" in prec:
        print("\nDirectional crosstab (adjacent, phrase type):")
        print(prec["adjacent_phrase_type_directional_crosstab"].to_string())


if __name__ == "__main__":
    main()
