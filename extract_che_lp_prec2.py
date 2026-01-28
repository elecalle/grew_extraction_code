import csv
from pathlib import Path

# === PATHS ===
INPUT_CONLLU_DIR = Path("che_XP_overtNullsubj")   #change to relevant folder names 
OUTPUT_CSV = "che_XP_overtnull_xp.csv"

# optional clause-level file (one row per clause with ordered XP sequence).
# if you want only ONE output, set this to None.
OUTPUT_CLAUSE_CSV = "che_XP_overtnull_clause.csv"


LP_DEPRELS = {
    "obj", "iobj", "obl", "obl:arg", "obl:tmod",
    "advmod", "ccomp", "csubj", "advcl",
    "dislocated", "discourse", "vocative"
}

XP_UPOS = {"NOUN", "PROPN", "ADV", "ADP", "ADJ", "INTJ"}
SUBJ_DEPRELS = {"nsubj", "nsubj:pass"}


def parse_feats(feats_str: str) -> dict:
    if not feats_str or feats_str == "_":
        return {}
    d = {}
    for part in feats_str.split("|"):
        if "=" in part:
            k, v = part.split("=", 1)
            d[k] = v
    return d


def read_conllu_sentences(path: Path):
    sent = []
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                if sent:
                    yield meta, sent
                sent = []
                meta = {}
                continue

            if line.startswith("#"):
                if line.startswith("# text ="):
                    meta["text"] = line[len("# text = "):]
                elif line.startswith("# sent_id ="):
                    meta["sent_id"] = line[len("# sent_id = "):]
                continue

            parts = line.split("\t")
            if len(parts) < 8:
                continue

            tid = parts[0]
            # skip multiword tokens and empty nodes
            if "-" in tid or "." in tid:
                continue

            sent.append({
                "id": int(parts[0]),
                "form": parts[1],
                "lemma": parts[2],
                "upos": parts[3],
                "xpos": parts[4],
                "feats_raw": parts[5],
                "feats": parse_feats(parts[5]),
                "head": int(parts[6]),
                "deprel": parts[7],
            })

    if sent:
        yield meta, sent


def build_children(sent):
    children = {t["id"]: [] for t in sent}
    for t in sent:
        children.setdefault(t["head"], []).append(t["id"])
    return children


def subtree_ids(root_id, children):
    seen = set()
    stack = [root_id]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        for ch in children.get(x, []):
            if ch not in seen:
                stack.append(ch)
    return seen


def tokens_text(ids, by_id):
    return " ".join(by_id[i]["form"] for i in sorted(ids))


def is_finite_verb(tok):
    return tok["upos"] == "VERB" and tok["feats"].get("VerbForm") == "Fin"


def is_pronominal(tok):
    if tok["upos"] == "PRON":
        return True
    if "PronType" in tok["feats"]:
        return True
    if tok["feats"].get("Clitic") == "Yes":
        return True
    return False


def iter_conllu_files(root: Path):
    if not root.exists():
        raise FileNotFoundError(f"Input folder not found: {root.resolve()}")
    if not root.is_dir():
        raise NotADirectoryError(f"Input is not a folder: {root.resolve()}")

    files = sorted(root.rglob("*.conllu"))  # recursive
    if not files:
        raise FileNotFoundError(f"No .conllu files found under: {root.resolve()}")
    return files


def guess_xp_type(XP, xp_ids, by_id):
    """
    Heuristic XP type classifier:
      - PP: nominal head with a 'case' dependent (UD-style) OR head is ADP
      - DP: nominal head without case marker
      - AdvP: head is ADV (or INTJ, treated as Other unless you prefer AdvP)
      - AdjP: head is ADJ
      - Other: fallback
    """
    head_upos = XP["upos"]

    # Collect deprels of tokens in the subtree
    subtree_toks = [by_id[i] for i in xp_ids if i in by_id]

    # UD PP signal: 'case' attached to a nominal head (often ADP)
    has_case_marker = any(t["deprel"] == "case" for t in subtree_toks)

    if head_upos == "ADP":
        return "PP"
    if head_upos in {"NOUN", "PROPN"}:
        return "PP" if has_case_marker else "DP"
    if head_upos == "ADV":
        return "AdvP"
    if head_upos == "ADJ":
        return "AdjP"

    return "Other"


def main():
    xp_rows = []
    clause_rows = []

    for file_path in iter_conllu_files(INPUT_CONLLU_DIR):
        for meta, sent in read_conllu_sentences(file_path):
            if not sent:
                continue

            by_id = {t["id"]: t for t in sent}
            children = build_children(sent)

            text = meta.get("text", "")
            sent_id = meta.get("sent_id", "")

            for V in sent:
                if not is_finite_verb(V):
                    continue

                # Rightmost "che" dependent of V to the left of V
                che_cands = [
                    t for t in sent
                    if t["head"] == V["id"]
                    and t["deprel"] == "mark"
                    and t["lemma"] == "che"
                    and t["id"] < V["id"]
                ]
                if not che_cands:
                    continue
                CHE = max(che_cands, key=lambda t: t["id"])

                # Subject filter: exclude if any subject is postverbal (your original behavior)
                subj_heads = [
                    t for t in sent
                    if t["head"] == V["id"] and t["deprel"] in SUBJ_DEPRELS
                ]
                if any(s["id"] > V["id"] for s in subj_heads):
                    continue

                subj_subtree_union = set()
                for s in subj_heads:
                    if s["id"] < V["id"]:
                        subj_subtree_union |= subtree_ids(s["id"], children)

                # Collect all matching XPs for THIS (CHE, V) clause
                xp_matches = []
                for XP in sent:
                    if XP["head"] != V["id"]:
                        continue
                    if XP["deprel"] not in LP_DEPRELS:
                        continue
                    if XP["upos"] not in XP_UPOS:
                        continue
                    if XP["lemma"] == "non":
                        continue
                    if is_pronominal(XP):
                        continue
                    if not (CHE["id"] < XP["id"] < V["id"]):
                        continue
                    if XP["id"] in subj_subtree_union:
                        continue

                    xp_ids = subtree_ids(XP["id"], children)
                    xp_text = tokens_text(xp_ids, by_id)

                    span_start = min(xp_ids) if xp_ids else XP["id"]
                    span_end = max(xp_ids) if xp_ids else XP["id"]
                    span_len = len(xp_ids) if xp_ids else 1

                    xp_type = guess_xp_type(XP, xp_ids, by_id)

                    xp_matches.append({
                        "XP_id": XP["id"],
                        "XP_form": XP["form"],
                        "XP_lemma": XP["lemma"],
                        "XP_upos": XP["upos"],
                        "XP_deprel": XP["deprel"],
                        "XP_span": xp_text,

                        # requested additions
                        "XP_span_start_id": span_start,
                        "XP_span_end_id": span_end,
                        "XP_span_len": span_len,
                        "dist_CHE_to_XP": XP["id"] - CHE["id"],
                        "dist_XP_to_V": V["id"] - XP["id"],
                        "XP_type": xp_type,
                    })

                #only keep clauses where we found at least one XP
                if not xp_matches:
                    continue

                # Precedence = linear order by token id
                xp_matches.sort(key=lambda d: d["XP_id"])
                xp_count = len(xp_matches)

                clause_key = f"{sent_id}::CHE{CHE['id']}::V{V['id']}"

                # Clause-level row (ordered XP sequence)
                clause_rows.append({
                    "source_file": str(file_path.relative_to(INPUT_CONLLU_DIR)),
                    "sent_id": sent_id,
                    "clause_key": clause_key,
                    "sentence": text,

                    "V_id": V["id"],
                    "V_form": V["form"],
                    "V_lemma": V["lemma"],
                    "V_feats_raw": V.get("feats_raw", "_"),

                    "CHE_id": CHE["id"],
                    "CHE_form": CHE["form"],

                    "xp_count": xp_count,
                    "xp_ids": ",".join(str(x["XP_id"]) for x in xp_matches),
                    "xp_deprels": "|".join(x["XP_deprel"] for x in xp_matches),
                    "xp_upos": "|".join(x["XP_upos"] for x in xp_matches),
                    "xp_types": "|".join(x["XP_type"] for x in xp_matches),
                    "xp_spans": " || ".join(x["XP_span"] for x in xp_matches),
                })

                # XP-level rows (one per XP) with rank inside the clause
                for rank, x in enumerate(xp_matches, start=1):
                    xp_rows.append({
                        "source_file": str(file_path.relative_to(INPUT_CONLLU_DIR)),
                        "sent_id": sent_id,
                        "clause_key": clause_key,
                        "sentence": text,

                        "V_id": V["id"],
                        "V_form": V["form"],
                        "V_lemma": V["lemma"],
                        "V_feats_raw": V.get("feats_raw", "_"),

                        "CHE_id": CHE["id"],
                        "CHE_form": CHE["form"],

                        "xp_count_in_clause": xp_count,
                        "xp_rank": rank,
                        **x,
                    })

    # Write XP-level output (your requested OUTPUT_CSV name)
    xp_fieldnames = [
        "source_file",
        "sent_id",
        "clause_key",
        "sentence",

        "V_id", "V_form", "V_lemma", "V_feats_raw",
        "CHE_id", "CHE_form",

        "xp_count_in_clause",
        "xp_rank",

        "XP_id", "XP_form", "XP_lemma", "XP_upos", "XP_deprel",
        "XP_span",

        # requested additions
        "XP_span_start_id",
        "XP_span_end_id",
        "XP_span_len",
        "dist_CHE_to_XP",
        "dist_XP_to_V",
        "XP_type",
    ]
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=xp_fieldnames)
        writer.writeheader()
        writer.writerows(xp_rows)

    # Optional clause-level output (adding this mainly for inspection and debugging)
    if OUTPUT_CLAUSE_CSV:
        clause_fieldnames = [
            "source_file",
            "sent_id",
            "clause_key",
            "sentence",

            "V_id", "V_form", "V_lemma", "V_feats_raw",
            "CHE_id", "CHE_form",

            "xp_count",
            "xp_ids", "xp_deprels", "xp_upos", "xp_types",
            "xp_spans",
        ]
        with open(OUTPUT_CLAUSE_CSV, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=clause_fieldnames)
            writer.writeheader()
            writer.writerows(clause_rows)


if __name__ == "__main__":
    main()
