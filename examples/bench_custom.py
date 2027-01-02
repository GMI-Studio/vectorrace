"""Developer-owned example: seeded projection shortlist with exact cosine rerank.

This is executed by the developer, never by the workbench server.
"""

import argparse
from pathlib import Path

from vectorbench.race.bench.catalog import Catalog
from vectorbench.race.bench.datasets import canonical
from vectorbench.race.bench.measure import SEED, measure, np
from vectorbench.race.bench.runner import DEFAULT_CATALOG, load_bundle


def projection(shortlist):
    def build(documents):
        rng = np.random.default_rng(SEED)
        matrix = rng.standard_normal((documents.shape[1], 24), dtype=np.float32)
        projected = documents @ matrix

        def search(query, k):
            # Stable order breaks ties by the already sorted document IDs.
            rough = np.argsort(-(projected @ (query @ matrix)), kind="stable")[:shortlist]
            rough.sort()
            ranked = rough[np.argsort(-(documents[rough] @ query), kind="stable")[:k]]
            return ranked

        return search, documents.nbytes + matrix.nbytes + projected.nbytes
    return build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="directory for two result JSON files")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--external", action="store_true", help="write artifacts without local timing receipts")
    args = parser.parse_args()
    ident, meta, docs, queries = load_bundle(args.workload)
    args.out.mkdir(parents=True, exist_ok=False)
    catalog = None if args.external else Catalog(args.catalog)
    for shortlist in (16, 32):
        result = measure("projection-shortlist", f"shortlist={shortlist}; dimensions=24; seed=71",
                         ident, meta, docs, queries, projection(shortlist))
        if catalog is not None:
            catalog.receipt(result)
        path = args.out / f"projection-{shortlist}.json"
        path.write_text(canonical(result), encoding="utf8")
        print(path)


if __name__ == "__main__":
    main()
