"""Compare two crawls site by site, and tell a difference from chance."""

from collections.abc import Iterable, Sequence
from functools import reduce

import pandas as pd

from openwpm_utils._crawl import OUTCOMES, RECORDED, Crawl, final_visits
from openwpm_utils._records import SYMBOL
from openwpm_utils._stats import column_means, log2_ratio


def _match(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    triples = a.merge(b, "outer", ["site_url", *SYMBOL], suffixes=("_a", "_b"))
    triples = triples.fillna({"calls_a": 0, "calls_b": 0})
    in_a, in_b = triples.calls_a > 0, triples.calls_b > 0
    found = {"both": in_a & in_b, "A only": in_a & ~in_b, "B only": in_b & ~in_a}
    return triples.assign(**found)


class Comparison:
    """Crawls A and B on the sites that all given crawls visited.

    ``floors`` are pairs of crawls with the same configuration, which differ by chance.
    ``sites`` limits the comparison, for example to the ``ok`` of another one.
    A site counts with its final_visits(), as 0 if that is not ok. Tables that a crawl
    lacks are left out.
    """

    sites: pd.Index
    ok: pd.Index
    """The sites that are ok in every crawl."""
    triples: pd.DataFrame
    """Calls in A and in B per site, symbol and operation, and who recorded any."""

    def __init__(
        self,
        a: Crawl,
        b: Crawl,
        floors: Sequence[tuple[Crawl, Crawl]] = (),
        sites: Iterable[str] | None = None,
    ) -> None:
        if any(x.visits.index.isin(y.visits.index).any() for x, y in floors):
            raise ValueError("a floor needs two crawls, not the same one twice")
        crawls = [a, b, *(crawl for floor in floors for crawl in floor)]
        if any(crawl.rename_symbol != a.rename_symbol for crawl in crawls):
            raise ValueError("load all crawls with the same rename_symbol")
        finals = [final_visits(crawl) for crawl in crawls]
        common = reduce(pd.Index.intersection, [final.index for final in finals])
        wanted = common if sites is None else pd.Index(sites)
        if len(lacking := wanted.difference(common)):
            raise ValueError(f"not visited in every crawl: {', '.join(lacking[:9])}")
        self.sites = common[common.isin(wanted)]
        if self.sites.empty:
            raise ValueError("no site to compare was visited in every crawl")

        tables = [name for name in RECORDED if all(name in final for final in finals)]
        self._outcomes, self._recorded, symbols = [], [], []
        for crawl, final in zip(crawls, finals, strict=True):
            final = final.loc[self.sites]
            ok = final.outcome == "ok"
            self._outcomes.append(
                pd.DataFrame({o: final.outcome == o for o in OUTCOMES}).astype(int)
            )
            self._recorded.append(final[tables].mul(ok, axis=0))
            calls = crawl.symbols.merge(final.visit_id[ok].reset_index())
            symbols.append(calls.drop(columns="visit_id"))
        self.ok = self.sites[
            pd.concat([o.ok for o in self._outcomes], axis=1).all(axis=1)
        ]
        self._matched = list(map(_match, symbols[::2], symbols[1::2]))
        self.triples = self._matched[0]
        pairs = [crawl.symbols[SYMBOL].drop_duplicates() for crawl in crawls]
        self._pairs = reduce(pd.merge, pairs)

    def outcome_changes(self) -> pd.DataFrame:
        """Sites per outcome in A (rows) and in B (columns)."""
        table = self._outcomes[0].T @ self._outcomes[1]
        return table.rename_axis(index="A \\ B")

    def measures(self) -> pd.DataFrame:
        """Totals and paired differences of what A and B recorded."""
        a, b = self._recorded[:2]
        return pd.DataFrame(
            {
                "A": a.sum(),
                "B": b.sum(),
                "B/A": b.sum() / a.sum(),
                **column_means(log2_ratio(a, b), "log2 B/A"),
                "sites A more": (a > b).sum(),
                "equal": (a == b).sum(),
                "sites B more": (a < b).sum(),
            }
        )

    def symbols(self) -> pd.DataFrame:
        """Sites per (symbol, operation) that recorded it in both, only in A or B."""
        by_symbol = self.triples.groupby(SYMBOL, dropna=False)
        table = by_symbol[["both", "A only", "B only"]].sum()
        return table.assign(net=table["B only"] - table["A only"]).sort_values(
            "net", key=abs, ascending=False
        )

    def noise(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Tell a difference from chance: the distances and the shifts.

        Distance: mean of the absolute differences. "excess" is that of A-B minus the
        mean of the floors. Shift: mean of the signed differences, second minus first.

        A difference on a site is -1, 0 or 1 for an outcome, log2((B + 1) / (A + 1)) for
        a count, and 1 - Jaccard index for the sets of (symbol, operation) pairs. JS
        measures cover the pairs that every crawl recorded on some site. Without any,
        they are left out.
        """
        if len(self._matched) == 1:
            raise ValueError("without floors, chance is unknown")
        differences = []
        for i, triples in enumerate(self._matched):
            a, b = 2 * i, 2 * i + 1
            counts = log2_ratio(self._recorded[a], self._recorded[b])
            table = (self._outcomes[b] - self._outcomes[a]).join(
                counts.drop(columns=["javascript", "JS pairs"])
            )
            if len(self._pairs):
                shared = triples.merge(self._pairs, on=SYMBOL)
                n = shared.groupby("site_url").sum(numeric_only=True)
                in_a, in_b = n.both + n["A only"], n.both + n["B only"]
                js = {
                    "JS pair set": 1 - n.both / (in_a + n["B only"]),
                    "shared JS pairs": log2_ratio(in_a, in_b),
                    "JS calls": log2_ratio(n.calls_a, n.calls_b),
                }
                # Two empty sets are equal, so sites without any pair get a 0.
                table = table.join(pd.DataFrame(js).reindex(self.sites, fill_value=0))
            differences.append(table)

        ab, *floors = differences
        named = {"A-B": ab, **{f"floor {i}": f for i, f in enumerate(floors, 1)}}
        excess = ab.abs() - sum(floor.abs() for floor in floors) / len(floors)
        distances = {name: signed.abs().mean() for name, signed in named.items()}
        shifts = [column_means(signed, name) for name, signed in named.items()]
        return (
            pd.DataFrame({**distances, **column_means(excess, "excess")}),
            pd.concat(shifts, axis=1).drop(index="JS pair set", errors="ignore"),
        )
