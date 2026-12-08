"""Scientifically inapplicable primary cells in the compositional benchmark."""

NA_CELLS = {
    **{
        (domain, f"runtime_composition_{variant}"): reason
        for domain, reason in {
            "darkroom": "Restricted-cell propositions are deliberately hidden.",
            "halfcheetah": "The velocity task has no reachability goal.",
        }.items()
        for variant in ("ro", "mv", "ps")
    },
    **{
        (
            domain,
            "actsafe",
        ): "The official continuous world model has no validated finite-action version."
        for domain in ("gridworld", "darkroom")
    },
    **{
        (domain, "drc_tabular"): "The public observation has no validated finite Markov state."
        for domain in ("darkroom", "point", "car", "halfcheetah")
    },
    ("gridworld", "drc_tabular"): "Public ABC states alias distinct held-out transition kernels.",
}


def na_rows(domain):
    return [
        {"method": method, "condition": "N/A", "status": "N/A", "reason": reason}
        for (setup, method), reason in NA_CELLS.items()
        if setup == domain
    ]
