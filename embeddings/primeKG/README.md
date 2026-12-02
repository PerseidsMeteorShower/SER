The KG database and index cache are created here automatically from the original KG during the first initialization.

SER updates the KG during self-evolution. When switching datasets, remove the existing KG database and index cache so they can be rebuilt from the original KG. This prevents knowledge learned from one dataset from carrying over to another and preserves comparability across experiments.
