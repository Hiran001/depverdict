# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The orchestration surface: the state, the catalogue, the policy and the
driver that runs the decision loop.

The package supplies measurements, operations and gates. The next step is
chosen by a caller of `driver.run`. The command line, the server and the
end-to-end chain all take that choice from the package's own deterministic
policy (`policy.chooser`), which ranks what the state record implies and
records why each operation was proposed. A caller may supply a chooser of
its own, an agent among them, and reads the same surface, so that surface
is built to be complete enough to decide from and explicit enough that an
absence cannot be mistaken for a good number.

`state` answers "what is the state of this structure right now", for one
model, and every field it returns carries its own provenance and its own
failure.

Submodules are imported by their own callers rather than here, so that a
module added to this package later cannot break an import of one that is
already in use.
"""
