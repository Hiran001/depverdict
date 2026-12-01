# Reference documents

`depverdict/fix/tls.py` quotes one sentence of the wwPDB deposition policy,
*wwPDB Policies and Processing Procedures, Section A: wwPDB Policies*,
version 5.5 of March 2025:

> All atoms described by TLS records must have associated ANISOU records.

The policy is published by the wwPDB at
<https://www.wwpdb.org/documentation/policy>, which carries version 5.6
of October 2026 and retains the sentence. Its text is not redistributed
here.

`tests/test_tls_repair.py` compares the quoted sentence against a local
text extract of the policy at `refs/wwpdb/wwPDB-A-2025Mar-V5.5.txt`, the
path `depverdict/fix/tls.py` records as its source. Where that file is
absent the comparison does not run, and the test reports itself skipped
with that reason rather than passing. To run it, save the text of the
policy to that path.
