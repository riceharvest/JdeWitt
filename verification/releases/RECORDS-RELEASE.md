# q3-4b RDO full 0.9 — the records release, verifiable in a clone

`verification/releases/q3-4b-rdo-full09-records/` is the **records-only** release for the
board-clearing arm: the same `README.md`, `evaluation.json` and `evidence/` files the signed
bundle carries, plus an index (`files.json`) that names exactly the bytes committed there.
It exists because the sealed bundle next door **cannot** pass `verify-release` in a clone,
for a reason no prose can fix:

- its seal indexes `model-merged.gguf` (4,280,406,080 B, sha256 `ab0790f7…a497b2be`), which
  is gitignored and 4.3 GB — the repository cannot commit it;
- its index is **signed** (`signature.json` covers `files_index_digest`), so dropping that
  name or adding `SIGNED-README.md` / `README.built.md` / `release-signing-key.pub.pem`
  after the fact would invalidate the seal.

So the sealed bundle is left exactly as built, and the records it ships are re-indexed here:

```
$ jdewitt verify-release verification/releases/q3-4b-rdo-full09-records
{"valid": true, "files": 9, "bytes": 46618,
 "release_identity": "e2b4b596700f8a2d…", "ledger_present": true,
 "evidence_entries": 5, "ledger_digest": "d0276333…",
 "scope": "File integrity only, not independent proof of model quality or authenticity"}
```

`files: 9` counts every file on disk (`files.json` and `evidence.json` included); the index
names **8**: `README.md`, `evaluation.json` and the six `evidence/` records. The
`release_identity` is the sealed one, because it is `digest({evaluation.json, README.md})`
and both are byte-identical to the signed set (`d535ae6a…` and `bb4ff09…`). The 5-entry
chained evidence ledger travels too, so `release-claims` and the ledger check both work.

**What this directory is not:** it is not re-signed, carries no weight, and does not replace
the sealed bundle's authority over the artifact digest. The seal remains the thing that
attests `ab0790f7…`; this is the thing that can be checked in a clone.

## Reproduce

```bash
python verification/releases/make_records_release.py           # rebuild the index, re-verify
python verification/releases/make_records_release.py --check   # exit 0
python verification/releases/release-check.py                  # both directories, one JSON
```

`release-check.py` also records the third case — the **sealed** bundle in a scratch tree
with the 4.3 GB artifact hardlinked under its indexed name, the signed README restored and
the three post-signing extras removed. That run reports `valid: true, files: 13,
bytes: 4281395348` and is what proves the sealed index itself is correct; the only obstacle
in a clone is the uncommitted weight. Both results are in
`verification/release-records-verify.json`.
