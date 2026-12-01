# NSE 2018 security-master acquisition log

**Research date:** 2026-12-01  
**Branch:** `research/identity-evidence-linkage`  
**Status:** Discovery completed; original 2018 security-master files not yet acquired; external request not sent  
**Scope:** NSE Capital Market, 2018 Q1/Q2, 11 unresolved identity-transition candidates

## Executive result

The official NSE material reviewed confirms that the historical `security.gz` / `nnf_security.gz` security masters were member-side Extranet files, distinct from public bhavcopy files. NSE's public website dissemination of the newer MII security file began on 05-Feb-2024. No official public source located in this acquisition pass exposes the original 2018 daily security-master snapshots.

Therefore:
- **0 of 124** requested 2018 daily security-master files acquired in this pass.
- **0 of 22** boundary-date security-master snapshots acquired.
- Existing 124 hash-checked daily bhavcopy archives and 22 observed identity rows remain unchanged.
- The 11 identity transitions remain `UNREVIEWED`; all 11 assessments remain `UNRESOLVED`.
- No identity-history interval or corporate-action approval was created.

## Official NSE source findings

| Source | What it establishes | What it does not establish |
|---|---|---|
| [NSE Circular NSE/MSD/56202 (29-Mar-2023)](https://archives.nseindia.com/content/circulars/MSD56202.pdf) | Identifies legacy CM `nnf_security.gz` as the Security Master File in the `/common/ntneat` Extranet folder, and separately identifies the public CM bhavcopy. | Does not provide 2018 files or establish public historical security-master availability. |
| [NSE Circular NSE/MSD/60315 (19-Jan-2024)](https://nsearchives.nseindia.com/content/circulars/MSD60315.pdf) | States that daily MII security/contract master files would additionally be published on the NSE website from 05-Feb-2024. | Does not retroactively establish 2018 public archive coverage. |
| [NSE Circular NSE/MSD/67344 (28-Mar-2025)](https://nsearchives.nseindia.com/content/circulars/MSD67344.pdf) | Documents `security.gz` and `nnf_security.gz` member Extranet paths and distinguishes the NSE-listed MII file from the NSE-plus-BSE-exclusive interoperability file. | Does not supply historical 2018 files. |
| [NSE Masters Data specification v1.6 (05-May-2025)](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/NSE-Masters%20Data-v1.6.pdf) | Describes current Capital Market security master structure, including header market/version/date and record fields for token, symbol, series, instrument type, permission, dates, delete flag, face value and ISIN. | It is a 2025 specification; it cannot be assumed to be the exact 2018 schema. |
| [NSE Department-wise Contacts](https://www.nseindia.com/static/contact/corporate-office) | Currently lists NSE Data & Analytics at `marketdata@nse.co.in`, telephone `+91-22-26598385`. | Does not confirm data retention, access entitlement, price, licensing or availability of 2018 files. |

### Schema implications

The 2025 specification describes pipe-delimited records and a header date represented as seconds elapsed since 01-Jan-1980. It also documents symbol, series, ISIN, listing date, ex-date and record date fields. These are useful fields to request and inspect, but a 2018 archive must be accompanied by its contemporaneous schema/version. Do not parse a recovered 2018 file by blindly applying the 2025 schema.

### Acquisition route

The most defensible next route is a written request to NSE Data & Analytics asking:
1. Whether original 2018 daily `security.gz` / `nnf_security.gz` files are retained.
2. Whether the archive can be supplied for all 124 captured sessions, or the 22 transition boundary sessions at minimum.
3. Whether NSE can provide the contemporaneous 2018 schema and file-generation/effective-date semantics.
4. If originals are unavailable, whether NSE can provide a certified historical extract or written confirmation of non-retention and explain whether any extract is reconstructed.
5. Applicable fees, licence terms and permitted research use.

The detailed request is maintained at:
`research_model/data_sources/requests/nse_2018_security_master_evidence_request.md`

**External submission state: NOT SENT.** No email was sent by this workflow. A repository commit cannot submit an external request.

## Candidate coverage requested

The authoritative candidate list is:
`data/research_model/reviews/year=2018/q1-q2/identity_transition_candidates.csv`

It contains 11 securities and 22 boundary observations:
- AMRUTANJAN
- AVANTIFEED
- CONCOR
- FILATEX
- INDNIPPON
- LUMAXTECH
- MARATHON
- MCDOWELL-N
- NBCC
- PHILIPCARB
- UNIPLY

The exact last-old and first-new dates, source URLs and hashes remain in that ledger. This log deliberately does not duplicate or alter those values.

## Integrity and safety controls for any response from NSE

For each returned artifact:
- Preserve the original bytes without rewriting or recompressing.
- Record the original filename, represented session date, generation timestamp/timezone if available, retrieval timestamp and source route.
- Compute SHA-256 and byte length from the exact received bytes.
- Store the contemporaneous schema/version and any NSE cover letter or provenance statement.
- Extract candidate rows only into a separate normalized observation file; never overwrite the original.
- Keep old and new ISINs as distinct securities unless an authorized human reviewer approves a relationship using sufficient venue-specific evidence.
- Record explicit missing dates, missing files, partial responses and licensing restrictions.

A later-generated extract, current MII file, bhavcopy, issuer annual report or MSEI circular must not be relabelled as an original 2018 NSE security-master snapshot.

## Next actions

- [ ] Submit the prepared request to `marketdata@nse.co.in` through an authorized external email channel.
- [ ] Record the actual sent timestamp, recipient, message ID/reference and any acknowledgement; do not mark sent until evidence exists.
- [ ] Follow up with NSE for archive retention and licensed access terms.
- [ ] Capture every response and supplied file with immutable provenance and SHA-256.
- [ ] Validate file schema/version and date semantics before parsing.
- [ ] Reconcile the 22 boundary sessions against the existing bhavcopy observations.
- [ ] Keep all 11 transitions unresolved pending independent human review.

## Change boundary

This step changes documentation only. It does not change:
- `main`
- the original capture manifest or captured source archives
- the 2018 bhavcopy archives
- the 11 candidate review statuses or assessments
- `security_identity_history.csv`
- production, shadow, ranking or model-training code
