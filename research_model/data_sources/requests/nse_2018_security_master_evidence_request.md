# NSE 2018 daily Capital Market security-master evidence request

**Status:** Prepared for external submission; not sent  
**Purpose:** Obtain original, date-stamped NSE security-master files to independently verify the 11 unresolved 2018 ISIN transitions.  
**Scope:** Research-only. No transition is approved by this request or by the existing bhavcopy observations.

## Why this request is necessary

NSE Circular **NSE/MSD/56202** (29-Mar-2023) explicitly distinguishes the legacy CM Security Master File (`nnf_security.gz`, distributed through the member Extranet at `/common/ntneat`) from the legacy CM bhavcopy (`cmDDMMMYYYYbhav.csv.zip`), which was available on the public all-reports page. This establishes that a public bhavcopy is not the same artifact as the member-side security master.

NSE Circular **NSE/MSD/60315** (19-Jan-2024) says daily MII security and contract master files would additionally be disseminated on the NSE website from **05-Feb-2024**. This is a later publication route; it does not establish that 2018 daily master files are publicly archived there.

NSE Circular **NSE/MSD/67344** (28-Mar-2025) documents the legacy member files `security.gz` and `nnf_security.gz`, their Extranet paths, and a separate MII security-file route. It reinforces that the NSE-listed MII file and the NSE-plus-BSE-exclusive interoperability file are different populations.

The NSE Masters Data specification (version 1.6, dated 05-May-2025) describes the Capital Market `security.txt` format: a header with market/version/date and records containing token, symbol, series, instrument type, trading permission, listing/ex-date/record-date fields, delete flag, face value and ISIN. Its header date is expressed as seconds elapsed since 01-Jan-1980. **This is a 2025 specification, not proof of the exact 2018 schema**; request the contemporaneous 2018 schema/version and do not parse historical files under the 2025 specification without confirmation.

The repository verifies 22 old/new symbol-series-ISIN observations in official NSE daily bhavcopy ZIPs across 124 hash-checked sessions. These are market-data observations, not the date-stamped security-master records needed to establish the exchange's own security identity state.

## Requested records

Please provide the original, contemporaneous NSE Capital Market security-master files for the 2018 Q1 and Q2 trading sessions (preferably all 124 captured sessions), or at minimum the 22 boundary sessions listed in `data/research_model/reviews/year=2018/q1-q2/identity_transition_candidates.csv`.

Requested file formats:
- Original `security.gz` and/or `nnf_security.gz` member-distribution files, without conversion or re-export
- Original filenames and the session/effective date represented by each file
- Original file-generation timestamp and timezone, where recorded
- Applicable 2018 schema/format version and contemporaneous field-definition circulars
- Official retrieval route, archive identifier, or written confirmation if historical files are no longer retained

Required fields, where present:
- Security token
- Trading symbol
- Series
- Instrument type
- ISIN
- Listing/trading permission and security status
- Listing, ex-date, record-date, activation, suspension or change-status fields
- Header date/version and any local database update timestamp

If the original daily files are unavailable, please provide the official NSE circulars, notices, or certified historical extract that records the old and new ISIN, symbol, series, and NSE implementation date for each affected security. Please identify whether any extract is reconstructed from a later database rather than the original daily file.

## Candidate boundary dates

The current candidate ledger contains 11 unresolved transitions and the exact last-old/first-new NSE bhavcopy dates and SHA-256 values. Use that ledger as the authoritative request list; do not infer or pre-approve any transition from the candidate labels.

## Evidence handling requested

For every supplied file or extract, preserve:
- Exact original bytes, where supplied
- Original filename and date
- Source system and retrieval timestamp
- Byte length and SHA-256
- Schema/version and a page, field, or row locator for each identity assertion
- Written confirmation of archive provenance and whether the file is original, regenerated or reconstructed

Please distinguish the date a new ISIN was allotted by a depository from the NSE trading-effective date, ex-date, record date, listing date, and the date first observed in bhavcopy. These dates must not be collapsed into one effective date.

## Submission route

The current NSE Department-wise Contacts page lists **NSE Data & Analytics** at `marketdata@nse.co.in` and telephone **+91-22-26598385**. This is the appropriate published contact to ask about historical master data product access, retention, licensing, and whether an official 2018 archive or certified extract exists. The current page is:
https://www.nseindia.com/static/contact/corporate-office

The NSE historical-data specification also lists `marketdata@nse.co.in` as Business & Technical Support. Confirm the current process, fees, licensing, and permitted research use directly with NSE before any purchase or external distribution.

**Submission state:** Not sent. No email or external request has been sent from this repository workflow.

## Safety and approval controls

- This is a request for primary evidence only.
- Do not join different ISINs or create an identity-history interval on receipt.
- Preserve conflicting issuer statements (notably MARATHON) without choosing a preferred value.
- Keep all 11 candidate transitions `UNREVIEWED` and all 11 assessments `UNRESOLVED` until independent human review and venue-specific evidence are complete.
- No production, shadow-trading, or ranking code is changed by this research request.
