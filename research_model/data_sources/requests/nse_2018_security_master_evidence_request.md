# NSE 2018 daily Capital Market security-master evidence request

**Status:** Prepared for external submission; not sent  
**Purpose:** Obtain original, date-stamped NSE security-master files to independently verify the 11 unresolved 2018 ISIN transitions.  
**Scope:** Research-only. No transition is approved by this request or by the existing bhavcopy observations.

## Why this request is necessary

NSE Circular **NSE/CMO/050/2008** describes daily `security.gz` and `nnf_security.gz` files distributed to members through the Extranet. The circular explicitly adds an ISIN field and identifies symbol and series fields.

NSE Circular **NSE/MSD/56202** (29-Mar-2023) distinguishes the legacy CM Security Master File (`nnf_security.gz`) in the `/common/ntneat` Extranet folder from the legacy CM bhavcopy (`cmDDMMMYYYYbhav.csv.zip`) available on the public all-reports page.

The repository now verifies 22 old/new symbol-series-ISIN observations in official NSE daily bhavcopy ZIPs. These are market-data observations, not the date-stamped security-master records needed to establish the exchange's own security identity state.

## Requested records

Please provide the original, contemporaneous NSE Capital Market security-master files for the 2018 Q1 and Q2 trading sessions (preferably all 124 captured sessions), or at minimum the 22 boundary sessions listed in `data/research_model/reviews/year=2018/q1-q2/identity_transition_candidates.csv`.

Requested file formats:
- Original `security.gz` and/or `nnf_security.gz` member-distribution files, without conversion or re-export
- Original filenames and the session/effective date represented by each file
- Original file-generation timestamp and timezone, where recorded
- Applicable schema/format version and any contemporaneous field-definition circular
- Official retrieval route, archive identifier, or written confirmation if historical files are no longer retained

Required fields, where present:
- Security token
- Trading symbol
- Series
- Instrument type
- ISIN
- Listing/trading permission and security status
- Any effective-date, activation-date, suspension, or change-status fields

If the original daily files are unavailable, please provide the official NSE circulars, notices, or certified historical extract that records the old and new ISIN, symbol, series, and NSE implementation date for each affected security.

## Candidate boundary dates

The current candidate ledger contains 11 unresolved transitions and the exact last-old/first-new NSE bhavcopy dates and SHA-256 values. Use that ledger as the authoritative request list; do not infer or pre-approve any transition from the candidate labels.

## Evidence handling requested

For every supplied file or extract, preserve:
- Exact original bytes
- Original filename and date
- Source system and retrieval timestamp
- Byte length and SHA-256
- Schema/version and a page, field, or row locator for each identity assertion

Please distinguish the date a new ISIN was allotted by a depository from the NSE trading-effective date, ex-date, record date, and the date first observed in bhavcopy. These dates must not be collapsed into one effective date.

## Submission route

NSE's public End-of-Day/Historical Data page lists `marketdata@nse.co.in` for historical-data enquiries. Confirm current access, licensing, and retention terms directly with NSE before submitting or paying for any data.

## Safety and approval controls

- This is a request for primary evidence only.
- Do not join different ISINs or create an identity-history interval on receipt.
- Preserve conflicting issuer statements (notably MARATHON) without choosing a preferred value.
- Keep all 11 candidate transitions `UNREVIEWED` and all 11 assessments `UNRESOLVED` until independent human review and venue-specific evidence are complete.
- No production, shadow-trading, or ranking code is changed by this research request.
